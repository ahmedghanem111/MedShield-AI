import json
from datetime import timezone

from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile, status
from fastapi.responses import Response
from sqlalchemy import func
from sqlalchemy.orm import Session

from app.core.config import settings
from app.core.jobs import enqueue_audit
from app.core.security import get_current_user_id
from app.db.database import get_db
from app.models.audit_model import AuditSession
from app.schemas.audit_schema import (
    AuditDetailResponse,
    AuditHistoryItem,
    AuditHistoryResponse,
    AuditSummary,
    SliceResult,
)
from app.services.result_storage import read_result_image
from app.services.scan_upload import (
    ScanUploadError,
    is_zip_filename,
    unpack_upload,
)
from app.services.staging_storage import store_encrypted_upload
from app.services.zip_service import file_extension

router = APIRouter(prefix="/api/uploads", tags=["Uploads"])

ALLOWED_UPLOAD_SUFFIXES = {
    ".zip",
    ".png",
    ".jpg",
    ".jpeg",
    ".bmp",
    ".tif",
    ".tiff",
    ".webp",
    ".dcm",
    ".dicom",
    ".nii",
    ".nii.gz",
    ".h5",
    ".hdf5",
}


def _as_utc(value):
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value


def _parse_result(audit: AuditSession) -> tuple[AuditSummary | None, list[SliceResult]]:
    if not audit.result_json:
        return None, []
    try:
        payload = json.loads(audit.result_json)
    except json.JSONDecodeError:
        return None, []
    summary = payload.get("summary")
    slices = payload.get("slices") or []
    return (
        AuditSummary(**summary) if summary else None,
        [SliceResult(**item) for item in slices],
    )


def _history_item(audit: AuditSession) -> AuditHistoryItem:
    summary, _ = _parse_result(audit)
    return AuditHistoryItem(
        audit_id=audit.id,
        original_filename=audit.original_filename,
        status=audit.status,
        files_count=audit.files_count,
        created_at=_as_utc(audit.created_at),
        overall_is_fake=None if summary is None else summary.overall_is_fake,
        overall_has_tumor=None if summary is None else summary.overall_has_tumor,
        slices_count=None if summary is None else summary.slices_count,
    )


async def _create_audit(file: UploadFile, user_id: int, db: Session) -> dict:
    filename = (file.filename or "").strip()
    if not filename:
        await file.close()
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Please choose a scan file or ZIP archive",
        )

    extension = ".zip" if is_zip_filename(filename) else file_extension(filename)
    if extension not in ALLOWED_UPLOAD_SUFFIXES:
        await file.close()
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Unsupported file type. Upload a ZIP, PNG, JPG, DICOM, NIfTI, or HDF5 MRI file.",
        )

    try:
        content = await file.read(settings.MAX_UPLOAD_SIZE + 1)
    finally:
        await file.close()

    if len(content) > settings.MAX_UPLOAD_SIZE:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail="Upload exceeds the 80 MB limit",
        )

    try:
        files = unpack_upload(filename, content)
    except ScanUploadError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    audit = AuditSession(
        user_id=user_id,
        original_filename=filename[:255],
        status="queued",
        files_count=len(files),
    )
    db.add(audit)

    try:
        db.commit()
        db.refresh(audit)
    except Exception:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Could not create audit session",
        )

    try:
        storage_id = store_encrypted_upload(audit.id, content)
        audit.storage_id = storage_id
        db.commit()
        db.refresh(audit)
        enqueue_audit(audit.id, storage_id)
    except Exception as exc:
        db.rollback()
        try:
            failed_audit = (
                db.query(AuditSession)
                .filter(AuditSession.id == audit.id)
                .first()
            )
            if failed_audit is not None and failed_audit.status == "queued":
                failed_audit.status = "failed"
                failed_audit.error_message = "Could not queue audit for processing"
                db.commit()
        except Exception:
            db.rollback()
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Could not confirm that the audit was queued. Check its status before retrying.",
        ) from exc

    return {
        "message": "Scan accepted for background processing",
        "audit_id": audit.id,
        "status": "queued",
        "files_count": len(files),
        "files": [
            {"filename": item["filename"], "size": item["size"]}
            for item in files
        ],
    }


@router.get("/audits", response_model=AuditHistoryResponse)
def list_audit_sessions(
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    user_id: int = Depends(get_current_user_id),
    db: Session = Depends(get_db),
):
    user_filter = AuditSession.user_id == user_id
    total = db.query(func.count(AuditSession.id)).filter(user_filter).scalar() or 0
    records = (
        db.query(AuditSession)
        .filter(user_filter)
        .order_by(AuditSession.created_at.desc(), AuditSession.id.desc())
        .offset(offset)
        .limit(limit)
        .all()
    )
    return AuditHistoryResponse(
        items=[_history_item(audit) for audit in records],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.post("", status_code=status.HTTP_202_ACCEPTED)
@router.post("/", status_code=status.HTTP_202_ACCEPTED)
async def upload_scan(
    file: UploadFile = File(...),
    user_id: int = Depends(get_current_user_id),
    db: Session = Depends(get_db),
):
    return await _create_audit(file, user_id, db)


@router.post("/zip", status_code=status.HTTP_202_ACCEPTED)
async def upload_zip(
    file: UploadFile = File(...),
    user_id: int = Depends(get_current_user_id),
    db: Session = Depends(get_db),
):
    if not file.filename or not is_zip_filename(file.filename):
        await file.close()
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Please upload a ZIP file",
        )
    return await _create_audit(file, user_id, db)


@router.get("/audits/{audit_id}", response_model=AuditDetailResponse)
def get_audit_session(
    audit_id: int,
    user_id: int = Depends(get_current_user_id),
    db: Session = Depends(get_db),
):
    audit = (
        db.query(AuditSession)
        .filter(
            AuditSession.id == audit_id,
            AuditSession.user_id == user_id,
        )
        .first()
    )

    if audit is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Audit session not found",
        )

    summary, slices = _parse_result(audit)
    return AuditDetailResponse(
        audit_id=audit.id,
        status=audit.status,
        files_count=audit.files_count,
        original_filename=audit.original_filename,
        created_at=_as_utc(audit.created_at),
        error_message=audit.error_message,
        summary=summary,
        slices=slices,
    )


@router.get("/audits/{audit_id}/slices/{slice_index}/{kind}")
def get_audit_slice_image(
    audit_id: int,
    slice_index: int,
    kind: str,
    user_id: int = Depends(get_current_user_id),
    db: Session = Depends(get_db),
):
    if kind not in {"preview", "overlay", "heatmap", "gradcam"}:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Image not found")

    audit = (
        db.query(AuditSession)
        .filter(
            AuditSession.id == audit_id,
            AuditSession.user_id == user_id,
        )
        .first()
    )
    if audit is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Audit session not found",
        )

    try:
        content = read_result_image(audit_id, f"{slice_index}_{kind}.png")
    except (FileNotFoundError, ValueError, OSError):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Result image not found",
        )

    return Response(content=content, media_type="image/png")
