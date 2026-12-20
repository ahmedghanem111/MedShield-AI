import logging
from datetime import datetime, timezone

from sqlalchemy.orm import Session

from app.db import base  # Register all SQLAlchemy models
from app.db.database import SessionLocal
from app.models.audit_model import AuditSession
from app.services.inference_service import analyze_upload, dump_result
from app.services.staging_storage import (
    delete_staged_upload,
    read_encrypted_upload,
)

logger = logging.getLogger(__name__)


def process_audit(audit_id: int, storage_id: str) -> dict:
    db: Session = SessionLocal()
    owns_processing = False

    try:
        audit = (
            db.query(AuditSession)
            .filter(AuditSession.id == audit_id)
            .first()
        )

        if audit is None:
            raise ValueError("Audit session not found")

        if audit.status != "queued":
            return {
                "audit_id": audit_id,
                "status": audit.status,
                "message": "Audit is not queued",
            }

        audit.status = "processing"
        audit.error_message = None
        audit.updated_at = datetime.now(timezone.utc)
        db.commit()
        owns_processing = True

        encrypted_upload = read_encrypted_upload(audit_id, storage_id)
        result = analyze_upload(audit.id, audit.original_filename, encrypted_upload)

        audit.status = "completed"
        audit.result_json = dump_result(result)
        audit.files_count = result["summary"]["slices_count"]
        audit.updated_at = datetime.now(timezone.utc)
        db.commit()
        owns_processing = False

        try:
            deleted = delete_staged_upload(storage_id)
            if not deleted:
                logger.warning(
                    "Staged file was already missing: audit_id=%s",
                    audit_id,
                )
        except Exception:
            logger.exception(
                "Could not delete staged file after analysis: audit_id=%s",
                audit_id,
            )

        return {
            "audit_id": audit_id,
            "status": "completed",
            "files_count": result["summary"]["slices_count"],
        }

    except Exception as exc:
        db.rollback()

        if owns_processing:
            try:
                audit = (
                    db.query(AuditSession)
                    .filter(AuditSession.id == audit_id)
                    .first()
                )

                if audit is not None and audit.status == "processing":
                    audit.status = "failed"
                    audit.error_message = str(exc)[:500]
                    audit.updated_at = datetime.now(timezone.utc)
                    db.commit()

            except Exception:
                db.rollback()
                logger.exception(
                    "Could not mark audit as failed: audit_id=%s",
                    audit_id,
                )

        logger.exception("Audit processing failed: audit_id=%s", audit_id)
        raise

    finally:
        db.close()
