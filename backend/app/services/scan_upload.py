"""Validate MRI uploads, including ZIP archives and single scan files."""

from pathlib import PurePosixPath

from app.core.config import settings
from app.services.zip_service import (
    ALLOWED_EXTENSIONS,
    MAX_FILE_SIZE,
    ZipValidationError,
    file_extension,
    validate_and_read_zip,
)

MAX_UPLOAD_SIZE = settings.MAX_UPLOAD_SIZE


class ScanUploadError(ValueError):
    """Raised when an uploaded scan or archive is not acceptable."""


def is_zip_filename(filename: str) -> bool:
    return filename.lower().endswith(".zip")


def validate_single_scan(filename: str, content: bytes) -> list[dict]:
    if not filename:
        raise ScanUploadError("The uploaded file needs a name")
    if not content:
        raise ScanUploadError("The uploaded file is empty")
    if len(content) > MAX_FILE_SIZE:
        raise ScanUploadError("The uploaded file exceeds the 40 MB limit")

    extension = file_extension(filename)
    if extension not in ALLOWED_EXTENSIONS:
        raise ScanUploadError(
            "Unsupported file type. Upload a ZIP, PNG, JPG, DICOM, NIfTI, or HDF5 MRI file."
        )

    return [
        {
            "filename": PurePosixPath(filename.replace("\\", "/")).name,
            "size": len(content),
            "content": content,
        }
    ]


def unpack_upload(filename: str, content: bytes) -> list[dict]:
    try:
        if is_zip_filename(filename):
            return validate_and_read_zip(content)
        return validate_single_scan(filename, content)
    except ZipValidationError as exc:
        raise ScanUploadError(str(exc)) from exc
