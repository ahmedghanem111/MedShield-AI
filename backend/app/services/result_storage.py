import os
import re
import tempfile
import time
from pathlib import Path

from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from app.core.config import settings
from app.services.encrypted_temp import _encryption_key

_MAGIC = b"MSR1"
_NONCE_SIZE = 12
_STORAGE_ID = re.compile(r"^[0-9a-f]{32}$")
_IMAGE_NAME = re.compile(r"^[0-9]+_(preview|overlay|heatmap|gradcam)\.png$")


def _results_directory() -> Path:
    directory = Path(settings.RESULTS_DIR).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    if os.name != "nt":
        os.chmod(directory, 0o700)
    return directory


def _audit_directory(audit_id: int) -> Path:
    if audit_id < 1:
        raise ValueError("Invalid audit ID")
    directory = _results_directory() / str(audit_id)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def store_result_image(audit_id: int, image_name: str, content: bytes) -> str:
    if not _IMAGE_NAME.fullmatch(image_name):
        raise ValueError("Invalid result image name")

    directory = _audit_directory(audit_id)
    nonce = os.urandom(_NONCE_SIZE)
    cipher = AESGCM(_encryption_key())
    associated_data = f"medshield:results:v1:{audit_id}:{image_name}".encode()
    payload = _MAGIC + nonce + cipher.encrypt(nonce, content, associated_data)

    path = directory / f"{image_name}.enc"
    descriptor, temporary_name = tempfile.mkstemp(prefix=".pending-", dir=directory)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_name, path)
        os.utime(path, (time.time(), time.time()))
    finally:
        if os.path.exists(temporary_name):
            os.unlink(temporary_name)
    return image_name


def read_result_image(audit_id: int, image_name: str) -> bytes:
    if audit_id < 1 or not _IMAGE_NAME.fullmatch(image_name):
        raise ValueError("Invalid result image reference")

    path = _audit_directory(audit_id) / f"{image_name}.enc"
    payload = path.read_bytes()
    if len(payload) < len(_MAGIC) + _NONCE_SIZE + 16 or not payload.startswith(_MAGIC):
        raise ValueError("Invalid encrypted result image")

    nonce = payload[len(_MAGIC):len(_MAGIC) + _NONCE_SIZE]
    ciphertext = payload[len(_MAGIC) + _NONCE_SIZE:]
    associated_data = f"medshield:results:v1:{audit_id}:{image_name}".encode()
    return AESGCM(_encryption_key()).decrypt(nonce, ciphertext, associated_data)


def delete_audit_results(audit_id: int) -> None:
    directory = _results_directory() / str(audit_id)
    if not directory.exists():
        return
    for path in directory.iterdir():
        if path.is_file():
            path.unlink()
    directory.rmdir()
