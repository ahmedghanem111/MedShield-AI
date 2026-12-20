"""Load MRI uploads and turn them into 2D RGB slices."""

from __future__ import annotations

import io
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
DICOM_EXTENSIONS = {".dcm", ".dicom"}
NIFTI_EXTENSIONS = {".nii", ".nii.gz"}
H5_EXTENSIONS = {".h5", ".hdf5"}
SCAN_EXTENSIONS = IMAGE_EXTENSIONS | DICOM_EXTENSIONS | NIFTI_EXTENSIONS | H5_EXTENSIONS

MAX_SLICES_PER_VOLUME = 32
MAX_SLICES_PER_AUDIT = 120
MIN_BRAIN_FRACTION = 0.02


class ScanReadError(ValueError):
    """Raised when an uploaded scan cannot be decoded."""


@dataclass
class ScanSlice:
    name: str
    image: Image.Image
    source_filename: str
    slice_index: int | None = None


def file_extension(filename: str) -> str:
    lower = filename.lower().strip()
    if lower.endswith(".nii.gz"):
        return ".nii.gz"
    return Path(lower).suffix


def is_zip_name(filename: str) -> bool:
    return filename.lower().endswith(".zip")


def is_scan_name(filename: str) -> bool:
    return file_extension(filename) in SCAN_EXTENSIONS


def _to_uint8(array: np.ndarray) -> np.ndarray:
    data = np.asarray(array, dtype=np.float32)
    finite = data[np.isfinite(data)]
    if finite.size == 0:
        return np.zeros(data.shape, dtype=np.uint8)
    lo, hi = np.percentile(finite, (1.0, 99.0))
    if hi <= lo:
        lo = float(finite.min())
        hi = float(finite.max())
    if hi <= lo:
        return np.zeros(data.shape, dtype=np.uint8)
    scaled = np.clip((data - lo) / (hi - lo), 0.0, 1.0)
    return (scaled * 255.0).astype(np.uint8)


def _as_rgb_image(array: np.ndarray) -> Image.Image:
    data = np.asarray(array)
    if data.ndim == 2:
        gray = data if data.dtype == np.uint8 else _to_uint8(data)
        return Image.fromarray(gray, mode="L").convert("RGB")
    if data.ndim == 3 and data.shape[-1] in (3, 4):
        rgb = data[..., :3]
        if rgb.dtype != np.uint8:
            rgb = _to_uint8(rgb)
        return Image.fromarray(rgb, mode="RGB")
    if data.ndim == 3 and data.shape[0] in (3, 4) and data.shape[-1] not in (3, 4):
        rgb = np.transpose(data[:3], (1, 2, 0))
        if rgb.dtype != np.uint8:
            rgb = _to_uint8(rgb)
        return Image.fromarray(rgb, mode="RGB")
    squeezed = np.squeeze(data)
    if squeezed.ndim == 2:
        return _as_rgb_image(squeezed)
    raise ScanReadError("This scan slice could not be converted to an image")


def _brain_fraction(image: Image.Image) -> float:
    gray = np.asarray(image.convert("L"), dtype=np.uint8)
    if gray.size == 0:
        return 0.0
    threshold = max(8, int(gray.max() * 0.08))
    return float((gray > threshold).mean())


def _select_volume_slices(volume: np.ndarray) -> list[tuple[int, np.ndarray]]:
    if volume.ndim != 3:
        raise ScanReadError("Expected a 3D MRI volume")

    # Use the axis with the fewest slices as the slice direction.
    slice_axis = int(np.argmin(volume.shape))
    moved = np.moveaxis(volume, slice_axis, 0)
    candidates: list[tuple[int, np.ndarray, float]] = []
    for index, slice_arr in enumerate(moved):
        image = _as_rgb_image(slice_arr)
        fraction = _brain_fraction(image)
        if fraction >= MIN_BRAIN_FRACTION:
            candidates.append((index, slice_arr, fraction))

    if not candidates:
        mid = moved.shape[0] // 2
        return [(mid, moved[mid])]

    if len(candidates) <= MAX_SLICES_PER_VOLUME:
        return [(index, slice_arr) for index, slice_arr, _ in candidates]

    chosen = np.linspace(0, len(candidates) - 1, MAX_SLICES_PER_VOLUME)
    picked = []
    seen = set()
    for raw in chosen:
        pos = int(round(float(raw)))
        if pos in seen:
            continue
        seen.add(pos)
        index, slice_arr, _ = candidates[pos]
        picked.append((index, slice_arr))
    return picked


def _channel_or_volume(array: np.ndarray) -> tuple[str, np.ndarray]:
    data = np.asarray(array)
    data = np.squeeze(data)
    if data.ndim == 2:
        return "slice", data
    if data.ndim == 3:
        # BraTS-style 2D multi-modal slice, e.g. (240, 240, 4)
        if data.shape[-1] <= 4 and min(data.shape[0], data.shape[1]) >= 16:
            return "slice", data[..., 0]
        if data.shape[0] <= 4 and min(data.shape[1], data.shape[2]) >= 16:
            return "slice", data[0]
        return "volume", data
    if data.ndim == 4:
        # Prefer the first channel / modality of a 3D volume.
        if data.shape[-1] <= 4:
            return "volume", data[..., 0]
        if data.shape[0] <= 4:
            return "volume", data[0]
        return "volume", data[..., 0]
    raise ScanReadError("Unsupported MRI array shape")


def _slices_from_array(array: np.ndarray, filename: str) -> list[ScanSlice]:
    kind, data = _channel_or_volume(array)
    if kind == "slice":
        return [
            ScanSlice(
                name=filename,
                image=_as_rgb_image(data),
                source_filename=filename,
            )
        ]

    slices = []
    for index, slice_arr in _select_volume_slices(data):
        slices.append(
            ScanSlice(
                name=f"{filename} · slice {index}",
                image=_as_rgb_image(slice_arr),
                source_filename=filename,
                slice_index=index,
            )
        )
    return slices


def _load_raster(content: bytes, filename: str) -> list[ScanSlice]:
    try:
        image = Image.open(io.BytesIO(content))
        image.load()
    except Exception as exc:
        raise ScanReadError(f"Could not read image file: {filename}") from exc

    frames = getattr(image, "n_frames", 1) or 1
    if frames == 1:
        return [
            ScanSlice(
                name=filename,
                image=image.convert("RGB"),
                source_filename=filename,
            )
        ]

    slices = []
    step = max(1, frames // MAX_SLICES_PER_VOLUME)
    for index in range(0, frames, step):
        image.seek(index)
        slices.append(
            ScanSlice(
                name=f"{filename} · frame {index}",
                image=image.convert("RGB"),
                source_filename=filename,
                slice_index=index,
            )
        )
        if len(slices) >= MAX_SLICES_PER_VOLUME:
            break
    return slices


def _load_dicom(content: bytes, filename: str) -> list[ScanSlice]:
    try:
        import pydicom
    except ImportError as exc:
        raise ScanReadError("DICOM support is not installed on the server") from exc

    try:
        dataset = pydicom.dcmread(io.BytesIO(content), force=True)
        pixels = dataset.pixel_array
    except Exception as exc:
        raise ScanReadError(f"Could not read DICOM file: {filename}") from exc

    array = np.asarray(pixels)
    if getattr(dataset, "PhotometricInterpretation", "") == "MONOCHROME1":
        array = array.max() - array
    return _slices_from_array(array, filename)


def _load_nifti(content: bytes, filename: str) -> list[ScanSlice]:
    try:
        import nibabel as nib
    except ImportError as exc:
        raise ScanReadError("NIfTI support is not installed on the server") from exc

    suffix = ".nii.gz" if filename.lower().endswith(".nii.gz") else ".nii"
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as handle:
            handle.write(content)
            tmp_path = handle.name
        volume = np.asanyarray(nib.load(tmp_path).dataobj)
    except Exception as exc:
        raise ScanReadError(f"Could not read NIfTI file: {filename}") from exc
    finally:
        if tmp_path:
            Path(tmp_path).unlink(missing_ok=True)
    return _slices_from_array(volume, filename)


def _first_h5_array(handle) -> np.ndarray:
    preferred = ("image", "img", "data", "volume", "scan", "mri")
    for key in preferred:
        if key in handle:
            return np.asarray(handle[key])

    found = None

    def visitor(_name, obj):
        nonlocal found
        if found is not None:
            return
        if hasattr(obj, "shape") and len(getattr(obj, "shape", ())) >= 2:
            found = np.asarray(obj)

    handle.visititems(visitor)
    if found is None:
        raise ScanReadError("HDF5 file does not contain an MRI array")
    return found


def _load_h5(content: bytes, filename: str) -> list[ScanSlice]:
    try:
        import h5py
    except ImportError as exc:
        raise ScanReadError("HDF5 support is not installed on the server") from exc

    try:
        with h5py.File(io.BytesIO(content), "r") as handle:
            array = _first_h5_array(handle)
    except ScanReadError:
        raise
    except Exception as exc:
        raise ScanReadError(f"Could not read HDF5 file: {filename}") from exc
    return _slices_from_array(array, filename)


def load_scan_bytes(filename: str, content: bytes) -> list[ScanSlice]:
    if not content:
        raise ScanReadError(f"{filename} is empty")

    extension = file_extension(filename)
    if extension in IMAGE_EXTENSIONS:
        return _load_raster(content, filename)
    if extension in DICOM_EXTENSIONS:
        return _load_dicom(content, filename)
    if extension in NIFTI_EXTENSIONS:
        return _load_nifti(content, filename)
    if extension in H5_EXTENSIONS:
        return _load_h5(content, filename)
    raise ScanReadError(f"Unsupported scan type: {extension or 'no extension'}")


def load_scan_files(files: list[dict]) -> list[ScanSlice]:
    slices: list[ScanSlice] = []
    errors: list[str] = []
    for item in files:
        filename = item["filename"]
        try:
            slices.extend(load_scan_bytes(filename, item["content"]))
        except ScanReadError as exc:
            errors.append(str(exc))
        if len(slices) >= MAX_SLICES_PER_AUDIT:
            slices = slices[:MAX_SLICES_PER_AUDIT]
            break

    if not slices:
        detail = errors[0] if errors else "No readable MRI slices were found"
        raise ScanReadError(detail)
    return slices
