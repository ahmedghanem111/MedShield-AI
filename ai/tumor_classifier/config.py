"""Shared paths and training constants for the 4-class MRI classifier."""

from __future__ import annotations

from pathlib import Path

AI_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = AI_ROOT.parent
DATA_ROOT = AI_ROOT / "data" / "brain-tumor-mri-dataset"
ARTIFACTS_DIR = AI_ROOT / "tumor_classifier_artifacts"
PLOTS_DIR = ARTIFACTS_DIR / "plots"
SAMPLES_DIR = PROJECT_ROOT / "backend" / "samples"

CLASS_NAMES = ("glioma", "meningioma", "notumor", "pituitary")
CLASS_TO_IDX = {name: i for i, name in enumerate(CLASS_NAMES)}
DISPLAY_NAMES = {
    "glioma": "Glioma",
    "meningioma": "Meningioma",
    "notumor": "No Tumor",
    "pituitary": "Pituitary",
}

IMG_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 14
LR = 3e-4
WEIGHT_DECAY = 1e-4
VAL_FRACTION = 0.15
SEED = 42
NUM_WORKERS = 0
EARLY_STOP_PATIENCE = 4
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# MRI orientation / laterality can carry anatomical meaning, so training
# never uses horizontal flips, vertical flips, or 90-degree rotations.
AUGMENTATION_POLICY = {
    "horizontal_flip": False,
    "vertical_flip": False,
    "rotate90": False,
    "small_rotation_degrees": 12,
    "shift_scale_rotate": True,
    "brightness_contrast": True,
    "gaussian_noise": True,
    "gaussian_blur": True,
    "clahe": True,
    "reason": (
        "Axial brain MRI has a consistent radiological orientation. "
        "Flips and 90-degree rotations would scramble left/right and "
        "superior/inferior cues, so only mild intensity and small affine "
        "changes are used."
    ),
}

DATASET_ID = "masoudnickparvar/brain-tumor-mri-dataset"
