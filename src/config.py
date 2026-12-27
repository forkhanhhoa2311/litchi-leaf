"""Centralized configuration, paths, and label mappings for Litchi Leaf AI."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
SOURCE_DATA_DIR = DATA_DIR / "source"
SPLITS_DIR = DATA_DIR / "splits"
DEFAULT_SPLIT_PATH = SPLITS_DIR / "split.csv"
CLEAN_SPLIT_PATH = SPLITS_DIR / "split_clean.csv"

CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"
V1_CHECKPOINT_PATH = PROJECT_ROOT / "convnextv2_tiny_v1.pth"
RESULTS_DIR = PROJECT_ROOT / "results"

DEFAULT_SEED = 42
MODEL_NAME = "convnextv2_tiny.fcmae_ft_in1k"
IMAGE_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# Mandatory label order to stay compatible with convnextv2_tiny_v1.pth.
LABELS_VI: dict[str, str] = {
    "Black Spot": "Đốm đen",
    "Healthy Leaf": "Lá khỏe",
    "Insect Chewing Damage": "Lá bị côn trùng cắn",
    "Leaf Blight Disease": "Bệnh cháy lá",
    "Red Rust Disease": "Bệnh rỉ sắt đỏ",
    "Yellow Mosaic Virus": "Bệnh khảm vàng",
}

LABEL_TO_IDX: dict[str, int] = {
    label: idx for idx, label in enumerate(LABELS_VI)
}
IDX_TO_LABEL: dict[int, str] = {
    idx: label for label, idx in LABEL_TO_IDX.items()
}
IDX_TO_LABEL_VI: dict[int, str] = {
    idx: LABELS_VI[label] for label, idx in LABEL_TO_IDX.items()
}
