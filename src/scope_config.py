"""Unified 5-class scope configuration for BDLitchi (Stage 3.1)."""

from __future__ import annotations

RAW_CLASSES: list[str] = [
    "Black Spot",
    "Healthy Leaf",
    "Insect Chewing Damage",
    "Leaf Blight Disease",
    "Red Rust Disease",
    "Yellow Mosaic Virus",
]

IN_SCOPE_CLASSES: list[str] = [
    "Black Spot",
    "Healthy Leaf",
    "Insect Chewing Damage",
    "Leaf Blight Disease",
    "Red Rust Disease",
]

OUT_OF_SCOPE_CLASSES: list[str] = [
    "Yellow Mosaic Virus",
]

CLASSES_VI: dict[str, str] = {
    "Black Spot": "Đốm đen",
    "Healthy Leaf": "Lá khỏe",
    "Insect Chewing Damage": "Lá bị côn trùng cắn",
    "Leaf Blight Disease": "Bệnh cháy lá",
    "Red Rust Disease": "Bệnh rỉ sắt đỏ",
    "Yellow Mosaic Virus": "Bệnh khảm vàng",
}

RAW_LABEL_TO_IDX: dict[str, int] = {name: idx for idx, name in enumerate(RAW_CLASSES)}
RAW_IDX_TO_LABEL: dict[int, str] = {idx: name for idx, name in enumerate(RAW_CLASSES)}

SCOPE_5_LABEL_TO_IDX: dict[str, int] = {name: idx for idx, name in enumerate(IN_SCOPE_CLASSES)}
SCOPE_5_IDX_TO_LABEL: dict[int, str] = {idx: name for idx, name in enumerate(IN_SCOPE_CLASSES)}

SCOPE_IN = "IN_SCOPE"
SCOPE_OUT = "OUT_OF_SCOPE"
OUT_OF_SCOPE_REASON = "CLASS_OUT_OF_SCOPE"


def get_scope_status(disease_label: str) -> str:
    """Return IN_SCOPE for the 5 active classes, OUT_OF_SCOPE otherwise."""
    return SCOPE_IN if str(disease_label).strip() in IN_SCOPE_CLASSES else SCOPE_OUT
