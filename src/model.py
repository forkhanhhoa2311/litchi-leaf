"""Model creation and checkpoint loading utilities for ConvNeXt V2."""

from pathlib import Path
from typing import Any

import timm
import torch
from torch import nn

from src.config import LABEL_TO_IDX, MODEL_NAME, V1_CHECKPOINT_PATH

REQUIRED_CHECKPOINT_KEYS = {
    "model_name",
    "model_state_dict",
    "label_to_idx",
    "idx_to_label_vi",
}


def get_device(device_name: str | None = None) -> torch.device:
    """Resolve the compute device, defaulting to CUDA when available."""
    if device_name is not None:
        return torch.device(device_name)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def create_convnextv2_model(
    model_name: str = MODEL_NAME,
    num_classes: int = len(LABEL_TO_IDX),
    pretrained: bool = False,
) -> nn.Module:
    """Instantiate a ConvNeXt V2 classifier from timm."""
    return timm.create_model(
        model_name,
        pretrained=pretrained,
        num_classes=num_classes,
    )


def count_parameters(model: nn.Module) -> tuple[int, int]:
    """Return (total_parameters, trainable_parameters) for a model."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def configure_convnextv2_feature_extraction(model: nn.Module) -> list[nn.Module]:
    """Freeze backbone and enable gradients only on the classifier head."""
    model.requires_grad_(False)
    classifier = model.get_classifier()
    classifier.requires_grad_(True)
    return [classifier]


def configure_convnextv2_finetune(
    model: nn.Module,
    unfreeze_last_n_stages: int = 1,
) -> tuple[list[nn.Module], nn.Module]:
    """Unfreeze the last N backbone stages and classifier for fine-tuning."""
    model.requires_grad_(False)
    stages = list(model.stages)
    if not 1 <= unfreeze_last_n_stages <= len(stages):
        raise ValueError(
            f"unfreeze_last_n_stages must be in [1, {len(stages)}], got {unfreeze_last_n_stages}"
        )

    unfrozen_stages = stages[-unfreeze_last_n_stages:]
    for stage in unfrozen_stages:
        stage.requires_grad_(True)

    # Also unfreeze final norm layer if present (timm ConvNeXt norm_pre / head.norm).
    if hasattr(model, "norm_pre"):
        model.norm_pre.requires_grad_(True)
    classifier = model.get_classifier()
    classifier.requires_grad_(True)
    return unfrozen_stages, classifier


def load_checkpoint(
    checkpoint_path: Path = V1_CHECKPOINT_PATH,
    map_location: str = "cpu",
) -> dict[str, Any]:
    """Load and validate a model checkpoint without executing arbitrary code."""
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    checkpoint = torch.load(
        checkpoint_path,
        map_location=map_location,
        weights_only=True,
    )
    missing_keys = REQUIRED_CHECKPOINT_KEYS - set(checkpoint.keys())
    if missing_keys:
        raise KeyError(f"Checkpoint missing required keys: {sorted(missing_keys)}")

    if checkpoint["label_to_idx"] != LABEL_TO_IDX:
        raise ValueError(
            "Checkpoint label_to_idx does not match expected LABEL_TO_IDX."
        )
    return checkpoint


def load_model_from_checkpoint(
    checkpoint_path: Path = V1_CHECKPOINT_PATH,
    device: torch.device | None = None,
) -> tuple[nn.Module, dict[str, Any], torch.device]:
    """Load a trained model in eval mode from a saved checkpoint."""
    target_device = device if device is not None else get_device()
    checkpoint = load_checkpoint(checkpoint_path, map_location="cpu")

    model = create_convnextv2_model(
        model_name=checkpoint["model_name"],
        num_classes=len(checkpoint["label_to_idx"]),
        pretrained=False,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(target_device).eval()
    return model, checkpoint, target_device
