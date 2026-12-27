"""Dataset and preprocessing utilities matching the V1 pipeline."""

import csv
from pathlib import Path
from typing import Callable

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from src.config import (
    DEFAULT_SPLIT_PATH,
    IMAGE_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
    LABEL_TO_IDX,
    SOURCE_DATA_DIR,
)


def build_v1_transform() -> transforms.Compose:
    """Return the exact image preprocessing pipeline used to train V1."""
    return transforms.Compose([
        transforms.Resize(
            (IMAGE_SIZE, IMAGE_SIZE),
            interpolation=transforms.InterpolationMode.BICUBIC,
        ),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def build_eval_transform() -> transforms.Compose:
    """Return deterministic evaluation preprocessing (identical to V1)."""
    return build_v1_transform()


def build_train_transform() -> transforms.Compose:
    """Return strong online data augmentation pipeline for training split only."""
    return transforms.Compose([
        transforms.RandomResizedCrop(
            (IMAGE_SIZE, IMAGE_SIZE),
            scale=(0.45, 1.0),
            ratio=(0.75, 1.33),
            interpolation=transforms.InterpolationMode.BICUBIC,
        ),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.2),
        transforms.RandomRotation(degrees=25),
        transforms.ColorJitter(
            brightness=0.35,
            contrast=0.35,
            saturation=0.35,
            hue=0.05,
        ),
        transforms.RandomAutocontrast(p=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        transforms.RandomErasing(p=0.25, scale=(0.02, 0.15)),
    ])


def load_split_rows(split_path: Path = DEFAULT_SPLIT_PATH) -> list[dict[str, str]]:
    """Load split metadata rows from a CSV file."""
    if not split_path.is_file():
        raise FileNotFoundError(f"Split file not found: {split_path}")
    with split_path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


class LitchiDataset(Dataset):
    """PyTorch Dataset for litchi leaf disease images."""

    def __init__(
        self,
        rows: list[dict[str, str]],
        split: str,
        root_dir: Path = SOURCE_DATA_DIR,
        transform: Callable | None = None,
    ) -> None:
        self.samples = [row for row in rows if row["split"] == split]
        self.root_dir = root_dir
        self.transform = transform if transform is not None else build_v1_transform()

        if not self.samples:
            raise ValueError(f"Split '{split}' has no samples in split metadata.")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        sample = self.samples[index]
        image_path = self.root_dir / sample["path"]
        with Image.open(image_path) as image:
            image_tensor = self.transform(image.convert("RGB"))
        return image_tensor, LABEL_TO_IDX[sample["label"]]


def create_dataloaders(
    split_path: Path = DEFAULT_SPLIT_PATH,
    root_dir: Path = SOURCE_DATA_DIR,
    batch_size: int = 16,
    num_workers: int = 0,
    splits: tuple[str, ...] = ("train", "val", "test"),
    augment_train: bool = False,
) -> dict[str, DataLoader]:
    """Create DataLoaders for the requested dataset splits."""
    rows = load_split_rows(split_path)
    eval_transform = build_eval_transform()
    train_transform = build_train_transform() if augment_train else eval_transform
    pin_memory = torch.cuda.is_available()

    loaders: dict[str, DataLoader] = {}
    for split in splits:
        transform = train_transform if split == "train" else eval_transform
        dataset = LitchiDataset(
            rows=rows,
            split=split,
            root_dir=root_dir,
            transform=transform,
        )
        loaders[split] = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=(split == "train"),
            num_workers=num_workers,
            pin_memory=pin_memory,
        )
    return loaders
