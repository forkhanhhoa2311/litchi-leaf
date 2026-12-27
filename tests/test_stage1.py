"""Stage 1 verification tests for config, dataset, preprocessing, and V1 model."""

import unittest

import torch
from torchvision import transforms

from src.config import (
    DEFAULT_SPLIT_PATH,
    IDX_TO_LABEL_VI,
    IMAGE_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
    LABEL_TO_IDX,
    MODEL_NAME,
    V1_CHECKPOINT_PATH,
)
from src.dataset import LitchiDataset, build_v1_transform, load_split_rows
from src.model import load_model_from_checkpoint


class TestStage1Foundation(unittest.TestCase):
    """Verify Stage 1 modules stay 100% compatible with V1."""

    def test_label_order_matches_v1_spec(self) -> None:
        expected = {
            "Black Spot": 0,
            "Healthy Leaf": 1,
            "Insect Chewing Damage": 2,
            "Leaf Blight Disease": 3,
            "Red Rust Disease": 4,
            "Yellow Mosaic Virus": 5,
        }
        self.assertEqual(LABEL_TO_IDX, expected)
        self.assertEqual(len(IDX_TO_LABEL_VI), 6)

    def test_v1_transform_configuration(self) -> None:
        transform = build_v1_transform()
        self.assertIsInstance(transform, transforms.Compose)
        resize, to_tensor, normalize = transform.transforms
        self.assertIsInstance(resize, transforms.Resize)
        self.assertEqual(resize.size, (IMAGE_SIZE, IMAGE_SIZE))
        self.assertEqual(resize.interpolation, transforms.InterpolationMode.BICUBIC)
        self.assertIsInstance(to_tensor, transforms.ToTensor)
        self.assertIsInstance(normalize, transforms.Normalize)
        self.assertEqual(tuple(normalize.mean), IMAGENET_MEAN)
        self.assertEqual(tuple(normalize.std), IMAGENET_STD)

    def test_split_csv_and_dataset_loading(self) -> None:
        rows = load_split_rows(DEFAULT_SPLIT_PATH)
        self.assertEqual(len(rows), 8664)

        train_ds = LitchiDataset(rows, "train")
        val_ds = LitchiDataset(rows, "val")
        test_ds = LitchiDataset(rows, "test")
        self.assertEqual(len(train_ds), 6168)
        self.assertEqual(len(val_ds), 1248)
        self.assertEqual(len(test_ds), 1248)

        image_tensor, label_idx = test_ds[0]
        self.assertEqual(tuple(image_tensor.shape), (3, IMAGE_SIZE, IMAGE_SIZE))
        self.assertIn(label_idx, IDX_TO_LABEL_VI)

    def test_v1_checkpoint_load_and_forward_pass(self) -> None:
        self.assertTrue(V1_CHECKPOINT_PATH.is_file())
        model, checkpoint, device = load_model_from_checkpoint(V1_CHECKPOINT_PATH)
        self.assertEqual(checkpoint["model_name"], MODEL_NAME)
        self.assertEqual(checkpoint["idx_to_label_vi"], IDX_TO_LABEL_VI)

        x = torch.randn(1, 3, IMAGE_SIZE, IMAGE_SIZE, device=device)
        with torch.inference_mode():
            logits = model(x)
        self.assertEqual(tuple(logits.shape), (1, 6))


if __name__ == "__main__":
    unittest.main()
