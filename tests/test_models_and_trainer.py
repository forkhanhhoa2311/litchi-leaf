"""Stage 3 verification tests for BaselineCNN, ConvNeXt V2 config, and Trainer/Evaluator."""

import unittest

import torch

from src.cnn_baseline import BaselineCNN
from src.config import IMAGE_SIZE, LABEL_TO_IDX
from src.dataset import build_train_transform
from src.model import (
    configure_convnextv2_feature_extraction,
    configure_convnextv2_finetune,
    count_parameters,
    create_convnextv2_model,
    get_device,
)
from src.trainer import set_seed


class TestStage3Models(unittest.TestCase):
    """Sanity checks for BaselineCNN and ConvNeXt V2 configurations without training."""

    def test_baseline_cnn_forward_and_params(self) -> None:
        set_seed(42)
        device = get_device()
        model = BaselineCNN(num_classes=len(LABEL_TO_IDX)).to(device).eval()
        total, trainable = count_parameters(model)
        self.assertGreater(total, 0)
        self.assertEqual(total, trainable)

        x = torch.randn(2, 3, IMAGE_SIZE, IMAGE_SIZE, device=device)
        with torch.inference_mode():
            with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                logits = model(x)
        self.assertEqual(tuple(logits.shape), (2, len(LABEL_TO_IDX)))
        self.assertFalse(torch.isnan(logits).any())

    def test_convnextv2_freeze_and_unfreeze_stages(self) -> None:
        device = get_device()
        model = create_convnextv2_model(pretrained=False).to(device)
        total, trainable_all = count_parameters(model)
        self.assertEqual(total, trainable_all)

        configure_convnextv2_feature_extraction(model)
        _, trainable_fe = count_parameters(model)
        self.assertLess(trainable_fe, total)
        self.assertGreater(trainable_fe, 0)

        configure_convnextv2_finetune(model, unfreeze_last_n_stages=1)
        _, trainable_ft = count_parameters(model)
        self.assertGreater(trainable_ft, trainable_fe)
        self.assertLess(trainable_ft, total)

        x = torch.randn(2, 3, IMAGE_SIZE, IMAGE_SIZE, device=device)
        with torch.inference_mode():
            with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                logits = model(x)
        self.assertEqual(tuple(logits.shape), (2, len(LABEL_TO_IDX)))
        self.assertFalse(torch.isnan(logits).any())

    def test_train_transform_runs_on_dummy_image(self) -> None:
        from PIL import Image

        img = Image.new("RGB", (480, 638), color=(60, 140, 60))
        tensor = build_train_transform()(img)
        self.assertEqual(tuple(tensor.shape), (3, IMAGE_SIZE, IMAGE_SIZE))


if __name__ == "__main__":
    unittest.main()
