"""Train and evaluate the 4-block CNN Baseline on split_clean.csv."""

import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.cnn_baseline import BaselineCNN
from src.config import CHECKPOINTS_DIR, CLEAN_SPLIT_PATH, DEFAULT_SEED, LABEL_TO_IDX, RESULTS_DIR
from src.dataset import create_dataloaders
from src.evaluator import evaluate_model
from src.model import get_device
from src.trainer import TrainConfig, set_seed, train_model


def main() -> None:
    set_seed(DEFAULT_SEED)
    device = get_device()

    ckpt_dir = CHECKPOINTS_DIR / "cnn_baseline_aug"
    res_dir = RESULTS_DIR / "cnn_baseline_aug"

    loaders = create_dataloaders(
        split_path=CLEAN_SPLIT_PATH,
        batch_size=32,
        num_workers=0,
        splits=("train", "val", "test"),
        augment_train=True,
    )

    model = BaselineCNN(num_classes=len(LABEL_TO_IDX)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=40)

    config = TrainConfig(
        experiment_name="cnn_baseline_aug",
        model_name="BaselineCNN_4blocks",
        split_path=str(CLEAN_SPLIT_PATH.relative_to(PROJECT_ROOT).as_posix()),
        output_dir=str(ckpt_dir),
        batch_size=32,
        epochs=40,
        lr=1e-3,
        weight_decay=1e-3,
        label_smoothing=0.1,
        seed=DEFAULT_SEED,
        use_amp=True,
        augment_train=True,
        patience=10,
    )

    train_summary = train_model(
        model=model,
        loaders=loaders,
        optimizer=optimizer,
        scheduler=scheduler,
        config=config,
        device=device,
    )
    print("Training summary:", train_summary)

    best_ckpt_path = Path(train_summary["best_checkpoint_path"])
    best_ckpt = torch.load(best_ckpt_path, map_location="cpu", weights_only=True)
    model.load_state_dict(best_ckpt["model_state_dict"])
    model = model.to(device).eval()

    test_metrics = evaluate_model(
        model=model,
        loader=loaders["test"],
        device=device,
        output_dir=res_dir,
        model_label="CNN Baseline (From Scratch)",
        checkpoint_path=best_ckpt_path,
    )
    print("Test metrics:", test_metrics)


if __name__ == "__main__":
    main()
