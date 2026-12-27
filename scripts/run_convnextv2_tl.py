"""Train and evaluate ConvNeXt V2 Tiny + Transfer Learning (2 stages) on split_clean.csv."""

import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    CHECKPOINTS_DIR,
    CLEAN_SPLIT_PATH,
    DEFAULT_SEED,
    LABEL_TO_IDX,
    MODEL_NAME,
    RESULTS_DIR,
)
from src.dataset import create_dataloaders
from src.evaluator import evaluate_model
from src.model import (
    configure_convnextv2_feature_extraction,
    configure_convnextv2_finetune,
    create_convnextv2_model,
    get_device,
)
from src.trainer import TrainConfig, set_seed, train_model


def main() -> None:
    set_seed(DEFAULT_SEED)
    device = get_device()

    stage1_dir = CHECKPOINTS_DIR / "convnextv2_tl_aug" / "stage1"
    stage2_dir = CHECKPOINTS_DIR / "convnextv2_tl_aug" / "stage2"
    res_dir = RESULTS_DIR / "convnextv2_tl_aug"

    loaders = create_dataloaders(
        split_path=CLEAN_SPLIT_PATH,
        batch_size=32,
        num_workers=0,
        splits=("train", "val", "test"),
        augment_train=True,
    )

    # --- Stage 1: Feature Extraction (freeze backbone, train classifier) ---
    model = create_convnextv2_model(
        model_name=MODEL_NAME,
        num_classes=len(LABEL_TO_IDX),
        pretrained=True,
    ).to(device)
    trainable_s1 = configure_convnextv2_feature_extraction(model)

    opt_s1 = torch.optim.AdamW(
        trainable_s1[0].parameters(), lr=1e-3, weight_decay=1e-4
    )
    sched_s1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt_s1, T_max=10)

    cfg_s1 = TrainConfig(
        experiment_name="convnextv2_tl_aug_stage1_fe",
        model_name=MODEL_NAME,
        split_path=str(CLEAN_SPLIT_PATH.relative_to(PROJECT_ROOT).as_posix()),
        output_dir=str(stage1_dir),
        batch_size=32,
        epochs=10,
        lr=1e-3,
        weight_decay=1e-4,
        label_smoothing=0.1,
        seed=DEFAULT_SEED,
        use_amp=True,
        augment_train=True,
        patience=5,
    )
    s1_summary = train_model(
        model=model,
        loaders=loaders,
        optimizer=opt_s1,
        scheduler=sched_s1,
        config=cfg_s1,
        device=device,
        trainable_modules=trainable_s1,
    )
    print("Stage 1 summary:", s1_summary)

    # --- Stage 2: Fine-tuning (last stage + classifier) ---
    s1_ckpt = torch.load(
        Path(s1_summary["best_checkpoint_path"]), map_location="cpu", weights_only=True
    )
    model.load_state_dict(s1_ckpt["model_state_dict"])
    model = model.to(device)

    unfrozen_stages, classifier = configure_convnextv2_finetune(
        model, unfreeze_last_n_stages=2
    )
    backbone_params = [p for stage in unfrozen_stages for p in stage.parameters()]
    if hasattr(model, "norm_pre"):
        backbone_params.extend(model.norm_pre.parameters())

    opt_s2 = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": 2e-5},
            {"params": classifier.parameters(), "lr": 1e-4},
        ],
        weight_decay=1e-4,
    )
    sched_s2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt_s2, T_max=18)

    cfg_s2 = TrainConfig(
        experiment_name="convnextv2_tl_aug_stage2_ft",
        model_name=MODEL_NAME,
        split_path=str(CLEAN_SPLIT_PATH.relative_to(PROJECT_ROOT).as_posix()),
        output_dir=str(stage2_dir),
        batch_size=32,
        epochs=18,
        lr=1e-4,
        backbone_lr=2e-5,
        weight_decay=1e-4,
        label_smoothing=0.1,
        seed=DEFAULT_SEED,
        use_amp=True,
        augment_train=True,
        patience=6,
    )
    trainable_s2 = [*unfrozen_stages, classifier]
    if hasattr(model, "norm_pre"):
        trainable_s2.append(model.norm_pre)

    s2_summary = train_model(
        model=model,
        loaders=loaders,
        optimizer=opt_s2,
        scheduler=sched_s2,
        config=cfg_s2,
        device=device,
        trainable_modules=trainable_s2,
    )
    print("Stage 2 summary:", s2_summary)

    # --- Final Evaluation on independent test set ---
    best_ckpt_path = Path(s2_summary["best_checkpoint_path"])
    best_ckpt = torch.load(best_ckpt_path, map_location="cpu", weights_only=True)
    model.load_state_dict(best_ckpt["model_state_dict"])
    model = model.to(device).eval()

    test_metrics = evaluate_model(
        model=model,
        loader=loaders["test"],
        device=device,
        output_dir=res_dir,
        model_label="ConvNeXt V2 Tiny + Transfer Learning",
        checkpoint_path=best_ckpt_path,
    )
    print("Test metrics:", test_metrics)


if __name__ == "__main__":
    main()
