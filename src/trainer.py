"""Unified training and validation engine with AMP, seeding, and early stopping."""

import csv
import json
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch import nn
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from src.config import DEFAULT_SEED, IDX_TO_LABEL_VI, LABEL_TO_IDX


def set_seed(seed: int = DEFAULT_SEED) -> None:
    """Set random seeds for reproducible experiments."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@dataclass
class TrainConfig:
    """Serializable configuration for a training run."""

    experiment_name: str
    model_name: str
    split_path: str
    output_dir: str
    batch_size: int = 32
    epochs: int = 20
    lr: float = 1e-3
    backbone_lr: float | None = None
    weight_decay: float = 1e-4
    label_smoothing: float = 0.0
    seed: int = DEFAULT_SEED
    use_amp: bool = True
    augment_train: bool = True
    patience: int = 7


def _set_train_mode(
    model: nn.Module,
    training: bool,
    trainable_modules: list[nn.Module] | None,
) -> None:
    """Keep frozen modules in eval mode when only a subset of modules trains."""
    if not training or trainable_modules is None:
        model.train(training)
        return
    model.eval()
    for module in trainable_modules:
        module.train(True)


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    training: bool,
    optimizer: torch.optim.Optimizer | None = None,
    scaler: torch.amp.GradScaler | None = None,
    use_amp: bool = False,
    trainable_modules: list[nn.Module] | None = None,
) -> tuple[float, float, float]:
    """Run one epoch of training or evaluation and return (loss, acc, macro_f1)."""
    _set_train_mode(model, training, trainable_modules)
    amp_enabled = use_amp and device.type == "cuda"

    total_loss = 0.0
    total = 0
    all_targets: list[int] = []
    all_preds: list[int] = []

    with torch.set_grad_enabled(training):
        for images, targets in tqdm(loader, leave=False, desc="train" if training else "val"):
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            if training:
                assert optimizer is not None
                optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
                logits = model(images)
                loss = criterion(logits, targets)

            if training:
                assert optimizer is not None
                if scaler is not None and amp_enabled:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()

            batch_size = targets.size(0)
            total_loss += loss.item() * batch_size
            total += batch_size
            preds = logits.argmax(dim=1)
            all_targets.extend(targets.detach().cpu().tolist())
            all_preds.extend(preds.detach().cpu().tolist())

    avg_loss = total_loss / total
    acc = sum(p == t for p, t in zip(all_preds, all_targets)) / total
    macro_f1 = float(f1_score(all_targets, all_preds, average="macro", zero_division=0))
    return avg_loss, acc, macro_f1


def train_model(
    model: nn.Module,
    loaders: dict[str, DataLoader],
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None,
    config: TrainConfig,
    device: torch.device,
    trainable_modules: list[nn.Module] | None = None,
    checkpoint_filename: str = "best.pth",
) -> dict[str, Any]:
    """Train a model, track metrics per epoch, and save the best checkpoint by val_macro_f1."""
    out_dir = Path(config.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with (out_dir / "config.json").open("w", encoding="utf-8") as f:
        json.dump(asdict(config), f, ensure_ascii=False, indent=2)

    criterion = nn.CrossEntropyLoss(label_smoothing=config.label_smoothing)
    amp_enabled = config.use_amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    history: list[dict[str, Any]] = []
    best_val_f1 = -1.0
    best_val_loss = float("inf")
    best_epoch = 0
    epochs_without_improve = 0
    best_ckpt_path = out_dir / checkpoint_filename

    train_start = time.perf_counter()

    for epoch in range(1, config.epochs + 1):
        epoch_start = time.perf_counter()
        train_loss, train_acc, train_f1 = run_epoch(
            model=model,
            loader=loaders["train"],
            criterion=criterion,
            device=device,
            training=True,
            optimizer=optimizer,
            scaler=scaler,
            use_amp=amp_enabled,
            trainable_modules=trainable_modules,
        )
        val_loss, val_acc, val_f1 = run_epoch(
            model=model,
            loader=loaders["val"],
            criterion=criterion,
            device=device,
            training=False,
            use_amp=amp_enabled,
        )
        if scheduler is not None:
            scheduler.step()

        epoch_time = time.perf_counter() - epoch_start
        row = {
            "epoch": epoch,
            "train_loss": round(train_loss, 6),
            "train_acc": round(train_acc, 6),
            "train_macro_f1": round(train_f1, 6),
            "val_loss": round(val_loss, 6),
            "val_acc": round(val_acc, 6),
            "val_macro_f1": round(val_f1, 6),
            "epoch_time_sec": round(epoch_time, 3),
        }
        history.append(row)

        print(
            f"[{config.experiment_name}] Epoch {epoch}/{config.epochs} | "
            f"train loss: {train_loss:.4f}, acc: {train_acc:.2%}, f1: {train_f1:.4f} | "
            f"val loss: {val_loss:.4f}, acc: {val_acc:.2%}, f1: {val_f1:.4f} | "
            f"{epoch_time:.1f}s"
        )

        improved = (val_f1 > best_val_f1) or (
            abs(val_f1 - best_val_f1) < 1e-8 and val_loss < best_val_loss
        )
        if improved:
            best_val_f1 = val_f1
            best_val_loss = val_loss
            best_epoch = epoch
            epochs_without_improve = 0
            torch.save(
                {
                    "model_name": config.model_name,
                    "model_state_dict": model.state_dict(),
                    "label_to_idx": LABEL_TO_IDX,
                    "idx_to_label_vi": IDX_TO_LABEL_VI,
                    "best_epoch": best_epoch,
                    "best_val_macro_f1": best_val_f1,
                    "best_val_loss": best_val_loss,
                },
                best_ckpt_path,
            )
        else:
            epochs_without_improve += 1
            if epochs_without_improve >= config.patience:
                print(f"[{config.experiment_name}] Early stopping at epoch {epoch}.")
                break

    total_time = time.perf_counter() - train_start
    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated(device) / (1024**2), 2)
        if device.type == "cuda"
        else 0.0
    )

    history_path = out_dir / "history.csv"
    with history_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)

    summary = {
        "experiment_name": config.experiment_name,
        "best_epoch": best_epoch,
        "best_val_macro_f1": round(best_val_f1, 6),
        "best_val_loss": round(best_val_loss, 6),
        "epochs_ran": len(history),
        "total_training_time_sec": round(total_time, 3),
        "peak_training_vram_mb": peak_vram_mb,
        "best_checkpoint_path": str(best_ckpt_path),
    }
    with (out_dir / "train_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    return summary
