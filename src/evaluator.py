"""Model evaluation, latency/VRAM benchmarking, and confusion matrix plotting."""

import csv
import json
import time
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from torch import nn
from torch.utils.data import DataLoader

from src.config import IMAGE_SIZE, LABELS_VI
from src.model import count_parameters


@torch.inference_mode()
def benchmark_inference_latency(
    model: nn.Module,
    device: torch.device,
    batch_size: int = 1,
    warmup_runs: int = 10,
    timed_runs: int = 50,
) -> float:
    """Measure average inference latency in milliseconds per image."""
    model.eval()
    x = torch.randn(batch_size, 3, IMAGE_SIZE, IMAGE_SIZE, device=device)

    for _ in range(warmup_runs):
        _ = model(x)
    if device.type == "cuda":
        torch.cuda.synchronize(device)

    start = time.perf_counter()
    for _ in range(timed_runs):
        _ = model(x)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return elapsed_ms / (timed_runs * batch_size)


@torch.inference_mode()
def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    output_dir: Path,
    model_label: str,
    checkpoint_path: Path | None = None,
) -> dict[str, Any]:
    """Evaluate model on a dataset split and export metrics, CSVs, and plots."""
    output_dir.mkdir(parents=True, exist_ok=True)
    model.eval()

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    y_true: list[int] = []
    y_pred: list[int] = []

    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        logits = model(images)
        preds = logits.argmax(dim=1).cpu().tolist()
        y_pred.extend(preds)
        y_true.extend(targets.tolist())

    eval_peak_vram_mb = (
        round(torch.cuda.max_memory_allocated(device) / (1024**2), 2)
        if device.type == "cuda"
        else 0.0
    )

    class_names = list(LABELS_VI.keys())
    label_indices = list(range(len(class_names)))

    acc = float(accuracy_score(y_true, y_pred))
    p_macro, r_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=label_indices, average="macro", zero_division=0
    )
    p_weighted, r_weighted, f1_weighted, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=label_indices, average="weighted", zero_division=0
    )

    report_dict = classification_report(
        y_true,
        y_pred,
        labels=label_indices,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(y_true, y_pred, labels=label_indices)

    total_params, trainable_params = count_parameters(model)
    model_size_mb = (
        round(checkpoint_path.stat().st_size / (1024**2), 2)
        if checkpoint_path is not None and checkpoint_path.is_file()
        else None
    )

    latency_bs1_ms = benchmark_inference_latency(model, device, batch_size=1)
    latency_bs32_ms = benchmark_inference_latency(model, device, batch_size=32)

    metrics = {
        "model_label": model_label,
        "num_samples": len(y_true),
        "accuracy": round(acc, 6),
        "precision_macro": round(float(p_macro), 6),
        "recall_macro": round(float(r_macro), 6),
        "macro_f1": round(float(f1_macro), 6),
        "precision_weighted": round(float(p_weighted), 6),
        "recall_weighted": round(float(r_weighted), 6),
        "weighted_f1": round(float(f1_weighted), 6),
        "total_params": total_params,
        "trainable_params": trainable_params,
        "model_size_mb": model_size_mb,
        "eval_peak_vram_mb": eval_peak_vram_mb,
        "inference_ms_per_image_bs1": round(latency_bs1_ms, 4),
        "inference_ms_per_image_bs32": round(latency_bs32_ms, 4),
    }

    with (output_dir / "test_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    report_csv = output_dir / "classification_report.csv"
    with report_csv.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["class_or_avg", "precision", "recall", "f1_score", "support"])
        for key, vals in report_dict.items():
            if isinstance(vals, dict):
                writer.writerow([
                    key,
                    round(vals["precision"], 6),
                    round(vals["recall"], 6),
                    round(vals["f1-score"], 6),
                    int(vals["support"]),
                ])

    cm_csv = output_dir / "confusion_matrix.csv"
    with cm_csv.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["true\\pred", *class_names])
        for name, row in zip(class_names, cm.tolist()):
            writer.writerow([name, *row])

    _plot_confusion_matrix(
        cm=cm,
        class_names=class_names,
        title=f"Confusion Matrix — {model_label}",
        out_path=output_dir / "confusion_matrix.png",
    )
    return metrics


def _plot_confusion_matrix(
    cm: np.ndarray,
    class_names: list[str],
    title: str,
    out_path: Path,
) -> None:
    """Save a high-resolution confusion matrix heatmap."""
    fig, ax = plt.subplots(figsize=(8.5, 7))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set(
        xticks=np.arange(len(class_names)),
        yticks=np.arange(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
        ylabel="True Label",
        xlabel="Predicted Label",
        title=title,
    )
    plt.setp(ax.get_xticklabels(), rotation=25, ha="right", rotation_mode="anchor")

    thresh = cm.max() / 2.0 if cm.size else 0.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                format(cm[i, j], "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
            )

    fig.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close(fig)
