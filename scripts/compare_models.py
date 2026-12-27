"""Aggregate metrics and generate comparison tables and plots."""

import csv
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import CHECKPOINTS_DIR, RESULTS_DIR


def _load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def compare_models() -> None:
    comp_dir = RESULTS_DIR / "comparison"
    comp_dir.mkdir(parents=True, exist_ok=True)

    cnn_metrics = _load_json(RESULTS_DIR / "cnn_baseline" / "test_metrics.json")
    cnn_train = _load_json(CHECKPOINTS_DIR / "cnn_baseline" / "train_summary.json")
    cnn_hist = pd.read_csv(CHECKPOINTS_DIR / "cnn_baseline" / "history.csv")

    cnx_metrics = _load_json(RESULTS_DIR / "convnextv2_tl" / "test_metrics.json")
    cnx_s1_train = _load_json(CHECKPOINTS_DIR / "convnextv2_tl" / "stage1" / "train_summary.json")
    cnx_s2_train = _load_json(CHECKPOINTS_DIR / "convnextv2_tl" / "stage2" / "train_summary.json")
    cnx_s1_hist = pd.read_csv(CHECKPOINTS_DIR / "convnextv2_tl" / "stage1" / "history.csv")
    cnx_s2_hist = pd.read_csv(CHECKPOINTS_DIR / "convnextv2_tl" / "stage2" / "history.csv")

    # Concatenate Stage 1 and Stage 2 epochs continuously for ConvNeXt V2 curves.
    cnx_s2_shifted = cnx_s2_hist.copy()
    cnx_s2_shifted["epoch"] = cnx_s2_shifted["epoch"] + len(cnx_s1_hist)
    cnx_hist = pd.concat([cnx_s1_hist, cnx_s2_shifted], ignore_index=True)

    cnx_total_time = round(
        cnx_s1_train["total_training_time_sec"] + cnx_s2_train["total_training_time_sec"], 3
    )
    cnx_peak_vram = max(
        cnx_s1_train["peak_training_vram_mb"], cnx_s2_train["peak_training_vram_mb"]
    )

    rows = [
        {
            **cnn_metrics,
            "training_time_sec": cnn_train["total_training_time_sec"],
            "epochs_ran": cnn_train["epochs_ran"],
            "best_epoch": cnn_train["best_epoch"],
            "peak_training_vram_mb": cnn_train["peak_training_vram_mb"],
        },
        {
            **cnx_metrics,
            "training_time_sec": cnx_total_time,
            "epochs_ran": cnx_s1_train["epochs_ran"] + cnx_s2_train["epochs_ran"],
            "best_epoch": f"S1:{cnx_s1_train['best_epoch']}, S2:{cnx_s2_train['best_epoch']}",
            "peak_training_vram_mb": cnx_peak_vram,
        },
    ]

    comp_json = comp_dir / "model_comparison.json"
    with comp_json.open("w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)

    comp_csv = comp_dir / "model_comparison.csv"
    with comp_csv.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    _plot_learning_curves(cnn_hist, cnx_hist, len(cnx_s1_hist), comp_dir / "learning_curves.png")
    _plot_metric_bars(rows, comp_dir / "metric_comparison.png")
    _plot_resource_bars(rows, comp_dir / "resource_comparison.png")

    print(f"Saved comparison outputs to: {comp_dir}")
    print(json.dumps(rows, ensure_ascii=False, indent=2))


def _plot_learning_curves(
    cnn_hist: pd.DataFrame,
    cnx_hist: pd.DataFrame,
    s1_end_epoch: int,
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Loss curves
    axes[0].plot(cnn_hist["epoch"], cnn_hist["train_loss"], "--", color="#2b6cb0", label="CNN Train Loss")
    axes[0].plot(cnn_hist["epoch"], cnn_hist["val_loss"], "-", color="#2b6cb0", label="CNN Val Loss")
    axes[0].plot(cnx_hist["epoch"], cnx_hist["train_loss"], "--", color="#dd6b20", label="ConvNeXt V2 Train Loss")
    axes[0].plot(cnx_hist["epoch"], cnx_hist["val_loss"], "-", color="#dd6b20", label="ConvNeXt V2 Val Loss")
    axes[0].axvline(s1_end_epoch + 0.5, color="gray", linestyle=":", label="ConvNeXt V2 Fine-tune Start")
    axes[0].set_title("Training & Validation Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.3)

    # Accuracy curves
    axes[1].plot(cnn_hist["epoch"], cnn_hist["train_acc"], "--", color="#2b6cb0", label="CNN Train Acc")
    axes[1].plot(cnn_hist["epoch"], cnn_hist["val_acc"], "-", color="#2b6cb0", label="CNN Val Acc")
    axes[1].plot(cnx_hist["epoch"], cnx_hist["train_acc"], "--", color="#dd6b20", label="ConvNeXt V2 Train Acc")
    axes[1].plot(cnx_hist["epoch"], cnx_hist["val_acc"], "-", color="#dd6b20", label="ConvNeXt V2 Val Acc")
    axes[1].axvline(s1_end_epoch + 0.5, color="gray", linestyle=":", label="ConvNeXt V2 Fine-tune Start")
    axes[1].set_title("Training & Validation Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_ylim(0, 1.05)
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close(fig)


def _plot_metric_bars(rows: list[dict], out_path: Path) -> None:
    metrics = ["accuracy", "macro_f1", "weighted_f1"]
    labels = ["Accuracy", "Macro F1", "Weighted F1"]
    cnn_vals = [rows[0][m] for m in metrics]
    cnx_vals = [rows[1][m] for m in metrics]

    x = range(len(metrics))
    width = 0.35
    fig, ax = plt.subplots(figsize=(8, 5))
    b1 = ax.bar([i - width / 2 for i in x], cnn_vals, width, label="CNN Baseline", color="#2b6cb0")
    b2 = ax.bar([i + width / 2 for i in x], cnx_vals, width, label="ConvNeXt V2 + TL", color="#dd6b20")

    ax.set_xticks(list(x))
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Score")
    ax.set_title("Test Set Performance Comparison (split_clean.csv)")
    ax.legend()
    ax.bar_label(b1, fmt="%.3f", padding=3)
    ax.bar_label(b2, fmt="%.3f", padding=3)
    fig.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close(fig)


def _plot_resource_bars(rows: list[dict], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5))
    names = ["CNN Baseline", "ConvNeXt V2 + TL"]
    colors = ["#2b6cb0", "#dd6b20"]

    # Model Size (MB)
    sizes = [rows[0]["model_size_mb"] or 0, rows[1]["model_size_mb"] or 0]
    b0 = axes[0].bar(names, sizes, color=colors)
    axes[0].set_title("Model Size (MB)")
    axes[0].bar_label(b0, fmt="%.2f", padding=3)

    # Inference Latency BS=1 (ms/image)
    lats = [rows[0]["inference_ms_per_image_bs1"], rows[1]["inference_ms_per_image_bs1"]]
    b1 = axes[1].bar(names, lats, color=colors)
    axes[1].set_title("Inference Time BS=1 (ms/img)")
    axes[1].bar_label(b1, fmt="%.2f", padding=3)

    # Peak Training VRAM (MB)
    vrams = [rows[0]["peak_training_vram_mb"], rows[1]["peak_training_vram_mb"]]
    b2 = axes[2].bar(names, vrams, color=colors)
    axes[2].set_title("Peak Training VRAM (MB)")
    axes[2].bar_label(b2, fmt="%.1f", padding=3)

    fig.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    compare_models()
