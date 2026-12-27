"""Analyze dataset integrity, image properties, and split.csv coverage."""

import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
from PIL import Image, UnidentifiedImageError

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DEFAULT_SPLIT_PATH, LABELS_VI, RESULTS_DIR, SOURCE_DATA_DIR
from src.dataset import load_split_rows

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
KNOWN_TECHNIQUES = (
    "zoomed",
    "shifted",
    "rotated",
    "motion_blur",
    "median_blur",
    "gaussian_blur",
    "flipped_horizontal",
    "flipped_vertical",
    "center_scaled",
    "center_crop",
    "augmented_crop",
    "augmented_pil",
    "mirrored",
)


def detect_technique(filename: str) -> str:
    """Infer augmentation/source prefix from filename."""
    stem = Path(filename).stem.lower()
    for technique in KNOWN_TECHNIQUES:
        if stem.startswith(f"{technique}_"):
            return technique
    return "other"


def analyze_dataset() -> dict:
    """Inspect all images in data/source and cross-check with split.csv."""
    audit_dir = RESULTS_DIR / "data_audit"
    audit_dir.mkdir(parents=True, exist_ok=True)

    split_rows = load_split_rows(DEFAULT_SPLIT_PATH)
    split_by_relpath = {row["path"]: row for row in split_rows}

    class_stats: dict[str, dict] = {}
    size_counter: Counter[tuple[int, int]] = Counter()
    mode_counter: Counter[str] = Counter()
    ext_counter: Counter[str] = Counter()
    technique_counter: Counter[str] = Counter()
    excluded_by_technique: Counter[str] = Counter()
    corrupt_files: list[str] = []
    all_relpaths: set[str] = set()

    for label in LABELS_VI:
        folder = SOURCE_DATA_DIR / label
        if not folder.is_dir():
            raise FileNotFoundError(f"Missing label directory: {folder}")

        files = sorted(
            p for p in folder.rglob("*")
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        split_counts: Counter[str] = Counter()
        group_ids_by_split: dict[str, set[str]] = defaultdict(set)
        excluded_count = 0

        for path in files:
            relpath = path.relative_to(SOURCE_DATA_DIR).as_posix()
            all_relpaths.add(relpath)
            ext_counter[path.suffix.lower()] += 1
            technique = detect_technique(path.name)
            technique_counter[technique] += 1

            try:
                with Image.open(path) as img:
                    img.verify()
                with Image.open(path) as img:
                    size_counter[img.size] += 1
                    mode_counter[img.mode] += 1
            except (UnidentifiedImageError, OSError) as exc:
                corrupt_files.append(f"{relpath}: {exc}")

            row = split_by_relpath.get(relpath)
            if row is not None:
                split_name = row["split"]
                split_counts[split_name] += 1
                group_ids_by_split[split_name].add(row["group_id"])
            else:
                excluded_count += 1
                excluded_by_technique[technique] += 1

        class_stats[label] = {
            "label_vi": LABELS_VI[label],
            "total_files": len(files),
            "in_split_csv": sum(split_counts.values()),
            "excluded_from_split": excluded_count,
            "train": split_counts["train"],
            "val": split_counts["val"],
            "test": split_counts["test"],
            "train_groups": len(group_ids_by_split["train"]),
            "val_groups": len(group_ids_by_split["val"]),
            "test_groups": len(group_ids_by_split["test"]),
        }

    missing_on_disk = sorted(set(split_by_relpath.keys()) - all_relpaths)

    summary = {
        "total_images_on_disk": len(all_relpaths),
        "total_rows_in_split_csv": len(split_rows),
        "excluded_images_count": len(all_relpaths) - len(split_rows),
        "missing_on_disk_from_split_csv": len(missing_on_disk),
        "corrupt_images_count": len(corrupt_files),
        "corrupt_files": corrupt_files,
        "extensions": dict(ext_counter),
        "color_modes": dict(mode_counter),
        "top_image_sizes": [
            {"width": w, "height": h, "count": c}
            for (w, h), c in size_counter.most_common(10)
        ],
        "techniques": dict(technique_counter.most_common()),
        "excluded_by_technique": dict(excluded_by_technique.most_common()),
        "per_class": class_stats,
    }

    summary_path = audit_dir / "data_summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    csv_path = audit_dir / "class_distribution.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        fieldnames = [
            "label",
            "label_vi",
            "total_files",
            "in_split_csv",
            "excluded_from_split",
            "train",
            "val",
            "test",
            "train_groups",
            "val_groups",
            "test_groups",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for label, stats in class_stats.items():
            writer.writerow({"label": label, **stats})

    _plot_class_distribution(class_stats, audit_dir / "class_distribution.png")
    print(f"Saved data summary to: {summary_path}")
    print(f"Total images: {summary['total_images_on_disk']} | "
          f"In split.csv: {summary['total_rows_in_split_csv']} | "
          f"Corrupt: {summary['corrupt_images_count']}")
    return summary


def _plot_class_distribution(class_stats: dict[str, dict], out_path: Path) -> None:
    """Save a stacked bar chart of train/val/test/excluded counts per class."""
    labels = list(class_stats.keys())
    train_vals = [class_stats[k]["train"] for k in labels]
    val_vals = [class_stats[k]["val"] for k in labels]
    test_vals = [class_stats[k]["test"] for k in labels]
    excl_vals = [class_stats[k]["excluded_from_split"] for k in labels]

    fig, ax = plt.subplots(figsize=(10, 5.5))
    x = range(len(labels))
    ax.bar(x, train_vals, label="Train", color="#2b6cb0")
    ax.bar(x, val_vals, bottom=train_vals, label="Validation", color="#dd6b20")
    bottom_test = [a + b for a, b in zip(train_vals, val_vals)]
    ax.bar(x, test_vals, bottom=bottom_test, label="Test", color="#2f855a")
    bottom_excl = [a + b for a, b in zip(bottom_test, test_vals)]
    ax.bar(x, excl_vals, bottom=bottom_excl, label="Excluded (PIL)", color="#a0aec0")

    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylabel("Number of Images")
    ax.set_title("Dataset Distribution by Class and Current Split (split.csv)")
    ax.legend(loc="upper right")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    analyze_dataset()
