"""Audit exact duplicates (SHA-256) and near-duplicates (pHash/dHash) for Data Leakage."""

import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import imagehash
import numpy as np
from PIL import Image, ImageOps

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DEFAULT_SPLIT_PATH, LABELS_VI, RESULTS_DIR, SOURCE_DATA_DIR
from src.dataset import load_split_rows

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
PHASH_THRESHOLDS = (4, 6, 8, 10)
DEFAULT_SUSPICIOUS_THRESHOLD = 6

# Precompute popcount lookup table for 8-bit integers.
_POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def _hash_to_uint8(h: imagehash.ImageHash) -> np.ndarray:
    """Pack a 64-bit ImageHash boolean matrix into 8 uint8 bytes."""
    return np.packbits(h.hash.flatten().astype(np.uint8))


def _sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest for a file."""
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _pairwise_hamming(a_bytes: np.ndarray, b_bytes: np.ndarray) -> np.ndarray:
    """Compute pairwise Hamming distances between (N, 8) and (M, 8) uint8 arrays."""
    xor = np.bitwise_xor(a_bytes[:, None, :], b_bytes[None, :, :])
    return _POPCOUNT_LUT[xor].sum(axis=2, dtype=np.uint8)


def check_leakage() -> dict:
    """Run SHA-256 and pHash/dHash leakage audit across all images."""
    audit_dir = RESULTS_DIR / "data_audit"
    audit_dir.mkdir(parents=True, exist_ok=True)

    split_rows = load_split_rows(DEFAULT_SPLIT_PATH)
    split_lookup = {row["path"]: row for row in split_rows}

    records: list[dict] = []
    phash_orig_list: list[np.ndarray] = []
    phash_flip_list: list[np.ndarray] = []
    dhash_orig_list: list[np.ndarray] = []
    dhash_flip_list: list[np.ndarray] = []
    sha_groups: dict[str, list[int]] = defaultdict(list)

    for label in LABELS_VI:
        folder = SOURCE_DATA_DIR / label
        for path in sorted(folder.rglob("*")):
            if not (path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS):
                continue
            relpath = path.relative_to(SOURCE_DATA_DIR).as_posix()
            row = split_lookup.get(relpath)
            sha = _sha256_file(path)

            with Image.open(path) as img:
                rgb = img.convert("RGB")
                mirrored = ImageOps.mirror(rgb)
                ph_orig = _hash_to_uint8(imagehash.phash(rgb, hash_size=8))
                ph_flip = _hash_to_uint8(imagehash.phash(mirrored, hash_size=8))
                dh_orig = _hash_to_uint8(imagehash.dhash(rgb, hash_size=8))
                dh_flip = _hash_to_uint8(imagehash.dhash(mirrored, hash_size=8))

            idx = len(records)
            sha_groups[sha].append(idx)
            records.append({
                "idx": idx,
                "path": relpath,
                "label": label,
                "split": row["split"] if row else "excluded",
                "group_id": row["group_id"] if row else "excluded",
                "sha256": sha,
            })
            phash_orig_list.append(ph_orig)
            phash_flip_list.append(ph_flip)
            dhash_orig_list.append(dh_orig)
            dhash_flip_list.append(dh_flip)

    phash_orig = np.vstack(phash_orig_list)
    phash_flip = np.vstack(phash_flip_list)
    dhash_orig = np.vstack(dhash_orig_list)
    dhash_flip = np.vstack(dhash_flip_list)

    # 1. Exact SHA-256 duplicates.
    exact_dup_rows: list[dict] = []
    exact_dup_groups = 0
    exact_cross_split_groups = 0
    exact_cross_class_groups = 0

    for sha, idxs in sha_groups.items():
        if len(idxs) > 1:
            exact_dup_groups += 1
            splits = {records[i]["split"] for i in idxs if records[i]["split"] != "excluded"}
            labels = {records[i]["label"] for i in idxs}
            if len(splits) > 1:
                exact_cross_split_groups += 1
            if len(labels) > 1:
                exact_cross_class_groups += 1
            for i in idxs:
                exact_dup_rows.append({**records[i], "dup_group_size": len(idxs)})

    exact_csv = audit_dir / "exact_duplicates.csv"
    with exact_csv.open("w", newline="", encoding="utf-8-sig") as f:
        fieldnames = ["sha256", "dup_group_size", "path", "label", "split", "group_id"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in exact_dup_rows:
            writer.writerow({k: r[k] for k in fieldnames})

    # 2. Near-duplicate check across train vs (val, test) and val vs test.
    split_indices = {
        s: np.array([r["idx"] for r in records if r["split"] == s], dtype=np.int64)
        for s in ("train", "val", "test")
    }

    split_pairs = [("train", "val"), ("train", "test"), ("val", "test")]
    threshold_summary: dict[str, dict[str, int]] = {
        f"{a}_vs_{b}": {f"le_{t}": 0 for t in PHASH_THRESHOLDS}
        for a, b in split_pairs
    }
    suspicious_pairs: list[dict] = []
    leaked_eval_indices: dict[str, set[int]] = {"val": set(), "test": set()}

    max_thresh = max(PHASH_THRESHOLDS)
    chunk_size = 512

    for split_a, split_b in split_pairs:
        idx_a = split_indices[split_a]
        idx_b = split_indices[split_b]
        pair_key = f"{split_a}_vs_{split_b}"

        for start in range(0, len(idx_a), chunk_size):
            sub_a = idx_a[start:start + chunk_size]
            d_orig = _pairwise_hamming(phash_orig[sub_a], phash_orig[idx_b])
            d_flip = _pairwise_hamming(phash_orig[sub_a], phash_flip[idx_b])
            best_phash = np.minimum(d_orig, d_flip)

            for t in PHASH_THRESHOLDS:
                threshold_summary[pair_key][f"le_{t}"] += int((best_phash <= t).sum())

            rows_i, cols_j = np.where(best_phash <= max_thresh)
            if len(rows_i) == 0:
                continue

            dh_orig = _pairwise_hamming(dhash_orig[sub_a], dhash_orig[idx_b])
            dh_flip = _pairwise_hamming(dhash_orig[sub_a], dhash_flip[idx_b])
            best_dhash = np.minimum(dh_orig, dh_flip)

            for r_i, c_j in zip(rows_i.tolist(), cols_j.tolist()):
                ph_dist = int(best_phash[r_i, c_j])
                dh_dist = int(best_dhash[r_i, c_j])
                if ph_dist <= DEFAULT_SUSPICIOUS_THRESHOLD:
                    ia = int(sub_a[r_i])
                    ib = int(idx_b[c_j])
                    rec_a = records[ia]
                    rec_b = records[ib]
                    mirrored_match = bool(d_flip[r_i, c_j] < d_orig[r_i, c_j])
                    suspicious_pairs.append({
                        "split_a": split_a,
                        "split_b": split_b,
                        "phash_dist": ph_dist,
                        "dhash_dist": dh_dist,
                        "mirrored_match": mirrored_match,
                        "same_label": rec_a["label"] == rec_b["label"],
                        "label_a": rec_a["label"],
                        "label_b": rec_b["label"],
                        "group_id_a": rec_a["group_id"],
                        "group_id_b": rec_b["group_id"],
                        "path_a": rec_a["path"],
                        "path_b": rec_b["path"],
                    })
                    if split_a == "train" and split_b in ("val", "test"):
                        leaked_eval_indices[split_b].add(ib)

    suspicious_pairs.sort(key=lambda x: (x["phash_dist"], x["dhash_dist"]))
    suspicious_csv = audit_dir / "suspicious_cross_split_pairs.csv"
    with suspicious_csv.open("w", newline="", encoding="utf-8-sig") as f:
        fieldnames = [
            "split_a", "split_b", "phash_dist", "dhash_dist", "mirrored_match",
            "same_label", "label_a", "label_b", "group_id_a", "group_id_b",
            "path_a", "path_b",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(suspicious_pairs)

    # 3. Check cross-group collisions within split.csv (all 8,664 images).
    # Count how many val/test images have at least one suspicious match in train.
    same_label_suspicious = sum(1 for p in suspicious_pairs if p["same_label"])
    cross_label_suspicious = len(suspicious_pairs) - same_label_suspicious

    report = {
        "total_images_scanned": len(records),
        "exact_sha256": {
            "duplicate_groups": exact_dup_groups,
            "duplicate_files_total": len(exact_dup_rows),
            "cross_split_groups": exact_cross_split_groups,
            "cross_class_groups": exact_cross_class_groups,
        },
        "near_duplicate_phash_pairs_by_threshold": threshold_summary,
        "suspicious_threshold_used": DEFAULT_SUSPICIOUS_THRESHOLD,
        "suspicious_cross_split_pairs_total": len(suspicious_pairs),
        "suspicious_same_label_pairs": same_label_suspicious,
        "suspicious_cross_label_pairs": cross_label_suspicious,
        "unique_val_images_matching_train_le_6": len(leaked_eval_indices["val"]),
        "unique_test_images_matching_train_le_6": len(leaked_eval_indices["test"]),
    }

    report_path = audit_dir / "leakage_report.json"
    with report_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(f"Saved leakage report to: {report_path}")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return report


if __name__ == "__main__":
    check_leakage()
