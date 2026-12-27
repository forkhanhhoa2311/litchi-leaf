"""Build a leakage-free group split (split_clean.csv) without modifying split.csv."""

import csv
import hashlib
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import imagehash
import numpy as np
from PIL import Image, ImageOps

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import LABELS_VI, RESULTS_DIR, SOURCE_DATA_DIR, SPLITS_DIR

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
CLEAN_SPLIT_PATH = SPLITS_DIR / "split_clean.csv"
PHASH_THRESHOLD = 2
DHASH_CONFIRM_THRESHOLD = 4
RANDOM_SEED = 42

_POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
_PIL_PATTERN = re.compile(r"augmented_pil_(\d+)_.*", re.IGNORECASE)
_ID_SUFFIX_PATTERN = re.compile(r"_(\d+)$")


class UnionFind:
    """Disjoint-set data structure for connected component grouping."""

    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def _hash_to_uint8(h: imagehash.ImageHash) -> np.ndarray:
    return np.packbits(h.hash.flatten().astype(np.uint8))


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _pairwise_hamming(a_bytes: np.ndarray, b_bytes: np.ndarray) -> np.ndarray:
    xor = np.bitwise_xor(a_bytes[:, None, :], b_bytes[None, :, :])
    return _POPCOUNT_LUT[xor].sum(axis=2, dtype=np.uint8)


def _extract_source_id(stem: str) -> int | None:
    pil_match = _PIL_PATTERN.fullmatch(stem)
    if pil_match:
        return int(pil_match.group(1)) + 1
    id_match = _ID_SUFFIX_PATTERN.search(stem)
    return int(id_match.group(1)) if id_match else None


def _pick_representative(paths: list[Path]) -> Path:
    """Pick an unblurred representative image for a source_id group."""
    for prefix in ("flipped_horizontal_", "flipped_vertical_", "center_scaled_1.1_"):
        for p in paths:
            if p.name.lower().startswith(prefix):
                return p
    return paths[0]


def prepare_clean_split() -> dict:
    """Deduplicate exact files, cluster source_id representatives per class, and split safely."""
    audit_dir = RESULTS_DIR / "data_audit"
    audit_dir.mkdir(parents=True, exist_ok=True)
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)

    rng = random.Random(RANDOM_SEED)
    rows: list[dict[str, str]] = []
    class_summary: dict[str, dict] = {}
    seen_sha: set[str] = set()
    exact_dup_dropped = 0

    for label in LABELS_VI:
        folder = SOURCE_DATA_DIR / label
        files = sorted(
            p for p in folder.rglob("*")
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )

        groups_by_source_id: dict[int, list[Path]] = defaultdict(list)
        unmatched_idx = -1

        for path in files:
            sha = _sha256_file(path)
            if sha in seen_sha:
                exact_dup_dropped += 1
                continue
            seen_sha.add(sha)

            sid = _extract_source_id(path.stem)
            if sid is None:
                sid = unmatched_idx
                unmatched_idx -= 1
            groups_by_source_id[sid].append(path)

        source_ids = sorted(groups_by_source_id.keys())
        n_src = len(source_ids)
        uf = UnionFind(n_src)

        ph_orig_list: list[np.ndarray] = []
        ph_flip_list: list[np.ndarray] = []
        dh_orig_list: list[np.ndarray] = []
        dh_flip_list: list[np.ndarray] = []

        for sid in source_ids:
            rep = _pick_representative(groups_by_source_id[sid])
            with Image.open(rep) as img:
                rgb = img.convert("RGB")
                mirrored = ImageOps.mirror(rgb)
                ph_orig_list.append(_hash_to_uint8(imagehash.phash(rgb, hash_size=8)))
                ph_flip_list.append(_hash_to_uint8(imagehash.phash(mirrored, hash_size=8)))
                dh_orig_list.append(_hash_to_uint8(imagehash.dhash(rgb, hash_size=8)))
                dh_flip_list.append(_hash_to_uint8(imagehash.dhash(mirrored, hash_size=8)))

        ph_orig = np.vstack(ph_orig_list)
        ph_flip = np.vstack(ph_flip_list)
        dh_orig = np.vstack(dh_orig_list)
        dh_flip = np.vstack(dh_flip_list)

        d_ph = np.minimum(
            _pairwise_hamming(ph_orig, ph_orig),
            _pairwise_hamming(ph_orig, ph_flip),
        )
        d_dh = np.minimum(
            _pairwise_hamming(dh_orig, dh_orig),
            _pairwise_hamming(dh_orig, dh_flip),
        )
        edge_i, edge_j = np.where(
            (d_ph <= PHASH_THRESHOLD) & (d_dh <= DHASH_CONFIRM_THRESHOLD)
        )
        for i, j in zip(edge_i.tolist(), edge_j.tolist()):
            if i < j:
                uf.union(i, j)

        components: dict[int, list[int]] = defaultdict(list)
        for idx, sid in enumerate(source_ids):
            components[uf.find(idx)].append(sid)

        comp_ids = sorted(components.keys())
        if len(comp_ids) < 3:
            raise ValueError(f"Class '{label}' has fewer than 3 clean groups ({len(comp_ids)}).")

        rng.shuffle(comp_ids)
        n_groups = len(comp_ids)
        holdout = min(max(1, round(n_groups * 0.15)), (n_groups - 1) // 2)
        n_train = n_groups - 2 * holdout

        split_groups = {
            "train": comp_ids[:n_train],
            "val": comp_ids[n_train:n_train + holdout],
            "test": comp_ids[n_train + holdout:],
        }

        counts = Counter()
        unique_in_class = 0
        for split_name, g_list in split_groups.items():
            for g_id in g_list:
                group_name = f"{label}::clean_{g_id}"
                for sid in components[g_id]:
                    for path in groups_by_source_id[sid]:
                        rows.append({
                            "path": path.relative_to(SOURCE_DATA_DIR).as_posix(),
                            "label": label,
                            "group_id": group_name,
                            "split": split_name,
                        })
                        counts[split_name] += 1
                        unique_in_class += 1

        class_summary[label] = {
            "unique_images": unique_in_class,
            "original_source_ids": n_src,
            "clean_groups_total": n_groups,
            "train_groups": len(split_groups["train"]),
            "val_groups": len(split_groups["val"]),
            "test_groups": len(split_groups["test"]),
            "train_images": counts["train"],
            "val_images": counts["val"],
            "test_images": counts["test"],
        }

    # Verify zero group overlap across splits.
    group_to_split: dict[str, str] = {}
    for row in rows:
        prev = group_to_split.setdefault(row["group_id"], row["split"])
        if prev != row["split"]:
            raise RuntimeError(f"Group leakage detected: {row['group_id']}")

    with CLEAN_SPLIT_PATH.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=["path", "label", "group_id", "split"])
        writer.writeheader()
        writer.writerows(rows)

    split_totals = Counter(r["split"] for r in rows)
    summary = {
        "clean_split_path": str(CLEAN_SPLIT_PATH.relative_to(PROJECT_ROOT).as_posix()),
        "random_seed": RANDOM_SEED,
        "phash_threshold": PHASH_THRESHOLD,
        "dhash_confirm_threshold": DHASH_CONFIRM_THRESHOLD,
        "exact_sha256_duplicates_dropped": exact_dup_dropped,
        "total_clean_images": len(rows),
        "split_counts": dict(split_totals),
        "per_class": class_summary,
    }

    summary_path = audit_dir / "clean_split_summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"Saved clean split to: {CLEAN_SPLIT_PATH}")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


if __name__ == "__main__":
    prepare_clean_split()
