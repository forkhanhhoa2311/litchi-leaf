"""Stage 1 EDA & Data Audit for BDLitchi dataset (read-only on data/raw/)."""

import csv
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import imagehash
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import ExifTags, Image, ImageOps, UnidentifiedImageError
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
OUT_DIR = PROJECT_ROOT / "results" / "eda"
FIG_DIR = OUT_DIR / "figures"

SEED = 42
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}

LABELS_VI = {
    "Black Spot": "Đốm đen",
    "Healthy Leaf": "Lá khỏe",
    "Insect Chewing Damage": "Lá bị côn trùng cắn",
    "Leaf Blight Disease": "Bệnh cháy lá",
    "Red Rust Disease": "Bệnh rỉ sắt đỏ",
    "Yellow Mosaic Virus": "Bệnh khảm vàng",
}
LABEL_TO_IDX = {lbl: idx for idx, lbl in enumerate(LABELS_VI)}

# Warning thresholds ONLY (never auto-drop images).
BLUR_WARN_THRESHOLD = 45.0
BRIGHTNESS_LOW_THRESHOLD = 50.0
BRIGHTNESS_HIGH_THRESHOLD = 220.0
LOW_RES_MIN_SIDE = 224
PHASH_NEAR_DUP_THRESHOLD = 6

_POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
_EXIF_TAGS = {v: k for k, v in ExifTags.TAGS.items()}
_DATE_IN_NAME_RE = re.compile(r"(20\d{2})[-_]?(\d{2})[-_]?(\d{2})")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _hash_to_uint8(h: imagehash.ImageHash) -> np.ndarray:
    return np.packbits(h.hash.flatten().astype(np.uint8))


def _pairwise_hamming(a_bytes: np.ndarray, b_bytes: np.ndarray) -> np.ndarray:
    xor = np.bitwise_xor(a_bytes[:, None, :], b_bytes[None, :, :])
    return _POPCOUNT_LUT[xor].sum(axis=2, dtype=np.uint8)


def _filename_pattern(stem: str) -> str:
    """Classify filename into a generalized pattern (letters/digits collapsed)."""
    p = re.sub(r"\d+", "<N>", stem)
    return p


def _extract_exif_summary(pil_img: Image.Image) -> tuple[bool, str, str, str]:
    try:
        exif = pil_img.getexif()
        if not exif:
            return False, "", "", ""
        make = str(exif.get(_EXIF_TAGS.get("Make", -1), "")).strip()
        model = str(exif.get(_EXIF_TAGS.get("Model", -1), "")).strip()
        dt = str(exif.get(_EXIF_TAGS.get("DateTime", -1), "")).strip()
        if not dt:
            dt = str(exif.get(_EXIF_TAGS.get("DateTimeOriginal", -1), "")).strip()
        return True, make, model, dt
    except Exception:
        return False, "", "", ""


def _analyze_quality(rgb: np.ndarray) -> dict[str, float]:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    lap_full = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    s_ch = hsv[:, :, 1]
    v_ch = hsv[:, :, 2]

    # Simple preliminary neutral bright background indicator (NOT segmentation).
    bg_mask = (s_ch <= 38) & (v_ch >= 175)
    bg_ratio = float(bg_mask.mean())
    fg_mask = ~bg_mask

    if fg_mask.sum() >= 50:
        lap_map = cv2.Laplacian(gray, cv2.CV_64F)
        lap_fg = float(lap_map[fg_mask].var())
        fg_brightness = float(gray[fg_mask].mean())
        fg_sat = float(s_ch[fg_mask].mean())
    else:
        lap_fg = lap_full
        fg_brightness = float(gray.mean())
        fg_sat = float(s_ch.mean())

    return {
        "blur_laplacian_full": round(lap_full, 2),
        "blur_laplacian_non_bg": round(lap_fg, 2),
        "brightness_mean": round(float(gray.mean()), 2),
        "contrast_std": round(float(gray.std()), 2),
        "saturation_mean": round(float(s_ch.mean()), 2),
        "bg_bright_neutral_ratio": round(bg_ratio, 4),
        "fg_brightness_mean": round(fg_brightness, 2),
        "fg_saturation_mean": round(fg_sat, 2),
    }


def _plot_basic_charts(inv_df: pd.DataFrame, qual_df: pd.DataFrame) -> None:
    classes = list(LABELS_VI.keys())
    ok_inv = inv_df[inv_df["status"] == "OK"].copy()

    # 1. Class distribution
    counts = [int((inv_df["label"] == c).sum()) for c in classes]
    fig, ax = plt.subplots(figsize=(9.5, 5))
    bars = ax.bar(classes, counts, color="#2b6cb0")
    ax.set_title("Phân bố số lượng ảnh theo lớp — BDLitchi (data/raw)")
    ax.set_ylabel("Số lượng ảnh")
    ax.set_xticklabels(classes, rotation=20, ha="right")
    ax.bar_label(bars, padding=3)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    plt.savefig(FIG_DIR / "class_distribution.png", dpi=200)
    plt.close(fig)

    # 2. Dimensions & Aspect ratio
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    size_counts = ok_inv.groupby(["width", "height"]).size().sort_values(ascending=False).head(12)
    size_labels = [f"{w}x{h}" for w, h in size_counts.index]
    axes[0].barh(size_labels[::-1], size_counts.values[::-1], color="#2f855a")
    axes[0].set_title("Top kích thước ảnh (W×H)")
    axes[0].set_xlabel("Số lượng ảnh")
    axes[0].grid(axis="x", alpha=0.3)

    axes[1].hist(ok_inv["aspect_ratio"], bins=30, color="#dd6b20", edgecolor="white")
    axes[1].set_title("Phân bố tỷ lệ khung hình (Width / Height)")
    axes[1].set_xlabel("Aspect Ratio")
    axes[1].set_ylabel("Số lượng ảnh")
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    plt.savefig(FIG_DIR / "dimensions_and_aspect.png", dpi=200)
    plt.close(fig)

    # 3. File size distribution (KB)
    fig, ax = plt.subplots(figsize=(9, 4.6))
    ax.hist(ok_inv["file_size_kb"], bins=40, color="#4a5568", edgecolor="white")
    ax.set_title("Phân bố dung lượng ảnh (KB)")
    ax.set_xlabel("Dung lượng (KB)")
    ax.set_ylabel("Số lượng ảnh")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    plt.savefig(FIG_DIR / "file_size_distribution.png", dpi=200)
    plt.close(fig)

    # 4. Blur distribution by class (full vs non-background)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    data_full = [qual_df[qual_df["label"] == c]["blur_laplacian_full"].values for c in classes]
    data_fg = [qual_df[qual_df["label"] == c]["blur_laplacian_non_bg"].values for c in classes]
    axes[0].boxplot(data_full, tick_labels=classes, showfliers=False)
    axes[0].axhline(BLUR_WARN_THRESHOLD, color="red", linestyle="--", label=f"Ngưỡng cảnh báo ({BLUR_WARN_THRESHOLD})")
    axes[0].set_title("Độ mờ toàn ảnh (Variance of Laplacian)")
    axes[0].tick_params(axis="x", rotation=22)
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="y", alpha=0.3)

    axes[1].boxplot(data_fg, tick_labels=classes, showfliers=False)
    axes[1].axhline(BLUR_WARN_THRESHOLD, color="red", linestyle="--", label=f"Ngưỡng cảnh báo ({BLUR_WARN_THRESHOLD})")
    axes[1].set_title("Độ mờ vùng không nền trắng (Laplacian non-bg)")
    axes[1].tick_params(axis="x", rotation=22)
    axes[1].legend(fontsize=8)
    axes[1].grid(axis="y", alpha=0.3)
    fig.tight_layout()
    plt.savefig(FIG_DIR / "blur_by_class.png", dpi=200)
    plt.close(fig)

    # 5. Brightness distribution by class
    fig, ax = plt.subplots(figsize=(10, 5))
    b_data = [qual_df[qual_df["label"] == c]["brightness_mean"].values for c in classes]
    ax.boxplot(b_data, tick_labels=classes, showfliers=False)
    ax.axhline(BRIGHTNESS_LOW_THRESHOLD, color="#2b6cb0", linestyle="--", label=f"Quá tối (<{BRIGHTNESS_LOW_THRESHOLD})")
    ax.axhline(BRIGHTNESS_HIGH_THRESHOLD, color="#c53030", linestyle="--", label=f"Quá sáng (>{BRIGHTNESS_HIGH_THRESHOLD})")
    ax.set_title("Phân bố độ sáng trung bình theo lớp")
    ax.set_ylabel("Độ sáng (0–255)")
    ax.tick_params(axis="x", rotation=20)
    ax.legend(fontsize=8.5)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    plt.savefig(FIG_DIR / "brightness_by_class.png", dpi=200)
    plt.close(fig)


def _render_contact_sheets(
    inv_df: pd.DataFrame,
    qual_df: pd.DataFrame,
    exact_df: pd.DataFrame,
    near_df: pd.DataFrame,
    conflict_df: pd.DataFrame,
) -> None:
    rng = random.Random(SEED)

    # 1. 12 random images per class
    for lbl in LABELS_VI:
        sub = inv_df[(inv_df["label"] == lbl) & (inv_df["status"] == "OK")]["image_path"].tolist()
        picked = rng.sample(sub, min(12, len(sub)))
        fig, axes = plt.subplots(3, 4, figsize=(13, 9.5))
        for ax, rel in zip(axes.flatten(), picked):
            with Image.open(RAW_DIR / rel) as im:
                ax.imshow(im.convert("RGB"))
            ax.set_title(Path(rel).name, fontsize=7.5)
            ax.axis("off")
        for ax in axes.flatten()[len(picked):]:
            ax.axis("off")
        fig.suptitle(f"12 ảnh ngẫu nhiên — {lbl} ({LABELS_VI[lbl]}) [seed={SEED}]", fontsize=12, fontweight="bold")
        fig.tight_layout(rect=(0, 0, 1, 0.96))
        plt.savefig(FIG_DIR / f"contact_sheet_{lbl.lower().replace(' ', '_')}.png", dpi=140)
        plt.close(fig)

    # 2. Low quality contact sheet (up to 12: lowest blur, darkest, brightest)
    low_items: list[tuple[str, str]] = []
    for tag, sub in [
        ("BLUR", qual_df.sort_values("blur_laplacian_non_bg").head(6)),
        ("DARK", qual_df.sort_values("brightness_mean").head(3)),
        ("BRIGHT", qual_df.sort_values("brightness_mean", ascending=False).head(3)),
    ]:
        for r in sub.itertuples(index=False):
            low_items.append((
                r.image_path,
                f"[{tag}] {r.label}\n{Path(r.image_path).name}\nblur={r.blur_laplacian_non_bg:.1f} bri={r.brightness_mean:.1f}",
            ))
    fig, axes = plt.subplots(3, 4, figsize=(13, 9.5))
    for ax, (rel, title) in zip(axes.flatten(), low_items):
        with Image.open(RAW_DIR / rel) as im:
            ax.imshow(im.convert("RGB"))
        ax.set_title(title, fontsize=7)
        ax.axis("off")
    for ax in axes.flatten()[len(low_items):]:
        ax.axis("off")
    fig.suptitle("Ảnh cảnh báo chất lượng thấp (mờ nhất / tối nhất / sáng nhất)", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    plt.savefig(FIG_DIR / "contact_sheet_low_quality.png", dpi=140)
    plt.close(fig)

    # 3. Duplicates & cross-class conflicts sheet (up to 10 pairs)
    pairs: list[tuple[str, str, str]] = []
    if len(conflict_df) > 0:
        for r in conflict_df.head(5).itertuples(index=False):
            pairs.append((r.path_a, r.path_b, f"[CONFLICT] {r.label_a} vs {r.label_b} | {r.dup_type} pHash={r.phash_dist}"))
    if len(exact_df) > 0:
        for sha, g in exact_df.groupby("sha256"):
            if len(pairs) >= 8:
                break
            paths = g["image_path"].tolist()
            lbls = g["label"].tolist()
            if len(paths) >= 2:
                pairs.append((paths[0], paths[1], f"[EXACT SHA] {lbls[0]} vs {lbls[1]}"))
    if len(near_df) > 0:
        for r in near_df.head(4).itertuples(index=False):
            if len(pairs) >= 10:
                break
            pairs.append((r.path_a, r.path_b, f"[NEAR pHash={r.phash_dist}] {r.label_a} vs {r.label_b}"))

    if pairs:
        fig, axes = plt.subplots(len(pairs), 2, figsize=(9.5, 2.7 * len(pairs)), squeeze=False)
        for idx, (pa, pb, cap) in enumerate(pairs):
            with Image.open(RAW_DIR / pa) as ia, Image.open(RAW_DIR / pb) as ib:
                axes[idx, 0].imshow(ia.convert("RGB"))
                axes[idx, 1].imshow(ib.convert("RGB"))
            axes[idx, 0].set_title(f"{cap}\nA: {pa}", fontsize=7)
            axes[idx, 1].set_title(f"B: {pb}", fontsize=7)
            axes[idx, 0].axis("off")
            axes[idx, 1].axis("off")
        fig.suptitle("Ứng viên trùng lặp & xung đột nhãn", fontsize=12, fontweight="bold")
        fig.tight_layout(rect=(0, 0, 1, 0.98))
        plt.savefig(FIG_DIR / "contact_sheet_duplicates_and_conflicts.png", dpi=140)
        plt.close(fig)


def main() -> None:
    random.seed(SEED)
    np.random.seed(SEED)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    # Check folder structure
    found_dirs = sorted(p.name for p in RAW_DIR.iterdir() if p.is_dir())
    missing_classes = [c for c in LABELS_VI if c not in found_dirs]
    extra_dirs = [d for d in found_dirs if d not in LABELS_VI]

    all_files: list[tuple[str, Path]] = []
    for lbl in LABELS_VI:
        folder = RAW_DIR / lbl
        if not folder.is_dir():
            continue
        for p in sorted(folder.rglob("*")):
            if p.is_file():
                all_files.append((lbl, p))

    inv_rows: list[dict] = []
    qual_rows: list[dict] = []
    sha_groups: dict[str, list[int]] = defaultdict(list)
    ph_orig_list: list[np.ndarray] = []
    ph_flip_list: list[np.ndarray] = []
    valid_indices: list[int] = []
    pattern_counter: Counter[str] = Counter()
    date_name_count = 0
    bad_ext_files: list[str] = []
    exif_present_count = 0
    camera_models: Counter[str] = Counter()
    exif_dates: list[str] = []

    for lbl, path in tqdm(all_files, desc="EDA BDLitchi"):
        rel = path.relative_to(RAW_DIR).as_posix()
        ext = path.suffix.lower()
        size_bytes = path.stat().st_size
        pattern_counter[_filename_pattern(path.stem)] += 1
        if _DATE_IN_NAME_RE.search(path.stem):
            date_name_count += 1
        if ext not in IMAGE_EXTENSIONS:
            bad_ext_files.append(rel)

        sha = _sha256_file(path)
        has_exif = False
        make = model = exif_dt = ""
        w = h = 0
        aspect = 0.0
        mode = ""
        fmt = ""
        status = "OK"
        q_metrics = {
            "blur_laplacian_full": 0.0,
            "blur_laplacian_non_bg": 0.0,
            "brightness_mean": 0.0,
            "contrast_std": 0.0,
            "saturation_mean": 0.0,
            "bg_bright_neutral_ratio": 0.0,
            "fg_brightness_mean": 0.0,
            "fg_saturation_mean": 0.0,
        }

        if ext in IMAGE_EXTENSIONS:
            try:
                with Image.open(path) as im:
                    fmt = str(im.format or "")
                    mode = str(im.mode)
                    has_exif, make, model, exif_dt = _extract_exif_summary(im)
                    rgb_pil = im.convert("RGB")
                    rgb = np.asarray(rgb_pil, dtype=np.uint8)
                    h, w = rgb.shape[:2]
                    aspect = round(w / max(1, h), 4)
                    q_metrics = _analyze_quality(rgb)
                    ph_orig_list.append(_hash_to_uint8(imagehash.phash(rgb_pil, hash_size=8)))
                    ph_flip_list.append(_hash_to_uint8(imagehash.phash(ImageOps.mirror(rgb_pil), hash_size=8)))
                    valid_indices.append(len(inv_rows))
            except (UnidentifiedImageError, OSError):
                status = "CORRUPT"
        else:
            status = "UNSUPPORTED_EXT"

        if has_exif:
            exif_present_count += 1
            if make or model:
                camera_models[f"{make} {model}".strip()] += 1
            if exif_dt:
                exif_dates.append(exif_dt)

        idx = len(inv_rows)
        sha_groups[sha].append(idx)

        inv_rows.append({
            "image_path": rel,
            "filename": path.name,
            "label": lbl,
            "label_idx": LABEL_TO_IDX[lbl],
            "extension": ext,
            "detected_format": fmt,
            "color_mode": mode,
            "file_size_bytes": size_bytes,
            "file_size_kb": round(size_bytes / 1024.0, 2),
            "width": w,
            "height": h,
            "aspect_ratio": aspect,
            "sha256": sha,
            "has_exif": has_exif,
            "exif_make": make,
            "exif_model": model,
            "exif_datetime": exif_dt,
            "status": status,
        })

        flags = []
        if status == "OK":
            if q_metrics["blur_laplacian_non_bg"] < BLUR_WARN_THRESHOLD:
                flags.append("LOW_SHARPNESS")
            if q_metrics["brightness_mean"] < BRIGHTNESS_LOW_THRESHOLD:
                flags.append("TOO_DARK")
            if q_metrics["brightness_mean"] > BRIGHTNESS_HIGH_THRESHOLD:
                flags.append("TOO_BRIGHT")
            if min(w, h) < LOW_RES_MIN_SIDE:
                flags.append("LOW_RES")
        else:
            flags.append(status)

        qual_rows.append({
            "image_path": rel,
            "label": lbl,
            "width": w,
            "height": h,
            **q_metrics,
            "warning_flags": ";".join(flags),
        })

    inv_df = pd.DataFrame(inv_rows)
    qual_df = pd.DataFrame(qual_rows)
    inv_df.to_csv(OUT_DIR / "inventory.csv", index=False, encoding="utf-8-sig")
    qual_df.to_csv(OUT_DIR / "image_quality.csv", index=False, encoding="utf-8-sig")

    # Class distribution
    dist_rows = []
    for lbl in LABELS_VI:
        sub_i = inv_df[inv_df["label"] == lbl]
        sub_q = qual_df[qual_df["label"] == lbl]
        dist_rows.append({
            "label_idx": LABEL_TO_IDX[lbl],
            "label": lbl,
            "label_vi": LABELS_VI[lbl],
            "total_files": int(len(sub_i)),
            "ok_files": int((sub_i["status"] == "OK").sum()),
            "corrupt_or_bad": int((sub_i["status"] != "OK").sum()),
            "unique_sha256": int(sub_i["sha256"].nunique()),
            "low_sharpness_warn": int(sub_q["warning_flags"].str.contains("LOW_SHARPNESS").sum()),
            "too_dark_warn": int(sub_q["warning_flags"].str.contains("TOO_DARK").sum()),
            "too_bright_warn": int(sub_q["warning_flags"].str.contains("TOO_BRIGHT").sum()),
            "low_res_warn": int(sub_q["warning_flags"].str.contains("LOW_RES").sum()),
            "mean_bg_ratio": round(float(sub_q["bg_bright_neutral_ratio"].mean()), 4),
            "mean_blur_non_bg": round(float(sub_q["blur_laplacian_non_bg"].mean()), 2),
            "mean_brightness": round(float(sub_q["brightness_mean"].mean()), 2),
        })
    pd.DataFrame(dist_rows).to_csv(OUT_DIR / "class_distribution.csv", index=False, encoding="utf-8-sig")

    # Exact SHA-256 duplicates
    exact_rows = []
    conflict_rows = []
    exact_group_count = 0
    exact_cross_class_groups = 0
    for sha, idxs in sha_groups.items():
        if len(idxs) > 1:
            exact_group_count += 1
            lbls = {inv_rows[i]["label"] for i in idxs}
            same_cls = len(lbls) == 1
            if not same_cls:
                exact_cross_class_groups += 1
                conflict_rows.append({
                    "dup_type": "EXACT_SHA256",
                    "path_a": inv_rows[idxs[0]]["image_path"],
                    "path_b": inv_rows[idxs[1]]["image_path"],
                    "label_a": inv_rows[idxs[0]]["label"],
                    "label_b": inv_rows[idxs[1]]["label"],
                    "phash_dist": 0,
                })
            for i in idxs:
                exact_rows.append({
                    "sha256": sha,
                    "group_size": len(idxs),
                    "same_class": same_cls,
                    "image_path": inv_rows[i]["image_path"],
                    "label": inv_rows[i]["label"],
                })
    exact_df = pd.DataFrame(exact_rows, columns=["sha256", "group_size", "same_class", "image_path", "label"])
    exact_df.to_csv(OUT_DIR / "exact_duplicates.csv", index=False, encoding="utf-8-sig")

    # Near-duplicates via pHash (chunked vectorized Hamming, orig + mirror)
    ph_orig = np.vstack(ph_orig_list)
    ph_flip = np.vstack(ph_flip_list)
    n_valid = len(valid_indices)
    near_rows = []
    chunk = 512
    for start in tqdm(range(0, n_valid, chunk), desc="pHash pairwise"):
        end = min(n_valid, start + chunk)
        d_o = _pairwise_hamming(ph_orig[start:end], ph_orig)
        d_f = _pairwise_hamming(ph_orig[start:end], ph_flip)
        d_min = np.minimum(d_o, d_f)
        ri, cj = np.where(d_min <= PHASH_NEAR_DUP_THRESHOLD)
        for r_i, c_j in zip(ri.tolist(), cj.tolist()):
            gi = start + r_i
            gj = c_j
            if gi >= gj:
                continue
            ia, ib = valid_indices[gi], valid_indices[gj]
            if inv_rows[ia]["sha256"] == inv_rows[ib]["sha256"]:
                continue
            same_cls = inv_rows[ia]["label"] == inv_rows[ib]["label"]
            rec = {
                "path_a": inv_rows[ia]["image_path"],
                "path_b": inv_rows[ib]["image_path"],
                "label_a": inv_rows[ia]["label"],
                "label_b": inv_rows[ib]["label"],
                "same_class": same_cls,
                "phash_dist": int(d_min[r_i, c_j]),
                "mirrored_match": bool(d_f[r_i, c_j] < d_o[r_i, c_j]),
            }
            near_rows.append(rec)
            if not same_cls:
                conflict_rows.append({
                    "dup_type": "NEAR_PHASH",
                    "path_a": rec["path_a"],
                    "path_b": rec["path_b"],
                    "label_a": rec["label_a"],
                    "label_b": rec["label_b"],
                    "phash_dist": rec["phash_dist"],
                })

    near_rows.sort(key=lambda x: x["phash_dist"])
    near_df = pd.DataFrame(
        near_rows,
        columns=["path_a", "path_b", "label_a", "label_b", "same_class", "phash_dist", "mirrored_match"],
    )
    near_df.to_csv(OUT_DIR / "near_duplicates.csv", index=False, encoding="utf-8-sig")

    conflict_df = pd.DataFrame(
        conflict_rows,
        columns=["dup_type", "path_a", "path_b", "label_a", "label_b", "phash_dist"],
    )
    conflict_df.to_csv(OUT_DIR / "cross_class_conflicts.csv", index=False, encoding="utf-8-sig")

    # Figures & contact sheets
    _plot_basic_charts(inv_df, qual_df)
    _render_contact_sheets(inv_df, qual_df, exact_df, near_df, conflict_df)

    ok_inv = inv_df[inv_df["status"] == "OK"]
    summary = {
        "seed": SEED,
        "dataset_dir": "data/raw",
        "found_class_dirs": found_dirs,
        "missing_classes": missing_classes,
        "extra_dirs": extra_dirs,
        "total_files": int(len(inv_df)),
        "ok_files": int(len(ok_inv)),
        "corrupt_files": int((inv_df["status"] == "CORRUPT").sum()),
        "unsupported_ext_files": bad_ext_files,
        "extensions": inv_df["extension"].value_counts().to_dict(),
        "formats": ok_inv["detected_format"].value_counts().to_dict(),
        "color_modes": ok_inv["color_mode"].value_counts().to_dict(),
        "top_sizes": {f"{w}x{h}": int(c) for (w, h), c in ok_inv.groupby(["width", "height"]).size().sort_values(ascending=False).head(10).items()},
        "file_size_kb": {
            "min": round(float(ok_inv["file_size_kb"].min()), 2),
            "median": round(float(ok_inv["file_size_kb"].median()), 2),
            "mean": round(float(ok_inv["file_size_kb"].mean()), 2),
            "max": round(float(ok_inv["file_size_kb"].max()), 2),
        },
        "filename_patterns_top10": dict(pattern_counter.most_common(10)),
        "filenames_with_date_pattern": date_name_count,
        "exif_present_count": exif_present_count,
        "exif_camera_models_top5": dict(camera_models.most_common(5)),
        "exif_date_range": [min(exif_dates), max(exif_dates)] if exif_dates else [],
        "thresholds": {
            "blur_laplacian_non_bg_warn": BLUR_WARN_THRESHOLD,
            "brightness_low_warn": BRIGHTNESS_LOW_THRESHOLD,
            "brightness_high_warn": BRIGHTNESS_HIGH_THRESHOLD,
            "low_res_min_side_warn": LOW_RES_MIN_SIDE,
            "phash_near_dup_threshold": PHASH_NEAR_DUP_THRESHOLD,
        },
        "exact_sha256_duplicate_groups": exact_group_count,
        "exact_sha256_duplicate_files": int(len(exact_df)),
        "exact_sha256_cross_class_groups": exact_cross_class_groups,
        "near_dup_pairs_total": int(len(near_df)),
        "near_dup_same_class_pairs": int(near_df["same_class"].sum()) if len(near_df) else 0,
        "cross_class_conflict_pairs_total": int(len(conflict_df)),
        "per_class": dist_rows,
    }
    with (OUT_DIR / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"EDA completed -> {OUT_DIR}")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
