"""Stage 2 Data Cleaning & Specimen Candidate Grouping for BDLitchi (read-only on data/raw/)."""

import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import cv2
import imagehash
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
EDA_DIR = PROJECT_ROOT / "results" / "eda"
CLEAN_DIR = PROJECT_ROOT / "results" / "cleaning"
FIG_DIR = CLEAN_DIR / "figures"
MANIFEST_PATH = PROJECT_ROOT / "data" / "annotations" / "manifest.csv"

LABELS_VI = {
    "Black Spot": "Đốm đen",
    "Healthy Leaf": "Lá khỏe",
    "Insect Chewing Damage": "Lá bị côn trùng cắn",
    "Leaf Blight Disease": "Bệnh cháy lá",
    "Red Rust Disease": "Bệnh rỉ sắt đỏ",
    "Yellow Mosaic Virus": "Bệnh khảm vàng",
}
LABEL_TO_IDX = {lbl: idx for idx, lbl in enumerate(LABELS_VI)}

_FN_TS_RE = re.compile(r"(20\d{2})(\d{2})(\d{2})[_-]?(\d{2})(\d{2})(\d{2})")
_ABNORMAL_NAME_RE = re.compile(r"(\.trashed|burst|copy)", re.IGNORECASE)
_TIME_WINDOWS = (5, 10, 15, 30, 60)
_PAIR_MAX_DT_SEC = 30.0
_SESSION_GAP_SEC = 60.0


def _parse_exif_dt(raw: str) -> datetime | None:
    raw = str(raw or "").strip().replace("\x00", "")
    if not raw:
        return None
    for fmt in ("%Y:%m:%d %H:%M:%S", "%Y-%m-%d %H:%M:%S"):
        try:
            return datetime.strptime(raw[:19], fmt)
        except ValueError:
            continue
    return None


def _extract_best_timestamp(path: Path) -> tuple[datetime | None, str]:
    """Priority: EXIF DateTimeOriginal -> DateTimeDigitized -> DateTime -> filename."""
    try:
        with Image.open(path) as im:
            exif = im.getexif()
            if exif:
                sub = {}
                try:
                    sub = exif.get_ifd(0x8769) or {}
                except Exception:
                    sub = {}
                dt_orig = _parse_exif_dt(sub.get(36867, "") or exif.get(36867, ""))
                if dt_orig is not None:
                    return dt_orig, "EXIF_DateTimeOriginal"
                dt_dig = _parse_exif_dt(sub.get(36868, "") or exif.get(36868, ""))
                if dt_dig is not None:
                    return dt_dig, "EXIF_DateTimeDigitized"
                dt_gen = _parse_exif_dt(exif.get(306, ""))
                if dt_gen is not None:
                    return dt_gen, "EXIF_DateTime"
    except Exception:
        pass

    m = _FN_TS_RE.search(path.stem)
    if m:
        try:
            y, mo, d, hh, mm, ss = map(int, m.groups())
            return datetime(y, mo, d, hh, mm, ss), "FILENAME_TIMESTAMP"
        except ValueError:
            pass
    return None, "MISSING"


def _extract_leaf_crop(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, bool, float, float]:
    """Border-connected HSV flood-fill keeping interior yellow/brown/red/necrotic lesions."""
    h, w = rgb.shape[:2]
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    s_ch, v_ch = hsv[:, :, 1], hsv[:, :, 2]

    bg_cand = ((s_ch <= 42) & (v_ch >= 158)).astype(np.uint8)
    _, labels = cv2.connectedComponents(bg_cand, connectivity=4)
    border_labels = set(
        np.concatenate([labels[0, :], labels[-1, :], labels[:, 0], labels[:, -1]]).tolist()
    )
    border_labels.discard(0)
    border_bg = np.isin(labels, list(border_labels)).astype(np.uint8)
    fg = 1 - border_bg

    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, k)
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, k)

    fg_num, fg_labels, fg_stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
    if fg_num > 1:
        areas = fg_stats[1:, cv2.CC_STAT_AREA]
        fg = (fg_labels == (int(np.argmax(areas)) + 1)).astype(np.uint8)

    fg_ratio = float(fg.mean())
    border_bg_ratio = float(
        np.concatenate([border_bg[0, :], border_bg[-1, :], border_bg[:, 0], border_bg[:, -1]]).mean()
    )
    reliable = (0.04 <= fg_ratio <= 0.90) and (border_bg_ratio >= 0.25)

    if reliable and fg.any():
        ys, xs = np.where(fg > 0)
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        py = max(6, int(0.05 * (y1 - y0)))
        px = max(6, int(0.05 * (x1 - x0)))
        y0, y1 = max(0, y0 - py), min(h, y1 + py)
        x0, x1 = max(0, x0 - px), min(w, x1 + px)
        crop = rgb[y0:y1, x0:x1]
        aspect = round((x1 - x0) / max(1, y1 - y0), 4)
    else:
        crop = rgb
        aspect = round(w / max(1, h), 4)

    return crop, fg, reliable, round(fg_ratio, 4), aspect


def _compute_ssim_fast(img_a: np.ndarray, img_b: np.ndarray) -> float:
    """Compute grayscale SSIM between two identically sized float32/uint8 arrays."""
    a = img_a.astype(np.float64)
    b = img_b.astype(np.float64)
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    mu_a = cv2.GaussianBlur(a, (11, 11), 1.5)
    mu_b = cv2.GaussianBlur(b, (11, 11), 1.5)
    mu_a2, mu_b2, mu_ab = mu_a * mu_a, mu_b * mu_b, mu_a * mu_b
    sig_a2 = cv2.GaussianBlur(a * a, (11, 11), 1.5) - mu_a2
    sig_b2 = cv2.GaussianBlur(b * b, (11, 11), 1.5) - mu_b2
    sig_ab = cv2.GaussianBlur(a * b, (11, 11), 1.5) - mu_ab
    num = (2.0 * mu_ab + c1) * (2.0 * sig_ab + c2)
    den = (mu_a2 + mu_b2 + c1) * (sig_a2 + sig_b2 + c2)
    return float(np.mean(num / np.maximum(den, 1e-12)))


def _best_ssim(gray_a: np.ndarray, gray_b: np.ndarray) -> tuple[float, bool]:
    s_orig = _compute_ssim_fast(gray_a, gray_b)
    s_flip = _compute_ssim_fast(gray_a, gray_b[:, ::-1])
    if s_flip > s_orig:
        return round(s_flip, 4), True
    return round(s_orig, 4), False


def _save_quality_sheet(q_df: pd.DataFrame) -> None:
    n = len(q_df)
    if n == 0:
        return
    cols = 4
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(14, 3.3 * rows), squeeze=False)
    for i, ax in enumerate(axes.flatten()):
        if i < n:
            r = q_df.iloc[i]
            with Image.open(RAW_DIR / r["image_path"]) as im:
                ax.imshow(im.convert("RGB"))
            ax.set_title(
                f"[{r['proposed_action']}] {r['label']}\n{Path(r['image_path']).name}\n"
                f"{r['capture_time']} | {r['warning_reason']}",
                fontsize=7,
            )
        ax.axis("off")
    fig.suptitle(f"Kiểm duyệt chất lượng & tên tệp bất thường ({n} ảnh)", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    plt.savefig(FIG_DIR / "quality_review_contact_sheet.png", dpi=150)
    plt.close(fig)


def _save_crop_sheet(crop_samples: list[tuple[str, np.ndarray, np.ndarray, np.ndarray, bool, float]]) -> None:
    n = len(crop_samples)
    if n == 0:
        return
    fig, axes = plt.subplots(n, 3, figsize=(10.5, 2.5 * n), squeeze=False)
    for r, (lbl, orig, mask, crop, rel, fgr) in enumerate(crop_samples):
        axes[r, 0].imshow(orig)
        axes[r, 0].set_title(f"{lbl} — Original", fontsize=7.5)
        axes[r, 1].imshow(mask, cmap="gray")
        axes[r, 1].set_title(f"Mask (fg={fgr:.1%}, ok={rel})", fontsize=7.5)
        axes[r, 2].imshow(crop)
        axes[r, 2].set_title("Leaf Crop (Analysis Only)", fontsize=7.5)
        for c in range(3):
            axes[r, c].axis("off")
    fig.suptitle("Đánh giá tách sơ bộ vùng lá (2 mẫu đại diện/lớp)", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    plt.savefig(FIG_DIR / "leaf_crop_review_sheet.png", dpi=140)
    plt.close(fig)


def _save_time_gap_plot(dts: np.ndarray) -> None:
    valid = dts[(dts >= 0) & (dts <= 120)]
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    ax.hist(valid, bins=60, color="#2b6cb0", edgecolor="white")
    for w in _TIME_WINDOWS:
        ax.axvline(w, color="#c53030", linestyle="--", linewidth=1.0, alpha=0.7)
        ax.text(w + 0.8, ax.get_ylim()[1] * 0.9, f"{w}s", color="#c53030", fontsize=8)
    ax.set_title("Phân bố khoảng cách thời gian giữa 2 ảnh liên tiếp (0–120s)")
    ax.set_xlabel("Khoảng cách thời gian (giây)")
    ax.set_ylabel("Số cặp liên tiếp")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    plt.savefig(FIG_DIR / "time_gap_distribution.png", dpi=180)
    plt.close(fig)


def _save_candidates_sheet(cand_df: pd.DataFrame, title: str, filename: str) -> None:
    if len(cand_df) == 0:
        return
    sub = cand_df.head(10)
    fig, axes = plt.subplots(len(sub), 2, figsize=(9.5, 2.8 * len(sub)), squeeze=False)
    for r, row in enumerate(sub.itertuples(index=False)):
        with Image.open(RAW_DIR / row.path_a) as ia, Image.open(RAW_DIR / row.path_b) as ib:
            axes[r, 0].imshow(ia.convert("RGB"))
            axes[r, 1].imshow(ib.convert("RGB"))
        axes[r, 0].set_title(
            f"[{row.confidence_tier}] {row.label_a} | dt={row.dt_seconds:.1f}s\n{row.path_a}",
            fontsize=7,
        )
        axes[r, 1].set_title(
            f"{row.label_b} | pHash={row.crop_phash_dist} SSIM={row.ssim_score:.3f}\n{row.path_b}",
            fontsize=7,
        )
        axes[r, 0].axis("off")
        axes[r, 1].axis("off")
    fig.suptitle(title, fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    plt.savefig(FIG_DIR / filename, dpi=140)
    plt.close(fig)


def main() -> None:
    CLEAN_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)

    # --- Task A: Verify EDA artifacts ---
    inv_df = pd.read_csv(EDA_DIR / "inventory.csv", dtype=str, keep_default_na=False)
    qual_df = pd.read_csv(EDA_DIR / "image_quality.csv", dtype=str, keep_default_na=False)
    with (EDA_DIR / "summary.json").open("r", encoding="utf-8") as f:
        eda_summary = json.load(f)

    assert len(inv_df) == eda_summary["total_files"] == 6311
    qual_map = qual_df.set_index("image_path").to_dict(orient="index")

    missing_on_disk = sum(1 for p in inv_df["image_path"] if not (RAW_DIR / p).is_file())
    if missing_on_disk > 0:
        raise FileNotFoundError(f"{missing_on_disk} images from inventory.csv missing on disk!")

    # --- Per-image extraction: timestamp, pixel SHA-256, leaf crop, crop pHash, 128x128 gray ---
    records: list[dict] = []
    pixel_sha_groups: dict[str, list[int]] = defaultdict(list)
    crop_samples_by_cls: dict[str, list] = defaultdict(list)
    unreliable_masks = 0
    ts_sources: Counter[str] = Counter()

    for idx, row in tqdm(enumerate(inv_df.itertuples(index=False)), total=len(inv_df), desc="Cleaning audit"):
        rel = row.image_path
        full = RAW_DIR / rel
        dt_obj, ts_src = _extract_best_timestamp(full)
        ts_sources[ts_src] += 1

        with Image.open(full) as im:
            rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)

        pixel_sha = hashlib.sha256(rgb.tobytes()).hexdigest()
        pixel_sha_groups[pixel_sha].append(idx)

        crop, mask, reliable, fg_ratio, aspect = _extract_leaf_crop(rgb)
        if not reliable:
            unreliable_masks += 1
        if len(crop_samples_by_cls[row.label]) < 2:
            crop_samples_by_cls[row.label].append((row.label, rgb, mask, crop, reliable, fg_ratio))

        crop_pil = Image.fromarray(crop)
        ph_orig = imagehash.phash(crop_pil, hash_size=8)
        ph_flip = imagehash.phash(ImageOps.mirror(crop_pil), hash_size=8)
        gray_128 = cv2.resize(cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY), (128, 128), interpolation=cv2.INTER_AREA)

        qm = qual_map.get(rel, {})
        warn_flags = str(qm.get("warning_flags", ""))
        abnormal_name = bool(_ABNORMAL_NAME_RE.search(row.filename))

        records.append({
            "orig_idx": idx,
            "image_id": f"BDL_{idx + 1:05d}",
            "image_path": rel,
            "filename": row.filename,
            "label": row.label,
            "label_id": int(LABEL_TO_IDX[row.label]),
            "capture_dt": dt_obj,
            "capture_time": dt_obj.strftime("%Y-%m-%d %H:%M:%S") if dt_obj else "",
            "timestamp_source": ts_src,
            "file_sha256": row.sha256,
            "pixel_sha256": pixel_sha,
            "mask_reliable": reliable,
            "fg_ratio": fg_ratio,
            "crop_aspect": aspect,
            "crop_phash": ph_orig,
            "crop_phash_flip": ph_flip,
            "gray_128": gray_128,
            "warning_flags": warn_flags,
            "abnormal_name": abnormal_name,
            "blur_non_bg": float(qm.get("blur_laplacian_non_bg", 0.0) or 0.0),
        })

    pixel_dup_groups = {k: v for k, v in pixel_sha_groups.items() if len(v) > 1}
    pixel_dup_idx_set = {i for idxs in pixel_dup_groups.values() for i in idxs}

    # --- Task B: Quality review (2 blurry + 12 abnormal filenames + pixel dups) ---
    quality_rows = []
    for r in records:
        reasons = []
        if "LOW_SHARPNESS" in r["warning_flags"]:
            reasons.append("LOW_SHARPNESS")
        if r["abnormal_name"]:
            if ".trashed" in r["filename"].lower():
                reasons.append("ABNORMAL_NAME_TRASHED")
            elif "burst" in r["filename"].lower():
                reasons.append("ABNORMAL_NAME_BURST")
            elif "copy" in r["filename"].lower():
                reasons.append("ABNORMAL_NAME_COPY")
        if r["orig_idx"] in pixel_dup_idx_set:
            reasons.append("EXACT_PIXEL_DUP")
        if reasons:
            action = "REVIEW"
            if "LOW_SHARPNESS" in reasons:
                action = "REVIEW"
            quality_rows.append({
                "image_id": r["image_id"],
                "image_path": r["image_path"],
                "label": r["label"],
                "capture_time": r["capture_time"],
                "blur_non_bg": r["blur_non_bg"],
                "warning_reason": ";".join(reasons),
                "proposed_action": action,
                "note": "Chưa loại vật lý; chờ duyệt thủ công.",
            })
    q_rev_df = pd.DataFrame(quality_rows)
    q_rev_df.to_csv(CLEAN_DIR / "quality_review.csv", index=False, encoding="utf-8-sig")
    _save_quality_sheet(q_rev_df)

    # Save leaf crop evaluation sheet (12 examples: 2/class).
    flat_crops = [item for lbl in LABELS_VI for item in crop_samples_by_cls[lbl]]
    _save_crop_sheet(flat_crops)

    # --- Task C: Time-series analysis across ALL classes ---
    sorted_recs = sorted(
        records,
        key=lambda r: (r["capture_dt"] is None, r["capture_dt"] or datetime.max, r["image_path"]),
    )
    dts = []
    for i in range(1, len(sorted_recs)):
        a, b = sorted_recs[i - 1]["capture_dt"], sorted_recs[i]["capture_dt"]
        dts.append((b - a).total_seconds() if (a and b) else -1.0)
    dts_arr = np.array(dts, dtype=np.float64)
    _save_time_gap_plot(dts_arr)

    window_stats = {}
    for win in _TIME_WINDOWS:
        groups = []
        cur = [sorted_recs[0]]
        for i in range(1, len(sorted_recs)):
            if 0.0 <= dts_arr[i - 1] <= win:
                cur.append(sorted_recs[i])
            else:
                groups.append(cur)
                cur = [sorted_recs[i]]
        groups.append(cur)
        sizes = [len(g) for g in groups]
        mixed_cls = sum(1 for g in groups if len({x["label"] for x in g}) > 1)
        window_stats[f"{win}s"] = {
            "num_groups": len(groups),
            "median_size": float(np.median(sizes)),
            "mean_size": round(float(np.mean(sizes)), 2),
            "max_size": int(max(sizes)),
            "singleton_groups": sum(1 for s in sizes if s == 1),
            "mixed_class_groups": mixed_cls,
        }

    # Assign session_id using 60s global gap (clearly distinct from specimen_id).
    sess_idx = 1
    sorted_recs[0]["session_id"] = f"SES_{sess_idx:04d}"
    for i in range(1, len(sorted_recs)):
        if not (0.0 <= dts_arr[i - 1] <= _SESSION_GAP_SEC):
            sess_idx += 1
        sorted_recs[i]["session_id"] = f"SES_{sess_idx:04d}"

    sessions_by_date = Counter(r["capture_time"][:10] for r in sorted_recs if r["capture_time"])

    # --- Task E: Candidate same-specimen pairs (temporal window <= 30s + leaf crop pHash + SSIM) ---
    cand_rows = []
    cross_rows = []
    low_conf_count = 0

    for i in tqdm(range(len(sorted_recs)), desc="Candidate pairs (dt<=30s)"):
        ra = sorted_recs[i]
        if ra["capture_dt"] is None:
            continue
        for j in range(i + 1, len(sorted_recs)):
            rb = sorted_recs[j]
            if rb["capture_dt"] is None:
                break
            dt = (rb["capture_dt"] - ra["capture_dt"]).total_seconds()
            if dt > _PAIR_MAX_DT_SEC:
                break

            dp = min(int(ra["crop_phash"] - rb["crop_phash"]), int(ra["crop_phash"] - rb["crop_phash_flip"]))
            aspect_diff = round(abs(ra["crop_aspect"] - rb["crop_aspect"]), 4)
            ssim_val, mirrored = _best_ssim(ra["gray_128"], rb["gray_128"])
            exact_pix = ra["pixel_sha256"] == rb["pixel_sha256"]

            if exact_pix or (dp <= 8 and ssim_val >= 0.72 and dt <= 15) or (ssim_val >= 0.85 and dp <= 6):
                tier = "HIGH_CONFIDENCE_CANDIDATE"
            elif (dp <= 10 and ssim_val >= 0.55) or (dt <= 10 and dp <= 12):
                tier = "NEEDS_REVIEW"
            else:
                tier = "LOW_CONFIDENCE"
                low_conf_count += 1
                continue

            same_cls = ra["label"] == rb["label"]
            rec_out = {
                "path_a": ra["image_path"],
                "path_b": rb["image_path"],
                "image_id_a": ra["image_id"],
                "image_id_b": rb["image_id"],
                "label_a": ra["label"],
                "label_b": rb["label"],
                "same_class": same_cls,
                "dt_seconds": round(dt, 2),
                "crop_phash_dist": dp,
                "ssim_score": ssim_val,
                "aspect_diff": aspect_diff,
                "mirrored_match": mirrored,
                "exact_pixel_dup": exact_pix,
                "confidence_tier": tier,
            }
            cand_rows.append(rec_out)
            if not same_cls:
                cross_rows.append(rec_out)

    # Also ensure any exact pixel duplicate pairs outside dt<=30s are captured.
    for sha, idxs in pixel_dup_groups.items():
        for a_i in range(len(idxs)):
            for b_i in range(a_i + 1, len(idxs)):
                ra, rb = records[idxs[a_i]], records[idxs[b_i]]
                rec_out = {
                    "path_a": ra["image_path"],
                    "path_b": rb["image_path"],
                    "image_id_a": ra["image_id"],
                    "image_id_b": rb["image_id"],
                    "label_a": ra["label"],
                    "label_b": rb["label"],
                    "same_class": ra["label"] == rb["label"],
                    "dt_seconds": -1.0,
                    "crop_phash_dist": 0,
                    "ssim_score": 1.0,
                    "aspect_diff": 0.0,
                    "mirrored_match": False,
                    "exact_pixel_dup": True,
                    "confidence_tier": "HIGH_CONFIDENCE_CANDIDATE",
                }
                cand_rows.append(rec_out)
                if ra["label"] != rb["label"]:
                    cross_rows.append(rec_out)

    cand_df = pd.DataFrame(cand_rows)
    if len(cand_df) > 0:
        cand_df = cand_df.drop_duplicates(subset=["path_a", "path_b"]).sort_values(
            ["confidence_tier", "ssim_score"], ascending=[True, False]
        )
    else:
        cand_df = pd.DataFrame(columns=[
            "path_a", "path_b", "image_id_a", "image_id_b", "label_a", "label_b",
            "same_class", "dt_seconds", "crop_phash_dist", "ssim_score",
            "aspect_diff", "mirrored_match", "exact_pixel_dup", "confidence_tier",
        ])
    cand_df.to_csv(CLEAN_DIR / "specimen_candidates.csv", index=False, encoding="utf-8-sig")

    cross_df = pd.DataFrame(cross_rows)
    if len(cross_df) > 0:
        cross_df = cross_df.drop_duplicates(subset=["path_a", "path_b"]).sort_values(
            ["confidence_tier", "ssim_score"], ascending=[True, False]
        )
    else:
        cross_df = pd.DataFrame(columns=list(cand_df.columns))
    cross_df.to_csv(CLEAN_DIR / "cross_class_review.csv", index=False, encoding="utf-8-sig")

    _save_candidates_sheet(
        cand_df[cand_df["confidence_tier"] == "HIGH_CONFIDENCE_CANDIDATE"],
        "Top 10 ứng viên cùng mẫu lá (HIGH_CONFIDENCE_CANDIDATE)",
        "specimen_candidates_sheet.png",
    )
    if len(cross_df) > 0:
        _save_candidates_sheet(
            cross_df,
            "Ứng viên xung đột nhãn khác lớp (cross_class_review)",
            "cross_class_conflicts_sheet.png",
        )

    # Non-transitive candidate_specimen_id assignment (star-anchor ONLY on HIGH_CONFIDENCE same-class).
    anchor_map: dict[str, str] = {}
    if len(cand_df) > 0:
        hc_same = cand_df[(cand_df["confidence_tier"] == "HIGH_CONFIDENCE_CANDIDATE") & (cand_df["same_class"])]
        for r in hc_same.itertuples(index=False):
            # Only attach B to A if neither has been attached as a child (prevents A->B->C chaining!).
            if r.image_id_b not in anchor_map and r.image_id_a not in anchor_map:
                anchor_map[r.image_id_b] = r.image_id_a

    # Map each image to its candidate_specimen_id.
    cs_counter = 1
    root_to_cs: dict[str, str] = {}
    in_needs_review = set()
    if len(cand_df) > 0:
        nr = cand_df[cand_df["confidence_tier"] == "NEEDS_REVIEW"]
        in_needs_review |= set(nr["image_id_a"].tolist()) | set(nr["image_id_b"].tolist())
    in_cross = set(cross_df["image_id_a"].tolist()) | set(cross_df["image_id_b"].tolist()) if len(cross_df) else set()
    q_flagged = set(q_rev_df["image_id"].tolist()) if len(q_rev_df) else set()

    # --- Task F: Build data/annotations/manifest.csv ---
    manifest_rows = []
    for r in sorted(records, key=lambda x: x["image_id"]):
        iid = r["image_id"]
        root_id = anchor_map.get(iid, iid)
        if root_id not in root_to_cs:
            root_to_cs[root_id] = f"CS_{cs_counter:05d}"
            cs_counter += 1

        q_status = "REVIEW" if iid in q_flagged else ("REVIEW_MASK" if not r["mask_reliable"] else "OK")
        dup_status = "EXACT_PIXEL_DUP" if r["orig_idx"] in pixel_dup_idx_set else (
            "CROSS_CLASS_CANDIDATE" if iid in in_cross else (
                "HIGH_CONF_CANDIDATE" if iid in anchor_map or iid in anchor_map.values() else (
                    "NEAR_DUP_REVIEW" if iid in in_needs_review else "UNIQUE_SO_FAR"
                )
            )
        )
        reasons = []
        if iid in q_flagged:
            reasons.append("QUALITY_OR_NAME")
        if iid in in_cross:
            reasons.append("CROSS_CLASS_CONFLICT")
        if iid in in_needs_review:
            reasons.append("NEAR_DUP_NEEDS_REVIEW")
        if not r["mask_reliable"]:
            reasons.append("UNRELIABLE_LEAF_MASK")

        rev_status = "NEEDS_REVIEW" if reasons else "PENDING"

        manifest_rows.append({
            "image_id": iid,
            "image_path": r["image_path"],
            "species": "lychee",
            "disease_label": r["label"],
            "label_id": r["label_id"],
            "capture_time": r["capture_time"],
            "timestamp_source": r["timestamp_source"],
            "session_id": r["session_id"],
            "candidate_specimen_id": root_to_cs[root_id],
            "specimen_id": "",  # Blank until human verification
            "quality_status": q_status,
            "duplicate_status": dup_status,
            "review_status": rev_status,
            "training_eligible": "PENDING",
            "review_reason": ";".join(reasons),
            "notes": "",
        })

    pd.DataFrame(manifest_rows).to_csv(MANIFEST_PATH, index=False, encoding="utf-8-sig")

    summary = {
        "total_images": len(records),
        "missing_on_disk": missing_on_disk,
        "decoded_pixel_sha256_dup_groups": len(pixel_dup_groups),
        "decoded_pixel_sha256_dup_images": len(pixel_dup_idx_set),
        "timestamp_sources": dict(ts_sources),
        "unreliable_leaf_masks": unreliable_masks,
        "quality_review_flagged_count": len(quality_rows),
        "total_sessions_60s": sess_idx,
        "capture_days_count": len(sessions_by_date),
        "time_window_analysis": window_stats,
        "candidate_pairs_within_30s_low_conf_skipped": low_conf_count,
        "specimen_candidates_saved": int(len(cand_df)),
        "high_confidence_candidates": int((cand_df["confidence_tier"] == "HIGH_CONFIDENCE_CANDIDATE").sum()) if len(cand_df) else 0,
        "needs_review_candidates": int((cand_df["confidence_tier"] == "NEEDS_REVIEW").sum()) if len(cand_df) else 0,
        "cross_class_review_pairs": int(len(cross_df)),
        "candidate_specimen_ids_total": len(root_to_cs),
        "manifest_status_counts": pd.Series([r["review_status"] for r in manifest_rows]).value_counts().to_dict(),
    }
    with (CLEAN_DIR / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"Stage 2 cleaning completed -> {CLEAN_DIR}")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
