"""Specimen ID management, confirmed specimen library, and cross-session leaf similarity search.

Lightweight OpenCV/NumPy/Pillow implementation — NO PyTorch, CUDA, or large AI models.
Similarity scores are heuristic visual aids only, NOT calibrated probabilities.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageOps

SPECIMEN_PREFIXES: dict[str, str] = {
    "Black Spot": "SPEC_BS",
    "Healthy Leaf": "SPEC_HL",
    "Insect Chewing Damage": "SPEC_ICD",
    "Leaf Blight Disease": "SPEC_LBD",
    "Red Rust Disease": "SPEC_RRD",
}


def get_specimen_prefix(disease_label: str) -> str:
    lbl = str(disease_label).strip()
    if lbl in SPECIMEN_PREFIXES:
        return SPECIMEN_PREFIXES[lbl]
    # Safe fallback for unexpected labels
    initials = "".join(w[0].upper() for w in lbl.split() if w) or "UNK"
    return f"SPEC_{initials}"


def collect_existing_specimen_ids(
    df: pd.DataFrame,
    reviews_dir: Path | None = None,
    history_path: Path | None = None,
) -> set[str]:
    """Collect all specimen_id values from manifest, reviewer overlays, and history (so emptied IDs are never reused)."""
    ids: set[str] = set()
    if "specimen_id" in df.columns:
        for val in df["specimen_id"].astype(str):
            s = val.strip()
            if s:
                ids.add(s)
    if reviews_dir is not None and Path(reviews_dir).exists():
        for ann_path in Path(reviews_dir).glob("*/annotations.csv"):
            try:
                rdf = pd.read_csv(ann_path, dtype=str, keep_default_na=False)
                if "specimen_id" in rdf.columns:
                    for val in rdf["specimen_id"].astype(str):
                        s = val.strip()
                        if s:
                            ids.add(s)
            except Exception:
                continue
    if history_path is not None and Path(history_path).exists():
        try:
            with Path(history_path).open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    sp = str(rec.get("specimen_id", "")).strip()
                    if sp:
                        ids.add(sp)
                    before_map = rec.get("before_specimen_ids")
                    if isinstance(before_map, dict):
                        for v in before_map.values():
                            sv = str(v).strip()
                            if sv:
                                ids.add(sv)
        except Exception:
            pass
    return ids


def suggest_next_specimen_id(disease_label: str, existing_ids: set[str] | list[str]) -> str:
    """Return the next unused specimen_id for the given class without resetting across sessions."""
    prefix = get_specimen_prefix(disease_label)
    pattern = re.compile(rf"^{re.escape(prefix)}_(\d+)$")
    max_num = 0
    for sid in existing_ids:
        m = pattern.match(str(sid).strip())
        if m:
            max_num = max(max_num, int(m.group(1)))
    return f"{prefix}_{max_num + 1:03d}"


def build_specimen_library(
    df: pd.DataFrame,
    cls_filter: str | None = None,
    session_filter: str | None = None,
    search_text: str = "",
) -> pd.DataFrame:
    """Aggregate confirmed specimen_id records into a summary DataFrame."""
    cols = [
        "specimen_id",
        "disease_label",
        "session_ids",
        "num_images",
        "representative_image_id",
        "representative_path",
        "image_ids",
    ]
    if "specimen_id" not in df.columns:
        return pd.DataFrame(columns=cols)
    sub = df[df["specimen_id"].astype(str).str.strip() != ""].copy()
    if sub.empty:
        return pd.DataFrame(columns=cols)

    if cls_filter and cls_filter in SPECIMEN_PREFIXES:
        sub = sub[sub["source_label"] == cls_filter]
    if session_filter and session_filter != "Tất cả":
        matched_specs = set(sub[sub["session_id"] == session_filter]["specimen_id"].tolist())
        sub = sub[sub["specimen_id"].isin(matched_specs)]

    q = str(search_text).strip().lower()
    if q:
        matched_specs = set(
            sub[
                sub["specimen_id"].str.lower().str.contains(q, regex=False)
                | sub["image_id"].str.lower().str.contains(q, regex=False)
            ]["specimen_id"].tolist()
        )
        sub = sub[sub["specimen_id"].isin(matched_specs)]

    if sub.empty:
        return pd.DataFrame(columns=cols)

    rows: list[dict[str, Any]] = []
    for spec_id, grp in sub.groupby("specimen_id", sort=True):
        if "capture_time" in grp.columns:
            grp = grp.sort_values(["capture_time", "image_id"])
        else:
            grp = grp.sort_values("image_id")
        rep = grp.iloc[0]
        sess_list = sorted(grp["session_id"].astype(str).unique().tolist())
        img_ids = grp["image_id"].astype(str).tolist()
        rows.append({
            "specimen_id": str(spec_id),
            "disease_label": str(rep.get("source_label", rep.get("disease_label", ""))),
            "session_ids": ", ".join(sess_list),
            "num_images": len(img_ids),
            "representative_image_id": str(rep["image_id"]),
            "representative_path": str(rep["image_path"]),
            "image_ids": ", ".join(img_ids),
        })
    return pd.DataFrame(rows, columns=cols)


def _extract_leaf_crop_and_mask(img_rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Conservative HSV neutral-background segmentation returning cropped leaf RGB & binary mask."""
    hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
    bg = (hsv[:, :, 1] < 28) & (hsv[:, :, 2] > 185)
    fg = (~bg).astype(np.uint8) * 255
    kernel = np.ones((5, 5), np.uint8)
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, kernel)
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

    # Keep largest connected component if reasonable to reduce background speckles
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
    if num_labels > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        largest_area = int(areas.max())
        total_fg = int(areas.sum())
        if largest_area > 0.35 * max(1, total_fg):
            keep = np.zeros_like(fg)
            for idx, area in enumerate(areas, start=1):
                if area >= 0.15 * largest_area:
                    keep[labels == idx] = 255
            fg = keep

    ys, xs = np.where(fg > 0)
    h, w = img_rgb.shape[:2]
    if len(xs) < 100 or len(ys) < 100:
        return img_rgb, np.full((h, w), 255, dtype=np.uint8)
    pad = int(0.04 * max(h, w))
    x0 = max(0, int(xs.min()) - pad)
    x1 = min(w, int(xs.max()) + pad)
    y0 = max(0, int(ys.min()) - pad)
    y1 = min(h, int(ys.max()) + pad)
    return img_rgb[y0:y1, x0:x1], fg[y0:y1, x0:x1]


def _dct_phash(gray: np.ndarray) -> np.ndarray:
    """Compute 64-bit perceptual hash using OpenCV DCT (pure numpy/cv2, no external dep)."""
    resized = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    dct = cv2.dct(resized)
    low = dct[:8, :8].copy()
    med = np.median(low[1:, :]) if low.size > 1 else np.median(low)
    return (low > med).flatten()


def _ssim_gray(a: np.ndarray, b: np.ndarray) -> float:
    """Fast Gaussian-window SSIM on same-sized float32 grayscale arrays in [0, 255]."""
    a = a.astype(np.float32)
    b = b.astype(np.float32)
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    mu_a = cv2.GaussianBlur(a, (7, 7), 1.5)
    mu_b = cv2.GaussianBlur(b, (7, 7), 1.5)
    mu_a2 = mu_a * mu_a
    mu_b2 = mu_b * mu_b
    mu_ab = mu_a * mu_b
    sig_a2 = cv2.GaussianBlur(a * a, (7, 7), 1.5) - mu_a2
    sig_b2 = cv2.GaussianBlur(b * b, (7, 7), 1.5) - mu_b2
    sig_ab = cv2.GaussianBlur(a * b, (7, 7), 1.5) - mu_ab
    num = (2.0 * mu_ab + c1) * (2.0 * sig_ab + c2)
    den = (mu_a2 + mu_b2 + c1) * (sig_a2 + sig_b2 + c2)
    return float(np.mean(num / np.maximum(den, 1e-6)))


def _hu_vector(mask: np.ndarray) -> np.ndarray:
    moments = cv2.moments(mask, binaryImage=True)
    hu = cv2.HuMoments(moments).flatten()
    out = np.zeros_like(hu)
    for i, val in enumerate(hu):
        if abs(val) > 1e-12:
            out[i] = -np.sign(val) * np.log10(abs(val))
    return out


def _dihedral_variants(arr: np.ndarray) -> list[tuple[str, np.ndarray]]:
    """Generate 8 rotation/flip variants for orientation-tolerant comparison."""
    variants: list[tuple[str, np.ndarray]] = []
    for k, label in [(0, "0°"), (1, "90°"), (2, "180°"), (3, "270°")]:
        rot = np.rot90(arr, k=k)
        variants.append((label, rot))
        variants.append((f"{label}+flip", np.fliplr(rot)))
    return variants


def _load_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(ImageOps.exif_transpose(im).convert("RGB"), dtype=np.uint8)


def _compute_leaf_signature(img_path: Path) -> dict[str, Any]:
    rgb = _load_rgb(img_path)
    crop, mask = _extract_leaf_crop_and_mask(rgb)
    h, w = mask.shape[:2]
    aspect_norm = min(h, w) / max(1, max(h, w))
    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    gray_128 = cv2.resize(gray, (128, 128), interpolation=cv2.INTER_AREA)
    # Foreground ratio inside crop (contour compactness proxy)
    fg_ratio = float(np.mean(mask > 0))
    return {
        "gray_128": gray_128,
        "phash": _dct_phash(gray_128),
        "hu": _hu_vector(mask),
        "aspect_norm": aspect_norm,
        "fg_ratio": fg_ratio,
    }


def _compare_signatures(query: dict[str, Any], cand: dict[str, Any]) -> dict[str, Any]:
    """Compare query leaf signature against all 8 orientations of candidate leaf signature."""
    best_phash_dist = 64
    best_ssim = -1.0
    best_orient = "0°"

    q_gray = query["gray_128"]
    q_hash = query["phash"]
    for label, c_gray in _dihedral_variants(cand["gray_128"]):
        c_hash = _dct_phash(c_gray)
        pdist = int(np.count_nonzero(q_hash != c_hash))
        ssim = _ssim_gray(q_gray, c_gray)
        # Rank orientation primarily by SSIM + pHash similarity
        cur_score = 0.55 * max(0.0, ssim) + 0.45 * (1.0 - pdist / 64.0)
        best_score = 0.55 * max(0.0, best_ssim) + 0.45 * (1.0 - best_phash_dist / 64.0)
        if cur_score > best_score:
            best_phash_dist = pdist
            best_ssim = ssim
            best_orient = label

    # Shape/contour similarity via log Hu moments (L1 distance mapped to (0, 1])
    hu_dist = float(np.mean(np.abs(query["hu"][:4] - cand["hu"][:4])))
    hu_sim = float(1.0 / (1.0 + 0.25 * hu_dist))
    aspect_sim = float(1.0 - abs(query["aspect_norm"] - cand["aspect_norm"]))
    fg_sim = float(1.0 - abs(query["fg_ratio"] - cand["fg_ratio"]))
    shape_sim = float(0.5 * hu_sim + 0.3 * aspect_sim + 0.2 * fg_sim)

    phash_sim = float(1.0 - best_phash_dist / 64.0)
    ssim_clamped = float(max(0.0, min(1.0, best_ssim)))
    # Heuristic ranking score ONLY — NOT a calibrated probability
    composite_score = float(0.40 * ssim_clamped + 0.30 * phash_sim + 0.30 * shape_sim)

    return {
        "best_orientation": best_orient,
        "phash_dist": best_phash_dist,
        "phash_sim": round(phash_sim, 4),
        "ssim": round(best_ssim, 4),
        "shape_sim": round(shape_sim, 4),
        "aspect_sim": round(aspect_sim, 4),
        "composite_score": round(composite_score, 4),
    }


def find_similar_specimens(
    query_image_id: str,
    df: pd.DataFrame,
    resolve_path_fn,
    top_k: int = 5,
) -> list[dict[str, Any]]:
    """Find top-K confirmed specimens of the SAME source_label across ALL sessions (no 30s limit)."""
    qrows = df[df["image_id"] == query_image_id]
    if qrows.empty:
        return []
    qrow = qrows.iloc[0]
    q_label = str(qrow.get("source_label", ""))
    q_spec = str(qrow.get("specimen_id", "")).strip()
    q_path = resolve_path_fn(str(qrow["image_path"]))
    if not q_path.exists():
        return []

    confirmed = df[
        (df["source_label"] == q_label)
        & (df["specimen_id"].astype(str).str.strip() != "")
        & (df["image_id"] != query_image_id)
    ].copy()
    if q_spec:
        confirmed = confirmed[confirmed["specimen_id"] != q_spec]
    if confirmed.empty:
        return []

    q_sig = _compute_leaf_signature(q_path)
    results: list[dict[str, Any]] = []

    for spec_id, grp in confirmed.groupby("specimen_id", sort=True):
        if "capture_time" in grp.columns:
            grp = grp.sort_values(["capture_time", "image_id"])
        else:
            grp = grp.sort_values("image_id")
        # Compare against up to 3 representative images per specimen and keep the best match
        idxs = np.linspace(0, len(grp) - 1, num=min(3, len(grp)), dtype=int)
        best_match: dict[str, Any] | None = None
        best_rep_row = grp.iloc[0]
        for idx in idxs:
            cand_row = grp.iloc[idx]
            c_path = resolve_path_fn(str(cand_row["image_path"]))
            if not c_path.exists():
                continue
            try:
                c_sig = _compute_leaf_signature(c_path)
                metrics = _compare_signatures(q_sig, c_sig)
            except Exception:
                continue
            if best_match is None or metrics["composite_score"] > best_match["composite_score"]:
                best_match = metrics
                best_rep_row = cand_row

        if best_match is None:
            continue
        sess_list = sorted(grp["session_id"].astype(str).unique().tolist())
        results.append({
            "specimen_id": str(spec_id),
            "disease_label": q_label,
            "session_ids": ", ".join(sess_list),
            "num_images": len(grp),
            "representative_image_id": str(best_rep_row["image_id"]),
            "representative_path": str(best_rep_row["image_path"]),
            **best_match,
        })

    results.sort(key=lambda r: (r["composite_score"], r["ssim"], -r["phash_dist"]), reverse=True)
    return results[: max(1, int(top_k))]
