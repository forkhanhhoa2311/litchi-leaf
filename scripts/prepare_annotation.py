"""Stage 3 Audit & Preparation: session stats, cross-session similarity, manifest enrichment, and review queue."""

import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import imagehash
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

RAW_DIR = PROJECT_ROOT / "data" / "raw"
MANIFEST_PATH = PROJECT_ROOT / "data" / "annotations" / "manifest.csv"
CLEAN_DIR = PROJECT_ROOT / "results" / "cleaning"
OUT_DIR = PROJECT_ROOT / "results" / "annotation"

_POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
_CROSS_SESSION_PHASH_MAX = 4
_CROSS_SESSION_SSIM_MIN = 0.70


def _extract_leaf_crop_fast(rgb: np.ndarray) -> tuple[np.ndarray, bool]:
    h, w = rgb.shape[:2]
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    s_ch, v_ch = hsv[:, :, 1], hsv[:, :, 2]
    bg_cand = ((s_ch <= 42) & (v_ch >= 158)).astype(np.uint8)
    _, labels = cv2.connectedComponents(bg_cand, connectivity=4)
    border_labels = set(np.concatenate([labels[0, :], labels[-1, :], labels[:, 0], labels[:, -1]]).tolist())
    border_labels.discard(0)
    border_bg = np.isin(labels, list(border_labels)).astype(np.uint8)
    fg = 1 - border_bg
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, k)
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, k)
    fg_num, fg_labels, fg_stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
    if fg_num > 1:
        fg = (fg_labels == (int(np.argmax(fg_stats[1:, cv2.CC_STAT_AREA])) + 1)).astype(np.uint8)
    fg_ratio = float(fg.mean())
    border_bg_ratio = float(np.concatenate([border_bg[0, :], border_bg[-1, :], border_bg[:, 0], border_bg[:, -1]]).mean())
    reliable = (0.04 <= fg_ratio <= 0.90) and (border_bg_ratio >= 0.25)
    if reliable and fg.any():
        ys, xs = np.where(fg > 0)
        y0, y1 = max(0, int(ys.min()) - 6), min(h, int(ys.max()) + 7)
        x0, x1 = max(0, int(xs.min()) - 6), min(w, int(xs.max()) + 7)
        return rgb[y0:y1, x0:x1], True
    return rgb, False


def _hash_to_uint8(h: imagehash.ImageHash) -> np.ndarray:
    return np.packbits(h.hash.flatten().astype(np.uint8))


def _pairwise_hamming(a_bytes: np.ndarray, b_bytes: np.ndarray) -> np.ndarray:
    xor = np.bitwise_xor(a_bytes[:, None, :], b_bytes[None, :, :])
    return _POPCOUNT_LUT[xor].sum(axis=2, dtype=np.uint8)


def _compute_ssim(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a.astype(np.float64), b.astype(np.float64)
    c1, c2 = (0.01 * 255.0) ** 2, (0.03 * 255.0) ** 2
    mu_a, mu_b = cv2.GaussianBlur(a, (11, 11), 1.5), cv2.GaussianBlur(b, (11, 11), 1.5)
    num = (2.0 * mu_a * mu_b + c1) * (2.0 * (cv2.GaussianBlur(a * b, (11, 11), 1.5) - mu_a * mu_b) + c2)
    den = (mu_a ** 2 + mu_b ** 2 + c1) * (
        (cv2.GaussianBlur(a * a, (11, 11), 1.5) - mu_a ** 2)
        + (cv2.GaussianBlur(b * b, (11, 11), 1.5) - mu_b ** 2)
        + c2
    )
    return float(np.mean(num / np.maximum(den, 1e-12)))


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(MANIFEST_PATH, dtype=str, keep_default_na=False)
    df["capture_dt"] = pd.to_datetime(df["capture_time"], errors="coerce")

    # --- 1. Session summary (59 sessions) ---
    sess_rows = []
    for sid, g in df.groupby("session_id"):
        g_sorted = g.sort_values("capture_dt")
        t0, t1 = g_sorted["capture_dt"].iloc[0], g_sorted["capture_dt"].iloc[-1]
        dur = float((t1 - t0).total_seconds()) if (pd.notna(t0) and pd.notna(t1)) else 0.0
        labels = g["disease_label"].unique().tolist()
        sess_rows.append({
            "session_id": sid,
            "disease_label": labels[0] if len(labels) == 1 else ";".join(labels),
            "num_classes": len(labels),
            "num_images": int(len(g)),
            "num_candidate_specimens": int(g["candidate_specimen_id"].nunique()),
            "start_time": g_sorted["capture_time"].iloc[0],
            "end_time": g_sorted["capture_time"].iloc[-1],
            "duration_sec": round(dur, 1),
            "session_review_status": "PENDING",
        })
    sess_df = pd.DataFrame(sess_rows).sort_values(["disease_label", "start_time"]).reset_index(drop=True)
    sess_df.to_csv(OUT_DIR / "session_summary.csv", index=False, encoding="utf-8-sig")

    sessions_per_class = sess_df.groupby("disease_label").agg(
        sessions=("session_id", "count"),
        total_images=("num_images", "sum"),
        min_images=("num_images", "min"),
        max_images=("num_images", "max"),
    ).reset_index()

    # --- 2. Cross-session & split-candidate similarity check (NO 30s limit) ---
    ph_o_list, ph_f_list, gray_list = [], [], []
    for rel in tqdm(df["image_path"].tolist(), desc="Cross-session pHash"):
        with Image.open(RAW_DIR / rel) as im:
            rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
        crop, _ = _extract_leaf_crop_fast(rgb)
        crop_pil = Image.fromarray(crop)
        ph_o_list.append(_hash_to_uint8(imagehash.phash(crop_pil, hash_size=8)))
        ph_f_list.append(_hash_to_uint8(imagehash.phash(crop_pil.transpose(Image.FLIP_LEFT_RIGHT), hash_size=8)))
        gray_list.append(cv2.resize(cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY), (128, 128), interpolation=cv2.INTER_AREA))

    ph_o = np.vstack(ph_o_list)
    ph_f = np.vstack(ph_f_list)
    sessions = df["session_id"].tolist()
    labels = df["disease_label"].tolist()
    cands = df["candidate_specimen_id"].tolist()
    paths = df["image_path"].tolist()
    iids = df["image_id"].tolist()
    times = df["capture_time"].tolist()

    cross_sess_same_cls = []
    cross_sess_diff_cls = []
    n = len(df)
    chunk = 512
    for start in tqdm(range(0, n, chunk), desc="Cross-session pairwise"):
        end = min(n, start + chunk)
        d_min = np.minimum(_pairwise_hamming(ph_o[start:end], ph_o), _pairwise_hamming(ph_o[start:end], ph_f))
        ri, cj = np.where(d_min <= _CROSS_SESSION_PHASH_MAX)
        for r_i, c_j in zip(ri.tolist(), cj.tolist()):
            gi, gj = start + r_i, c_j
            if gi >= gj or sessions[gi] == sessions[gj]:
                continue
            s_val = max(_compute_ssim(gray_list[gi], gray_list[gj]), _compute_ssim(gray_list[gi], gray_list[gj][:, ::-1]))
            if s_val < _CROSS_SESSION_SSIM_MIN:
                continue
            rec = {
                "priority": "P1_CROSS_CLASS_CONFLICT" if labels[gi] != labels[gj] else "P2_CROSS_SESSION_SAME_SPECIMEN",
                "image_id_a": iids[gi],
                "image_id_b": iids[gj],
                "path_a": paths[gi],
                "path_b": paths[gj],
                "label_a": labels[gi],
                "label_b": labels[gj],
                "session_a": sessions[gi],
                "session_b": sessions[gj],
                "time_a": times[gi],
                "time_b": times[gj],
                "candidate_a": cands[gi],
                "candidate_b": cands[gj],
                "phash_dist": int(d_min[r_i, c_j]),
                "ssim_score": round(s_val, 4),
                "decision": "PENDING",
                "notes": "",
            }
            if labels[gi] != labels[gj]:
                cross_sess_diff_cls.append(rec)
            else:
                cross_sess_same_cls.append(rec)

    # Also check strong candidates from specimen_candidates.csv that got split into different candidate_specimen_id
    sc_df = pd.read_csv(CLEAN_DIR / "specimen_candidates.csv", dtype=str, keep_default_na=False)
    iid_to_cand = dict(zip(iids, cands))
    split_strong_count = 0
    for r in sc_df[sc_df["confidence_tier"] == "HIGH_CONFIDENCE_CANDIDATE"].itertuples(index=False):
        if iid_to_cand.get(r.image_id_a) != iid_to_cand.get(r.image_id_b):
            split_strong_count += 1

    # --- 3. Build prioritized review_queue.csv for Tab 3 ---
    queue_items = sorted(cross_sess_diff_cls, key=lambda x: (-x["ssim_score"], x["phash_dist"]))
    queue_items.extend(sorted(cross_sess_same_cls, key=lambda x: (-x["ssim_score"], x["phash_dist"]))[:100])
    # Add top NEEDS_REVIEW from specimen_candidates (different candidates) up to 80 items
    nr_df = sc_df[sc_df["confidence_tier"] == "NEEDS_REVIEW"].head(80)
    iid_to_sess = dict(zip(iids, sessions))
    iid_to_time = dict(zip(iids, times))
    for r in nr_df.itertuples(index=False):
        queue_items.append({
            "priority": "P4_SYMPTOM_OR_PAIR_REVIEW",
            "image_id_a": r.image_id_a,
            "image_id_b": r.image_id_b,
            "path_a": r.path_a,
            "path_b": r.path_b,
            "label_a": r.label_a,
            "label_b": r.label_b,
            "session_a": iid_to_sess.get(r.image_id_a, ""),
            "session_b": iid_to_sess.get(r.image_id_b, ""),
            "time_a": iid_to_time.get(r.image_id_a, ""),
            "time_b": iid_to_time.get(r.image_id_b, ""),
            "candidate_a": iid_to_cand.get(r.image_id_a, ""),
            "candidate_b": iid_to_cand.get(r.image_id_b, ""),
            "phash_dist": int(r.crop_phash_dist),
            "ssim_score": float(r.ssim_score),
            "decision": "PENDING",
            "notes": "",
        })

    for idx, it in enumerate(queue_items, start=1):
        it["queue_id"] = f"RQ_{idx:04d}"

    rq_cols = [
        "queue_id", "priority", "image_id_a", "image_id_b", "path_a", "path_b",
        "label_a", "label_b", "session_a", "session_b", "time_a", "time_b",
        "candidate_a", "candidate_b", "phash_dist", "ssim_score", "decision", "notes",
    ]
    pd.DataFrame(queue_items, columns=rq_cols).to_csv(OUT_DIR / "review_queue.csv", index=False, encoding="utf-8-sig")

    # --- 4. Enrich manifest.csv with required Stage 3 columns (preserve existing values) ---
    q_rev_df = pd.read_csv(CLEAN_DIR / "quality_review.csv", dtype=str, keep_default_na=False)
    q_flagged_ids = set(q_rev_df["image_id"].tolist())

    new_cols = {
        "source_label": df["disease_label"],
        "label_provenance": "BDLITCHI_SOURCE",
        "label_review_status": np.where(df["review_status"] == "NEEDS_REVIEW", "NEEDS_REVIEW", "SOURCE_ACCEPTED"),
        "quality_review_status": np.where(df["image_id"].isin(q_flagged_ids), "NEEDS_REVIEW", "KEEP"),
        "session_review_status": "PENDING",
        "exclusion_reason": "",
        "split_group_id": df["candidate_specimen_id"],
        "observed_symptoms": "",
    }
    for col, val in new_cols.items():
        if col not in df.columns:
            df[col] = val

    # Ensure drop temporary capture_dt before saving
    df = df.drop(columns=["capture_dt"])
    df.to_csv(MANIFEST_PATH, index=False, encoding="utf-8-sig")

    # --- 5. Write Stage 3 Audit Report ---
    report_lines = [
        "# Báo cáo Kiểm toán Bổ sung — Giai đoạn 3 (BDLitchi)\n",
        f"- Tổng số ảnh trong `manifest.csv`: **{len(df)}** | Tổng số phiên (`session_id`): **{len(sess_df)}**",
        f"- Số cặp `HIGH_CONFIDENCE_CANDIDATE` bị tách khác `candidate_specimen_id` (do quy tắc chống gộp bắc cầu): **{split_strong_count}**",
        f"- Số cặp tương đồng mạnh giữa các phiên khác nhau (`crop_pHash <= 4 & SSIM >= 0.70`):",
        f"  - Khác lớp (`P1_CROSS_CLASS_CONFLICT`): **{len(cross_sess_diff_cls)}** cặp",
        f"  - Cùng lớp (`P2_CROSS_SESSION_SAME_SPECIMEN`): **{len(cross_sess_same_cls)}** cặp",
        f"- Tổng số mục trong `review_queue.csv`: **{len(queue_items)}**",
        "\n## Thống kê `session_id` theo từng lớp\n",
        "| Lớp bệnh | Số phiên (`session_id`) | Tổng ảnh | Ảnh/phiên (Min–Max) |",
        "| :--- | :---: | :---: | :---: |",
    ]
    for r in sessions_per_class.itertuples(index=False):
        report_lines.append(f"| {r.disease_label} | {r.sessions} | {r.total_images} | {r.min_images}–{r.max_images} |")

    report_lines.extend([
        "\n## Đánh giá khả thi chia Train/Val/Test theo `session_id` (Chưa chia tập)\n",
        "- Các lớp có **6–13 phiên** (`Black Spot`, `Healthy Leaf`, `Insect Chewing Damage`, `Leaf Blight Disease`, `Red Rust Disease`, `Yellow Mosaic Virus`). Nếu chia theo `session_id`, các lớp chỉ có **6–7 phiên** sẽ rất nhạy cảm với kích thước phiên (mỗi phiên 1–393 ảnh). Vì vậy, việc dùng `split_group_id` kết hợp kiểm duyệt các cặp tương đồng liên phiên (`P2_CROSS_SESSION_SAME_SPECIMEN`) giúp tránh cả rò rỉ lẫn mất cân bằng cực đoan.",
        "\n## Giới hạn của các ngưỡng tự động\n",
        "- `crop_pHash <= 4` + `SSIM >= 0.70` giúp lọc mạnh dương tính giả nền trắng từ EDA (`10.278` cặp), nhưng vẫn có thể bỏ sót cặp xoay góc lớn (`>30°`) hoặc gộp nhầm hai lá có dáng thuôn giống nhau. Quyết định cuối cùng vẫn cần người dùng duyệt trên Tab 3.",
    ])
    (OUT_DIR / "report.md").write_text("\n".join(report_lines), encoding="utf-8")

    print(f"Prepared Stage 3 audit -> {OUT_DIR}")
    print(f"Cross-session diff-class: {len(cross_sess_diff_cls)} | same-class: {len(cross_sess_same_cls)} | queue total: {len(queue_items)}")


if __name__ == "__main__":
    main()
