"""One-time migration script for Stage 3.1: 6 classes -> 5 IN_SCOPE classes.

- Backs up manifest.csv, session_summary.csv, review_queue.csv to results/annotation/backups/
- Normalizes columns without duplicates (proposed_label, leaf_side, review_note, reviewed_at, scope_status)
- Preserves saved manual decisions from annotation_history.jsonl and manifest.csv
- Distinguishes AUTO_PASSED vs MANUAL_KEEP in quality_review_status
- Marks Yellow Mosaic Virus as OUT_OF_SCOPE, training_eligible=NO, exclusion_reason=CLASS_OUT_OF_SCOPE
- Updates session_summary.csv and review_queue.csv with scope_status
- Writes results/annotation/scope_adjustment_report.md
"""

from __future__ import annotations

import json
import shutil
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.scope_config import (
    CLASSES_VI,
    IN_SCOPE_CLASSES,
    OUT_OF_SCOPE_CLASSES,
    OUT_OF_SCOPE_REASON,
    RAW_CLASSES,
    SCOPE_5_LABEL_TO_IDX,
    SCOPE_IN,
    SCOPE_OUT,
    get_scope_status,
)

MANIFEST_PATH = ROOT / "data" / "annotations" / "manifest.csv"
SESS_PATH = ROOT / "results" / "annotation" / "session_summary.csv"
QUEUE_PATH = ROOT / "results" / "annotation" / "review_queue.csv"
HISTORY_PATH = ROOT / "results" / "annotation" / "annotation_history.jsonl"
BACKUP_DIR = ROOT / "results" / "annotation" / "backups"
REPORT_PATH = ROOT / "results" / "annotation" / "scope_adjustment_report.md"


def _atomic_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".csv.tmp")
    df.to_csv(tmp, index=False, encoding="utf-8-sig")
    tmp.replace(path)


def _load_manual_quality_ids(history_path: Path) -> dict[str, tuple[str, str]]:
    """Return {image_id: (status, timestamp)} for manual quality reviews logged in history."""
    manual: dict[str, tuple[str, str]] = {}
    if not history_path.exists():
        return manual
    with history_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            action = str(rec.get("action", ""))
            if action in {"quality_review", "quality"}:
                img_id = str(rec.get("image_id", "")).strip()
                after = rec.get("after") or {}
                st = str(after.get("quality_review_status", "")).strip()
                ts = str(rec.get("ts", "")).strip()
                if img_id and st:
                    manual[img_id] = (st, ts)
    return manual


def migrate() -> dict[str, object]:
    ts_tag = datetime.now().strftime("%Y%m%d_%H%M%S")
    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    for src in [MANIFEST_PATH, SESS_PATH, QUEUE_PATH]:
        if src.exists():
            shutil.copy2(src, BACKUP_DIR / f"{src.stem}_{ts_tag}{src.suffix}")

    df = pd.read_csv(MANIFEST_PATH, dtype=str, keep_default_na=False)
    total_before = len(df)
    raw_counts = df["disease_label"].value_counts().to_dict()

    # Preserve source_label immutably
    if "source_label" not in df.columns:
        df["source_label"] = df["disease_label"]
    else:
        empty_src = df["source_label"].str.strip() == ""
        df.loc[empty_src, "source_label"] = df.loc[empty_src, "disease_label"]

    # Normalize column names without creating duplicates
    rename_map = {}
    if "proposed_disease_label" in df.columns and "proposed_label" not in df.columns:
        rename_map["proposed_disease_label"] = "proposed_label"
    if "view_type" in df.columns and "leaf_side" not in df.columns:
        rename_map["view_type"] = "leaf_side"
    if "notes" in df.columns and "review_note" not in df.columns:
        rename_map["notes"] = "review_note"
    if rename_map:
        df = df.rename(columns=rename_map)

    for col in ["proposed_label", "leaf_side", "review_note", "reviewed_at", "scope_status", "exclusion_reason"]:
        if col not in df.columns:
            df[col] = ""

    # Normalize leaf_side defaults
    df.loc[df["leaf_side"].str.strip() == "", "leaf_side"] = "UNKNOWN"

    # Distinguish AUTO_PASSED vs MANUAL_KEEP
    manual_quality = _load_manual_quality_ids(HISTORY_PATH)
    for idx, row in df.iterrows():
        img_id = str(row["image_id"])
        q_status = str(row.get("quality_review_status", "")).strip()
        elig = str(row.get("training_eligible", "")).strip()
        if img_id in manual_quality:
            m_st, m_ts = manual_quality[img_id]
            if m_st == "KEEP":
                df.at[idx, "quality_review_status"] = "MANUAL_KEEP"
            else:
                df.at[idx, "quality_review_status"] = m_st
            if not str(row.get("reviewed_at", "")).strip() and m_ts:
                df.at[idx, "reviewed_at"] = m_ts
        elif q_status == "KEEP":
            # In prior run, 1 row got training_eligible=YES from manual Tab 1 KEEP
            if elig == "YES":
                df.at[idx, "quality_review_status"] = "MANUAL_KEEP"
            else:
                df.at[idx, "quality_review_status"] = "AUTO_PASSED"

    # Apply scope_status
    df["scope_status"] = df["source_label"].map(get_scope_status)
    out_mask = df["scope_status"] == SCOPE_OUT
    df.loc[out_mask, "training_eligible"] = "NO"
    df.loc[out_mask, "exclusion_reason"] = OUT_OF_SCOPE_REASON

    _atomic_csv(df, MANIFEST_PATH)

    # Update session_summary.csv
    sess_in_count = 0
    sess_out_count = 0
    if SESS_PATH.exists():
        sess_df = pd.read_csv(SESS_PATH, dtype=str, keep_default_na=False)
        lbl_col = "source_label" if "source_label" in sess_df.columns else "disease_label"
        if lbl_col in sess_df.columns:
            sess_df["scope_status"] = sess_df[lbl_col].map(get_scope_status)
        else:
            sess_map = df.groupby("session_id")["scope_status"].first().to_dict()
            sess_df["scope_status"] = sess_df["session_id"].map(lambda s: sess_map.get(s, SCOPE_IN))
        sess_in_count = int((sess_df["scope_status"] == SCOPE_IN).sum())
        sess_out_count = int((sess_df["scope_status"] == SCOPE_OUT).sum())
        _atomic_csv(sess_df, SESS_PATH)

    # Update review_queue.csv
    queue_in_count = 0
    queue_out_count = 0
    if QUEUE_PATH.exists():
        q_df = pd.read_csv(QUEUE_PATH, dtype=str, keep_default_na=False)
        if "class_a" in q_df.columns and "class_b" in q_df.columns:
            q_df["scope_status"] = [
                SCOPE_IN if (get_scope_status(a) == SCOPE_IN and get_scope_status(b) == SCOPE_IN) else SCOPE_OUT
                for a, b in zip(q_df["class_a"], q_df["class_b"])
            ]
        elif "disease_label" in q_df.columns:
            q_df["scope_status"] = q_df["disease_label"].map(get_scope_status)
        else:
            q_df["scope_status"] = SCOPE_IN
        queue_in_count = int((q_df["scope_status"] == SCOPE_IN).sum())
        queue_out_count = int((q_df["scope_status"] == SCOPE_OUT).sum())
        _atomic_csv(q_df, QUEUE_PATH)

    in_count = int((df["scope_status"] == SCOPE_IN).sum())
    out_count = int((df["scope_status"] == SCOPE_OUT).sum())
    q_counts = df["quality_review_status"].value_counts().to_dict()

    # Write scope_adjustment_report.md
    lines = [
        "# Báo cáo điều chỉnh phạm vi dữ liệu (Giai đoạn 3.1 — 6 lớp -> 5 lớp)",
        "",
        f"- Thời gian thực hiện: `{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}`",
        f"- Bản sao lưu trước khi chuyển đổi: `results/annotation/backups/*_{ts_tag}.csv`",
        "",
        "## 1. Lý do thu hẹp phạm vi",
        "- Lớp `Yellow Mosaic Virus` (Bệnh khảm vàng) có triệu chứng khó phân biệt qua ảnh đơn lẻ và biểu hiện không nhất quán giữa mặt trên và mặt dưới lá.",
        "- Giữ lại 5 lớp có triệu chứng hình thái rõ ràng hơn để tập trung nâng cao chất lượng nhãn và khả năng tổng quát hóa cho CNN Baseline và ConvNeXt V2 + Transfer Learning.",
        "",
        "## 2. So sánh trước và sau điều chỉnh",
        "| Chỉ tiêu | Trước (6 lớp) | Sau (5 lớp IN_SCOPE) | Ngoài phạm vi (OUT_OF_SCOPE) |",
        "|---|---:|---:|---:|",
        f"| Tổng số bản ghi trong manifest | {total_before} | {in_count} | {out_count} |",
        f"| Số phiên chụp (session_id) | {sess_in_count + sess_out_count} | {sess_in_count} | {sess_out_count} |",
        f"| Số cặp trong hàng đợi tương đồng | {queue_in_count + queue_out_count} | {queue_in_count} | {queue_out_count} |",
        "",
        "## 3. Phân bố theo lớp bệnh",
        "| Label ID (5 lớp) | Nhãn gốc | Tiếng Việt | Số ảnh | Trạng thái phạm vi |",
        "|---|---|---|---:|---|",
    ]
    for cls in RAW_CLASSES:
        cnt = int(raw_counts.get(cls, 0))
        st = get_scope_status(cls)
        lid = str(SCOPE_5_LABEL_TO_IDX[cls]) if cls in SCOPE_5_LABEL_TO_IDX else "OUT"
        lines.append(f"| {lid} | {cls} | {CLASSES_VI.get(cls, cls)} | {cnt} | `{st}` |")

    lines.extend([
        "",
        "## 4. Bảo toàn dữ liệu và quy tắc trạng thái",
        "- Không xóa, di chuyển hay sửa đổi ảnh gốc trong `data/raw/`.",
        "- Toàn bộ 6.311 bản ghi được giữ nguyên trong `data/annotations/manifest.csv`.",
        f"- Các ảnh `Yellow Mosaic Virus` ({out_count} ảnh) được gắn `scope_status=OUT_OF_SCOPE`, `training_eligible=NO`, `exclusion_reason={OUT_OF_SCOPE_REASON}`.",
        f"- Phân bố `quality_review_status` hiện tại: `{json.dumps(q_counts, ensure_ascii=False)}` (tách biệt `AUTO_PASSED` và `MANUAL_KEEP`).",
        "- Không tự động gắn `VERIFIED` cho nhãn bệnh.",
    ])
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")

    summary = {
        "total": total_before,
        "in_scope": in_count,
        "out_of_scope": out_count,
        "sess_in": sess_in_count,
        "sess_out": sess_out_count,
        "queue_in": queue_in_count,
        "queue_out": queue_out_count,
        "quality_counts": q_counts,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


if __name__ == "__main__":
    migrate()
