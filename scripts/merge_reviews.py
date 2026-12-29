"""Merge per-reviewer annotations from data/reviews/<reviewer_id>/ and detect conflicts.

- Never modifies the reference data/annotations/manifest.csv.
- Never auto-overwrites conflicting decisions between reviewers.
- Outputs summary, agreed merged CSVs, and conflicts_report.csv under results/annotation/merged/.
"""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MANIFEST = ROOT / "data" / "annotations" / "manifest.csv"
DEFAULT_REVIEWS_DIR = ROOT / "data" / "reviews"
DEFAULT_OUTPUT_DIR = ROOT / "results" / "annotation" / "merged"

ANNOTATION_COMPARE_FIELDS = [
    "quality_review_status",
    "proposed_label",
    "label_review_status",
    "observed_symptoms",
    "leaf_side",
    "symptom_visibility",
    "training_eligible",
    "exclusion_reason",
    "specimen_id",
]


def _atomic_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".csv.tmp")
    df.to_csv(tmp, index=False, encoding="utf-8-sig")
    tmp.replace(path)


def _merge_table(
    records: list[pd.DataFrame],
    key_col: str,
    compare_fields: list[str],
    record_type: str,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Merge per-reviewer DataFrames; flag conflicts whenever >=2 reviewers disagree."""
    if not records:
        return pd.DataFrame(columns=[key_col, "merge_status", "reviewers"] + compare_fields), []

    combined = pd.concat(records, ignore_index=True)
    merged_rows: list[dict[str, Any]] = []
    conflicts: list[dict[str, Any]] = []

    for key_val, grp in combined.groupby(key_col, sort=True):
        reviewers = sorted(grp["reviewer_id"].astype(str).unique().tolist())
        row_out: dict[str, Any] = {
            key_col: key_val,
            "reviewers": ";".join(reviewers),
        }
        has_conflict = False
        for field in compare_fields:
            if field not in grp.columns:
                row_out[field] = ""
                continue
            vals_by_rev: dict[str, str] = {}
            for _, r in grp.iterrows():
                val = str(r.get(field, "")).strip()
                if val:
                    vals_by_rev[str(r["reviewer_id"])] = val
            unique_vals = sorted(set(vals_by_rev.values()))
            if len(unique_vals) == 0:
                row_out[field] = ""
            elif len(unique_vals) == 1:
                row_out[field] = unique_vals[0]
            else:
                has_conflict = True
                row_out[field] = "CONFLICT"
                conflicts.append({
                    "record_type": record_type,
                    "record_id": key_val,
                    "field": field,
                    "reviewer_values": " | ".join(f"{rv}={vl}" for rv, vl in sorted(vals_by_rev.items())),
                })
        row_out["merge_status"] = "CONFLICT" if has_conflict else "AGREED"
        merged_rows.append(row_out)

    return pd.DataFrame(merged_rows), conflicts


def merge_reviews(
    manifest_path: Path = DEFAULT_MANIFEST,
    reviews_dir: Path = DEFAULT_REVIEWS_DIR,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
) -> dict[str, Any]:
    reviews_dir = Path(reviews_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    reviewer_dirs = sorted(
        d for d in reviews_dir.iterdir()
        if d.is_dir() and not d.name.startswith("_") and not d.name.startswith(".")
    ) if reviews_dir.exists() else []

    ann_dfs: list[pd.DataFrame] = []
    sess_dfs: list[pd.DataFrame] = []
    sim_dfs: list[pd.DataFrame] = []

    for rdir in reviewer_dirs:
        rid = rdir.name
        ap = rdir / "annotations.csv"
        if ap.exists():
            df = pd.read_csv(ap, dtype=str, keep_default_na=False)
            if len(df):
                df["reviewer_id"] = rid
                ann_dfs.append(df)
        sp = rdir / "session_reviews.csv"
        if sp.exists():
            df = pd.read_csv(sp, dtype=str, keep_default_na=False)
            if len(df):
                df["reviewer_id"] = rid
                sess_dfs.append(df)
        qp = rdir / "similarity_reviews.csv"
        if qp.exists():
            df = pd.read_csv(qp, dtype=str, keep_default_na=False)
            if len(df):
                df["reviewer_id"] = rid
                sim_dfs.append(df)

    merged_ann, c_ann = _merge_table(ann_dfs, "image_id", ANNOTATION_COMPARE_FIELDS, "annotation")
    merged_sess, c_sess = _merge_table(sess_dfs, "session_id", ["session_review_status"], "session")
    merged_sim, c_sim = _merge_table(sim_dfs, "queue_id", ["decision", "notes"], "similarity")

    all_conflicts = c_ann + c_sess + c_sim
    conflicts_df = pd.DataFrame(
        all_conflicts,
        columns=["record_type", "record_id", "field", "reviewer_values"],
    )

    _atomic_csv(merged_ann, output_dir / "merged_annotations.csv")
    _atomic_csv(merged_sess, output_dir / "merged_session_reviews.csv")
    _atomic_csv(merged_sim, output_dir / "merged_similarity_reviews.csv")
    _atomic_csv(conflicts_df, output_dir / "conflicts_report.csv")

    summary = {
        "reviewers": [d.name for d in reviewer_dirs],
        "annotations_merged": len(merged_ann),
        "annotations_agreed": int((merged_ann["merge_status"] == "AGREED").sum()) if len(merged_ann) else 0,
        "annotations_conflict": int((merged_ann["merge_status"] == "CONFLICT").sum()) if len(merged_ann) else 0,
        "sessions_merged": len(merged_sess),
        "sessions_conflict": int((merged_sess["merge_status"] == "CONFLICT").sum()) if len(merged_sess) else 0,
        "similarity_merged": len(merged_sim),
        "similarity_conflict": int((merged_sim["merge_status"] == "CONFLICT").sum()) if len(merged_sim) else 0,
        "total_conflict_fields": len(all_conflicts),
    }

    md_lines = [
        "# Báo cáo tổng hợp kết quả kiểm duyệt nhóm (BDLitchi Stage 3.1)",
        "",
        f"- Thời gian tổng hợp: `{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}`",
        f"- File tham chiếu gốc (không bị sửa đổi): `{manifest_path}`",
        f"- Thư mục đánh giá thành viên: `{reviews_dir}`",
        f"- Số thành viên tìm thấy: `{len(summary['reviewers'])}` ({', '.join(summary['reviewers']) or 'chưa có'})",
        "",
        "## Thống kê tổng hợp",
        "| Loại bản ghi | Tổng bản ghi đã duyệt | Thống nhất (`AGREED`) | Xung đột (`CONFLICT`) |",
        "|---|---:|---:|---:|",
        f"| Ảnh / nhãn (`annotations`) | {summary['annotations_merged']} | {summary['annotations_agreed']} | {summary['annotations_conflict']} |",
        f"| Phiên chụp (`sessions`) | {summary['sessions_merged']} | {summary['sessions_merged'] - summary['sessions_conflict']} | {summary['sessions_conflict']} |",
        f"| Cặp tương đồng (`similarity`) | {summary['similarity_merged']} | {summary['similarity_merged'] - summary['similarity_conflict']} | {summary['similarity_conflict']} |",
        "",
        f"- Tổng số trường xung đột ghi nhận trong `conflicts_report.csv`: `{summary['total_conflict_fields']}`",
        "- Các mục xung đột **không được tự động ghi đè** — cần cả nhóm đối chiếu và chốt lại thủ công.",
    ]
    (output_dir / "merge_summary.md").write_text("\n".join(md_lines), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge per-reviewer annotations and report conflicts.")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--reviews-dir", type=Path, default=DEFAULT_REVIEWS_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()
    summary = merge_reviews(args.manifest, args.reviews_dir, args.output_dir)
    for k, v in summary.items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()
