"""BDLitchi Stage 3.1 Annotation & Review Tool (5 IN_SCOPE classes, localhost:7861)."""

from __future__ import annotations

import argparse
import json
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import gradio as gr
import numpy as np
import pandas as pd
from PIL import Image, ImageOps

from src.scope_config import (
    CLASSES_VI,
    IN_SCOPE_CLASSES,
    OUT_OF_SCOPE_CLASSES,
    OUT_OF_SCOPE_REASON,
    RAW_CLASSES,
    SCOPE_IN,
    SCOPE_OUT,
)
from src.specimen_tools import (
    build_specimen_library,
    collect_existing_specimen_ids,
    find_similar_specimens,
    suggest_next_specimen_id as _suggest_next_spec_id,
)

ROOT = Path(__file__).resolve().parent
MANIFEST_PATH = ROOT / "data" / "annotations" / "manifest.csv"
SESS_PATH = ROOT / "results" / "annotation" / "session_summary.csv"
QUEUE_PATH = ROOT / "results" / "annotation" / "review_queue.csv"
CLEAN_QUALITY_PATH = ROOT / "results" / "cleaning" / "quality_review.csv"
HISTORY_PATH = ROOT / "results" / "annotation" / "annotation_history.jsonl"
REVIEWS_DIR = ROOT / "data" / "reviews"
ASSIGNMENTS_PATH = REVIEWS_DIR / "assignments.csv"

REVIEWER_OVERLAY_FIELDS = [
    "image_id",
    "quality_review_status",
    "proposed_label",
    "observed_symptoms",
    "leaf_side",
    "symptom_visibility",
    "label_review_status",
    "session_review_status",
    "training_eligible",
    "exclusion_reason",
    "review_note",
    "specimen_id",
    "reviewed_at",
    "reviewer_id",
]


def sanitize_reviewer_id(raw: str | None) -> str | None:
    if raw is None:
        return None
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", str(raw).strip()).strip("_-")
    return cleaned or None

SYMPTOM_CHOICES = [
    "Đốm đen",
    "Đốm nâu",
    "Đốm đỏ/cam",
    "Cháy mép lá",
    "Cháy giữa phiến lá",
    "Hoại tử",
    "Mép lá bị cắn",
    "Lỗ thủng",
    "Lá biến dạng",
    "Không thấy triệu chứng",
    "Triệu chứng khác",
]

PROPOSED_LABEL_CHOICES = IN_SCOPE_CLASSES + ["UNCERTAIN", "OTHER_MIXED"]
LEAF_SIDE_CHOICES = ["UPPER", "LOWER", "UNKNOWN"]
SYMPTOM_VIS_CHOICES = ["CLEAR", "PARTIAL", "NOT_VISIBLE", "UNCERTAIN"]
QUALITY_CHOICES = ["MANUAL_KEEP", "AUTO_PASSED", "NEEDS_REVIEW", "EXCLUDE"]
LABEL_REVIEW_CHOICES = ["SOURCE_ACCEPTED", "NEEDS_REVIEW", "VERIFIED", "UNCERTAIN", "EXCLUDED"]
ELIGIBLE_CHOICES = ["YES", "NO", "PENDING"]
SIMILARITY_DECISIONS = [
    "SAME_SPECIMEN",
    "DIFFERENT_SPECIMEN",
    "UNCERTAIN",
    "LABEL_NEEDS_EXPERT_REVIEW",
]


def _now_iso() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _atomic_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".csv.tmp")
    df.to_csv(tmp, index=False, encoding="utf-8-sig")
    tmp.replace(path)


def _resolve_path(rel_or_abs: str, root: Path = ROOT) -> Path:
    raw = str(rel_or_abs).strip().replace("\\", "/")
    p = Path(raw)
    if p.is_absolute():
        return p
    raw_candidate = root / "data" / "raw" / p
    if raw_candidate.exists():
        return raw_candidate
    root_candidate = root / p
    if root_candidate.exists():
        return root_candidate
    return raw_candidate


def _leaf_crop_preview(img_rgb: np.ndarray) -> np.ndarray:
    """Create a conservative bounding-box crop around non-white foreground for visual inspection."""
    hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
    # Neutral white/bright background mask
    bg = (hsv[:, :, 1] < 28) & (hsv[:, :, 2] > 185)
    fg = (~bg).astype(np.uint8) * 255
    kernel = np.ones((5, 5), np.uint8)
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, kernel)
    ys, xs = np.where(fg > 0)
    h, w = img_rgb.shape[:2]
    if len(xs) < 100 or len(ys) < 100:
        return img_rgb
    pad = int(0.04 * max(h, w))
    x0 = max(0, int(xs.min()) - pad)
    x1 = min(w, int(xs.max()) + pad)
    y0 = max(0, int(ys.min()) - pad)
    y1 = min(h, int(ys.max()) + pad)
    return img_rgb[y0:y1, x0:x1]


def _load_orig_and_crop(
    rel_path: str,
    root: Path = ROOT,
) -> tuple[np.ndarray | None, np.ndarray | None, str | None]:
    p = _resolve_path(rel_path, root)
    if not p.exists():
        return None, None, f"Lỗi đọc ảnh: không tìm thấy tệp `{p}`."
    try:
        with Image.open(p) as im:
            im_rgb = ImageOps.exif_transpose(im).convert("RGB")
            rgb = np.asarray(im_rgb, dtype=np.uint8)
    except Exception as exc:
        return None, None, f"Lỗi giải mã ảnh `{p}` bằng PIL: {exc}"
    crop = _leaf_crop_preview(rgb)
    return rgb, crop, None


class ReviewWorkspace:
    """Thread-safe workspace managing manifest, sessions, similarity queue, and audit history."""

    def __init__(
        self,
        root: Path = ROOT,
        manifest_path: Path = MANIFEST_PATH,
        sess_path: Path = SESS_PATH,
        queue_path: Path = QUEUE_PATH,
        clean_quality_path: Path = CLEAN_QUALITY_PATH,
        history_path: Path = HISTORY_PATH,
        reviewer_id: str | None = None,
        reviews_dir: Path = REVIEWS_DIR,
        assignments_path: Path | None = ASSIGNMENTS_PATH,
        only_assigned: bool = False,
    ) -> None:
        self.root = Path(root)
        self.manifest_path = Path(manifest_path)
        self.sess_path = Path(sess_path)
        self.queue_path = Path(queue_path)
        self.clean_quality_path = Path(clean_quality_path)
        self.reviews_dir = Path(reviews_dir)
        self.assignments_path = Path(assignments_path) if assignments_path is not None else None
        self.reviewer_id = sanitize_reviewer_id(reviewer_id)
        self.only_assigned = bool(only_assigned)
        self.reviewer_dir: Path | None = (self.reviews_dir / self.reviewer_id) if self.reviewer_id else None
        self.history_path = (self.reviewer_dir / "history.jsonl") if self.reviewer_dir else Path(history_path)
        self.undo_stack: list[dict[str, Any]] = []
        self.assignments: dict[str, set[str]] = {"disease_label": set(), "session_id": set(), "image_id": set()}
        self.reload()

    def set_reviewer(self, reviewer_id: str | None, only_assigned: bool | None = None) -> str:
        self.reviewer_id = sanitize_reviewer_id(reviewer_id)
        self.reviewer_dir = (self.reviews_dir / self.reviewer_id) if self.reviewer_id else None
        self.history_path = (self.reviewer_dir / "history.jsonl") if self.reviewer_dir else HISTORY_PATH
        if only_assigned is not None:
            self.only_assigned = bool(only_assigned)
        self.undo_stack.clear()
        self.reload()
        return self.reviewer_id or ""

    def load_assignments(self) -> dict[str, set[str]]:
        result: dict[str, set[str]] = {"disease_label": set(), "session_id": set(), "image_id": set()}
        if not self.reviewer_id or self.assignments_path is None or not self.assignments_path.exists():
            return result
        adf = pd.read_csv(self.assignments_path, dtype=str, keep_default_na=False, comment="#")
        if "reviewer_id" not in adf.columns or "assignment_type" not in adf.columns or "value" not in adf.columns:
            return result
        sub = adf[adf["reviewer_id"].str.strip() == self.reviewer_id]
        for _, r in sub.iterrows():
            atype = str(r["assignment_type"]).strip()
            val = str(r["value"]).strip()
            if atype in result and val:
                result[atype].add(val)
        return result

    def has_assignments(self) -> bool:
        return any(bool(v) for v in self.assignments.values())

    def check_raw_data_status(self) -> tuple[bool, str]:
        raw_dir = self.root / "data" / "raw"
        if not raw_dir.exists():
            return False, (
                f"Cảnh báo thiếu dữ liệu ảnh: Không tìm thấy thư mục `{raw_dir}`. "
                "Hãy tải bộ ảnh gốc BDLitchi (được chia sẻ riêng, không lưu trên GitHub) và đặt vào `data/raw/`."
            )
        has_any = any(raw_dir.rglob("*.jpg")) or any(raw_dir.rglob("*.JPG")) or any(raw_dir.rglob("*.png"))
        if not has_any:
            return False, (
                f"Cảnh báo thiếu dữ liệu ảnh: Thư mục `{raw_dir}` đang trống. "
                "Hãy chép các thư mục lớp bệnh BDLitchi vào `data/raw/` rồi tải lại trang."
            )
        return True, ""

    def _apply_reviewer_overlays(self) -> None:
        if not self.reviewer_dir:
            return
        ann_path = self.reviewer_dir / "annotations.csv"
        if ann_path.exists():
            ov = pd.read_csv(ann_path, dtype=str, keep_default_na=False)
            if "image_id" in ov.columns and len(ov):
                idx_map = {str(v): i for i, v in zip(self.df.index, self.df["image_id"])}
                for _, r in ov.iterrows():
                    img_id = str(r["image_id"]).strip()
                    if img_id not in idx_map:
                        continue
                    idx = idx_map[img_id]
                    if self.df.at[idx, "scope_status"] == SCOPE_OUT:
                        continue
                    for col in REVIEWER_OVERLAY_FIELDS:
                        if col in ("image_id", "reviewer_id") or col not in ov.columns:
                            continue
                        val = str(r[col])
                        if val != "" or col in ("exclusion_reason", "review_note", "observed_symptoms"):
                            self.df.at[idx, col] = val

        sess_ov_path = self.reviewer_dir / "session_reviews.csv"
        if sess_ov_path.exists():
            sov = pd.read_csv(sess_ov_path, dtype=str, keep_default_na=False)
            if "session_id" in sov.columns and "session_review_status" in sov.columns and len(sov):
                for _, r in sov.iterrows():
                    sid = str(r["session_id"]).strip()
                    st = str(r["session_review_status"]).strip()
                    if sid and st:
                        self.df.loc[self.df["session_id"] == sid, "session_review_status"] = st
                        if sid in self.sess_df["session_id"].values:
                            self.sess_df.loc[self.sess_df["session_id"] == sid, "session_review_status"] = st

        sim_ov_path = self.reviewer_dir / "similarity_reviews.csv"
        if sim_ov_path.exists():
            qov = pd.read_csv(sim_ov_path, dtype=str, keep_default_na=False)
            id_col = self.queue_id_col
            note_col = self.queue_note_col
            if id_col in qov.columns and len(qov):
                for _, r in qov.iterrows():
                    pid = str(r[id_col]).strip()
                    mask = self.queue_df[id_col].astype(str) == pid
                    if not mask.any():
                        continue
                    if "decision" in qov.columns and str(r["decision"]).strip():
                        self.queue_df.loc[mask, "decision"] = str(r["decision"]).strip()
                    if note_col in qov.columns:
                        self.queue_df.loc[mask, note_col] = str(r[note_col])
                    elif "notes" in qov.columns:
                        self.queue_df.loc[mask, note_col] = str(r["notes"])
                    if "reviewed_at" in qov.columns and str(r["reviewed_at"]).strip():
                        self.queue_df.loc[mask, "reviewed_at"] = str(r["reviewed_at"]).strip()

    def _persist_annotation_rows(self, image_ids: list[str]) -> None:
        if not self.reviewer_dir:
            _atomic_csv(self.df, self.manifest_path)
            return
        self.reviewer_dir.mkdir(parents=True, exist_ok=True)
        ann_path = self.reviewer_dir / "annotations.csv"
        existing = (
            pd.read_csv(ann_path, dtype=str, keep_default_na=False)
            if ann_path.exists()
            else pd.DataFrame(columns=REVIEWER_OVERLAY_FIELDS)
        )
        sub = self.df[self.df["image_id"].isin(image_ids)].copy()
        sub["reviewer_id"] = self.reviewer_id
        for col in REVIEWER_OVERLAY_FIELDS:
            if col not in sub.columns:
                sub[col] = ""
        sub = sub[REVIEWER_OVERLAY_FIELDS]
        if len(existing):
            existing = existing[~existing["image_id"].isin(image_ids)]
            merged = pd.concat([existing, sub], ignore_index=True)
        else:
            merged = sub
        _atomic_csv(merged, ann_path)

    def _persist_session_row(self, session_id: str, status: str) -> None:
        if not self.reviewer_dir:
            _atomic_csv(self.df, self.manifest_path)
            if session_id in self.sess_df["session_id"].values:
                _atomic_csv(self.sess_df, self.sess_path)
            return
        self.reviewer_dir.mkdir(parents=True, exist_ok=True)
        sp = self.reviewer_dir / "session_reviews.csv"
        cols = ["session_id", "session_review_status", "reviewer_id", "reviewed_at"]
        existing = pd.read_csv(sp, dtype=str, keep_default_na=False) if sp.exists() else pd.DataFrame(columns=cols)
        if len(existing):
            existing = existing[existing["session_id"] != session_id]
        new_row = pd.DataFrame([{
            "session_id": session_id,
            "session_review_status": status,
            "reviewer_id": self.reviewer_id,
            "reviewed_at": _now_iso(),
        }])
        _atomic_csv(pd.concat([existing, new_row], ignore_index=True), sp)

    def _persist_similarity_row(self, queue_id: str, decision: str, note: str) -> None:
        id_col = self.queue_id_col
        note_col = self.queue_note_col
        if not self.reviewer_dir:
            _atomic_csv(self.queue_df, self.queue_path)
            return
        self.reviewer_dir.mkdir(parents=True, exist_ok=True)
        qp = self.reviewer_dir / "similarity_reviews.csv"
        cols = [id_col, "decision", note_col, "reviewer_id", "reviewed_at"]
        existing = pd.read_csv(qp, dtype=str, keep_default_na=False) if qp.exists() else pd.DataFrame(columns=cols)
        if len(existing) and id_col in existing.columns:
            existing = existing[existing[id_col].astype(str) != str(queue_id)]
        new_row = pd.DataFrame([{
            id_col: str(queue_id),
            "decision": decision,
            note_col: str(note).strip(),
            "reviewer_id": self.reviewer_id,
            "reviewed_at": _now_iso(),
        }])
        _atomic_csv(pd.concat([existing, new_row], ignore_index=True), qp)

    def _apply_assignment_filter(self, sub: pd.DataFrame) -> pd.DataFrame:
        if not self.only_assigned or not self.has_assignments():
            return sub
        mask = pd.Series(False, index=sub.index)
        if self.assignments["disease_label"] and "source_label" in sub.columns:
            mask |= sub["source_label"].isin(self.assignments["disease_label"])
        if self.assignments["session_id"] and "session_id" in sub.columns:
            mask |= sub["session_id"].isin(self.assignments["session_id"])
        if self.assignments["image_id"] and "image_id" in sub.columns:
            mask |= sub["image_id"].isin(self.assignments["image_id"])
        return sub[mask]

    def reload(self) -> None:
        self.df = pd.read_csv(self.manifest_path, dtype=str, keep_default_na=False)
        required_cols = [
            "source_label",
            "scope_status",
            "proposed_label",
            "observed_symptoms",
            "leaf_side",
            "symptom_visibility",
            "quality_review_status",
            "label_review_status",
            "session_review_status",
            "training_eligible",
            "exclusion_reason",
            "review_note",
            "reviewed_at",
            "specimen_id",
        ]
        for col in required_cols:
            if col not in self.df.columns:
                self.df[col] = ""

        # Enforce OUT_OF_SCOPE safety invariant on load without mutating saved IN_SCOPE decisions
        if "scope_status" in self.df.columns:
            empty_scope = self.df["scope_status"].str.strip() == ""
            if empty_scope.any():
                self.df.loc[empty_scope, "scope_status"] = self.df.loc[empty_scope, "source_label"].map(
                    lambda x: SCOPE_IN if str(x).strip() in IN_SCOPE_CLASSES else SCOPE_OUT
                )

        if self.sess_path.exists():
            self.sess_df = pd.read_csv(self.sess_path, dtype=str, keep_default_na=False)
            if "scope_status" not in self.sess_df.columns:
                s_map = self.df.groupby("session_id")["scope_status"].first().to_dict()
                self.sess_df["scope_status"] = self.sess_df["session_id"].map(lambda s: s_map.get(s, SCOPE_IN))
            if "session_review_status" not in self.sess_df.columns:
                self.sess_df["session_review_status"] = "PENDING"
        else:
            self.sess_df = pd.DataFrame(columns=["session_id", "source_label", "scope_status", "session_review_status"])

        if self.queue_path.exists():
            self.queue_df = pd.read_csv(self.queue_path, dtype=str, keep_default_na=False)
            self.queue_id_col = "queue_id" if "queue_id" in self.queue_df.columns else "pair_id"
            self.queue_note_col = "notes" if "notes" in self.queue_df.columns else "label_note"
            if self.queue_id_col not in self.queue_df.columns:
                self.queue_df[self.queue_id_col] = ""
            if "scope_status" not in self.queue_df.columns:
                self.queue_df["scope_status"] = SCOPE_IN
            if "decision" not in self.queue_df.columns:
                self.queue_df["decision"] = "PENDING"
            if self.queue_note_col not in self.queue_df.columns:
                self.queue_df[self.queue_note_col] = ""
            if "reviewed_at" not in self.queue_df.columns:
                self.queue_df["reviewed_at"] = ""
        else:
            self.queue_id_col = "queue_id"
            self.queue_note_col = "notes"
            self.queue_df = pd.DataFrame(
                columns=[
                    "queue_id", "priority", "image_id_a", "image_id_b",
                    "path_a", "path_b", "label_a", "label_b",
                    "session_a", "session_b", "time_a", "time_b",
                    "phash_dist", "ssim_score", "decision", "notes",
                    "label_accuracy_decision", "scope_status", "reviewed_at",
                ]
            )

        self.quality_warnings: dict[str, str] = {}
        if self.clean_quality_path.exists():
            qdf = pd.read_csv(self.clean_quality_path, dtype=str, keep_default_na=False)
            for _, r in qdf.iterrows():
                img_id = str(r.get("image_id", "")).strip()
                reason = str(r.get("reason", r.get("warning_reason", ""))).strip()
                if img_id and reason:
                    self.quality_warnings[img_id] = reason

        self.assignments = self.load_assignments()
        self._apply_reviewer_overlays()

    def _log_event(self, action: str, payload: dict[str, Any]) -> None:
        self.history_path.parent.mkdir(parents=True, exist_ok=True)
        rec = {"ts": _now_iso(), "reviewer_id": self.reviewer_id or "legacy", "action": action, **payload}
        with self.history_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def in_scope_df(self) -> pd.DataFrame:
        sub = self.df[self.df["scope_status"] == SCOPE_IN].copy()
        return self._apply_assignment_filter(sub)

    # -------------------- Tab 1: Quality Review --------------------
    def get_quality_candidates(
        self,
        cls_filter: str = "Tất cả (5 lớp IN_SCOPE)",
        mode: str = "Lấy mẫu ngẫu nhiên theo lớp (seed=42)",
        sample_per_class: int = 50,
        search_text: str = "",
    ) -> list[str]:
        sub = self.in_scope_df()
        if cls_filter in IN_SCOPE_CLASSES:
            sub = sub[sub["source_label"] == cls_filter]

        q = str(search_text).strip().lower()
        if q:
            mask = (
                sub["image_id"].str.lower().str.contains(q, regex=False)
                | sub["image_path"].str.lower().str.contains(q, regex=False)
            )
            sub = sub[mask]
            return sub["image_id"].tolist()

        if mode == "Có cảnh báo (NEEDS_REVIEW / quality_flag)":
            flagged_ids = set(self.quality_warnings.keys())
            sub = sub[(sub["quality_review_status"] == "NEEDS_REVIEW") | (sub["image_id"].isin(flagged_ids))]
        elif mode == "Chưa kiểm duyệt thủ công (AUTO_PASSED / NEEDS_REVIEW)":
            sub = sub[sub["quality_review_status"].isin(["AUTO_PASSED", "NEEDS_REVIEW"])]
        elif mode == "Đã kiểm duyệt thủ công (MANUAL_KEEP / EXCLUDE)":
            sub = sub[sub["quality_review_status"].isin(["MANUAL_KEEP", "EXCLUDE"])]
        elif mode == "Lấy mẫu ngẫu nhiên theo lớp (seed=42)":
            n = max(1, int(sample_per_class))
            parts = []
            for cls in ( [cls_filter] if cls_filter in IN_SCOPE_CLASSES else IN_SCOPE_CLASSES ):
                csub = sub[sub["source_label"] == cls]
                if len(csub) > n:
                    parts.append(csub.sample(n=n, random_state=42))
                elif len(csub) > 0:
                    parts.append(csub)
            sub = pd.concat(parts, ignore_index=False) if parts else sub.iloc[0:0]

        return sub["image_id"].tolist()

    def save_quality_decision(
        self,
        image_id: str,
        quality_status: str,
        exclusion_reason: str = "",
        review_note: str = "",
    ) -> dict[str, Any]:
        idx_list = self.df.index[self.df["image_id"] == image_id].tolist()
        if not idx_list:
            raise KeyError(f"Không tìm thấy image_id: {image_id}")
        idx = idx_list[0]
        if self.df.at[idx, "scope_status"] == SCOPE_OUT:
            raise ValueError("Không thể mở khóa training_eligible cho ảnh OUT_OF_SCOPE.")

        before = self.df.loc[idx, ["quality_review_status", "training_eligible", "exclusion_reason", "review_note"]].to_dict()
        self.df.at[idx, "quality_review_status"] = quality_status
        if quality_status == "EXCLUDE":
            self.df.at[idx, "training_eligible"] = "NO"
        elif quality_status == "MANUAL_KEEP" and self.df.at[idx, "training_eligible"] in ("", "PENDING"):
            self.df.at[idx, "training_eligible"] = "YES"
        self.df.at[idx, "exclusion_reason"] = str(exclusion_reason).strip()
        self.df.at[idx, "review_note"] = str(review_note).strip()
        self.df.at[idx, "reviewed_at"] = _now_iso()

        self._persist_annotation_rows([image_id])
        after = self.df.loc[idx, ["quality_review_status", "training_eligible", "exclusion_reason", "review_note"]].to_dict()
        self._log_event("quality_review", {"image_id": image_id, "before": before, "after": after})
        return after

    # -------------------- Tab 2: Session Review --------------------
    def get_sessions(self, cls_filter: str = "Tất cả (5 lớp IN_SCOPE)", include_out_of_scope: bool = False) -> pd.DataFrame:
        sdf = self.sess_df.copy()
        if not include_out_of_scope:
            sdf = sdf[sdf["scope_status"] == SCOPE_IN]
        if self.only_assigned and self.has_assignments():
            allowed_sessions = set(self.assignments["session_id"])
            if self.assignments["disease_label"]:
                lbl_col = "source_label" if "source_label" in sdf.columns else "disease_label"
                if lbl_col in sdf.columns:
                    allowed_sessions |= set(sdf[sdf[lbl_col].isin(self.assignments["disease_label"])]["session_id"].tolist())
            if self.assignments["image_id"]:
                allowed_sessions |= set(self.df[self.df["image_id"].isin(self.assignments["image_id"])]["session_id"].tolist())
            sdf = sdf[sdf["session_id"].isin(allowed_sessions)]
        if cls_filter in IN_SCOPE_CLASSES:
            lbl_col = "source_label" if "source_label" in sdf.columns else "disease_label"
            if lbl_col in sdf.columns:
                sdf = sdf[sdf[lbl_col] == cls_filter]
        return sdf

    def get_session_representative_images(self, session_id: str, max_items: int = 12) -> pd.DataFrame:
        sub = self.df[self.df["session_id"] == session_id].copy()
        if len(sub) <= max_items:
            return sub
        if "capture_time" in sub.columns:
            sub = sub.sort_values("capture_time")
        indices = np.linspace(0, len(sub) - 1, num=max_items, dtype=int)
        return sub.iloc[indices]

    def get_all_known_specimen_ids(self) -> set[str]:
        return collect_existing_specimen_ids(self.df, self.reviews_dir, self.history_path)

    def suggest_next_specimen_id(self, disease_label: str) -> str:
        return _suggest_next_spec_id(disease_label, self.get_all_known_specimen_ids())

    def get_existing_specimens_for_class(self, disease_label: str) -> list[str]:
        sub = self.df[
            (self.df["source_label"] == disease_label)
            & (self.df["specimen_id"].astype(str).str.strip() != "")
        ]
        return sorted(sub["specimen_id"].astype(str).unique().tolist())

    def get_specimen_library(
        self,
        cls_filter: str = "Tất cả (5 lớp IN_SCOPE)",
        session_filter: str = "Tất cả",
        search_text: str = "",
    ) -> pd.DataFrame:
        return build_specimen_library(
            self.df,
            cls_filter=cls_filter if cls_filter in IN_SCOPE_CLASSES else None,
            session_filter=session_filter,
            search_text=search_text,
        )

    def get_specimen_images(self, specimen_id: str) -> pd.DataFrame:
        sid = str(specimen_id).strip()
        if not sid:
            return self.df.iloc[0:0]
        sub = self.df[self.df["specimen_id"].astype(str).str.strip() == sid].copy()
        if "capture_time" in sub.columns:
            sub = sub.sort_values(["capture_time", "image_id"])
        return sub

    def get_session_progress(self) -> dict[str, Any]:
        sess_in = self.get_sessions(include_out_of_scope=False)
        total = len(sess_in)
        checked = int((sess_in["session_review_status"] == "REPRESENTATIVE_CHECKED").sum()) if total else 0
        per_class: dict[str, tuple[int, int]] = {}
        lbl_col = "source_label" if "source_label" in sess_in.columns else "disease_label"
        for cls in IN_SCOPE_CLASSES:
            csub = sess_in[sess_in[lbl_col] == cls] if lbl_col in sess_in.columns else sess_in.iloc[0:0]
            per_class[cls] = (int((csub["session_review_status"] == "REPRESENTATIVE_CHECKED").sum()), len(csub))
        return {"checked": checked, "total": total, "pending": total - checked, "per_class": per_class}

    def get_overwrite_conflicts(self, image_ids: list[str], new_specimen_id: str) -> list[tuple[str, str]]:
        target = str(new_specimen_id).strip()
        conflicts: list[tuple[str, str]] = []
        if not image_ids:
            return conflicts
        sub = self.df[self.df["image_id"].isin(image_ids)]
        for _, r in sub.iterrows():
            old = str(r.get("specimen_id", "")).strip()
            if old and old != target:
                conflicts.append((str(r["image_id"]), old))
        return conflicts

    def find_similar_confirmed_specimens(self, image_id: str, top_k: int = 5) -> list[dict[str, Any]]:
        return find_similar_specimens(
            query_image_id=image_id,
            df=self.df,
            resolve_path_fn=lambda p: _resolve_path(p, self.root),
            top_k=top_k,
        )

    def confirm_session_specimen(
        self,
        session_id: str,
        image_ids: list[str],
        specimen_id: str,
        status: str = "CONFIRMED",
        allow_overwrite: bool = False,
    ) -> dict[str, Any]:
        target_id = str(specimen_id).strip()
        if not target_id:
            return {"ok": False, "count": 0, "error": "Vui lòng nhập hoặc chọn `specimen_id`."}
        if not image_ids:
            return {"ok": False, "count": 0, "error": "Chưa chọn ảnh nào để gán nhóm."}
        conflicts = self.get_overwrite_conflicts(image_ids, target_id)
        if conflicts and not allow_overwrite:
            sample = ", ".join(f"{iid} (đang là {old})" for iid, old in conflicts[:5])
            return {
                "ok": False,
                "count": 0,
                "conflicts": conflicts,
                "error": (
                    f"Cảnh báo ghi đè: {len(conflicts)} ảnh đã có `specimen_id` khác ({sample}). "
                    "Hãy tích chọn **Xác nhận ghi đè specimen_id** nếu muốn thay đổi."
                ),
            }
        mask = (self.df["session_id"] == session_id) & (self.df["image_id"].isin(image_ids))
        count = int(mask.sum())
        if count > 0:
            touched_ids = self.df.loc[mask, "image_id"].tolist()
            before_map = {
                str(r["image_id"]): str(r["specimen_id"])
                for _, r in self.df.loc[mask, ["image_id", "specimen_id"]].iterrows()
            }
            before_reviewed_at = {
                str(r["image_id"]): str(r["reviewed_at"])
                for _, r in self.df.loc[mask, ["image_id", "reviewed_at"]].iterrows()
            }

            def _restore_memory() -> None:
                for iid, old_sp in before_map.items():
                    self.df.loc[self.df["image_id"] == iid, "specimen_id"] = old_sp
                for iid, old_ts in before_reviewed_at.items():
                    self.df.loc[self.df["image_id"] == iid, "reviewed_at"] = old_ts

            self.df.loc[mask, "specimen_id"] = target_id
            self.df.loc[mask, "reviewed_at"] = _now_iso()
            try:
                self._persist_annotation_rows(touched_ids)
            except Exception as exc:
                _restore_memory()
                return {
                    "ok": False,
                    "count": 0,
                    "rolled_back": True,
                    "conflicts": conflicts,
                    "error": f"Lỗi khi lưu dữ liệu (đã hoàn tác bộ nhớ, dữ liệu cũ được giữ nguyên): {exc}",
                }
            try:
                self._log_event(
                    "session_specimen_group",
                    {
                        "session_id": session_id,
                        "image_ids": list(before_map.keys()),
                        "before_specimen_ids": before_map,
                        "specimen_id": target_id,
                        "overwrite": bool(conflicts),
                        "status": status,
                    },
                )
            except Exception as log_exc:
                # Attempt full transaction rollback (memory + persisted CSV)
                _restore_memory()
                try:
                    self._persist_annotation_rows(touched_ids)
                except Exception as rb_exc:
                    # Rollback failed; restore in-memory to match persisted disk state and warn explicitly
                    self.df.loc[mask, "specimen_id"] = target_id
                    return {
                        "ok": False,
                        "count": count,
                        "rolled_back": False,
                        "partial_commit": True,
                        "conflicts": conflicts,
                        "error": (
                            f"Cảnh báo nghiêm trọng: tệp dữ liệu đã lưu `specimen_id={target_id}` nhưng ghi lịch sử thất bại "
                            f"({log_exc}) và không thể tự hoàn tác ({rb_exc}). Vui lòng kiểm tra lại manifest và lịch sử."
                        ),
                    }
                return {
                    "ok": False,
                    "count": 0,
                    "rolled_back": True,
                    "partial_commit": False,
                    "conflicts": conflicts,
                    "error": (
                        f"Lỗi khi ghi lịch sử ({log_exc}). Đã hoàn tác cả bộ nhớ và tệp dữ liệu về trạng thái trước đó."
                    ),
                }
        return {"ok": True, "count": count, "specimen_id": target_id, "conflicts": conflicts, "error": ""}

    def mark_session_reviewed(self, session_id: str, status: str = "REPRESENTATIVE_CHECKED") -> None:
        mask = self.df["session_id"] == session_id
        self.df.loc[mask, "session_review_status"] = status
        if session_id in self.sess_df["session_id"].values:
            self.sess_df.loc[self.sess_df["session_id"] == session_id, "session_review_status"] = status
        self._persist_session_row(session_id, status)
        self._log_event("session_review", {"session_id": session_id, "status": status})

    # -------------------- Tab 3: Similarity Queue --------------------
    def get_similarity_queue(self, include_out_of_scope: bool = False, only_pending: bool = True) -> pd.DataFrame:
        qdf = self.queue_df.copy()
        if not include_out_of_scope and "scope_status" in qdf.columns:
            qdf = qdf[qdf["scope_status"] == SCOPE_IN]
        if self.only_assigned and self.has_assignments():
            allowed = pd.Series(False, index=qdf.index)
            if self.assignments["disease_label"]:
                if "label_a" in qdf.columns:
                    allowed |= qdf["label_a"].isin(self.assignments["disease_label"])
                if "label_b" in qdf.columns:
                    allowed |= qdf["label_b"].isin(self.assignments["disease_label"])
            if self.assignments["session_id"]:
                if "session_a" in qdf.columns:
                    allowed |= qdf["session_a"].isin(self.assignments["session_id"])
                if "session_b" in qdf.columns:
                    allowed |= qdf["session_b"].isin(self.assignments["session_id"])
            if self.assignments["image_id"]:
                if "image_id_a" in qdf.columns:
                    allowed |= qdf["image_id_a"].isin(self.assignments["image_id"])
                if "image_id_b" in qdf.columns:
                    allowed |= qdf["image_id_b"].isin(self.assignments["image_id"])
            qdf = qdf[allowed]
        if only_pending and "decision" in qdf.columns:
            qdf = qdf[qdf["decision"].isin(["", "PENDING", "UNCERTAIN"])]
        return qdf

    def save_similarity_decision(self, queue_id: str, decision: str, note: str = "") -> None:
        id_col = getattr(self, "queue_id_col", "queue_id" if "queue_id" in self.queue_df.columns else "pair_id")
        note_col = getattr(self, "queue_note_col", "notes" if "notes" in self.queue_df.columns else "label_note")
        mask = self.queue_df[id_col].astype(str) == str(queue_id)
        if not mask.any():
            raise KeyError(f"Không tìm thấy {id_col}: {queue_id}")
        self.queue_df.loc[mask, "decision"] = decision
        self.queue_df.loc[mask, note_col] = str(note).strip()
        self.queue_df.loc[mask, "reviewed_at"] = _now_iso()
        self._persist_similarity_row(str(queue_id), decision, str(note).strip())
        self._log_event("similarity_review", {id_col: queue_id, "decision": decision, "notes": str(note).strip()})

    # -------------------- Tab 4: Symptom & Label Annotation --------------------
    def get_annotation_candidates(
        self,
        cls_filter: str = "Tất cả (5 lớp IN_SCOPE)",
        session_filter: str = "Tất cả",
        label_status_filter: str = "Ưu tiên NEEDS_REVIEW trước",
        search_text: str = "",
    ) -> list[str]:
        sub = self.in_scope_df()
        if cls_filter in IN_SCOPE_CLASSES:
            sub = sub[sub["source_label"] == cls_filter]
        if session_filter and session_filter != "Tất cả":
            sub = sub[sub["session_id"] == session_filter]

        q = str(search_text).strip().lower()
        if q:
            sub = sub[
                sub["image_id"].str.lower().str.contains(q, regex=False)
                | sub["image_path"].str.lower().str.contains(q, regex=False)
                | sub["candidate_specimen_id"].str.lower().str.contains(q, regex=False)
            ]

        if label_status_filter == "Ưu tiên NEEDS_REVIEW trước":
            sub["_prio"] = sub["label_review_status"].map(lambda s: 0 if s == "NEEDS_REVIEW" else 1)
            sub = sub.sort_values(["_prio", "image_id"]).drop(columns=["_prio"])
        elif label_status_filter in LABEL_REVIEW_CHOICES:
            sub = sub[sub["label_review_status"] == label_status_filter]

        return sub["image_id"].tolist()

    def get_image_record(self, image_id: str) -> dict[str, str]:
        rows = self.df[self.df["image_id"] == image_id]
        if rows.empty:
            raise KeyError(f"Không tìm thấy image_id: {image_id}")
        return {k: str(v) for k, v in rows.iloc[0].to_dict().items()}

    def save_annotation(
        self,
        image_id: str,
        proposed_label: str,
        observed_symptoms: list[str],
        leaf_side: str,
        symptom_visibility: str,
        quality_review_status: str,
        label_review_status: str,
        training_eligible: str,
        exclusion_reason: str,
        review_note: str,
    ) -> dict[str, str]:
        idx_list = self.df.index[self.df["image_id"] == image_id].tolist()
        if not idx_list:
            raise KeyError(f"Không tìm thấy image_id: {image_id}")
        idx = idx_list[0]
        if self.df.at[idx, "scope_status"] == SCOPE_OUT:
            raise ValueError("Ảnh OUT_OF_SCOPE không thuộc phạm vi gán nhãn huấn luyện 5 lớp.")

        fields = [
            "proposed_label",
            "observed_symptoms",
            "leaf_side",
            "symptom_visibility",
            "quality_review_status",
            "label_review_status",
            "training_eligible",
            "exclusion_reason",
            "review_note",
            "reviewed_at",
        ]
        before = {k: str(self.df.at[idx, k]) for k in fields}
        self.undo_stack.append({"type": "single", "image_id": image_id, "before": before})

        self.df.at[idx, "proposed_label"] = str(proposed_label).strip()
        self.df.at[idx, "observed_symptoms"] = "; ".join(observed_symptoms) if observed_symptoms else ""
        self.df.at[idx, "leaf_side"] = leaf_side
        self.df.at[idx, "symptom_visibility"] = symptom_visibility
        self.df.at[idx, "quality_review_status"] = quality_review_status
        self.df.at[idx, "label_review_status"] = label_review_status
        self.df.at[idx, "training_eligible"] = "NO" if quality_review_status == "EXCLUDE" else training_eligible
        self.df.at[idx, "exclusion_reason"] = str(exclusion_reason).strip()
        self.df.at[idx, "review_note"] = str(review_note).strip()
        self.df.at[idx, "reviewed_at"] = _now_iso()

        self._persist_annotation_rows([image_id])
        after = {k: str(self.df.at[idx, k]) for k in fields}
        self._log_event("annotation_save", {"image_id": image_id, "before": before, "after": after})
        return after

    def batch_annotate_specimen_group(
        self,
        candidate_specimen_id: str,
        proposed_label: str,
        observed_symptoms: list[str],
        leaf_side: str,
        symptom_visibility: str,
        label_review_status: str,
        training_eligible: str,
        review_note: str,
    ) -> int:
        mask = (self.df["scope_status"] == SCOPE_IN) & (self.df["candidate_specimen_id"] == candidate_specimen_id)
        if not mask.any():
            return 0
        indices = self.df.index[mask].tolist()
        snapshot = []
        fields = [
            "proposed_label",
            "observed_symptoms",
            "leaf_side",
            "symptom_visibility",
            "label_review_status",
            "training_eligible",
            "review_note",
            "reviewed_at",
        ]
        for idx in indices:
            snapshot.append((str(self.df.at[idx, "image_id"]), {k: str(self.df.at[idx, k]) for k in fields}))
        self.undo_stack.append({"type": "batch", "snapshot": snapshot})

        ts = _now_iso()
        for idx in indices:
            self.df.at[idx, "proposed_label"] = str(proposed_label).strip()
            self.df.at[idx, "observed_symptoms"] = "; ".join(observed_symptoms) if observed_symptoms else ""
            self.df.at[idx, "leaf_side"] = leaf_side
            self.df.at[idx, "symptom_visibility"] = symptom_visibility
            self.df.at[idx, "label_review_status"] = label_review_status
            if self.df.at[idx, "quality_review_status"] != "EXCLUDE":
                self.df.at[idx, "training_eligible"] = training_eligible
            self.df.at[idx, "review_note"] = str(review_note).strip()
            self.df.at[idx, "reviewed_at"] = ts

        self._persist_annotation_rows([str(self.df.at[i, "image_id"]) for i in indices])
        self._log_event(
            "annotation_batch",
            {"candidate_specimen_id": candidate_specimen_id, "count": len(indices)},
        )
        return len(indices)

    def undo_last(self) -> str:
        if not self.undo_stack:
            return "Không có thao tác nào để hoàn tác."
        op = self.undo_stack.pop()
        if op["type"] == "single":
            img_id = op["image_id"]
            idx_list = self.df.index[self.df["image_id"] == img_id].tolist()
            if idx_list:
                idx = idx_list[0]
                for k, v in op["before"].items():
                    self.df.at[idx, k] = v
                self._persist_annotation_rows([img_id])
                self._log_event("undo_single", {"image_id": img_id})
                return f"Đã hoàn tác thay đổi cho {img_id}."
        elif op["type"] == "batch":
            touched: list[str] = []
            for img_id, before in op["snapshot"]:
                idx_list = self.df.index[self.df["image_id"] == img_id].tolist()
                if idx_list:
                    idx = idx_list[0]
                    for k, v in before.items():
                        self.df.at[idx, k] = v
                    touched.append(img_id)
            self._persist_annotation_rows(touched)
            self._log_event("undo_batch", {"count": len(op["snapshot"])})
            return f"Đã hoàn tác thao tác hàng loạt ({len(op['snapshot'])} ảnh)."
        return "Không thể hoàn tác."

    # -------------------- Tab 5: Overview --------------------
    def get_overview_stats(self) -> tuple[str, pd.DataFrame]:
        in_df = self.in_scope_df()
        out_df = self.df[self.df["scope_status"] == SCOPE_OUT]
        sess_in = self.get_sessions(include_out_of_scope=False)
        sess_checked = int((sess_in["session_review_status"] == "REPRESENTATIVE_CHECKED").sum()) if len(sess_in) else 0

        q_counts = in_df["quality_review_status"].value_counts().to_dict()
        l_counts = in_df["label_review_status"].value_counts().to_dict()
        e_counts = in_df["training_eligible"].value_counts().to_dict()
        sym_filled = int((in_df["observed_symptoms"].str.strip() != "").sum())
        side_filled = int((in_df["leaf_side"].isin(["UPPER", "LOWER"])).sum())

        md = "\n".join([
            "### Tổng quan dữ liệu BDLitchi (Phạm vi 5 lớp — Giai đoạn 3.1)",
            f"- **Tổng bản ghi trong manifest**: `{len(self.df)}` (giữ nguyên toàn bộ 6.311 bản ghi)",
            f"- **Trong phạm vi huấn luyện (`IN_SCOPE`, 5 lớp)**: `{len(in_df)}` ảnh | **Ngoài phạm vi (`OUT_OF_SCOPE` - Yellow Mosaic Virus)**: `{len(out_df)}` ảnh",
            f"- **Phiên chụp `IN_SCOPE`**: `{sess_checked} / {len(sess_in)}` phiên đã kiểm tra mẫu đại diện",
            f"- **Kiểm duyệt chất lượng (`IN_SCOPE`)**: `MANUAL_KEEP={q_counts.get('MANUAL_KEEP', 0)}`, `AUTO_PASSED={q_counts.get('AUTO_PASSED', 0)}`, `NEEDS_REVIEW={q_counts.get('NEEDS_REVIEW', 0)}`, `EXCLUDE={q_counts.get('EXCLUDE', 0)}`",
            f"- **Trạng thái nhãn (`IN_SCOPE`)**: `SOURCE_ACCEPTED={l_counts.get('SOURCE_ACCEPTED', 0)}`, `VERIFIED={l_counts.get('VERIFIED', 0)}`, `NEEDS_REVIEW={l_counts.get('NEEDS_REVIEW', 0)}`, `UNCERTAIN={l_counts.get('UNCERTAIN', 0)}`, `EXCLUDED={l_counts.get('EXCLUDED', 0)}`",
            f"- **Gán nhãn chi tiết (`IN_SCOPE`)**: Đã ghi triệu chứng: `{sym_filled}` | Đã xác định mặt lá (UPPER/LOWER): `{side_filled}` | `training_eligible`: `YES={e_counts.get('YES', 0)}`, `PENDING={e_counts.get('PENDING', 0)}`, `NO={e_counts.get('NO', 0)}`",
        ])

        rows = []
        for cls in RAW_CLASSES:
            c_df = self.df[self.df["source_label"] == cls]
            rows.append({
                "Lớp bệnh": f"{cls} ({CLASSES_VI.get(cls, cls)})",
                "Phạm vi": SCOPE_IN if cls in IN_SCOPE_CLASSES else SCOPE_OUT,
                "Tổng ảnh": len(c_df),
                "MANUAL_KEEP": int((c_df["quality_review_status"] == "MANUAL_KEEP").sum()),
                "AUTO_PASSED": int((c_df["quality_review_status"] == "AUTO_PASSED").sum()),
                "EXCLUDE": int((c_df["quality_review_status"] == "EXCLUDE").sum()),
                "VERIFIED": int((c_df["label_review_status"] == "VERIFIED").sum()),
                "NEEDS_REVIEW": int((c_df["label_review_status"] == "NEEDS_REVIEW").sum()),
                "Có triệu chứng": int((c_df["observed_symptoms"].str.strip() != "").sum()),
                "Eligible YES": int((c_df["training_eligible"] == "YES").sum()),
            })
        return md, pd.DataFrame(rows)


def build_app(ws: ReviewWorkspace | None = None) -> gr.Blocks:
    ws = ws or ReviewWorkspace()

    with gr.Blocks(title="BDLitchi Stage 3.1 — Kiểm duyệt & Gán nhãn (5 lớp)") as demo:
        raw_ok, raw_msg = ws.check_raw_data_status()
        gr.Markdown(
            "# Công cụ Kiểm duyệt & Gán nhãn BDLitchi (Giai đoạn 3.1 — 5 lớp IN_SCOPE)\n"
            "Giữ nguyên 6.311 bản ghi trong `manifest.csv` làm dữ liệu tham chiếu. "
            "`Yellow Mosaic Virus` (1.074 ảnh) được đánh dấu `OUT_OF_SCOPE` (`training_eligible=NO`)."
        )
        if not raw_ok:
            gr.Markdown(f"> **⚠️ {raw_msg}**")
        with gr.Row():
            rev_id_box = gr.Textbox(
                value=ws.reviewer_id or "",
                label="Reviewer ID (lưu riêng tại data/reviews/<reviewer_id>/)",
                placeholder="VD: member_1, member_2, member_3",
            )
            only_assigned_cb = gr.Checkbox(
                value=ws.only_assigned,
                label="Chỉ hiển thị mục được phân công (nếu có assignments.csv)",
            )
            rev_apply_btn = gr.Button("Áp dụng reviewer", variant="secondary")
        rev_status_md = gr.Markdown(
            f"Đang lưu kết quả cho: **`{ws.reviewer_id}`** (`data/reviews/{ws.reviewer_id}/`)"
            if ws.reviewer_id
            else "Chế độ mặc định (chưa nhập `reviewer_id` — khuyến nghị nhập `reviewer_id` để không ghi đè dữ liệu tham chiếu)."
        )

        def _apply_reviewer(rid_raw: str, only_asg: bool):
            rid = ws.set_reviewer(rid_raw, only_assigned=only_asg)
            if not rid:
                return "Chưa đặt `reviewer_id` hợp lệ (chỉ dùng chữ cái, số, `_`, `-`)."
            asg_note = f" | Phân công: `{sum(len(v) for v in ws.assignments.values())}` mục" if ws.has_assignments() else " | Chưa có phân công riêng (hiển thị toàn bộ 5 lớp `IN_SCOPE`)"
            return f"Đang lưu riêng cho **`{rid}`** tại `data/reviews/{rid}/`{asg_note}. Bấm **Tải lại danh sách** ở các tab để áp dụng."

        rev_apply_btn.click(_apply_reviewer, [rev_id_box, only_assigned_cb], [rev_status_md])

        # =====================================================================
        # TAB 1: KIỂM DUYỆT CHẤT LƯỢNG
        # =====================================================================
        with gr.Tab("1. Kiểm duyệt chất lượng"):
            with gr.Row():
                t1_cls = gr.Dropdown(
                    choices=["Tất cả (5 lớp IN_SCOPE)"] + IN_SCOPE_CLASSES,
                    value="Tất cả (5 lớp IN_SCOPE)",
                    label="Lớp bệnh (5 lớp IN_SCOPE)",
                )
                t1_mode = gr.Dropdown(
                    choices=[
                        "Lấy mẫu ngẫu nhiên theo lớp (seed=42)",
                        "Có cảnh báo (NEEDS_REVIEW / quality_flag)",
                        "Chưa kiểm duyệt thủ công (AUTO_PASSED / NEEDS_REVIEW)",
                        "Đã kiểm duyệt thủ công (MANUAL_KEEP / EXCLUDE)",
                        "Tất cả IN_SCOPE",
                    ],
                    value="Lấy mẫu ngẫu nhiên theo lớp (seed=42)",
                    label="Bộ lọc kiểm duyệt",
                )
                t1_n = gr.Number(value=50, minimum=1, maximum=1200, precision=0, label="Số mẫu / lớp (seed=42)")
                t1_search = gr.Textbox(label="Tìm image_id hoặc filename", placeholder="VD: BDL_0001")
                t1_load_btn = gr.Button("Tải danh sách", variant="primary")

            t1_ids_state = gr.State([])
            t1_idx_state = gr.State(0)

            with gr.Row():
                t1_prev_btn = gr.Button("⬅ Ảnh trước")
                t1_pos_md = gr.Markdown("Chưa tải danh sách")
                t1_next_btn = gr.Button("Ảnh tiếp theo ➡")

            with gr.Row():
                t1_img = gr.Image(label="Ảnh gốc (kích thước lớn)", height=480)
                with gr.Column():
                    t1_meta = gr.Markdown()
                    t1_status = gr.Radio(
                        choices=["MANUAL_KEEP", "EXCLUDE", "NEEDS_REVIEW"],
                        value=None,
                        label="Quyết định chất lượng (phân biệt MANUAL_KEEP với AUTO_PASSED)",
                    )
                    t1_reason = gr.Textbox(label="Lý do loại (nếu EXCLUDE)", placeholder="VD: BLURRY / OCCLUDED / NON_LEAF")
                    t1_note = gr.Textbox(label="Ghi chú kiểm duyệt")
                    with gr.Row():
                        t1_save_btn = gr.Button("Lưu", variant="secondary")
                        t1_save_next_btn = gr.Button("Lưu & Ảnh tiếp theo", variant="primary")
                    t1_msg = gr.Markdown()

            def _t1_render(ids: list[str], idx: int):
                if not ids:
                    return None, "Danh sách trống (0 ảnh)", "Không có ảnh phù hợp bộ lọc.", None, "", "", 0, ""
                idx = max(0, min(idx, len(ids) - 1))
                img_id = ids[idx]
                rec = ws.get_image_record(img_id)
                rgb, _, err_msg = _load_orig_and_crop(rec["image_path"], ws.root)
                warn = ws.quality_warnings.get(img_id, "Không có cảnh báo tự động")
                meta = (
                    f"- **image_id**: `{img_id}`\n"
                    f"- **File**: `{rec['image_path']}`\n"
                    f"- **source_label**: `{rec['source_label']}` | **session_id**: `{rec['session_id']}`\n"
                    f"- **quality_review_status**: `{rec['quality_review_status']}` | **training_eligible**: `{rec['training_eligible']}`\n"
                    f"- **Cảnh báo kiểm toán**: `{warn}`"
                )
                cur_st = rec["quality_review_status"] if rec["quality_review_status"] in ["MANUAL_KEEP", "EXCLUDE", "NEEDS_REVIEW"] else None
                return rgb, f"Ảnh **{idx + 1} / {len(ids)}** (`{img_id}`)", meta, cur_st, rec["exclusion_reason"], rec["review_note"], idx, (err_msg or "")

            def _t1_load(cls_f, mode, n_val, q):
                ids = ws.get_quality_candidates(cls_f, mode, int(n_val or 50), q)
                rgb, pos, meta, st, rsn, note, idx, err_msg = _t1_render(ids, 0)
                return ids, idx, rgb, pos, meta, st, rsn, note, err_msg

            def _t1_step(ids, idx, delta):
                rgb, pos, meta, st, rsn, note, nidx, err_msg = _t1_render(ids, idx + delta)
                return nidx, rgb, pos, meta, st, rsn, note, err_msg

            def _t1_save(ids, idx, st, rsn, note, advance: bool):
                if not ids:
                    return idx, None, "Danh sách trống", "", st, rsn, note, "Không có ảnh để lưu."
                if st not in ["MANUAL_KEEP", "EXCLUDE", "NEEDS_REVIEW"]:
                    rgb, pos, meta, cur_st, cur_rsn, cur_note, cur_idx, err_msg = _t1_render(ids, idx)
                    return cur_idx, rgb, pos, meta, cur_st, cur_rsn, cur_note, err_msg or "Vui lòng chọn quyết định chất lượng (`MANUAL_KEEP` / `EXCLUDE` / `NEEDS_REVIEW`) trước khi lưu."
                img_id = ids[idx]
                ws.save_quality_decision(img_id, st, rsn, note)
                msg = f"Đã lưu `{img_id}` -> `{st}` lúc {_now_iso()}"
                next_idx = idx + 1 if (advance and idx + 1 < len(ids)) else idx
                rgb, pos, meta, nst, nrsn, nnote, nidx, err_msg = _t1_render(ids, next_idx)
                final_msg = f"{msg}\n\n{err_msg}" if err_msg else msg
                return nidx, rgb, pos, meta, nst, nrsn, nnote, final_msg

            t1_load_btn.click(
                _t1_load,
                [t1_cls, t1_mode, t1_n, t1_search],
                [t1_ids_state, t1_idx_state, t1_img, t1_pos_md, t1_meta, t1_status, t1_reason, t1_note, t1_msg],
            )
            t1_prev_btn.click(
                lambda ids, idx: _t1_step(ids, idx, -1),
                [t1_ids_state, t1_idx_state],
                [t1_idx_state, t1_img, t1_pos_md, t1_meta, t1_status, t1_reason, t1_note, t1_msg],
            )
            t1_next_btn.click(
                lambda ids, idx: _t1_step(ids, idx, 1),
                [t1_ids_state, t1_idx_state],
                [t1_idx_state, t1_img, t1_pos_md, t1_meta, t1_status, t1_reason, t1_note, t1_msg],
            )
            t1_save_btn.click(
                lambda ids, idx, st, rsn, note: _t1_save(ids, idx, st, rsn, note, False),
                [t1_ids_state, t1_idx_state, t1_status, t1_reason, t1_note],
                [t1_idx_state, t1_img, t1_pos_md, t1_meta, t1_status, t1_reason, t1_note, t1_msg],
            )
            t1_save_next_btn.click(
                lambda ids, idx, st, rsn, note: _t1_save(ids, idx, st, rsn, note, True),
                [t1_ids_state, t1_idx_state, t1_status, t1_reason, t1_note],
                [t1_idx_state, t1_img, t1_pos_md, t1_meta, t1_status, t1_reason, t1_note, t1_msg],
            )

        # =====================================================================
        # TAB 2: KIỂM DUYỆT PHIÊN CHỤP & QUẢN LÝ SPECIMEN_ID (50 PHIÊN IN_SCOPE)
        # =====================================================================
        with gr.Tab("2. Kiểm duyệt phiên chụp"):
            def _format_session_progress() -> str:
                prog = ws.get_session_progress()
                cls_parts = [f"{CLASSES_VI.get(c, c)}: **{d}/{t}**" for c, (d, t) in prog["per_class"].items()]
                return (
                    f"### Tiến độ kiểm duyệt phiên: **{prog['checked']} / {prog['total']}** phiên `REPRESENTATIVE_CHECKED` "
                    f"(chưa duyệt: **{prog['pending']}**)\n"
                    + " | ".join(cls_parts)
                )

            t2_progress_md = gr.Markdown(_format_session_progress())

            with gr.Row():
                t2_cls = gr.Dropdown(
                    choices=["Tất cả (5 lớp IN_SCOPE)"] + IN_SCOPE_CLASSES,
                    value="Tất cả (5 lớp IN_SCOPE)",
                    label="Lớp bệnh (mặc định 50 phiên IN_SCOPE)",
                )
                t2_sess = gr.Dropdown(
                    choices=ws.get_sessions()["session_id"].tolist(),
                    value=ws.get_sessions()["session_id"].tolist()[0] if len(ws.get_sessions()) else None,
                    label="Chọn session_id",
                )
                t2_expand = gr.Checkbox(value=False, label="Mở rộng toàn bộ ảnh trong phiên")
                t2_load_btn = gr.Button("Tải phiên", variant="primary")
            with gr.Row():
                t2_prev_sess_btn = gr.Button("⬅ Phiên trước")
                t2_next_pending_btn = gr.Button("Phiên tiếp theo chưa kiểm duyệt ➡", variant="secondary")

            t2_info = gr.Markdown()
            t2_gallery = gr.Gallery(
                label="Ảnh trong phiên (hiển thị image_id | specimen_id | candidate_specimen_id)",
                columns=4,
                height=420,
            )

            with gr.Row():
                t2_img_select = gr.Dropdown(choices=[], label="Chọn image_id để so sánh Gốc vs Crop")
                t2_orig = gr.Image(label="Ảnh gốc", height=320)
                t2_crop = gr.Image(label="Ảnh crop vùng lá", height=320)

            _init_sess_list = ws.get_sessions()["session_id"].tolist()
            _init_sess_id = _init_sess_list[0] if _init_sess_list else None
            _init_cls = (
                str(ws.df.loc[ws.df["session_id"] == _init_sess_id, "source_label"].iloc[0])
                if _init_sess_id and len(ws.df.loc[ws.df["session_id"] == _init_sess_id])
                else ""
            )
            _init_existing_specs = ws.get_existing_specimens_for_class(_init_cls) if _init_cls else []
            _init_next_spec = ws.suggest_next_specimen_id(_init_cls) if _init_cls else ""
            _init_lib_df = ws.get_specimen_library()
            _init_lib_choices = _init_lib_df["specimen_id"].tolist() if len(_init_lib_df) else []

            with gr.Row():
                t2_group_imgs = gr.CheckboxGroup(choices=[], label="Chọn các ảnh cùng một chiếc lá vật lý (nếu đủ căn cứ)")
                with gr.Column():
                    t2_spec_id = gr.Textbox(
                        value=_init_next_spec,
                        label="specimen_id (tự động đề xuất mã mới tiếp theo theo lớp)",
                        placeholder="VD: SPEC_BS_005",
                    )
                    t2_existing_spec_dd = gr.Dropdown(
                        choices=_init_existing_specs,
                        value=None,
                        visible=True,
                        interactive=True,
                        label="Chọn specimen_id đã xác nhận cùng lớp",
                    )
                    t2_overwrite_cb = gr.Checkbox(
                        value=False,
                        label="Xác nhận ghi đè nếu ảnh đã có specimen_id khác",
                    )
                    t2_spec_btn = gr.Button("Xác nhận cùng mẫu lá (cập nhật specimen_id)")
                    t2_sess_done_btn = gr.Button("Đánh dấu phiên đã kiểm tra mẫu đại diện", variant="primary")
                    t2_msg = gr.Markdown()

            gr.Markdown("---\n### Thư viện mẫu lá đã xác nhận")
            with gr.Row():
                t2_lib_cls = gr.Dropdown(
                    choices=["Tất cả (5 lớp IN_SCOPE)"] + IN_SCOPE_CLASSES,
                    value="Tất cả (5 lớp IN_SCOPE)",
                    label="Lọc theo lớp",
                )
                t2_lib_sess = gr.Dropdown(
                    choices=["Tất cả"] + _init_sess_list,
                    value="Tất cả",
                    label="Lọc theo phiên",
                )
                t2_lib_search = gr.Textbox(label="Tìm specimen_id hoặc image_id", placeholder="VD: SPEC_BS_001")
                t2_lib_refresh_btn = gr.Button("Làm mới thư viện")
            t2_lib_table = gr.Dataframe(
                value=_init_lib_df,
                interactive=False,
                label="Danh sách mẫu lá đã xác nhận",
            )
            with gr.Row():
                t2_lib_pick = gr.Dropdown(
                    choices=_init_lib_choices,
                    value=_init_lib_choices[0] if _init_lib_choices else None,
                    interactive=True,
                    label="Chọn specimen_id để xem toàn bộ ảnh",
                )
                t2_lib_open_btn = gr.Button("Mở toàn bộ ảnh thuộc mẫu")
            t2_lib_gallery = gr.Gallery(label="Ảnh thuộc mẫu lá đã chọn", columns=5, height=260)

            def _t2_filter_sessions(cls_f):
                s_list = ws.get_sessions(cls_f)["session_id"].tolist()
                return gr.update(choices=s_list, value=s_list[0] if s_list else None)

            def _t2_lib_refresh(cls_f, sess_f, q, preferred_spec: str | None = None):
                ldf = ws.get_specimen_library(cls_f, sess_f, q)
                spec_choices = ldf["specimen_id"].tolist() if len(ldf) else []
                selected = preferred_spec if (preferred_spec and preferred_spec in spec_choices) else (spec_choices[0] if spec_choices else None)
                gal = _t2_open_specimen_gallery(selected) if selected else []
                return ldf, gr.update(choices=spec_choices, value=selected, visible=True, interactive=True), gal

            def _t2_open_specimen_gallery(spec_id):
                if not spec_id:
                    return []
                sub = ws.get_specimen_images(spec_id)
                out = []
                for _, r in sub.iterrows():
                    p = _resolve_path(r["image_path"], ws.root)
                    if p.exists():
                        out.append((str(p), f"{r['image_id']} | {r['session_id']} | {r['specimen_id']}"))
                return out

            def _t2_load_session(sess_id, expand_all):
                prog_md = _format_session_progress()
                if not sess_id:
                    return prog_md, "Chưa chọn phiên.", [], gr.update(choices=[], value=None), gr.update(choices=[], value=[]), "", gr.update(choices=[], value=None), ""
                full = ws.df[ws.df["session_id"] == sess_id].copy()
                shown = full if expand_all else ws.get_session_representative_images(sess_id, 12)
                items = []
                errors = []
                for _, r in shown.iterrows():
                    p = _resolve_path(r["image_path"], ws.root)
                    if not p.exists():
                        errors.append(f"Thiếu tệp `{p}`")
                        continue
                    sp = str(r.get("specimen_id", "")).strip()
                    sp_tag = f"✅ {sp}" if sp else "⬜ CHƯA GÁN"
                    items.append((str(p), f"{r['image_id']} | {sp_tag} | {r['candidate_specimen_id']}"))
                cls_name = str(full["source_label"].iloc[0]) if len(full) else ""
                sess_row = ws.sess_df[ws.sess_df["session_id"] == sess_id]
                sess_status = str(sess_row["session_review_status"].iloc[0]) if len(sess_row) else "PENDING"
                n_cand = full["candidate_specimen_id"].nunique()
                n_confirmed = int((full["specimen_id"].astype(str).str.strip() != "").sum())
                t_min = full["capture_time"].min() if "capture_time" in full.columns else ""
                t_max = full["capture_time"].max() if "capture_time" in full.columns else ""
                info = (
                    f"- **Phiên**: `{sess_id}` (`{sess_status}`) | **Lớp**: `{cls_name}`\n"
                    f"- **Tổng ảnh**: `{len(full)}` | **Đã gán specimen_id**: `{n_confirmed}` | **Số nhóm ứng viên**: `{n_cand}` | **Thời gian**: `{t_min}` -> `{t_max}`\n"
                    f"- *Lưu ý: Không bắt buộc xác định `specimen_id` cho mọi ảnh mới được hoàn thành kiểm tra mẫu đại diện.*"
                )
                id_choices = full["image_id"].tolist()
                next_spec = ws.suggest_next_specimen_id(cls_name) if cls_name else ""
                existing_specs = ws.get_existing_specimens_for_class(cls_name) if cls_name else []
                err_msg = f"Lỗi hiển thị {len(errors)} ảnh: " + "; ".join(errors[:3]) if errors else ""
                return (
                    prog_md,
                    info,
                    items,
                    gr.update(choices=id_choices, value=id_choices[0] if id_choices else None),
                    gr.update(choices=id_choices, value=[]),
                    next_spec,
                    gr.update(choices=existing_specs, value=None, visible=True, interactive=True),
                    err_msg,
                )

            def _t2_nav_prev(cls_f, cur_sess, expand_all):
                s_list = ws.get_sessions(cls_f)["session_id"].tolist()
                if not s_list:
                    return (gr.update(),) + _t2_load_session(cur_sess, expand_all)
                idx = s_list.index(cur_sess) if cur_sess in s_list else 0
                nxt = s_list[max(0, idx - 1)]
                return (gr.update(value=nxt),) + _t2_load_session(nxt, expand_all)

            def _t2_nav_next_pending(cls_f, cur_sess, expand_all):
                sdf = ws.get_sessions(cls_f)
                s_list = sdf["session_id"].tolist()
                if not s_list:
                    return (gr.update(),) + _t2_load_session(cur_sess, expand_all)
                pending = sdf[sdf["session_review_status"] != "REPRESENTATIVE_CHECKED"]["session_id"].tolist()
                if not pending:
                    res = _t2_load_session(cur_sess, expand_all)
                    return (gr.update(value=cur_sess),) + res[:-1] + ("Tất cả phiên trong bộ lọc đã được kiểm tra mẫu đại diện!",)
                start_idx = s_list.index(cur_sess) if cur_sess in s_list else -1
                nxt = None
                for i in range(start_idx + 1, len(s_list)):
                    if s_list[i] in pending:
                        nxt = s_list[i]
                        break
                if nxt is None:
                    nxt = pending[0]
                return (gr.update(value=nxt),) + _t2_load_session(nxt, expand_all)

            def _t2_confirm_spec(sess_id, imgs, sp, allow_ov, expand_all, lib_cls, lib_sess, lib_q):
                target_sp = str(sp or "").strip()
                res = ws.confirm_session_specimen(sess_id, imgs, target_sp, allow_overwrite=bool(allow_ov))
                ldf, lpick, lgal = _t2_lib_refresh(lib_cls, lib_sess, lib_q, preferred_spec=target_sp if res["ok"] else None)
                cls_rows = ws.df.loc[ws.df["session_id"] == sess_id, "source_label"] if sess_id else pd.Series([], dtype=str)
                cls_name = str(cls_rows.iloc[0]) if len(cls_rows) else ""
                existing_specs = ws.get_existing_specimens_for_class(cls_name) if cls_name else []
                existing_dd_update = gr.update(choices=existing_specs, value=None, visible=True, interactive=True)
                if not res["ok"]:
                    return gr.update(), gr.update(), gr.update(), gr.update(), gr.update(), gr.update(), existing_dd_update, res["error"], ldf, lpick, lgal, gr.update()
                prog_md, info, items, img_sel, grp_reset, next_spec, existing_dd, _ = _t2_load_session(sess_id, expand_all)
                msg = f"Đã lưu `specimen_id={target_sp}` cho **{res['count']}** ảnh. Mã mới tiếp theo: `{next_spec}`."
                return prog_md, info, items, img_sel, grp_reset, next_spec, existing_dd, msg, ldf, lpick, lgal, False

            def _t2_mark_done(sess_id, expand_all):
                ws.mark_session_reviewed(sess_id)
                prog_md, info, items, img_sel, grp_reset, next_spec, existing_dd, _ = _t2_load_session(sess_id, expand_all)
                return prog_md, info, items, img_sel, grp_reset, next_spec, existing_dd, f"Đã đánh dấu phiên `{sess_id}` là `REPRESENTATIVE_CHECKED`."

            def _t2_preview_one(img_id):
                if not img_id:
                    return None, None, ""
                rec = ws.get_image_record(img_id)
                rgb, crop, err_msg = _load_orig_and_crop(rec["image_path"], ws.root)
                return rgb, crop, (err_msg or "")

            def _t2_pick_existing_spec(val):
                # Only populate textbox; never auto-save or clear dropdown choices
                return str(val).strip() if val else gr.update()

            t2_load_outputs = [t2_progress_md, t2_info, t2_gallery, t2_img_select, t2_group_imgs, t2_spec_id, t2_existing_spec_dd, t2_msg]
            t2_cls.change(_t2_filter_sessions, [t2_cls], [t2_sess])
            t2_load_btn.click(_t2_load_session, [t2_sess, t2_expand], t2_load_outputs)
            t2_prev_sess_btn.click(_t2_nav_prev, [t2_cls, t2_sess, t2_expand], [t2_sess] + t2_load_outputs)
            t2_next_pending_btn.click(_t2_nav_next_pending, [t2_cls, t2_sess, t2_expand], [t2_sess] + t2_load_outputs)
            t2_img_select.change(_t2_preview_one, [t2_img_select], [t2_orig, t2_crop, t2_msg])
            t2_existing_spec_dd.change(_t2_pick_existing_spec, [t2_existing_spec_dd], [t2_spec_id])
            t2_spec_btn.click(
                _t2_confirm_spec,
                [t2_sess, t2_group_imgs, t2_spec_id, t2_overwrite_cb, t2_expand, t2_lib_cls, t2_lib_sess, t2_lib_search],
                t2_load_outputs + [t2_lib_table, t2_lib_pick, t2_lib_gallery, t2_overwrite_cb],
            )
            t2_sess_done_btn.click(_t2_mark_done, [t2_sess, t2_expand], t2_load_outputs)
            t2_lib_refresh_btn.click(_t2_lib_refresh, [t2_lib_cls, t2_lib_sess, t2_lib_search, t2_lib_pick], [t2_lib_table, t2_lib_pick, t2_lib_gallery])
            t2_lib_pick.change(_t2_open_specimen_gallery, [t2_lib_pick], [t2_lib_gallery])
            t2_lib_open_btn.click(_t2_open_specimen_gallery, [t2_lib_pick], [t2_lib_gallery])

        # =====================================================================
        # TAB 3: KIỂM DUYỆT ẢNH TƯƠNG ĐỒNG
        # =====================================================================
        with gr.Tab("3. Kiểm duyệt ảnh tương đồng") as tab3:
            with gr.Row():
                t3_only_pending = gr.Checkbox(value=True, label="Chỉ hiển thị cặp chưa chốt")
                t3_include_oos = gr.Checkbox(value=False, label="Hiển thị cả lịch sử OUT_OF_SCOPE")
                t3_load_btn = gr.Button("Tải hàng đợi", variant="primary")
            t3_idx_state = gr.State(0)
            t3_pairs_state = gr.State([])

            with gr.Row():
                t3_prev_btn = gr.Button("⬅ Cặp trước")
                t3_pos_md = gr.Markdown("Chưa tải hàng đợi")
                t3_next_btn = gr.Button("Cặp tiếp theo ➡")

            t3_meta = gr.Markdown()
            with gr.Row():
                t3_img_a = gr.Image(label="Ảnh A", height=380)
                t3_img_b = gr.Image(label="Ảnh B", height=380)

            with gr.Row():
                t3_decision = gr.Radio(choices=SIMILARITY_DECISIONS, value="UNCERTAIN", label="Quyết định tương đồng")
                t3_note = gr.Textbox(label="Ghi chú đối chiếu nhãn / mẫu lá")
                t3_save_btn = gr.Button("Lưu & Cặp tiếp theo", variant="primary")
            t3_msg = gr.Markdown()

            def _t3_render(pair_ids: list[str], idx: int):
                if not pair_ids:
                    return 0, "Hàng đợi trống (0 cặp)", "Không có cặp phù hợp.", None, None, "UNCERTAIN", "", ""
                id_col = ws.queue_id_col
                note_col = ws.queue_note_col
                idx = max(0, min(idx, len(pair_ids) - 1))
                pid = str(pair_ids[idx])
                rows = ws.queue_df[ws.queue_df[id_col].astype(str) == pid]
                if rows.empty:
                    return idx, f"Cặp **{idx + 1} / {len(pair_ids)}**", f"Không tìm thấy `{id_col}={pid}` trong hàng đợi.", None, None, "UNCERTAIN", "", f"Lỗi: không tìm thấy `{pid}`."
                row = rows.iloc[0]
                rec_a = ws.get_image_record(str(row["image_id_a"]))
                rec_b = ws.get_image_record(str(row["image_id_b"]))
                path_a = str(row.get("path_a", "")).strip() or rec_a["image_path"]
                path_b = str(row.get("path_b", "")).strip() or rec_b["image_path"]
                rgb_a, _, err_a = _load_orig_and_crop(path_a, ws.root)
                rgb_b, _, err_b = _load_orig_and_crop(path_b, ws.root)
                ph = row.get("phash_dist", row.get("phash_distance", "N/A"))
                ssim = row.get("ssim_score", row.get("ssim", "N/A"))
                prio = str(row.get("priority", "N/A"))
                lbl_acc = str(row.get("label_accuracy_decision", "PENDING"))
                meta = (
                    f"- **{id_col}**: `{pid}` | **Lý do kiểm duyệt**: `{prio}` | **pHash**: `{ph}` | **SSIM**: `{ssim}` | **Trạng thái**: `{row.get('decision', 'PENDING')}` | **Kiểm tra nhãn**: `{lbl_acc}`\n"
                    f"- **Ảnh A**: `{rec_a['image_id']}` | `{row.get('label_a') or rec_a['source_label']}` | `{row.get('session_a') or rec_a['session_id']}` | `{row.get('time_a') or rec_a['capture_time']}` (`{path_a}`)\n"
                    f"- **Ảnh B**: `{rec_b['image_id']}` | `{row.get('label_b') or rec_b['source_label']}` | `{row.get('session_b') or rec_b['session_id']}` | `{row.get('time_b') or rec_b['capture_time']}` (`{path_b}`)\n"
                    f"- *Mẹo: Copy `image_id` sang Tab 4 để kiểm tra crop và gán nhãn chi tiết.*"
                )
                cur_dec = row.get("decision", "UNCERTAIN")
                if cur_dec not in SIMILARITY_DECISIONS:
                    cur_dec = "UNCERTAIN"
                errs = [e for e in (err_a, err_b) if e]
                return idx, f"Cặp **{idx + 1} / {len(pair_ids)}** (`{pid}`)", meta, rgb_a, rgb_b, cur_dec, str(row.get(note_col, "")), ("\n\n".join(errs))

            def _t3_load(only_p, inc_oos):
                qdf = ws.get_similarity_queue(include_out_of_scope=inc_oos, only_pending=only_p)
                id_col = ws.queue_id_col
                pids = qdf[id_col].astype(str).tolist() if id_col in qdf.columns else []
                idx, pos, meta, a, b, dec, note, err_msg = _t3_render(pids, 0)
                return pids, idx, pos, meta, a, b, dec, note, err_msg

            def _t3_save(pids, idx, dec, note):
                if not pids:
                    return idx, "Hàng đợi trống", "", None, None, dec, note, "Không có cặp để lưu."
                pid = pids[idx]
                ws.save_similarity_decision(pid, dec, note)
                next_idx = idx + 1 if idx + 1 < len(pids) else idx
                nidx, pos, meta, a, b, ndec, nnote, err_msg = _t3_render(pids, next_idx)
                msg = f"Đã lưu cặp `{pid}` -> `{dec}`."
                if err_msg:
                    msg = f"{msg}\n\n{err_msg}"
                return nidx, pos, meta, a, b, ndec, nnote, msg

            t3_load_btn.click(
                _t3_load,
                [t3_only_pending, t3_include_oos],
                [t3_pairs_state, t3_idx_state, t3_pos_md, t3_meta, t3_img_a, t3_img_b, t3_decision, t3_note, t3_msg],
            )
            t3_prev_btn.click(
                lambda pids, idx: _t3_render(pids, idx - 1),
                [t3_pairs_state, t3_idx_state],
                [t3_idx_state, t3_pos_md, t3_meta, t3_img_a, t3_img_b, t3_decision, t3_note, t3_msg],
            )
            t3_next_btn.click(
                lambda pids, idx: _t3_render(pids, idx + 1),
                [t3_pairs_state, t3_idx_state],
                [t3_idx_state, t3_pos_md, t3_meta, t3_img_a, t3_img_b, t3_decision, t3_note, t3_msg],
            )
            t3_save_btn.click(
                _t3_save,
                [t3_pairs_state, t3_idx_state, t3_decision, t3_note],
                [t3_idx_state, t3_pos_md, t3_meta, t3_img_a, t3_img_b, t3_decision, t3_note, t3_msg],
            )

        # =====================================================================
        # TAB 4: GÁN NHÃN VÀ KIỂM DUYỆT TRIỆU CHỨNG (TRỌNG TÂM)
        # =====================================================================
        with gr.Tab("4. Gán nhãn & Triệu chứng (5.237 ảnh)") as tab4:
            with gr.Row():
                t4_cls = gr.Dropdown(
                    choices=["Tất cả (5 lớp IN_SCOPE)"] + IN_SCOPE_CLASSES,
                    value="Tất cả (5 lớp IN_SCOPE)",
                    label="Lớp bệnh",
                )
                t4_sess = gr.Dropdown(
                    choices=["Tất cả"] + ws.get_sessions()["session_id"].tolist(),
                    value="Tất cả",
                    label="Phiên chụp",
                )
                t4_lstatus = gr.Dropdown(
                    choices=["Ưu tiên NEEDS_REVIEW trước", "Tất cả"] + LABEL_REVIEW_CHOICES,
                    value="Ưu tiên NEEDS_REVIEW trước",
                    label="Trạng thái nhãn",
                )
                t4_search = gr.Textbox(label="Tìm image_id / filename / candidate_specimen_id")
                t4_load_btn = gr.Button("Lọc danh sách", variant="primary")

            t4_ids_state = gr.State([])
            t4_idx_state = gr.State(0)

            with gr.Row():
                t4_prev_btn = gr.Button("⬅ Ảnh trước")
                t4_pos_md = gr.Markdown("Chưa tải danh sách")
                t4_next_btn = gr.Button("Ảnh tiếp theo ➡")

            t4_meta = gr.Markdown()
            with gr.Row():
                t4_orig = gr.Image(label="Ảnh gốc (nhấn để phóng to)", height=400)
                t4_crop = gr.Image(label="Ảnh crop vùng lá (nhấn để phóng to)", height=400)

            with gr.Row():
                t4_proposed = gr.Dropdown(choices=PROPOSED_LABEL_CHOICES, value=IN_SCOPE_CLASSES[0], label="Nhãn bệnh đề xuất (không ghi đè source_label)")
                t4_leaf_side = gr.Radio(choices=LEAF_SIDE_CHOICES, value="UNKNOWN", label="Mặt lá")
                t4_sym_vis = gr.Radio(choices=SYMPTOM_VIS_CHOICES, value="UNCERTAIN", label="Mức độ hiển thị triệu chứng")

            t4_symptoms = gr.CheckboxGroup(choices=SYMPTOM_CHOICES, label="Triệu chứng quan sát được (chọn nhiều)")

            with gr.Row():
                t4_qstatus = gr.Dropdown(choices=QUALITY_CHOICES, value="AUTO_PASSED", label="Chất lượng ảnh")
                t4_lreview = gr.Dropdown(choices=LABEL_REVIEW_CHOICES, value="SOURCE_ACCEPTED", label="Trạng thái kiểm duyệt nhãn")
                t4_eligible = gr.Radio(choices=ELIGIBLE_CHOICES, value="PENDING", label="training_eligible")

            with gr.Row():
                t4_reason = gr.Textbox(label="Lý do loại (nếu có)")
                t4_note = gr.Textbox(label="Ghi chú kiểm duyệt")

            with gr.Row():
                t4_save_btn = gr.Button("Lưu", variant="secondary")
                t4_save_next_btn = gr.Button("Lưu & Ảnh tiếp theo", variant="primary")
                t4_undo_btn = gr.Button("Hoàn tác (Undo)")
                t4_batch_confirm = gr.Checkbox(value=False, label="Xác nhận áp dụng hàng loạt cho cùng candidate_specimen_id")
                t4_batch_btn = gr.Button("Áp dụng hàng loạt cho nhóm mẫu")

            t4_msg = gr.Markdown()

            def _t4_render(ids: list[str], idx: int):
                if not ids:
                    return 0, "Danh sách trống (0 ảnh)", "Không có ảnh phù hợp.", None, None, IN_SCOPE_CLASSES[0], "UNKNOWN", "UNCERTAIN", [], "AUTO_PASSED", "SOURCE_ACCEPTED", "PENDING", "", "", ""
                idx = max(0, min(idx, len(ids) - 1))
                img_id = ids[idx]
                rec = ws.get_image_record(img_id)
                rgb, crop, err_msg = _load_orig_and_crop(rec["image_path"], ws.root)
                meta = (
                    f"- **image_id**: `{img_id}` | **File**: `{rec['image_path']}`\n"
                    f"- **Nhãn nguồn (bất biến)**: `{rec['source_label']}` | **session_id**: `{rec['session_id']}` | **candidate_specimen_id**: `{rec['candidate_specimen_id']}` | **specimen_id**: `{rec['specimen_id']}`\n"
                    f"- **scope_status**: `{rec['scope_status']}` | **reviewed_at**: `{rec['reviewed_at']}`"
                )
                prop = rec["proposed_label"] if rec["proposed_label"] in PROPOSED_LABEL_CHOICES else rec["source_label"]
                side = rec["leaf_side"] if rec["leaf_side"] in LEAF_SIDE_CHOICES else "UNKNOWN"
                vis = rec["symptom_visibility"] if rec["symptom_visibility"] in SYMPTOM_VIS_CHOICES else "UNCERTAIN"
                syms = [s.strip() for s in rec["observed_symptoms"].split(";") if s.strip() in SYMPTOM_CHOICES]
                qst = rec["quality_review_status"] if rec["quality_review_status"] in QUALITY_CHOICES else "AUTO_PASSED"
                lrv = rec["label_review_status"] if rec["label_review_status"] in LABEL_REVIEW_CHOICES else "SOURCE_ACCEPTED"
                elg = rec["training_eligible"] if rec["training_eligible"] in ELIGIBLE_CHOICES else "PENDING"
                return idx, f"Ảnh **{idx + 1} / {len(ids)}** (`{img_id}`)", meta, rgb, crop, prop, side, vis, syms, qst, lrv, elg, rec["exclusion_reason"], rec["review_note"], (err_msg or "")

            def _t4_load(cls_f, sess_f, lstat_f, q):
                ids = ws.get_annotation_candidates(cls_f, sess_f, lstat_f, q)
                res = _t4_render(ids, 0)
                return (ids,) + res

            def _t4_save(ids, idx, prop, syms, side, vis, qst, lrv, elg, rsn, note, advance: bool):
                if not ids:
                    return (idx, "Danh sách trống", "", None, None, prop, side, vis, syms, qst, lrv, elg, rsn, note, "Không có ảnh để lưu.")
                img_id = ids[idx]
                ws.save_annotation(img_id, prop, syms, side, vis, qst, lrv, elg, rsn, note)
                msg = f"Đã lưu `{img_id}` lúc {_now_iso()}"
                next_idx = idx + 1 if (advance and idx + 1 < len(ids)) else idx
                res = _t4_render(ids, next_idx)
                err_msg = res[-1]
                final_msg = f"{msg}\n\n{err_msg}" if err_msg else msg
                return res[:-1] + (final_msg,)

            def _t4_batch(ids, idx, confirm, prop, syms, side, vis, lrv, elg, note):
                if not ids:
                    return "Danh sách trống."
                if not confirm:
                    return "Vui lòng tích chọn **Xác nhận áp dụng hàng loạt** trước khi thực hiện."
                rec = ws.get_image_record(ids[idx])
                cand_id = rec["candidate_specimen_id"]
                cnt = ws.batch_annotate_specimen_group(cand_id, prop, syms, side, vis, lrv, elg, note)
                return f"Đã áp dụng hàng loạt cho `{cnt}` ảnh thuộc `{cand_id}`."

            t4_outputs = [
                t4_idx_state, t4_pos_md, t4_meta, t4_orig, t4_crop,
                t4_proposed, t4_leaf_side, t4_sym_vis, t4_symptoms,
                t4_qstatus, t4_lreview, t4_eligible, t4_reason, t4_note, t4_msg,
            ]
            t4_load_btn.click(_t4_load, [t4_cls, t4_sess, t4_lstatus, t4_search], [t4_ids_state] + t4_outputs)
            t4_prev_btn.click(lambda ids, idx: _t4_render(ids, idx - 1), [t4_ids_state, t4_idx_state], t4_outputs)
            t4_next_btn.click(lambda ids, idx: _t4_render(ids, idx + 1), [t4_ids_state, t4_idx_state], t4_outputs)
            t4_save_btn.click(
                lambda ids, idx, p, sy, sd, v, q, l, e, r, n: _t4_save(ids, idx, p, sy, sd, v, q, l, e, r, n, False),
                [t4_ids_state, t4_idx_state, t4_proposed, t4_symptoms, t4_leaf_side, t4_sym_vis, t4_qstatus, t4_lreview, t4_eligible, t4_reason, t4_note],
                t4_outputs,
            )
            t4_save_next_btn.click(
                lambda ids, idx, p, sy, sd, v, q, l, e, r, n: _t4_save(ids, idx, p, sy, sd, v, q, l, e, r, n, True),
                [t4_ids_state, t4_idx_state, t4_proposed, t4_symptoms, t4_leaf_side, t4_sym_vis, t4_qstatus, t4_lreview, t4_eligible, t4_reason, t4_note],
                t4_outputs,
            )
            t4_undo_btn.click(lambda: ws.undo_last(), [], [t4_msg])
            t4_batch_btn.click(
                _t4_batch,
                [t4_ids_state, t4_idx_state, t4_batch_confirm, t4_proposed, t4_symptoms, t4_leaf_side, t4_sym_vis, t4_lreview, t4_eligible, t4_note],
                [t4_msg],
            )

        # =====================================================================
        # TAB 5: TỔNG QUAN DỮ LIỆU
        # =====================================================================
        with gr.Tab("5. Tổng quan dữ liệu"):
            t5_refresh_btn = gr.Button("Làm mới thống kê", variant="primary")
            init_md, init_df = ws.get_overview_stats()
            t5_md = gr.Markdown(init_md)
            t5_table = gr.Dataframe(value=init_df, interactive=False)
            t5_refresh_btn.click(lambda: ws.get_overview_stats(), [], [t5_md, t5_table])

        # Auto-load on tab select as well as initial page open
        tab3.select(
            _t3_load,
            [t3_only_pending, t3_include_oos],
            [t3_pairs_state, t3_idx_state, t3_pos_md, t3_meta, t3_img_a, t3_img_b, t3_decision, t3_note, t3_msg],
        )
        tab4.select(
            _t4_load,
            [t4_cls, t4_sess, t4_lstatus, t4_search],
            [t4_ids_state] + t4_outputs,
        )

        # Auto-load initial Tab 1, Tab 2, Tab 3, Tab 4 views on page open
        demo.load(
            _t1_load,
            [t1_cls, t1_mode, t1_n, t1_search],
            [t1_ids_state, t1_idx_state, t1_img, t1_pos_md, t1_meta, t1_status, t1_reason, t1_note, t1_msg],
        )
        demo.load(
            _t2_load_session,
            [t2_sess, t2_expand],
            t2_load_outputs,
        )
        demo.load(
            _t3_load,
            [t3_only_pending, t3_include_oos],
            [t3_pairs_state, t3_idx_state, t3_pos_md, t3_meta, t3_img_a, t3_img_b, t3_decision, t3_note, t3_msg],
        )
        demo.load(
            _t4_load,
            [t4_cls, t4_sess, t4_lstatus, t4_search],
            [t4_ids_state] + t4_outputs,
        )

    return demo


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="BDLitchi Stage 3.1 Annotation Tool")
    parser.add_argument("--reviewer", type=str, default=os.environ.get("REVIEWER_ID", ""), help="Reviewer ID (saves under data/reviews/<id>/)")
    parser.add_argument("--assignments", type=Path, default=ASSIGNMENTS_PATH, help="Path to assignments CSV")
    parser.add_argument("--only-assigned", action="store_true", help="Filter tabs to items assigned to reviewer")
    parser.add_argument("--port", type=int, default=7861, help="Server port (default: 7861)")
    args = parser.parse_args()
    ws = ReviewWorkspace(
        reviewer_id=args.reviewer or None,
        assignments_path=args.assignments,
        only_assigned=args.only_assigned,
    )
    app = build_app(ws)
    app.launch(server_name="127.0.0.1", server_port=args.port, inbrowser=False)
