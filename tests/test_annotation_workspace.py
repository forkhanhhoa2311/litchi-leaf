"""Unit tests for Stage 3.1 5-class scope & ReviewWorkspace using synthetic fixtures."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from annotation_app import ReviewWorkspace, _load_orig_and_crop, _resolve_path, build_app
from src.scope_config import (
    IN_SCOPE_CLASSES,
    OUT_OF_SCOPE_CLASSES,
    OUT_OF_SCOPE_REASON,
    SCOPE_5_LABEL_TO_IDX,
    SCOPE_IN,
    SCOPE_OUT,
)
from tests.fixtures import build_synthetic_project

ROOT = Path(__file__).resolve().parent.parent
REAL_MANIFEST = ROOT / "data" / "annotations" / "manifest.csv"
REAL_SESS = ROOT / "results" / "annotation" / "session_summary.csv"
REAL_QUEUE = ROOT / "results" / "annotation" / "review_queue.csv"
REAL_QUALITY = ROOT / "results" / "cleaning" / "quality_review.csv"


class TestStage31WorkspaceSynthetic(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.paths = build_synthetic_project(Path(self.tmpdir.name))
        self.ws = ReviewWorkspace(
            root=self.paths["root"],
            manifest_path=self.paths["manifest_path"],
            sess_path=self.paths["sess_path"],
            queue_path=self.paths["queue_path"],
            clean_quality_path=self.paths["quality_path"],
            history_path=self.paths["history_path"],
            reviews_dir=self.paths["reviews_dir"],
        )

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def test_01_scope_split_and_class_mapping(self) -> None:
        self.assertEqual(len(self.ws.df), 33)
        self.assertEqual(int((self.ws.df["scope_status"] == SCOPE_IN).sum()), 30)
        self.assertEqual(int((self.ws.df["scope_status"] == SCOPE_OUT).sum()), 3)
        self.assertEqual(len(IN_SCOPE_CLASSES), 5)
        self.assertEqual(len(SCOPE_5_LABEL_TO_IDX), 5)
        self.assertEqual(OUT_OF_SCOPE_CLASSES, ["Yellow Mosaic Virus"])
        self.assertEqual(sorted(self.ws.in_scope_df()["source_label"].unique().tolist()), sorted(IN_SCOPE_CLASSES))

    def test_02_in_scope_sessions_and_oos_ineligible(self) -> None:
        self.assertEqual(len(self.ws.get_sessions(include_out_of_scope=False)), 10)
        self.assertEqual(len(self.ws.get_sessions(include_out_of_scope=True)), 11)
        oos = self.ws.df[self.ws.df["scope_status"] == SCOPE_OUT]
        self.assertTrue((oos["training_eligible"] == "NO").all())
        self.assertTrue((oos["exclusion_reason"] == OUT_OF_SCOPE_REASON).all())
        self.assertEqual(int((oos["training_eligible"] == "YES").sum()), 0)

    def test_03_save_and_reload_persistence(self) -> None:
        img_id = "SYN_00003"
        self.ws.save_annotation(
            image_id=img_id,
            proposed_label="Black Spot",
            observed_symptoms=["Đốm đen", "Hoại tử"],
            leaf_side="UPPER",
            symptom_visibility="CLEAR",
            quality_review_status="MANUAL_KEEP",
            label_review_status="SOURCE_ACCEPTED",
            training_eligible="YES",
            exclusion_reason="",
            review_note="Unit test save",
        )
        ws2 = ReviewWorkspace(
            root=self.paths["root"],
            manifest_path=self.paths["manifest_path"],
            sess_path=self.paths["sess_path"],
            queue_path=self.paths["queue_path"],
            clean_quality_path=self.paths["quality_path"],
            history_path=self.paths["history_path"],
            reviews_dir=self.paths["reviews_dir"],
        )
        rec = ws2.get_image_record(img_id)
        self.assertEqual(rec["leaf_side"], "UPPER")
        self.assertEqual(rec["symptom_visibility"], "CLEAR")
        self.assertEqual(rec["quality_review_status"], "MANUAL_KEEP")
        self.assertEqual(rec["observed_symptoms"], "Đốm đen; Hoại tử")
        self.assertEqual(rec["review_note"], "Unit test save")

    def test_04_filter_and_search_excludes_oos(self) -> None:
        sampled = self.ws.get_quality_candidates(
            cls_filter="Tất cả (5 lớp IN_SCOPE)",
            mode="Lấy mẫu ngẫu nhiên theo lớp (seed=42)",
            sample_per_class=2,
        )
        self.assertEqual(len(sampled), 10)
        target_id = "SYN_00005"
        self.assertIn(target_id, self.ws.get_annotation_candidates(search_text=target_id))
        oos_id = self.ws.df[self.ws.df["scope_status"] == SCOPE_OUT]["image_id"].iloc[0]
        self.assertEqual(self.ws.get_annotation_candidates(search_text=oos_id), [])

    def test_05_source_label_immutable(self) -> None:
        row = self.ws.in_scope_df()[self.ws.in_scope_df()["source_label"] == "Healthy Leaf"].iloc[0]
        img_id = row["image_id"]
        self.ws.save_annotation(
            image_id=img_id,
            proposed_label="UNCERTAIN",
            observed_symptoms=["Triệu chứng khác"],
            leaf_side="LOWER",
            symptom_visibility="PARTIAL",
            quality_review_status="NEEDS_REVIEW",
            label_review_status="NEEDS_REVIEW",
            training_eligible="PENDING",
            exclusion_reason="",
            review_note="Check source_label unchanged",
        )
        rec = self.ws.get_image_record(img_id)
        self.assertEqual(rec["source_label"], "Healthy Leaf")
        self.assertEqual(rec["proposed_label"], "UNCERTAIN")

    def test_06_no_auto_verified_and_distinguish_auto_vs_manual(self) -> None:
        before_verified = int((self.ws.df["label_review_status"] == "VERIFIED").sum())
        before_manual = int((self.ws.df["quality_review_status"] == "MANUAL_KEEP").sum())
        before_auto = int((self.ws.df["quality_review_status"] == "AUTO_PASSED").sum())
        self.ws.reload()
        self.assertEqual(int((self.ws.df["label_review_status"] == "VERIFIED").sum()), before_verified)
        self.assertEqual(int((self.ws.df["quality_review_status"] == "MANUAL_KEEP").sum()), before_manual)
        self.assertEqual(int((self.ws.df["quality_review_status"] == "AUTO_PASSED").sum()), before_auto)

    def test_07_tab3_queue_and_save_reload(self) -> None:
        qdf = self.ws.get_similarity_queue(include_out_of_scope=False, only_pending=True)
        self.assertEqual(len(qdf), 2)
        first_qid = str(qdf[self.ws.queue_id_col].iloc[0])
        self.ws.save_similarity_decision(first_qid, "DIFFERENT_SPECIMEN", "Test note")
        ws2 = ReviewWorkspace(
            root=self.paths["root"],
            manifest_path=self.paths["manifest_path"],
            sess_path=self.paths["sess_path"],
            queue_path=self.paths["queue_path"],
            clean_quality_path=self.paths["quality_path"],
            history_path=self.paths["history_path"],
            reviews_dir=self.paths["reviews_dir"],
        )
        row = ws2.queue_df[ws2.queue_df[ws2.queue_id_col].astype(str) == first_qid].iloc[0]
        self.assertEqual(row["decision"], "DIFFERENT_SPECIMEN")
        self.assertEqual(row["notes"], "Test note")

    def test_08_tab4_counts_priority_and_undo(self) -> None:
        all_ids = self.ws.get_annotation_candidates("Tất cả (5 lớp IN_SCOPE)", "Tất cả", "Tất cả", "")
        prio_ids = self.ws.get_annotation_candidates("Tất cả (5 lớp IN_SCOPE)", "Tất cả", "Ưu tiên NEEDS_REVIEW trước", "")
        nr_ids = self.ws.get_annotation_candidates("Tất cả (5 lớp IN_SCOPE)", "Tất cả", "NEEDS_REVIEW", "")
        self.assertEqual(len(all_ids), 30)
        self.assertEqual(len(prio_ids), 30)
        self.assertEqual(len(nr_ids), 2)
        first_rec = self.ws.get_image_record(prio_ids[0])
        self.assertEqual(first_rec["label_review_status"], "NEEDS_REVIEW")
        orig_note = first_rec["review_note"]
        self.ws.save_annotation(
            prio_ids[0], first_rec["source_label"], ["Đốm đen"], "UPPER", "CLEAR",
            first_rec["quality_review_status"], first_rec["label_review_status"], "PENDING", "", "Temp note",
        )
        self.assertEqual(self.ws.get_image_record(prio_ids[0])["review_note"], "Temp note")
        self.ws.undo_last()
        self.assertEqual(self.ws.get_image_record(prio_ids[0])["review_note"], orig_note)

    def test_09_missing_image_returns_explicit_error(self) -> None:
        rgb, crop, err = _load_orig_and_crop("Black Spot/NON_EXISTENT_FILE_12345.jpg", self.paths["root"])
        self.assertIsNone(rgb)
        self.assertIsNone(crop)
        self.assertIsNotNone(err)
        self.assertIn("không tìm thấy", err)

    def test_10_build_app_succeeds(self) -> None:
        app = build_app(self.ws)
        self.assertIsNotNone(app)


class TestRealProjectInvariants(unittest.TestCase):
    """Read-only structural invariants on the real project (never asserts mutable review progress)."""

    def test_01_real_scope_and_session_invariants(self) -> None:
        if not REAL_MANIFEST.exists():
            self.skipTest("Real manifest.csv not present")
        ws = ReviewWorkspace(
            root=ROOT,
            manifest_path=REAL_MANIFEST,
            sess_path=REAL_SESS,
            queue_path=REAL_QUEUE,
            clean_quality_path=REAL_QUALITY,
        )
        self.assertEqual(len(ws.df), 6311)
        self.assertEqual(int((ws.df["scope_status"] == SCOPE_IN).sum()), 5237)
        self.assertEqual(int((ws.df["scope_status"] == SCOPE_OUT).sum()), 1074)
        self.assertEqual(len(ws.get_sessions(include_out_of_scope=False)), 50)
        self.assertEqual(len(ws.get_sessions(include_out_of_scope=True)), 59)
        oos = ws.df[ws.df["scope_status"] == SCOPE_OUT]
        self.assertTrue((oos["training_eligible"] == "NO").all())
        self.assertTrue((oos["exclusion_reason"] == OUT_OF_SCOPE_REASON).all())

    def test_02_real_images_load_all_5_classes(self) -> None:
        raw_dir = ROOT / "data" / "raw"
        if not raw_dir.exists():
            self.skipTest("data/raw not present")
        ws = ReviewWorkspace(
            root=ROOT,
            manifest_path=REAL_MANIFEST,
            sess_path=REAL_SESS,
            queue_path=REAL_QUEUE,
            clean_quality_path=REAL_QUALITY,
        )
        sample_rel = "Black Spot/IMG20250601124904.jpg"
        resolved = _resolve_path(sample_rel, ROOT)
        self.assertTrue(resolved.exists())
        self.assertEqual(_resolve_path(sample_rel.replace("/", "\\"), ROOT), resolved)
        self.assertEqual(_resolve_path(str(resolved), ROOT), resolved)
        for cls in IN_SCOPE_CLASSES:
            row = ws.in_scope_df()[ws.in_scope_df()["source_label"] == cls].iloc[0]
            rgb, crop, err = _load_orig_and_crop(row["image_path"], ROOT)
            self.assertIsNone(err, f"Unexpected error for {cls}: {err}")
            self.assertIsNotNone(rgb)
            self.assertIsNotNone(crop)
            self.assertEqual(rgb.ndim, 3)
            self.assertEqual(rgb.shape[2], 3)


if __name__ == "__main__":
    unittest.main()
