"""Unit tests for multi-reviewer isolation, assignment filtering, merge & conflicts (synthetic fixture)."""

from __future__ import annotations

import hashlib
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from annotation_app import ReviewWorkspace
from scripts.merge_reviews import merge_reviews
from tests.fixtures import build_synthetic_project


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class TestMultiReviewerWorkflow(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.tmp = Path(self.tmpdir.name)
        self.paths = build_synthetic_project(self.tmp / "proj")
        self.reviews_dir = self.paths["reviews_dir"]
        self.merged_dir = self.tmp / "merged"
        self.assignments_path = self.reviews_dir / "assignments.csv"
        self.manifest_hash_before = _sha256(self.paths["manifest_path"])

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def _make_ws(self, reviewer_id: str, only_assigned: bool = False) -> ReviewWorkspace:
        return ReviewWorkspace(
            root=self.paths["root"],
            manifest_path=self.paths["manifest_path"],
            sess_path=self.paths["sess_path"],
            queue_path=self.paths["queue_path"],
            clean_quality_path=self.paths["quality_path"],
            reviewer_id=reviewer_id,
            reviews_dir=self.reviews_dir,
            assignments_path=self.assignments_path,
            only_assigned=only_assigned,
        )

    def test_01_isolation_persistence_and_reference_unchanged(self) -> None:
        ws1 = self._make_ws("member_1")
        ws2 = self._make_ws("member_2")
        img_id = "SYN_00003"
        pending_sessions = ws1.get_sessions()
        sess_id = pending_sessions[pending_sessions["session_review_status"] == "PENDING"]["session_id"].iloc[0]
        qid = str(ws1.get_similarity_queue()["queue_id"].iloc[0])

        ws1.save_annotation(
            img_id, "Black Spot", ["Đốm đen"], "UPPER", "CLEAR",
            "MANUAL_KEEP", "SOURCE_ACCEPTED", "YES", "", "Note M1",
        )
        ws1.mark_session_reviewed(sess_id)
        ws1.save_similarity_decision(qid, "SAME_SPECIMEN", "M1 sim")

        ws2.save_annotation(
            img_id, "Black Spot", ["Đốm đen"], "LOWER", "PARTIAL",
            "MANUAL_KEEP", "NEEDS_REVIEW", "PENDING", "", "Note M2",
        )
        ws2.save_similarity_decision(qid, "DIFFERENT_SPECIMEN", "M2 sim")

        # Reference manifest MUST remain byte-for-byte untouched
        self.assertEqual(_sha256(self.paths["manifest_path"]), self.manifest_hash_before)

        # Reloading restores each reviewer's own decisions independently
        ws1_re = self._make_ws("member_1")
        ws2_re = self._make_ws("member_2")
        self.assertEqual(ws1_re.get_image_record(img_id)["leaf_side"], "UPPER")
        self.assertEqual(ws2_re.get_image_record(img_id)["leaf_side"], "LOWER")
        self.assertEqual(
            ws1_re.sess_df.loc[ws1_re.sess_df["session_id"] == sess_id, "session_review_status"].iloc[0],
            "REPRESENTATIVE_CHECKED",
        )
        self.assertEqual(
            ws2_re.sess_df.loc[ws2_re.sess_df["session_id"] == sess_id, "session_review_status"].iloc[0],
            "PENDING",
        )
        self.assertEqual(
            ws1_re.queue_df.loc[ws1_re.queue_df["queue_id"] == qid, "decision"].iloc[0],
            "SAME_SPECIMEN",
        )
        self.assertEqual(
            ws2_re.queue_df.loc[ws2_re.queue_df["queue_id"] == qid, "decision"].iloc[0],
            "DIFFERENT_SPECIMEN",
        )

    def test_02_assignment_by_class_session_and_image(self) -> None:
        ref = pd.read_csv(self.paths["manifest_path"], dtype=str, keep_default_na=False)
        bs_count = int((ref["source_label"] == "Black Spot").sum())
        sample_img = ref[ref["source_label"] == "Red Rust Disease"]["image_id"].iloc[0]
        sample_sess = ref[ref["source_label"] == "Leaf Blight Disease"]["session_id"].iloc[0]
        self.assignments_path.write_text(
            "\n".join([
                "reviewer_id,assignment_type,value,notes",
                "member_1,disease_label,Black Spot,cls",
                f"member_2,session_id,{sample_sess},sess",
                f"member_3,image_id,{sample_img},img",
            ]),
            encoding="utf-8",
        )
        ws1 = self._make_ws("member_1", only_assigned=True)
        ws2 = self._make_ws("member_2", only_assigned=True)
        ws3 = self._make_ws("member_3", only_assigned=True)

        self.assertEqual(len(ws1.in_scope_df()), bs_count)
        self.assertEqual(set(ws2.in_scope_df()["session_id"].unique()), {sample_sess})
        self.assertEqual(ws3.in_scope_df()["image_id"].tolist(), [sample_img])

    def test_03_merge_and_conflict_detection_including_specimen_id(self) -> None:
        ws1 = self._make_ws("member_1")
        ws2 = self._make_ws("member_2")
        img_agree = "SYN_00003"
        img_conflict = "SYN_00007"
        qid = str(ws1.get_similarity_queue()["queue_id"].iloc[0])

        ws1.save_annotation(img_agree, "Black Spot", ["Đốm đen"], "UPPER", "CLEAR", "MANUAL_KEEP", "SOURCE_ACCEPTED", "YES", "", "")
        ws2.save_annotation(img_agree, "Black Spot", ["Đốm đen"], "UPPER", "CLEAR", "MANUAL_KEEP", "SOURCE_ACCEPTED", "YES", "", "")

        ws1.save_annotation(img_conflict, "Healthy Leaf", [], "UPPER", "CLEAR", "MANUAL_KEEP", "SOURCE_ACCEPTED", "YES", "", "")
        ws2.save_annotation(img_conflict, "UNCERTAIN", ["Đốm nâu"], "LOWER", "PARTIAL", "EXCLUDE", "NEEDS_REVIEW", "NO", "BLURRY", "")

        # Conflicting specimen_id on same image must be flagged, NOT auto-merged
        sid_conflict = ws1.get_image_record(img_conflict)["session_id"]
        ws1.confirm_session_specimen(sid_conflict, [img_conflict], "SPEC_HL_001")
        ws2.confirm_session_specimen(sid_conflict, [img_conflict], "SPEC_HL_002")

        ws1.save_similarity_decision(qid, "SAME_SPECIMEN", "")
        ws2.save_similarity_decision(qid, "DIFFERENT_SPECIMEN", "")

        summary = merge_reviews(self.paths["manifest_path"], self.reviews_dir, self.merged_dir)
        self.assertEqual(summary["annotations_agreed"], 1)
        self.assertEqual(summary["annotations_conflict"], 1)
        self.assertEqual(summary["similarity_conflict"], 1)

        m_ann = pd.read_csv(self.merged_dir / "merged_annotations.csv", dtype=str, keep_default_na=False)
        c_row = m_ann[m_ann["image_id"] == img_conflict].iloc[0]
        self.assertEqual(c_row["merge_status"], "CONFLICT")
        self.assertEqual(c_row["specimen_id"], "CONFLICT")
        self.assertTrue((self.merged_dir / "merge_summary.md").exists())
        self.assertEqual(_sha256(self.paths["manifest_path"]), self.manifest_hash_before)

    def test_04_missing_raw_data_reports_clear_warning(self) -> None:
        empty_root = self.tmp / "empty_project"
        empty_root.mkdir(parents=True, exist_ok=True)
        ws = ReviewWorkspace(
            root=empty_root,
            manifest_path=self.paths["manifest_path"],
            sess_path=self.paths["sess_path"],
            queue_path=self.paths["queue_path"],
            clean_quality_path=self.paths["quality_path"],
            reviewer_id="member_1",
            reviews_dir=self.reviews_dir,
            assignments_path=self.assignments_path,
        )
        ok, msg = ws.check_raw_data_status()
        self.assertFalse(ok)
        self.assertIn("data/raw/", msg)


if __name__ == "__main__":
    unittest.main()
