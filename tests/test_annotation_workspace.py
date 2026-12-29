"""Unit tests for Stage 3 ReviewWorkspace (save, reload, filter, manifest consistency)."""

import shutil
import tempfile
import unittest
from pathlib import Path

import pandas as pd

import annotation_app as app_mod


class TestAnnotationWorkspace(unittest.TestCase):
    """Verify manifest integrity, filtering, and atomic save/reload without touching real files."""

    def test_manifest_and_queue_consistency(self) -> None:
        ws = app_mod.ReviewWorkspace()
        self.assertEqual(len(ws.manifest), 6311)
        self.assertEqual(len(ws.sessions), 59)
        self.assertEqual(len(ws.quality), 14)
        self.assertGreater(len(ws.queue), 0)
        required_cols = {
            "source_label", "label_provenance", "label_review_status",
            "quality_review_status", "session_review_status", "exclusion_reason",
            "split_group_id", "observed_symptoms",
        }
        self.assertTrue(required_cols.issubset(set(ws.manifest.columns)))
        # Ensure no image was auto-marked VERIFIED
        self.assertEqual(int((ws.manifest["label_review_status"] == "VERIFIED").sum()), 0)

    def test_filter_save_and_reload_in_temp_workspace(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            m_tmp = tmp_dir / "manifest.csv"
            s_tmp = tmp_dir / "session_summary.csv"
            q_tmp = tmp_dir / "review_queue.csv"
            qual_tmp = tmp_dir / "quality_review.csv"
            hist_tmp = tmp_dir / "annotation_history.jsonl"

            shutil.copy2(app_mod.MANIFEST_PATH, m_tmp)
            shutil.copy2(app_mod.SESS_PATH, s_tmp)
            shutil.copy2(app_mod.QUEUE_PATH, q_tmp)
            shutil.copy2(app_mod.CLEAN_QUALITY_PATH, qual_tmp)

            orig_paths = (
                app_mod.MANIFEST_PATH, app_mod.SESS_PATH, app_mod.QUEUE_PATH,
                app_mod.CLEAN_QUALITY_PATH, app_mod.HISTORY_PATH,
            )
            try:
                app_mod.MANIFEST_PATH = m_tmp
                app_mod.SESS_PATH = s_tmp
                app_mod.QUEUE_PATH = q_tmp
                app_mod.CLEAN_QUALITY_PATH = qual_tmp
                app_mod.HISTORY_PATH = hist_tmp

                ws = app_mod.ReviewWorkspace()
                # Tab 1 save
                ws.save_quality_item(0, "EXCLUDE", "too_blurry", "Test note")
                # Tab 2 mark session
                sid = ws.list_sessions_for_class("Black Spot")[0]
                ws.mark_session_checked(sid)
                # Tab 3 filter & save
                p1 = ws.filter_queue("P1_CROSS_CLASS_CONFLICT", "PENDING")
                self.assertGreater(len(p1), 0)
                ws.save_queue_item(p1[0], "UNCERTAIN", "Needs expert")

                # Reload workspace to verify persistence
                ws2 = app_mod.ReviewWorkspace()
                iid0 = ws2.quality.iloc[0]["image_id"]
                row0 = ws2.manifest[ws2.manifest["image_id"] == iid0].iloc[0]
                self.assertEqual(row0["quality_review_status"], "EXCLUDE")
                self.assertEqual(row0["training_eligible"], "NO")
                self.assertEqual(
                    ws2.sessions[ws2.sessions["session_id"] == sid]["session_review_status"].iloc[0],
                    "REPRESENTATIVES_CHECKED",
                )
                self.assertEqual(
                    ws2.queue[ws2.queue["queue_id"] == p1[0]]["decision"].iloc[0],
                    "UNCERTAIN",
                )
            finally:
                (
                    app_mod.MANIFEST_PATH, app_mod.SESS_PATH, app_mod.QUEUE_PATH,
                    app_mod.CLEAN_QUALITY_PATH, app_mod.HISTORY_PATH,
                ) = orig_paths


if __name__ == "__main__":
    unittest.main()
