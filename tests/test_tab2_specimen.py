"""Unit tests for Tab 2 data integrity, UI callbacks, sync, and failure rollback (synthetic fixture)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

from annotation_app import ReviewWorkspace, build_app
from src.specimen_tools import SPECIMEN_PREFIXES, suggest_next_specimen_id
from tests.fixtures import build_synthetic_project


class TestTab2IntegrityAndCallbacks(unittest.TestCase):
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

    def test_01_existing_decisions_preserved_before_vs_after(self) -> None:
        before_quality = self.ws.df["quality_review_status"].value_counts().to_dict()
        before_label = self.ws.df["label_review_status"].value_counts().to_dict()
        before_eligible = self.ws.df["training_eligible"].value_counts().to_dict()
        before_prog = self.ws.get_session_progress()
        before_spec = self.ws.df[self.ws.df["specimen_id"] != ""][["image_id", "specimen_id"]].to_dict(orient="records")

        # Assign specimen_id to an unassigned image
        res = self.ws.confirm_session_specimen("SES_0002", ["SYN_00006"], "SPEC_BS_002")
        self.assertTrue(res["ok"])

        # Quality, label, training_eligible, and session progress must be completely unchanged
        self.assertEqual(self.ws.df["quality_review_status"].value_counts().to_dict(), before_quality)
        self.assertEqual(self.ws.df["label_review_status"].value_counts().to_dict(), before_label)
        self.assertEqual(self.ws.df["training_eligible"].value_counts().to_dict(), before_eligible)
        self.assertEqual(self.ws.get_session_progress(), before_prog)
        # Previously assigned specimens remain intact
        for item in before_spec:
            self.assertEqual(self.ws.get_image_record(item["image_id"])["specimen_id"], item["specimen_id"])

    def test_02_create_2_then_add_1_same_count_in_table_and_gallery(self) -> None:
        spec_id = self.ws.suggest_next_specimen_id("Healthy Leaf")
        self.assertEqual(spec_id, "SPEC_HL_001")
        sess_hl = str(self.ws.df[self.ws.df["source_label"] == "Healthy Leaf"]["session_id"].iloc[0])
        ids = self.ws.df[self.ws.df["session_id"] == sess_hl]["image_id"].tolist()

        self.assertTrue(self.ws.confirm_session_specimen(sess_hl, ids[:2], spec_id)["ok"])
        self.assertTrue(self.ws.confirm_session_specimen(sess_hl, ids[2:], spec_id)["ok"])

        lib = self.ws.get_specimen_library(search_text=spec_id)
        self.assertEqual(int(lib["num_images"].iloc[0]), 3)
        self.assertEqual(len(self.ws.get_specimen_images(spec_id)), 3)

    def test_03_add_image_from_another_session(self) -> None:
        # Add SYN_00003 (SES_0001) to SPEC_BS_002 (originally only SES_0002)
        res = self.ws.confirm_session_specimen("SES_0001", ["SYN_00003"], "SPEC_BS_002")
        self.assertTrue(res["ok"])
        lib = self.ws.get_specimen_library(search_text="SPEC_BS_002")
        self.assertEqual(int(lib["num_images"].iloc[0]), 3)
        self.assertIn("SES_0001", str(lib["session_ids"].iloc[0]))
        self.assertIn("SES_0002", str(lib["session_ids"].iloc[0]))

    def test_04_move_partial_images_between_specimens_updates_both(self) -> None:
        # Move SYN_00005 from SPEC_BS_002 (2) to SPEC_BS_001 (2)
        blocked = self.ws.confirm_session_specimen("SES_0002", ["SYN_00005"], "SPEC_BS_001", allow_overwrite=False)
        self.assertFalse(blocked["ok"])
        self.assertIn("Cảnh báo ghi đè", blocked["error"])

        ok = self.ws.confirm_session_specimen("SES_0002", ["SYN_00005"], "SPEC_BS_001", allow_overwrite=True)
        self.assertTrue(ok["ok"])
        lib = self.ws.get_specimen_library().set_index("specimen_id")
        self.assertEqual(int(lib.loc["SPEC_BS_001", "num_images"]), 3)
        self.assertEqual(int(lib.loc["SPEC_BS_002", "num_images"]), 1)

    def test_05_move_all_images_hides_empty_specimen_and_never_reuses_id(self) -> None:
        res = self.ws.confirm_session_specimen("SES_0002", ["SYN_00004", "SYN_00005"], "SPEC_BS_001", allow_overwrite=True)
        self.assertTrue(res["ok"])
        lib = self.ws.get_specimen_library()
        self.assertNotIn("SPEC_BS_002", lib["specimen_id"].tolist())
        self.assertEqual(self.ws.suggest_next_specimen_id("Black Spot"), "SPEC_BS_003")
        lines = [json.loads(x) for x in self.paths["history_path"].read_text(encoding="utf-8").splitlines() if x.strip()]
        self.assertTrue(any("SPEC_BS_002" in l.get("before_specimen_ids", {}).values() for l in lines))

    def test_06_representative_updates_when_old_rep_moved_out(self) -> None:
        old_rep = str(self.ws.get_specimen_library(search_text="SPEC_BS_001")["representative_image_id"].iloc[0])
        sid = str(self.ws.get_image_record(old_rep)["session_id"])
        self.assertTrue(self.ws.confirm_session_specimen(sid, [old_rep], "SPEC_BS_002", allow_overwrite=True)["ok"])
        new_rep = str(self.ws.get_specimen_library(search_text="SPEC_BS_001")["representative_image_id"].iloc[0])
        self.assertNotEqual(new_rep, old_rep)
        self.assertEqual(self.ws.get_image_record(new_rep)["specimen_id"], "SPEC_BS_001")

    def test_07_dropdown_and_gallery_callback_stay_synced_after_save(self) -> None:
        """Directly invoke the actual Gradio Tab 2 callbacks built by build_app(ws)."""
        app = build_app(self.ws)
        confirm_fn = None
        pick_fn = None
        for fn_obj in app.fns.values():
            name = getattr(fn_obj.fn, "__name__", "")
            if name == "_t2_confirm_spec":
                confirm_fn = fn_obj.fn
            elif name == "_t2_pick_existing_spec":
                pick_fn = fn_obj.fn
        self.assertIsNotNone(confirm_fn, "Tab 2 _t2_confirm_spec callback not found")
        self.assertIsNotNone(pick_fn, "Tab 2 _t2_pick_existing_spec callback not found")

        # 1) Create SPEC_BS_003 with 1 image (SYN_00003) via UI callback
        out1 = confirm_fn(
            "SES_0001", ["SYN_00003"], "SPEC_BS_003", False, False,
            "Tất cả (5 lớp IN_SCOPE)", "Tất cả", "",
        )
        # Tuple order: prog_md, info, items, img_sel, grp_reset, next_spec, existing_dd, msg, lib_df, lib_pick, lib_gal, overwrite_cb
        next_spec_1, existing_dd_1, lib_df_1, lib_pick_1, lib_gal_1 = out1[5], out1[6], out1[8], out1[9], out1[10]
        self.assertEqual(next_spec_1, "SPEC_BS_004")
        self.assertTrue(existing_dd_1["visible"])
        self.assertTrue(existing_dd_1["interactive"])
        self.assertIn("SPEC_BS_003", existing_dd_1["choices"])
        self.assertEqual(len(lib_gal_1), 1)
        row_bs3 = lib_df_1[lib_df_1["specimen_id"] == "SPEC_BS_003"].iloc[0]
        self.assertEqual(int(row_bs3["num_images"]), 1)
        self.assertEqual(lib_pick_1["value"], "SPEC_BS_003")

        # 2) Move SYN_00005 from SPEC_BS_002 into SPEC_BS_003 via UI callback (with overwrite=True)
        out2 = confirm_fn(
            "SES_0002", ["SYN_00005"], "SPEC_BS_003", True, False,
            "Tất cả (5 lớp IN_SCOPE)", "Tất cả", "",
        )
        existing_dd_2, lib_df_2, lib_gal_2 = out2[6], out2[8], out2[10]
        self.assertTrue(existing_dd_2["visible"])
        self.assertTrue(existing_dd_2["interactive"])
        self.assertEqual(existing_dd_2["choices"], ["SPEC_BS_001", "SPEC_BS_002", "SPEC_BS_003"])
        row_bs3_after = lib_df_2[lib_df_2["specimen_id"] == "SPEC_BS_003"].iloc[0]
        self.assertEqual(int(row_bs3_after["num_images"]), 2)
        self.assertEqual(len(lib_gal_2), 2)

        # 3) Selecting an existing specimen only populates textbox value
        self.assertEqual(pick_fn("SPEC_BS_001"), "SPEC_BS_001")
        self.assertEqual(len(SPECIMEN_PREFIXES), 5)
        self.assertEqual(suggest_next_specimen_id("Healthy Leaf", {"SPEC_BS_009"}), "SPEC_HL_001")

    def test_08_reload_persistence_matches_saved_state(self) -> None:
        self.assertTrue(self.ws.confirm_session_specimen("SES_0002", ["SYN_00005"], "SPEC_BS_001", allow_overwrite=True)["ok"])
        ws2 = ReviewWorkspace(
            root=self.paths["root"],
            manifest_path=self.paths["manifest_path"],
            sess_path=self.paths["sess_path"],
            queue_path=self.paths["queue_path"],
            clean_quality_path=self.paths["quality_path"],
            history_path=self.paths["history_path"],
            reviews_dir=self.paths["reviews_dir"],
        )
        self.assertEqual(ws2.get_image_record("SYN_00005")["specimen_id"], "SPEC_BS_001")

    def test_09_save_failure_rolls_back_without_losing_data(self) -> None:
        with mock.patch.object(self.ws, "_persist_annotation_rows", side_effect=OSError("disk full")):
            res = self.ws.confirm_session_specimen("SES_0002", ["SYN_00005"], "SPEC_BS_001", allow_overwrite=True)
        self.assertFalse(res["ok"])
        self.assertIn("disk full", res["error"])
        self.assertEqual(self.ws.get_image_record("SYN_00005")["specimen_id"], "SPEC_BS_002")
        on_disk = pd.read_csv(self.paths["manifest_path"], dtype=str, keep_default_na=False)
        self.assertEqual(on_disk.loc[on_disk["image_id"] == "SYN_00005", "specimen_id"].iloc[0], "SPEC_BS_002")

    def test_10_atomic_replace_failure_leaves_manifest_intact(self) -> None:
        before_bytes = self.paths["manifest_path"].read_bytes()
        with mock.patch("pathlib.Path.replace", side_effect=PermissionError("locked")):
            res = self.ws.confirm_session_specimen("SES_0002", ["SYN_00005"], "SPEC_BS_001", allow_overwrite=True)
        self.assertFalse(res["ok"])
        self.assertIn("locked", res["error"])
        # Memory rolled back AND disk bytes completely unchanged
        self.assertEqual(self.ws.get_image_record("SYN_00005")["specimen_id"], "SPEC_BS_002")
        self.assertEqual(self.paths["manifest_path"].read_bytes(), before_bytes)

    def test_11_history_write_failure_rolls_back_manifest_and_memory(self) -> None:
        with mock.patch.object(self.ws, "_log_event", side_effect=OSError("history readonly")):
            res = self.ws.confirm_session_specimen("SES_0002", ["SYN_00005"], "SPEC_BS_001", allow_overwrite=True)
        self.assertFalse(res["ok"])
        self.assertTrue(res.get("rolled_back"))
        self.assertFalse(res.get("partial_commit"))
        self.assertIn("Đã hoàn tác cả bộ nhớ và tệp dữ liệu", res["error"])
        # Memory, manifest on disk, and return status are ALL consistent (SPEC_BS_002)
        self.assertEqual(self.ws.get_image_record("SYN_00005")["specimen_id"], "SPEC_BS_002")
        on_disk = pd.read_csv(self.paths["manifest_path"], dtype=str, keep_default_na=False)
        self.assertEqual(len(on_disk), 33)
        self.assertEqual(on_disk.loc[on_disk["image_id"] == "SYN_00005", "specimen_id"].iloc[0], "SPEC_BS_002")
        # History was not polluted
        self.assertFalse(self.paths["history_path"].exists())

    def test_12_history_and_rollback_both_fail_reports_partial_commit(self) -> None:
        orig_persist = self.ws._persist_annotation_rows
        calls = {"n": 0}

        def fail_on_rollback(image_ids):
            calls["n"] += 1
            if calls["n"] >= 2:
                raise OSError("rollback disk error")
            return orig_persist(image_ids)

        with (
            mock.patch.object(self.ws, "_persist_annotation_rows", side_effect=fail_on_rollback),
            mock.patch.object(self.ws, "_log_event", side_effect=OSError("history readonly")),
        ):
            res = self.ws.confirm_session_specimen("SES_0002", ["SYN_00005"], "SPEC_BS_001", allow_overwrite=True)

        self.assertFalse(res["ok"])
        self.assertFalse(res.get("rolled_back"))
        self.assertTrue(res.get("partial_commit"))
        self.assertIn("tệp dữ liệu đã lưu", res["error"])
        self.assertIn("ghi lịch sử thất bại", res["error"])
        # Memory stays aligned with what is actually on disk (SPEC_BS_001)
        self.assertEqual(self.ws.get_image_record("SYN_00005")["specimen_id"], "SPEC_BS_001")
        on_disk = pd.read_csv(self.paths["manifest_path"], dtype=str, keep_default_na=False)
        self.assertEqual(on_disk.loc[on_disk["image_id"] == "SYN_00005", "specimen_id"].iloc[0], "SPEC_BS_001")


if __name__ == "__main__":
    unittest.main()
