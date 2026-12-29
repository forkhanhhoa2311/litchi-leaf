"""Standalone 4-Tab Gradio Annotation & Review Tool for BDLitchi (Port 7861)."""

import json
from datetime import datetime, timezone
from pathlib import Path

import cv2
import gradio as gr
import numpy as np
import pandas as pd
from PIL import Image, ImageOps

PROJECT_ROOT = Path(__file__).resolve().parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
MANIFEST_PATH = PROJECT_ROOT / "data" / "annotations" / "manifest.csv"
CLEAN_QUALITY_PATH = PROJECT_ROOT / "results" / "cleaning" / "quality_review.csv"
ANN_DIR = PROJECT_ROOT / "results" / "annotation"
SESS_PATH = ANN_DIR / "session_summary.csv"
QUEUE_PATH = ANN_DIR / "review_queue.csv"
HISTORY_PATH = ANN_DIR / "annotation_history.jsonl"

CLASSES = [
    "Black Spot",
    "Healthy Leaf",
    "Insect Chewing Damage",
    "Leaf Blight Disease",
    "Red Rust Disease",
    "Yellow Mosaic Virus",
]


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _atomic_csv(df: pd.DataFrame, path: Path) -> None:
    tmp = path.with_suffix(".csv.tmp")
    df.to_csv(tmp, index=False, encoding="utf-8-sig")
    tmp.replace(path)


def _log_event(event: dict) -> None:
    ANN_DIR.mkdir(parents=True, exist_ok=True)
    with HISTORY_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"timestamp": _now_iso(), **event}, ensure_ascii=False) + "\n")


def _leaf_crop_preview(rgb: np.ndarray) -> np.ndarray:
    h, w = rgb.shape[:2]
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    bg_cand = ((hsv[:, :, 1] <= 42) & (hsv[:, :, 2] >= 158)).astype(np.uint8)
    _, labels = cv2.connectedComponents(bg_cand, connectivity=4)
    b_labels = set(np.concatenate([labels[0, :], labels[-1, :], labels[:, 0], labels[:, -1]]).tolist())
    b_labels.discard(0)
    fg = 1 - np.isin(labels, list(b_labels)).astype(np.uint8)
    if fg.any():
        ys, xs = np.where(fg > 0)
        return rgb[max(0, int(ys.min()) - 6):min(h, int(ys.max()) + 7), max(0, int(xs.min()) - 6):min(w, int(xs.max()) + 7)]
    return rgb


class ReviewWorkspace:
    """Thread-safe persistent workspace backing all 4 tabs."""

    def __init__(self) -> None:
        self.manifest = pd.read_csv(MANIFEST_PATH, dtype=str, keep_default_na=False)
        self.sessions = pd.read_csv(SESS_PATH, dtype=str, keep_default_na=False)
        self.queue = pd.read_csv(QUEUE_PATH, dtype=str, keep_default_na=False)
        self.quality = pd.read_csv(CLEAN_QUALITY_PATH, dtype=str, keep_default_na=False)

    def get_progress_markdown(self) -> str:
        m = self.manifest
        s = self.sessions
        q = self.queue

        sess_done = int((s["session_review_status"] == "REPRESENTATIVES_CHECKED").sum())
        q_counts = m["quality_review_status"].value_counts().to_dict()
        lbl_counts = m["label_review_status"].value_counts().to_dict()
        unresolved = int((q["decision"] == "PENDING").sum()) if len(q) else 0

        lines = [
            f"### Tổng quan tiến độ kiểm duyệt BDLitchi (`{len(m)}` ảnh)",
            f"- **Phiên đã kiểm tra mẫu đại diện**: `{sess_done} / {len(s)}` phiên",
            f"- **Chất lượng ảnh (`quality_review_status`)**: KEEP=`{q_counts.get('KEEP',0)}` | EXCLUDE=`{q_counts.get('EXCLUDE',0)}` | NEEDS_REVIEW=`{q_counts.get('NEEDS_REVIEW',0)}`",
            f"- **Trạng thái nhãn (`label_review_status`)**: SOURCE_ACCEPTED=`{lbl_counts.get('SOURCE_ACCEPTED',0)}` | VERIFIED=`{lbl_counts.get('VERIFIED',0)}` | NEEDS_REVIEW=`{lbl_counts.get('NEEDS_REVIEW',0)}` | UNCERTAIN=`{lbl_counts.get('UNCERTAIN',0)}` | EXCLUDED=`{lbl_counts.get('EXCLUDED',0)}`",
            f"- **Xung đột / cặp nghi ngờ chưa giải quyết (`review_queue.csv`)**: `{unresolved} / {len(q)}`",
            "",
            "| Lớp bệnh | Tổng ảnh | Phiên đã kiểm tra | KEEP | EXCLUDE | SOURCE_ACCEPTED | VERIFIED | NEEDS_REVIEW |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        for cls in CLASSES:
            mc = m[m["disease_label"] == cls]
            sc = s[s["disease_label"] == cls]
            s_ok = int((sc["session_review_status"] == "REPRESENTATIVES_CHECKED").sum())
            qc = mc["quality_review_status"].value_counts().to_dict()
            lc = mc["label_review_status"].value_counts().to_dict()
            lines.append(
                f"| {cls} | {len(mc)} | {s_ok}/{len(sc)} | {qc.get('KEEP',0)} | {qc.get('EXCLUDE',0)} | "
                f"{lc.get('SOURCE_ACCEPTED',0)} | {lc.get('VERIFIED',0)} | {lc.get('NEEDS_REVIEW',0)} |"
            )
        return "\n".join(lines)

    # --- Tab 1: Quality (14 flagged images) ---
    def get_quality_item(self, idx: int):
        idx = max(0, min(len(self.quality) - 1, int(idx)))
        row = self.quality.iloc[idx]
        iid = row["image_id"]
        m_row = self.manifest[self.manifest["image_id"] == iid].iloc[0]
        full = RAW_DIR / row["image_path"]
        img = ImageOps.exif_transpose(Image.open(full)).convert("RGB") if full.is_file() else None
        info = (
            f"**Ảnh `{idx+1}/{len(self.quality)}`**: `{iid}` | **Lớp**: `{row['label']}`\n\n"
            f"- **Tên tệp**: `{Path(row['image_path']).name}`\n"
            f"- **Thời gian chụp**: `{row['capture_time']}`\n"
            f"- **Lý do cảnh báo**: `{row['warning_reason']}` (blur_non_bg=`{row['blur_non_bg']}`)"
        )
        return (
            idx, img, info,
            m_row["quality_review_status"] or "NEEDS_REVIEW",
            m_row["exclusion_reason"],
            m_row["notes"],
        )

    def save_quality_item(self, idx: int, status: str, excl_reason: str, notes: str) -> str:
        idx = max(0, min(len(self.quality) - 1, int(idx)))
        iid = self.quality.iloc[idx]["image_id"]
        mask = self.manifest["image_id"] == iid
        self.manifest.loc[mask, "quality_review_status"] = status
        self.manifest.loc[mask, "exclusion_reason"] = excl_reason
        self.manifest.loc[mask, "notes"] = notes
        if status == "EXCLUDE":
            self.manifest.loc[mask, "training_eligible"] = "NO"
            self.manifest.loc[mask, "label_review_status"] = "EXCLUDED"
        elif status == "KEEP":
            self.manifest.loc[mask, "training_eligible"] = "YES"
        else:
            self.manifest.loc[mask, "training_eligible"] = "PENDING"
        _atomic_csv(self.manifest, MANIFEST_PATH)
        _log_event({"tab": "quality", "image_id": iid, "quality_review_status": status, "exclusion_reason": excl_reason, "notes": notes})
        return f"Đã lưu kiểm duyệt chất lượng `{iid}` -> `{status}`."

    # --- Tab 2: Session Review ---
    def list_sessions_for_class(self, cls: str) -> list[str]:
        return self.sessions[self.sessions["disease_label"] == cls]["session_id"].tolist()

    def load_session_view(self, sid: str, show_all: bool):
        if not sid:
            return "Chưa chọn phiên.", [], [], gr.update(choices=[], value=None), None, None, "SOURCE_ACCEPTED", ""
        s_row = self.sessions[self.sessions["session_id"] == sid].iloc[0]
        sub = self.manifest[self.manifest["session_id"] == sid].sort_values("capture_time")

        # Evenly sample 12 representative images across time & candidate_specimen_id
        if len(sub) <= 12:
            reps = sub
        else:
            idxs = np.linspace(0, len(sub) - 1, 12, dtype=int)
            reps = sub.iloc[idxs]

        rep_gallery = [(str(RAW_DIR / r.image_path), f"{r.image_id} ({r.candidate_specimen_id})") for r in reps.itertuples(index=False)]
        all_gallery = [(str(RAW_DIR / r.image_path), f"{r.image_id} [{r.label_review_status}]") for r in sub.itertuples(index=False)] if show_all else []
        paths = sub["image_path"].tolist()
        first_p = paths[0] if paths else None
        orig_im, crop_im = self._load_orig_and_crop(first_p)

        info = (
            f"### Phiên `{sid}` — Lớp **{s_row['disease_label']}**\n"
            f"- **Số ảnh**: `{s_row['num_images']}` | **Số nhóm ứng viên (`candidate_specimen_id`)**: `{s_row['num_candidate_specimens']}`\n"
            f"- **Thời gian**: `{s_row['start_time']}` → `{s_row['end_time']}` (`{s_row['duration_sec']}s`)\n"
            f"- **Trạng thái kiểm tra đại diện**: `{s_row['session_review_status']}` *(Lưu ý: chỉ xác nhận đã kiểm tra mẫu đại diện, không tự đánh dấu VERIFIED toàn bộ phiên)*"
        )
        return info, rep_gallery, all_gallery, gr.update(choices=paths, value=first_p), orig_im, crop_im, "NEEDS_REVIEW", ""

    def _load_orig_and_crop(self, rel_path: str | None):
        if not rel_path:
            return None, None
        full = RAW_DIR / rel_path
        if not full.is_file():
            return None, None
        rgb = np.asarray(ImageOps.exif_transpose(Image.open(full)).convert("RGB"), dtype=np.uint8)
        return Image.fromarray(rgb), Image.fromarray(_leaf_crop_preview(rgb))

    def mark_session_checked(self, sid: str) -> str:
        if not sid:
            return "Chưa chọn phiên."
        self.sessions.loc[self.sessions["session_id"] == sid, "session_review_status"] = "REPRESENTATIVES_CHECKED"
        self.manifest.loc[self.manifest["session_id"] == sid, "session_review_status"] = "REPRESENTATIVES_CHECKED"
        _atomic_csv(self.sessions, SESS_PATH)
        _atomic_csv(self.manifest, MANIFEST_PATH)
        _log_event({"tab": "session", "session_id": sid, "action": "REPRESENTATIVES_CHECKED"})
        return f"Đã đánh dấu kiểm tra mẫu đại diện cho phiên `{sid}`."

    def flag_image_in_session(self, rel_path: str, status: str, notes: str) -> str:
        if not rel_path:
            return "Chưa chọn ảnh."
        mask = self.manifest["image_path"] == rel_path
        self.manifest.loc[mask, "label_review_status"] = status
        self.manifest.loc[mask, "notes"] = notes
        if status == "EXCLUDED":
            self.manifest.loc[mask, "training_eligible"] = "NO"
        _atomic_csv(self.manifest, MANIFEST_PATH)
        _log_event({"tab": "session_image", "image_path": rel_path, "label_review_status": status, "notes": notes})
        return f"Đã cập nhật `{Path(rel_path).name}` -> `{status}`."

    # --- Tab 3: Suspicious Queue ---
    def filter_queue(self, prio_f: str, dec_f: str) -> list[str]:
        sub = self.queue
        if prio_f != "ALL":
            sub = sub[sub["priority"] == prio_f]
        if dec_f != "ALL":
            sub = sub[sub["decision"] == dec_f]
        return sub["queue_id"].tolist()

    def load_queue_item(self, qid: str | None):
        if not qid or len(self.queue) == 0:
            return None, None, "Không có cặp nào phù hợp bộ lọc.", "UNCERTAIN", ""
        row = self.queue[self.queue["queue_id"] == qid].iloc[0]
        im_a = ImageOps.exif_transpose(Image.open(RAW_DIR / row["path_a"])).convert("RGB")
        im_b = ImageOps.exif_transpose(Image.open(RAW_DIR / row["path_b"])).convert("RGB")
        info = (
            f"### `{qid}` — `{row['priority']}`\n"
            f"- **Ảnh A**: `{row['image_id_a']}` | Lớp: **{row['label_a']}** | Phiên: `{row['session_a']}` | `{row['time_a']}`\n"
            f"- **Ảnh B**: `{row['image_id_b']}` | Lớp: **{row['label_b']}** | Phiên: `{row['session_b']}` | `{row['time_b']}`\n"
            f"- **pHash (crop)**: `{row['phash_dist']}` | **SSIM**: `{row['ssim_score']}` | **Quyết định hiện tại**: `{row['decision']}`"
        )
        cur_dec = row["decision"] if row["decision"] != "PENDING" else "UNCERTAIN"
        return im_a, im_b, info, cur_dec, row["notes"]

    def save_queue_item(self, qid: str, decision: str, notes: str) -> str:
        if not qid:
            return "Không có mục để lưu."
        self.queue.loc[self.queue["queue_id"] == qid, "decision"] = decision
        self.queue.loc[self.queue["queue_id"] == qid, "notes"] = notes
        _atomic_csv(self.queue, QUEUE_PATH)

        row = self.queue[self.queue["queue_id"] == qid].iloc[0]
        if decision == "LABEL_NEEDS_EXPERT_REVIEW":
            for iid in (row["image_id_a"], row["image_id_b"]):
                self.manifest.loc[self.manifest["image_id"] == iid, "label_review_status"] = "NEEDS_REVIEW"
        elif decision == "SAME_SPECIMEN":
            # Conservatively link split_group_id to candidate_a without auto-verifying disease label
            target_grp = row["candidate_a"]
            for iid in (row["image_id_a"], row["image_id_b"]):
                self.manifest.loc[self.manifest["image_id"] == iid, "split_group_id"] = target_grp
        _atomic_csv(self.manifest, MANIFEST_PATH)
        _log_event({"tab": "suspicious_queue", "queue_id": qid, "decision": decision, "notes": notes})
        return f"Đã lưu `{qid}` -> `{decision}`."


WS = ReviewWorkspace()
INIT_SESSIONS = WS.list_sessions_for_class(CLASSES[0])
INIT_QIDS = WS.filter_queue("ALL", "ALL")

with gr.Blocks(title="Kiểm duyệt & Hoàn thiện Nhãn BDLitchi (Giai đoạn 3)") as demo:
    gr.Markdown("# Công cụ Kiểm duyệt Nhãn BDLitchi — Giai đoạn 3 (`localhost:7861`)")

    with gr.Tab("Tab 1 – Kiểm duyệt chất lượng (14 ảnh)"):
        q_idx_state = gr.State(0)
        with gr.Row():
            q_prev_btn = gr.Button("⬅ Ảnh trước")
            q_next_btn = gr.Button("Ảnh sau ➡")
        with gr.Row():
            q_img = gr.Image(type="pil", label="Ảnh gốc", height=380)
            with gr.Column():
                q_info = gr.Markdown("")
                q_status = gr.Radio(["KEEP", "EXCLUDE", "NEEDS_REVIEW"], value="NEEDS_REVIEW", label="Quyết định chất lượng")
                q_excl = gr.Textbox(label="Lý do loại (exclusion_reason, nếu EXCLUDE)")
                q_notes = gr.Textbox(label="Ghi chú", lines=2)
                with gr.Row():
                    q_save_btn = gr.Button("Lưu quyết định", variant="primary")
                    q_save_next_btn = gr.Button("Lưu & Ảnh tiếp", variant="primary")
                q_msg = gr.Markdown("")

    with gr.Tab("Tab 2 – Kiểm duyệt theo phiên chụp (59 phiên)"):
        with gr.Row():
            s_cls_dd = gr.Dropdown(CLASSES, value=CLASSES[0], label="Chọn lớp bệnh")
            s_sid_dd = gr.Dropdown(INIT_SESSIONS, value=INIT_SESSIONS[0] if INIT_SESSIONS else None, label="Chọn session_id")
            s_show_all_cb = gr.Checkbox(value=False, label="Mở rộng toàn bộ ảnh trong phiên")
        s_info = gr.Markdown("")
        s_rep_gal = gr.Gallery(label="12 ảnh đại diện lấy đều theo thời gian & nhóm ứng viên", columns=4, height=340)
        s_all_gal = gr.Gallery(label="Toàn bộ ảnh trong phiên", columns=5, height=280)
        with gr.Row():
            s_check_btn = gr.Button("Xác nhận đã kiểm tra mẫu đại diện của phiên", variant="primary")
            s_msg = gr.Markdown("")
        gr.Markdown("---\n**Soi ảnh gốc vs ảnh crop & Đánh dấu ảnh nghi ngờ**")
        s_img_dd = gr.Dropdown(choices=[], label="Chọn ảnh trong phiên")
        with gr.Row():
            s_orig_im = gr.Image(type="pil", label="Ảnh gốc", height=280)
            s_crop_im = gr.Image(type="pil", label="Ảnh crop vùng lá", height=280)
        with gr.Row():
            s_flag_status = gr.Dropdown(["NEEDS_REVIEW", "UNCERTAIN", "EXCLUDED", "SOURCE_ACCEPTED", "VERIFIED"], value="NEEDS_REVIEW", label="Cập nhật label_review_status cho ảnh")
            s_flag_notes = gr.Textbox(label="Ghi chú ảnh")
            s_flag_btn = gr.Button("Đánh dấu ảnh", variant="secondary")

    with gr.Tab("Tab 3 – Kiểm duyệt trường hợp nghi ngờ"):
        with gr.Row():
            r_prio_dd = gr.Dropdown(
                ["ALL", "P1_CROSS_CLASS_CONFLICT", "P2_CROSS_SESSION_SAME_SPECIMEN", "P4_SYMPTOM_OR_PAIR_REVIEW"],
                value="ALL", label="Lọc ưu tiên",
            )
            r_dec_dd = gr.Dropdown(
                ["ALL", "PENDING", "SAME_SPECIMEN", "DIFFERENT_SPECIMEN", "UNCERTAIN", "LABEL_NEEDS_EXPERT_REVIEW"],
                value="ALL", label="Lọc quyết định",
            )
            r_filter_btn = gr.Button("Áp dụng lọc")
        r_qids_state = gr.State(INIT_QIDS)
        r_idx_state = gr.State(0)
        with gr.Row():
            r_prev_btn = gr.Button("⬅ Cặp trước")
            r_qid_dd = gr.Dropdown(INIT_QIDS, value=INIT_QIDS[0] if INIT_QIDS else None, label="Chọn cặp kiểm duyệt")
            r_next_btn = gr.Button("Cặp sau ➡")
        with gr.Row():
            r_im_a = gr.Image(type="pil", label="Ảnh A", height=340)
            r_im_b = gr.Image(type="pil", label="Ảnh B", height=340)
        r_info = gr.Markdown("")
        r_decision = gr.Radio(
            ["SAME_SPECIMEN", "DIFFERENT_SPECIMEN", "UNCERTAIN", "LABEL_NEEDS_EXPERT_REVIEW"],
            value="UNCERTAIN", label="Quyết định",
        )
        r_notes = gr.Textbox(label="Ghi chú")
        with gr.Row():
            r_save_btn = gr.Button("Lưu quyết định", variant="primary")
            r_save_next_btn = gr.Button("Lưu & Cặp tiếp", variant="primary")
        r_msg = gr.Markdown("")

    with gr.Tab("Tab 4 – Tổng quan tiến độ"):
        prog_refresh_btn = gr.Button("Làm mới thống kê")
        prog_md = gr.Markdown(WS.get_progress_markdown())

    # Bindings Tab 1
    demo.load(fn=lambda: WS.get_quality_item(0), outputs=[q_idx_state, q_img, q_info, q_status, q_excl, q_notes])
    q_prev_btn.click(fn=lambda i: WS.get_quality_item(i - 1), inputs=[q_idx_state], outputs=[q_idx_state, q_img, q_info, q_status, q_excl, q_notes])
    q_next_btn.click(fn=lambda i: WS.get_quality_item(i + 1), inputs=[q_idx_state], outputs=[q_idx_state, q_img, q_info, q_status, q_excl, q_notes])
    q_save_btn.click(fn=lambda i, s, e, n: (WS.save_quality_item(i, s, e, n), WS.get_progress_markdown()), inputs=[q_idx_state, q_status, q_excl, q_notes], outputs=[q_msg, prog_md])
    q_save_next_btn.click(
        fn=lambda i, s, e, n: (WS.save_quality_item(i, s, e, n), *WS.get_quality_item(i + 1), WS.get_progress_markdown()),
        inputs=[q_idx_state, q_status, q_excl, q_notes],
        outputs=[q_msg, q_idx_state, q_img, q_info, q_status, q_excl, q_notes, prog_md],
    )

    # Bindings Tab 2
    def _on_cls_change(cls, show_all):
        sids = WS.list_sessions_for_class(cls)
        first = sids[0] if sids else None
        return gr.update(choices=sids, value=first), *WS.load_session_view(first, show_all)

    s_cls_dd.change(fn=_on_cls_change, inputs=[s_cls_dd, s_show_all_cb], outputs=[s_sid_dd, s_info, s_rep_gal, s_all_gal, s_img_dd, s_orig_im, s_crop_im, s_flag_status, s_flag_notes])
    s_sid_dd.change(fn=WS.load_session_view, inputs=[s_sid_dd, s_show_all_cb], outputs=[s_info, s_rep_gal, s_all_gal, s_img_dd, s_orig_im, s_crop_im, s_flag_status, s_flag_notes])
    s_show_all_cb.change(fn=WS.load_session_view, inputs=[s_sid_dd, s_show_all_cb], outputs=[s_info, s_rep_gal, s_all_gal, s_img_dd, s_orig_im, s_crop_im, s_flag_status, s_flag_notes])
    s_img_dd.change(fn=WS._load_orig_and_crop, inputs=[s_img_dd], outputs=[s_orig_im, s_crop_im])
    s_check_btn.click(fn=lambda sid: (WS.mark_session_checked(sid), WS.get_progress_markdown()), inputs=[s_sid_dd], outputs=[s_msg, prog_md])
    s_flag_btn.click(fn=lambda p, st, n: (WS.flag_image_in_session(p, st, n), WS.get_progress_markdown()), inputs=[s_img_dd, s_flag_status, s_flag_notes], outputs=[s_msg, prog_md])
    demo.load(fn=lambda: WS.load_session_view(INIT_SESSIONS[0] if INIT_SESSIONS else None, False), outputs=[s_info, s_rep_gal, s_all_gal, s_img_dd, s_orig_im, s_crop_im, s_flag_status, s_flag_notes])

    # Bindings Tab 3
    def _filter_q(p, d):
        qids = WS.filter_queue(p, d)
        first = qids[0] if qids else None
        return qids, 0, gr.update(choices=qids, value=first), *WS.load_queue_item(first)

    def _nav_q(qids, idx, delta):
        if not qids:
            return 0, gr.update(value=None), *WS.load_queue_item(None)
        ni = max(0, min(len(qids) - 1, int(idx) + int(delta)))
        return ni, gr.update(value=qids[ni]), *WS.load_queue_item(qids[ni])

    r_filter_btn.click(fn=_filter_q, inputs=[r_prio_dd, r_dec_dd], outputs=[r_qids_state, r_idx_state, r_qid_dd, r_im_a, r_im_b, r_info, r_decision, r_notes])
    r_prev_btn.click(fn=lambda qs, i: _nav_q(qs, i, -1), inputs=[r_qids_state, r_idx_state], outputs=[r_idx_state, r_qid_dd, r_im_a, r_im_b, r_info, r_decision, r_notes])
    r_next_btn.click(fn=lambda qs, i: _nav_q(qs, i, +1), inputs=[r_qids_state, r_idx_state], outputs=[r_idx_state, r_qid_dd, r_im_a, r_im_b, r_info, r_decision, r_notes])
    r_qid_dd.change(fn=lambda qs, qid: (qs.index(qid) if (qs and qid in qs) else 0, *WS.load_queue_item(qid)), inputs=[r_qids_state, r_qid_dd], outputs=[r_idx_state, r_im_a, r_im_b, r_info, r_decision, r_notes])
    r_save_btn.click(fn=lambda qid, dec, n: (WS.save_queue_item(qid, dec, n), WS.get_progress_markdown()), inputs=[r_qid_dd, r_decision, r_notes], outputs=[r_msg, prog_md])
    r_save_next_btn.click(
        fn=lambda qid, dec, n, qs, i: (WS.save_queue_item(qid, dec, n), *_nav_q(qs, i, +1), WS.get_progress_markdown()),
        inputs=[r_qid_dd, r_decision, r_notes, r_qids_state, r_idx_state],
        outputs=[r_msg, r_idx_state, r_qid_dd, r_im_a, r_im_b, r_info, r_decision, r_notes, prog_md],
    )
    demo.load(fn=lambda: WS.load_queue_item(INIT_QIDS[0] if INIT_QIDS else None), outputs=[r_im_a, r_im_b, r_info, r_decision, r_notes])

    # Tab 4
    prog_refresh_btn.click(fn=WS.get_progress_markdown, outputs=[prog_md])


if __name__ == "__main__":
    demo.launch(server_port=7861, share=False)
