"""Deterministic synthetic project fixture for unit tests.

Decouples unit tests from the user's evolving manual review progress in data/annotations/manifest.csv.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from src.scope_config import IN_SCOPE_CLASSES, OUT_OF_SCOPE_CLASSES, SCOPE_IN, SCOPE_OUT

MANIFEST_COLUMNS = [
    "image_id",
    "image_path",
    "species",
    "disease_label",
    "label_id",
    "capture_time",
    "timestamp_source",
    "session_id",
    "candidate_specimen_id",
    "specimen_id",
    "quality_status",
    "duplicate_status",
    "review_status",
    "training_eligible",
    "review_reason",
    "review_note",
    "source_label",
    "label_provenance",
    "label_review_status",
    "quality_review_status",
    "session_review_status",
    "exclusion_reason",
    "split_group_id",
    "observed_symptoms",
    "proposed_label",
    "leaf_side",
    "symptom_visibility",
    "species_provenance",
    "scope_status",
    "reviewed_at",
]


def _make_dummy_image(path: Path, color: tuple[int, int, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # White background with a colored rectangle in the center so crop preview works
    arr = np.full((64, 64, 3), 245, dtype=np.uint8)
    arr[16:48, 16:48] = color
    Image.fromarray(arr, mode="RGB").save(path)


def build_synthetic_project(base_dir: Path) -> dict[str, Path]:
    """Build a small self-contained BDLitchi-like project inside base_dir.

    Layout:
      - 5 IN_SCOPE classes × 2 sessions × 3 images = 30 IN_SCOPE images (10 sessions)
      - 1 OUT_OF_SCOPE class (Yellow Mosaic Virus) × 1 session × 3 images = 3 OUT_OF_SCOPE images
      - Total: 33 images, 11 sessions
      - Pre-seeded manual progress (for testing preservation & before/after comparisons):
          * 2 images already MANUAL_KEEP, 1 image EXCLUDE, 1 image NEEDS_REVIEW
          * 4 images already assigned to SPEC_BS_001 (2 in SES_0001) and SPEC_BS_002 (2 in SES_0002)
          * 1 session (SES_0001) already REPRESENTATIVE_CHECKED
          * 2 images with label_review_status=NEEDS_REVIEW
          * 3 similarity review queue pairs (all IN_SCOPE, PENDING)
    """
    base_dir = Path(base_dir)
    raw_dir = base_dir / "data" / "raw"
    ann_dir = base_dir / "data" / "annotations"
    res_ann_dir = base_dir / "results" / "annotation"
    res_clean_dir = base_dir / "results" / "cleaning"
    reviews_dir = base_dir / "data" / "reviews"

    for d in (raw_dir, ann_dir, res_ann_dir, res_clean_dir, reviews_dir):
        d.mkdir(parents=True, exist_ok=True)

    colors = {
        "Black Spot": (40, 80, 40),
        "Healthy Leaf": (30, 150, 30),
        "Insect Chewing Damage": (60, 130, 40),
        "Leaf Blight Disease": (140, 90, 40),
        "Red Rust Disease": (160, 60, 30),
        "Yellow Mosaic Virus": (180, 170, 40),
    }

    rows: list[dict[str, str]] = []
    sess_rows: list[dict[str, str]] = []
    img_counter = 1
    sess_counter = 1

    all_classes = [(c, SCOPE_IN, 2) for c in IN_SCOPE_CLASSES] + [(c, SCOPE_OUT, 1) for c in OUT_OF_SCOPE_CLASSES]
    for label_id, (cls, scope, n_sess) in enumerate(all_classes):
        for s_idx in range(n_sess):
            sess_id = f"SES_{sess_counter:04d}"
            sess_counter += 1
            sess_status = "REPRESENTATIVE_CHECKED" if sess_id == "SES_0001" else "PENDING"
            for i in range(3):
                img_id = f"SYN_{img_counter:05d}"
                rel_path = f"{cls}/IMG_{img_counter:05d}.jpg"
                _make_dummy_image(raw_dir / rel_path, colors[cls])
                cap_time = f"2025-06-01 10:{sess_counter:02d}:{i * 5:02d}"

                q_status = "AUTO_PASSED"
                l_status = "SOURCE_ACCEPTED"
                spec_id = ""
                elig = "NO" if scope == SCOPE_OUT else "PENDING"
                excl = "CLASS_OUT_OF_SCOPE" if scope == SCOPE_OUT else ""

                if img_id == "SYN_00001":
                    q_status = "MANUAL_KEEP"
                    spec_id = "SPEC_BS_001"
                    elig = "YES"
                elif img_id == "SYN_00002":
                    q_status = "MANUAL_KEEP"
                    spec_id = "SPEC_BS_001"
                    elig = "YES"
                elif img_id == "SYN_00003":
                    l_status = "NEEDS_REVIEW"
                elif img_id == "SYN_00004":
                    spec_id = "SPEC_BS_002"
                    l_status = "NEEDS_REVIEW"
                elif img_id == "SYN_00005":
                    spec_id = "SPEC_BS_002"
                elif img_id == "SYN_00006":
                    q_status = "EXCLUDE"
                    elig = "NO"
                    excl = "BLURRY"
                elif img_id == "SYN_00007":
                    q_status = "NEEDS_REVIEW"

                rows.append({
                    "image_id": img_id,
                    "image_path": rel_path,
                    "species": "lychee",
                    "disease_label": cls,
                    "label_id": str(label_id),
                    "capture_time": cap_time,
                    "timestamp_source": "EXIF",
                    "session_id": sess_id,
                    "candidate_specimen_id": f"CS_{img_counter:04d}",
                    "specimen_id": spec_id,
                    "quality_status": "GOOD",
                    "duplicate_status": "UNIQUE",
                    "review_status": "PENDING",
                    "training_eligible": elig,
                    "review_reason": "",
                    "review_note": "",
                    "source_label": cls,
                    "label_provenance": "SOURCE_BDLITCHI",
                    "label_review_status": l_status,
                    "quality_review_status": q_status,
                    "session_review_status": sess_status,
                    "exclusion_reason": excl,
                    "split_group_id": "",
                    "observed_symptoms": "",
                    "proposed_label": cls,
                    "leaf_side": "UNKNOWN",
                    "symptom_visibility": "UNCERTAIN",
                    "species_provenance": "SOURCE_BDLITCHI",
                    "scope_status": scope,
                    "reviewed_at": "",
                })
                img_counter += 1

            sess_rows.append({
                "session_id": sess_id,
                "disease_label": cls,
                "num_classes": "1",
                "num_images": "3",
                "num_candidate_specimens": "3",
                "start_time": f"2025-06-01 10:{sess_counter:02d}:00",
                "end_time": f"2025-06-01 10:{sess_counter:02d}:10",
                "duration_sec": "10",
                "session_review_status": sess_status,
                "scope_status": scope,
            })

    manifest_path = ann_dir / "manifest.csv"
    sess_path = res_ann_dir / "session_summary.csv"
    queue_path = res_ann_dir / "review_queue.csv"
    quality_path = res_clean_dir / "quality_review.csv"
    history_path = res_ann_dir / "annotation_history.jsonl"

    pd.DataFrame(rows, columns=MANIFEST_COLUMNS).to_csv(manifest_path, index=False, encoding="utf-8-sig")
    pd.DataFrame(sess_rows).to_csv(sess_path, index=False, encoding="utf-8-sig")

    queue_rows = [
        {
            "queue_id": "RQ_0001",
            "priority": "P1_CROSS_CLASS_CONFLICT",
            "image_id_a": "SYN_00001",
            "image_id_b": "SYN_00007",
            "path_a": rows[0]["image_path"],
            "path_b": rows[6]["image_path"],
            "label_a": rows[0]["source_label"],
            "label_b": rows[6]["source_label"],
            "session_a": rows[0]["session_id"],
            "session_b": rows[6]["session_id"],
            "time_a": rows[0]["capture_time"],
            "time_b": rows[6]["capture_time"],
            "candidate_a": rows[0]["candidate_specimen_id"],
            "candidate_b": rows[6]["candidate_specimen_id"],
            "phash_dist": "4",
            "ssim_score": "0.80",
            "decision": "PENDING",
            "notes": "",
            "label_accuracy_decision": "PENDING",
            "scope_status": SCOPE_IN,
        },
        {
            "queue_id": "RQ_0002",
            "priority": "P2_CROSS_SESSION_SAME_SPECIMEN",
            "image_id_a": "SYN_00001",
            "image_id_b": "SYN_00004",
            "path_a": rows[0]["image_path"],
            "path_b": rows[3]["image_path"],
            "label_a": rows[0]["source_label"],
            "label_b": rows[3]["source_label"],
            "session_a": rows[0]["session_id"],
            "session_b": rows[3]["session_id"],
            "time_a": rows[0]["capture_time"],
            "time_b": rows[3]["capture_time"],
            "candidate_a": rows[0]["candidate_specimen_id"],
            "candidate_b": rows[3]["candidate_specimen_id"],
            "phash_dist": "2",
            "ssim_score": "0.91",
            "decision": "PENDING",
            "notes": "",
            "label_accuracy_decision": "PENDING",
            "scope_status": SCOPE_IN,
        },
    ]
    pd.DataFrame(queue_rows).to_csv(queue_path, index=False, encoding="utf-8-sig")

    pd.DataFrame([
        {"image_id": "SYN_00007", "reason": "BLUR_WARNING"},
    ]).to_csv(quality_path, index=False, encoding="utf-8-sig")

    return {
        "root": base_dir,
        "manifest_path": manifest_path,
        "sess_path": sess_path,
        "queue_path": queue_path,
        "quality_path": quality_path,
        "history_path": history_path,
        "reviews_dir": reviews_dir,
    }
