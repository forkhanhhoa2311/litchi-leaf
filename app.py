"""Gradio web interface for uploading a litchi leaf image and comparing model predictions."""

import os
from pathlib import Path

import gradio as gr
import torch
from dotenv import load_dotenv
from PIL import Image, ImageOps

from src.cnn_baseline import BaselineCNN
from src.config import CHECKPOINTS_DIR, IDX_TO_LABEL_VI, LABEL_TO_IDX, V1_CHECKPOINT_PATH
from src.dataset import build_eval_transform
from src.model import get_device, load_model_from_checkpoint

load_dotenv()

DEVICE = get_device()
TRANSFORM = build_eval_transform()
LOW_CONFIDENCE_THRESHOLD = 0.65


def _load_models() -> tuple[torch.nn.Module, str, torch.nn.Module | None, str]:
    """Load ConvNeXt V2 TL (preferring _aug) and CNN Baseline if available."""
    cnx_candidates = [
        CHECKPOINTS_DIR / "convnextv2_tl_aug" / "stage2" / "best.pth",
        CHECKPOINTS_DIR / "convnextv2_tl" / "stage2" / "best.pth",
        V1_CHECKPOINT_PATH,
    ]
    cnx_path = next((p for p in cnx_candidates if p.is_file()), V1_CHECKPOINT_PATH)
    convnext_model, _, _ = load_model_from_checkpoint(cnx_path, device=DEVICE)

    cnn_candidates = [
        CHECKPOINTS_DIR / "cnn_baseline_aug" / "best.pth",
        CHECKPOINTS_DIR / "cnn_baseline" / "best.pth",
    ]
    cnn_path = next((p for p in cnn_candidates if p.is_file()), None)
    cnn_model: torch.nn.Module | None = None
    if cnn_path is not None:
        ckpt = torch.load(cnn_path, map_location="cpu", weights_only=True)
        cnn_model = BaselineCNN(num_classes=len(LABEL_TO_IDX))
        cnn_model.load_state_dict(ckpt["model_state_dict"])
        cnn_model = cnn_model.to(DEVICE).eval()

    cnn_name = str(cnn_path.relative_to(CHECKPOINTS_DIR.parent)) if cnn_path else "N/A"
    cnx_name = str(cnx_path.relative_to(CHECKPOINTS_DIR.parent))
    return convnext_model, cnx_name, cnn_model, cnn_name


CONVNEXT_MODEL, CNX_CKPT_NAME, CNN_MODEL, CNN_CKPT_NAME = _load_models()


def _center_crop_ratio(image: Image.Image, ratio: float) -> Image.Image:
    """Crop the central region of an image by the given ratio in (0, 1]."""
    if ratio >= 0.99:
        return image
    w, h = image.size
    new_w = max(1, int(w * ratio))
    new_h = max(1, int(h * ratio))
    left = (w - new_w) // 2
    top = (h - new_h) // 2
    return image.crop((left, top, left + new_w, top + new_h))


@torch.inference_mode()
def _predict_probs(
    model: torch.nn.Module,
    image: Image.Image,
    use_tta: bool = True,
) -> dict[str, float]:
    """Run inference (with optional TTA) and return Vietnamese label -> probability."""
    if use_tta:
        crop80 = _center_crop_ratio(image, 0.80)
        views = [image, ImageOps.mirror(image), crop80, ImageOps.mirror(crop80)]
    else:
        views = [image]

    batch = torch.stack([TRANSFORM(v) for v in views]).to(DEVICE)
    logits = model(batch)
    probs = torch.softmax(logits, dim=1).mean(dim=0).cpu().tolist()
    return {IDX_TO_LABEL_VI[idx]: float(prob) for idx, prob in enumerate(probs)}


def predict_image(
    image: Image.Image | None,
    use_tta: bool = True,
    center_crop_pct: int = 100,
) -> tuple[str, dict[str, float] | None, dict[str, float] | None]:
    """Handle image upload and return comparison predictions with confidence warning."""
    if image is None:
        return "Vui lòng tải lên một ảnh lá vải.", None, None

    rgb_image = ImageOps.exif_transpose(image).convert("RGB")
    focused_image = _center_crop_ratio(rgb_image, center_crop_pct / 100.0)

    cnx_probs = _predict_probs(CONVNEXT_MODEL, focused_image, use_tta=use_tta)
    cnn_probs = (
        _predict_probs(CNN_MODEL, focused_image, use_tta=use_tta)
        if CNN_MODEL is not None
        else None
    )

    top_label = max(cnx_probs, key=cnx_probs.get)
    top_conf = cnx_probs[top_label]

    if top_conf < LOW_CONFIDENCE_THRESHOLD:
        status = (
            f"⚠️ Độ tin cậy thấp: {top_label} ({top_conf:.2%} < {LOW_CONFIDENCE_THRESHOLD:.0%}). "
            "Ảnh có thể chứa nhiều lá/nền phức tạp hoặc ngoài phạm vi lá vải. "
            "Hãy chụp cận 1 lá bệnh hoặc giảm thanh 'Vùng trung tâm (%)'."
        )
    else:
        status = f"Dự đoán chính (ConvNeXt V2): {top_label} ({top_conf:.2%})"

    if CNN_MODEL is None:
        status += " | CNN Baseline chưa có checkpoint."

    return status, cnx_probs, cnn_probs


demo = gr.Interface(
    fn=predict_image,
    inputs=[
        gr.Image(type="pil", sources=["upload", "clipboard"], label="Tải ảnh lá vải"),
        gr.Checkbox(value=True, label="Bật TTA (lật ngang + crop trung tâm 80%)"),
        gr.Slider(
            minimum=40,
            maximum=100,
            step=5,
            value=100,
            label="Lấy vùng trung tâm (%) — giảm xuống 50–70% nếu ảnh chụp cả cành nhiều lá",
        ),
    ],
    outputs=[
        gr.Textbox(label="Kết luận & Cảnh báo độ tin cậy"),
        gr.Label(num_top_classes=6, label="ConvNeXt V2 + Transfer Learning"),
        gr.Label(num_top_classes=6, label="CNN Baseline (From Scratch)"),
    ],
    title="Nhận diện và phân loại bệnh trên lá cây vải",
    description=(
        f"Checkpoints đang nạp: ConvNeXt V2 = `{CNX_CKPT_NAME}` | CNN Baseline = `{CNN_CKPT_NAME}`. "
        "Lưu ý: Mô hình được huấn luyện trên ảnh 1 lá đơn; nếu ảnh chụp cả cành nhiều lá, "
        "hãy chụp/cắt cận 1 lá bệnh hoặc dùng thanh trượt 'Lấy vùng trung tâm (%)'."
    ),
    submit_btn="Phân tích ảnh",
    clear_btn="Xóa ảnh",
)


if __name__ == "__main__":
    share = os.getenv("GRADIO_SHARE", "false").strip().lower() == "true"
    demo.launch(share=share)
