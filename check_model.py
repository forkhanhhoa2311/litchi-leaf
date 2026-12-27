
from pathlib import Path
import torch
import timm

project_dir = Path(__file__).resolve().parent
checkpoint_path = project_dir / "convnextv2_tiny_v1.pth"

device = torch.device("cuda")

checkpoint = torch.load(
    checkpoint_path,
    map_location="cpu",
    weights_only=True
)

model = timm.create_model(
    checkpoint["model_name"],
    pretrained=False,
    num_classes=len(checkpoint["label_to_idx"])
)

model.load_state_dict(checkpoint["model_state_dict"])
model = model.to(device).eval()

print("Nap mo hinh thanh cong!")
print("Mo hinh:", checkpoint["model_name"])
print("GPU:", torch.cuda.get_device_name(0))
print("Thiet bi:", next(model.parameters()).device)

x = torch.randn(1, 3, 224, 224, device=device)

with torch.inference_mode():
    output = model(x)

print("Input shape:", x.shape)
print("Output shape:", output.shape)
print("Nhan:", checkpoint["idx_to_label_vi"])

print("VRAM:", round(
    torch.cuda.memory_allocated() / 1024**2, 2
), "MB")

print("KIEM TRA HOAN TAT!")
