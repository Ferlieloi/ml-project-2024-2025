import numpy as np
import torch

from train_vision import SmallUNet, STNDetector
from bounding_box_model import ZombieBoundingBoxModel

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

checkpoint_path = "models_2agents/low_res_few_zombies_phase5_STN_True.pt"
data_path = "datasets_2agents/low_res_many_zombies.npz"

# -----------------------------
# Load image
# -----------------------------
data = np.load(data_path, allow_pickle=True)

image = data["images"][0].copy()

if image.max() > 1:
    image = image / 255.0

# -----------------------------
# PyTorch model
# -----------------------------
torch_model = STNDetector(SmallUNet()).to(device)

checkpoint = torch.load(
    checkpoint_path,
    map_location=device,
)

torch_model.load_state_dict(checkpoint["model"])
torch_model.eval()

image_tensor = torch.from_numpy(image).float().unsqueeze(0).unsqueeze(0).to(device)

with torch.no_grad():
    torch_heatmap = torch_model(image_tensor)

torch_heatmap = torch_heatmap.squeeze().cpu().numpy()

# -----------------------------
# ONNX model
# -----------------------------
onnx_detector = ZombieBoundingBoxModel(
    checkpoint_path=checkpoint_path,
    use_onnx=True,
)

onnx_heatmap = onnx_detector.predict_heatmap(image)

# -----------------------------
# Compare
# -----------------------------
print("image shape:", image.shape)
print("torch shape:", torch_heatmap.shape)
print("onnx shape:", onnx_heatmap.shape)

print()
print("Torch:")
print("  min :", torch_heatmap.min())
print("  max :", torch_heatmap.max())
print("  mean:", torch_heatmap.mean())

print()
print("ONNX:")
print("  min :", onnx_heatmap.min())
print("  max :", onnx_heatmap.max())
print("  mean:", onnx_heatmap.mean())

print()
print("Difference:")
print("  max abs :", np.max(np.abs(torch_heatmap - onnx_heatmap)))
print("  mean abs:", np.mean(np.abs(torch_heatmap - onnx_heatmap)))
