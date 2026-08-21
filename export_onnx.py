import torch

from vision_model import load_vision_model


checkpoint = (
    "models/"
    "low_res_few_zombies_phase5_STN_True.pt"
)

output_path = (
    "models/"
    "zombie_detector.onnx"
)


model = load_vision_model(checkpoint)
model.eval()


dummy_input = torch.randn(
    1,
    1,
    64,
    64,
    dtype=torch.float32,
)


print("Exporting...")


torch.onnx.export(
    model,
    dummy_input,
    output_path,
    input_names=["image"],
    output_names=["heatmap"],
    opset_version=20,
    dynamo=False,
)


print("Export successful!")
print(output_path)