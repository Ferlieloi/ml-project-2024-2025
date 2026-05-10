import matplotlib.pyplot as plt
import numpy as np
import torch

from train_vision import SmallUNet
#Plot the generated training data to verify that the labels are correct.
# plot every 20 steps
def plot_training_data(data_path):
    data = np.load(data_path)
    images = data["images"]
    heatmaps = data["heatmaps"]

    num_samples = min(10, len(images)) * 5
    plt.figure(figsize=(30, 30))
    
    for i in range(0, num_samples, 5):
        plt.subplot(5, 2, i // 5 + 1)
        plt.imshow(images[i])
        plt.imshow(heatmaps[i], alpha=0.2)  # Overlay heatmap with some transparency
        plt.title(f"Sample {i}")
    plt.tight_layout()
    plt.show()

def plot_model_predictions(
    model,
    checkpoint_path,
    data_path,
    num_samples=10,
    device=None,
    alpha_pred=0.45,
    alpha_gt=0.25,
):
    import torch
    import numpy as np
    import matplotlib.pyplot as plt

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"Using device: {device}")

    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model"])

    model.to(device)
    model.eval()

    data = np.load(data_path)
    images = data["images"]
    heatmaps = data["heatmaps"]

    total_samples = len(images)
    offset = 0

    while offset < total_samples:

        current_num_samples = min(num_samples, total_samples - offset)

        plt.figure(figsize=(15, current_num_samples * 5))

        with torch.no_grad():

            for i in range(current_num_samples):

                j = offset + i

                image = images[j]
                gt_heatmap = heatmaps[j]

                if image.max() > 1.0:
                    image = image / 255.0

                image_tensor = (
                    torch.from_numpy(image)
                    .float()
                    .unsqueeze(0)
                    .unsqueeze(0)
                    .to(device)
                )

                pred_heatmap = model(image_tensor)
                pred_heatmap = pred_heatmap.squeeze().cpu().numpy()

                # Ground truth
                plt.subplot(current_num_samples, 2, i * 2 + 1)
                plt.imshow(image, cmap="gray")
                plt.imshow(gt_heatmap, cmap="jet", alpha=alpha_gt)
                plt.title(f"Sample {j} - Ground Truth")
                plt.axis("off")

                # Prediction
                plt.subplot(current_num_samples, 2, i * 2 + 2)
                plt.imshow(image, cmap="gray")
                plt.imshow(pred_heatmap, cmap="jet", alpha=alpha_pred, vmin=0, vmax=1)
                plt.title(f"Sample {j} - Prediction")
                plt.axis("off")

        plt.tight_layout()
        plt.show()

        offset += num_samples

        if offset >= total_samples:
            print("Reached end of dataset.")
            break


        user_input = input(
            "Press ENTER to see next samples (or type 'q' to quit): "
        )

        if user_input.lower() == "q":
            break

if __name__ == "__main__":
    #plot_training_data("datasets/high_res_few_zombies.npz")
    plot_model_predictions(model=SmallUNet(in_channels=1, out_channels=1, base_channels=32, final_activation="sigmoid"), checkpoint_path="_low_res_few_zombies_20260509_183458_epochs_20.pt", data_path="datasets/low_res_many_zombies.npz", num_samples=10)


