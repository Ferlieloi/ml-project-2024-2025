import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import Rectangle

from train_vision import SmallUNet, STNDetector, apply_distortions
from bounding_box_model import ZombieBoundingBoxModel
import math

def plot_training_data(data_path):
    data = np.load(data_path, allow_pickle=True)
    images = data["images"]
    heatmaps = data["heatmaps"]

    num_samples = min(10, len(images)) * 5
    plt.figure(figsize=(30, 30))
    
    for i in range(0, num_samples, 5):
        plt.subplot(5, 2, i // 5 + 1)
        plt.imshow(images[i])
        plt.imshow(heatmaps[i], alpha=0.2)
        plt.title(f"Sample {i}")
    plt.tight_layout()
    plt.show()

def plot_model_predictions(model, checkpoint_path, data_path, distortion_level=0, num_samples=10, device=None, alpha_pred=0.45, alpha_gt=0.25):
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

    print(f"\nDistortion level: {distortion_level}")

    detector = ZombieBoundingBoxModel(checkpoint_path=checkpoint_path, use_onnx=True)

    while offset < total_samples:

        current_num_samples = min(num_samples, total_samples - offset)

        plt.figure(figsize=(16, current_num_samples * 4))

        with torch.no_grad():

            for i in range(current_num_samples):

                j = offset + i

                original_image = images[j].copy()
                gt_heatmap = heatmaps[j].copy()

                if original_image.max() > 1.0:
                    original_image = original_image / 255.0

                distorted_image = original_image.copy()

                if distortion_level > 0:
                    distorted_image, _ = apply_distortions(distorted_image, gt_heatmap, distortion_level)

                image_tensor = (torch.from_numpy(distorted_image).float().unsqueeze(0).unsqueeze(0).to(device))

                pred_heatmap = model(image_tensor)

                pred_heatmap = (pred_heatmap.squeeze().cpu().numpy())

                # Two columns: left = distorted + GT overlay, right = distorted + Pred overlay
                plt.subplot(current_num_samples, 2, i * 2 + 1)
                plt.imshow(distorted_image, cmap="gray")
                plt.imshow(gt_heatmap, cmap="jet", alpha=alpha_gt)
                plt.title("Distorted + Ground Truth")
                plt.axis("off")

                plt.subplot(current_num_samples, 2, i * 2 + 2)
                plt.imshow(distorted_image, cmap="gray")
                plt.imshow(pred_heatmap, cmap="jet", alpha=alpha_pred, vmin=0, vmax=1)
                plt.title("Distorted + Prediction")
                plt.axis("off")

                # overlay predicted bounding boxes on the prediction subplot
                try:
                    centers = detector.find_peak_centers(pred_heatmap)
                    boxes = detector.centers_to_bounding_boxes(centers, pred_heatmap.shape)
                except Exception:
                    boxes = []

                ax = plt.gca()
                for box in boxes:
                    rect = Rectangle(
                        (box.x1, box.y1),
                        box.x2 - box.x1,
                        box.y2 - box.y1,
                        fill=False,
                        edgecolor="lime",
                        linewidth=2,
                    )
                    ax.add_patch(rect)
                    ax.text(
                        box.x1,
                        max(0, box.y1 - 2),
                        f"{box.score:.2f}",
                        color="yellow",
                        fontsize=8,
                        bbox=dict(facecolor="black", alpha=0.5, pad=1, edgecolor="none"),
                    )

        plt.tight_layout()
        plt.show()

        offset += num_samples

        if offset >= total_samples:
            print("Reached end of dataset.")
            break

        user_input = input("Press ENTER for next samples ""(or type 'q' to quit): ")

        if user_input.lower() == "q":
            break

def evaluate_bboxes_vs_centers(model, checkpoint_path, data_path, device=None, num_samples=None, distortion_levels=0, verbose=True):

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if verbose:
        print(f"Using device: {device}")

    try:
        detector = ZombieBoundingBoxModel(checkpoint_path=checkpoint_path, use_onnx=True)
    except Exception:
        detector = ZombieBoundingBoxModel()

    data = np.load(data_path, allow_pickle=True)
    images = data["images"]
    heatmaps = data["heatmaps"]
    centers = data["centers"]

    total = len(images)
    if num_samples is None:
        num_samples = total
    else:
        num_samples = min(num_samples, total)

    # normalize distortion_levels into a list
    if isinstance(distortion_levels, (list, tuple, range, np.ndarray)):
        levels = list(distortion_levels)
    else:
        levels = [int(distortion_levels)]

    results_by_level = {}

    for level in levels:
        TP = 0
        FP = 0
        FN = 0
        distances = []

        for i in range(num_samples):
            img = images[i].copy()
            gt_heatmap = heatmaps[i].copy()
            if img.max() > 1.0:
                img = img / 255.0

            if level and level > 0:
                try:
                    img, _ = apply_distortions(img, gt_heatmap, int(level))
                except Exception:
                    pass

            with torch.no_grad():
                pred_heatmap = detector.predict_heatmap(img)

            try:
                predicted_centers = detector.find_peak_centers(pred_heatmap)
                boxes = detector.centers_to_bounding_boxes(predicted_centers, pred_heatmap.shape)
            except Exception:
                boxes = []

            gt_centers = centers[i]
            if gt_centers is None or len(gt_centers) == 0:
                FP += len(boxes)
                if verbose and len(boxes) > 0:
                    print(f"Level {level} Sample {i}: no GT, predicted {len(boxes)} boxes -> FP+={len(boxes)}")
                continue

            gt_centers = np.asarray(gt_centers, dtype=np.float32)

            if boxes:
                box_centers = [((b.x1 + b.x2) / 2.0, (b.y1 + b.y2) / 2.0) for b in boxes]
                matched_gt = set()
                matched_pred = set()

                for pred_idx, box in enumerate(boxes):
                    for gt_idx, (gt_x, gt_y) in enumerate(gt_centers):
                        if box.x1 <= gt_x <= box.x2 and box.y1 <= gt_y <= box.y2:
                            matched_pred.add(pred_idx)
                            matched_gt.add(gt_idx)
                            distances.append(math.hypot(box_centers[pred_idx][0] - gt_x, box_centers[pred_idx][1] - gt_y))

                TP += len(matched_gt)
                FN += len(gt_centers) - len(matched_gt)
                FP += len(boxes) - len(matched_pred)
            else:
                FN += len(gt_centers)

        precision = TP / (TP + FP) if (TP + FP) > 0 else 0.0
        recall = TP / (TP + FN) if (TP + FN) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

        stats = {
            "distortion_level": int(level),
            "samples_evaluated": num_samples,
            "TP": TP,
            "FP": FP,
            "FN": FN,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "mean_distance": float(np.nanmean(distances)) if distances else float("nan"),
            "median_distance": float(np.nanmedian(distances)) if distances else float("nan"),
            "distance_count": len(distances),
        }

        if verbose:
            print(f"Evaluation summary (level={level}):")
            print(stats)

        results_by_level[int(level)] = stats

    if len(levels) == 1:
        return results_by_level[levels[0]]
    return results_by_level


if __name__ == "__main__":

    distortion_level = 0
    """
    evaluate_bboxes_vs_centers(
        model = SmallUNet(in_channels=1, out_channels=1, base_channels=32),
        checkpoint_path="models_2agents/low_res_few_zombies_phase5_STN_True.pt",
        data_path="datasets_2agents/low_res_many_zombies.npz",
        num_samples=5560,
        verbose=True,
        distortion_levels=[0, 1, 2, 3, 4, 5]
    )"""
    plot_model_predictions(model = STNDetector(SmallUNet()), checkpoint_path="models_2agents/low_res_few_zombies_phase5_STN_True.pt", data_path="datasets_2agents/low_res_many_zombies.npz", distortion_level=distortion_level, num_samples=4)
