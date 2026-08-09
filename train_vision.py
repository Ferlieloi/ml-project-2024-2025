import cv2
import torch.nn.functional as F
import torch, torch.nn as nn, torch.optim as optim 
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import Dataset, DataLoader, Subset
import numpy as np
import os
from tqdm import tqdm
from vision_model import SmallUNet, STNDetector
def apply_distortions(img: np.ndarray, heatmap: np.ndarray, level: int) -> tuple[np.ndarray, np.ndarray]:
    if level >= 1:
        img = add_stars(img)
    if level >= 4:
        img = corrupt_zombie_pixels(img, heatmap)
    if level >= 3:
        img = color_shift(img)
    if level >= 2:
        img = add_clouds(img)
    if level >= 5:
        img = add_waves(img)
    return img, heatmap

def add_stars(img, density=(0.01, 0.05)):
    noisy = img.copy()
    num_stars = int(np.random.uniform(*density) * img.size)
    coords = [np.random.randint(0, d, num_stars) for d in img.shape[:2]]
    noisy[coords[0], coords[1]] = 1.0
    return noisy

def add_clouds(img, num_clouds=3, max_radius=20):
    out = img.copy()
    H, W = img.shape[:2]

    for _ in range(num_clouds):
        cx, cy = np.random.randint(0, (W, H))
        r = np.random.randint(5, max_radius)

        blob = np.zeros((H, W), dtype=np.float32)

        cv2.circle(blob, (cx, cy), r, 1.0, -1)

        blob = cv2.GaussianBlur(
            blob,
            (r * 2 + 1 | 1, r * 2 + 1 | 1),
            r / 2
        )

        intensity = np.random.uniform(0.4, 0.9)

        # grayscale-safe
        out = np.clip(out + blob * intensity, 0, 1)

    return out

def color_shift(img):
    gamma = np.random.uniform(0.3, 1.3)
    return np.clip(img ** gamma, 0, 1)

def corrupt_zombie_pixels(img, heatmap, corruption_rate=0.3):
    out = img.copy()
    zombie_mask = heatmap > 0.3
    coords = np.argwhere(zombie_mask)
    n = int(len(coords) * corruption_rate)
    if n > 0:
        chosen = coords[np.random.choice(len(coords), n, replace=False)]
        out[chosen[:, 0], chosen[:, 1]] = np.random.uniform(0, 1, n)
    return out

def add_waves(img, amplitude=(0, 4), frequency=(0.05, 0.15)):
    H, W = img.shape[:2]
    map_x = np.tile(np.arange(W), (H, 1)).astype(np.float32)
    map_y = np.tile(np.arange(H), (W, 1)).T.astype(np.float32)
    amplitude = np.random.uniform(*amplitude)
    frequency = np.random.uniform(*frequency)
    map_x += amplitude * np.sin(2 * np.pi * frequency * map_y)
    return cv2.remap(img, map_x, map_y, cv2.INTER_LINEAR)

class KAZDetectionDataset(Dataset):
    def __init__(self, data_path, distortion_level=0, distortion_prob=1):
        data = np.load(data_path)
        self.images = np.array(data["images"], dtype=np.float32)
        self.heatmaps = np.array(data["heatmaps"], dtype=np.float32)
        self.name = data_path
        self.size = self.images.shape[1:] # (H, W)
        self.distortion_level = distortion_level
        self.distortion_prob = distortion_prob

    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        image = self.images[idx]  # shape (H, W)
        heatmap = self.heatmaps[idx]  # shape (H, W)

        # Normalize image to [0, 1]
        if image.max() > 1.0:
            image = image / 255.0

        # Apply distortion if enabled
        if np.random.rand() < self.distortion_prob and self.distortion_level > 0:
            level = np.random.randint(1, self.distortion_level + 1)
            image, heatmap = apply_distortions(image, heatmap, level)
        
        image_tensor = torch.from_numpy(image).float().unsqueeze(0)  # shape (1, H, W)
        heatmap_tensor = torch.from_numpy(heatmap).float().unsqueeze(0)  # shape (1, H, W)

        return image_tensor, heatmap_tensor
    
class WeightedMSELoss(nn.Module):
    def __init__(self, pos_weight=10.0, player_weight=8.0, resize_dim=(128, 128), original_dim=(512, 512), archer_sprite_size=32):
        super().__init__()
        self.pos_weight = pos_weight
        self.player_weight = player_weight

        scale = resize_dim[0] / original_dim[0]
        self.player_weight_radius = (archer_sprite_size / 2) * scale

    def forward(self, pred, target):
        H, W = pred.shape[-2], pred.shape[-1]
        cx, cy = W // 2, H // 2

        ys, xs = torch.meshgrid(torch.arange(H, device=pred.device), torch.arange(W, device=pred.device), indexing="ij")
        dist = ((xs - cx) ** 2 + (ys - cy) ** 2).float().sqrt()
        center_mask = dist <= self.player_weight_radius
        weights = 1.0 + self.pos_weight * target
        center_penalty = center_mask * (1.0 - target) * self.player_weight
        weights = weights + center_penalty
        return (weights * (pred - target) ** 2).mean()

def run_epoch(model, loader, criterion, optimizer, device, train):
    if train:
        model.train()
    else:
        model.eval()
    total_loss = 0.0
    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for images, heatmaps in loader:
            images = images.to(device)
            heatmaps = heatmaps.to(device)

            outputs = model(images)
            loss = criterion(outputs, heatmaps)

            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * images.size(0)

    return total_loss / len(loader.dataset)

def train_model(model, name, train_loader, val_loader, device, criterion, phase_name, save_path, num_epochs=20, lr=1e-3):

    optimizer = optim.Adam(model.parameters(), lr=lr)
    lr_sceduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.1, patience=5)

    best_val_loss = float("inf")

    print(f"  Phase: {phase_name}  |  epochs={num_epochs}")

    best_path = None

    for epoch in tqdm(range(num_epochs)):
        train_loss = run_epoch(model, train_loader, criterion, optimizer, device, train=True)
        val_loss = run_epoch(model, val_loader, criterion, optimizer, device, train=False)

        lr_sceduler.step(val_loss)
        print(f"  [{phase_name}] epoch {epoch:>3}/{num_epochs} | "
              f"train {train_loss:.5f} | val {val_loss:.5f}")
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_path = save_path.format(name=name, epoch=epoch, val_loss=val_loss)
            torch.save(
                {
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "phase": phase_name,
                    "epoch": epoch,
                    "val_loss": val_loss,
                },
                best_path,
            )
            print("Model saved.")
    model.load_state_dict(torch.load(best_path)["model"])
    return best_val_loss

def progressive_training(data_path, output_dir, batch_size, use_stn, training_steps):
    os.makedirs(output_dir, exist_ok=True)
    dataset_name = os.path.basename(data_path).split(".")[0]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device} to train on dataset: {dataset_name}")
    if training_steps is None:
            training_steps = [
            dict(level=0, prob=0.0,  epochs=15, lr=1e-3,
                 name="phase0"),
            dict(level=1, prob=0.6,  epochs=8,  lr=5e-4,
                 name="phase1"),
            dict(level=2, prob=0.7,  epochs=8,  lr=3e-4,
                 name="phase2"),
            dict(level=3, prob=0.8,  epochs=8,  lr=2e-4,
                 name="phase3"),
            dict(level=4, prob=0.9,  epochs=8,  lr=1e-4,
                 name="phase4"),
            dict(level=5, prob=1.0,  epochs=10, lr=5e-5,
                 name="phase5"),
            ]
    ds = np.load(data_path)
    H, W = ds["images"].shape[1], ds["images"].shape[2]
    del ds

    base_model = SmallUNet(in_channels=1, out_channels=1, base_channels=32, final_activation="sigmoid")

    if use_stn:
        model = STNDetector(base_model, in_channels=1, input=(H, W))
        print(f"Using STNDetector -> U-Net model, [{{H}}x{{W}}] input.")
    else:
        model = base_model
        print(f"Using standard U-Net model, [{{H}}x{{W}}] input.")
    
    model.to(device)
    criterion = WeightedMSELoss(pos_weight=10.0, player_weight=8.0, resize_dim=(H, W), original_dim=(512, 512), archer_sprite_size=32)

    for phase in training_steps:
        dataset = KAZDetectionDataset(data_path, distortion_level=phase["level"], distortion_prob=phase["prob"])
        n = len(dataset)
        n_train = int(0.8 * n)
        indices = np.random.permutation(n)
        train_dataset = Subset(dataset, indices[:n_train])
        val_dataset = Subset(dataset, indices[n_train:])
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, pin_memory=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, pin_memory=True)
        save_path = os.path.join(output_dir, f"{dataset_name}_{phase['name']}_STN_{use_stn}.pt")
        train_model(name = dataset_name, model=model, train_loader=train_loader, val_loader=val_loader, num_epochs=phase["epochs"], device=device, criterion=criterion, phase_name=phase["name"], save_path=save_path, lr=phase["lr"])

def evaluate_model_by_distortion(model, model_name, data_path, device, criterion=None, batch_size=32, num_levels=6, samples_per_level=None):
    model.eval()
    model.to(device)


    base_dataset = KAZDetectionDataset(
        data_path=data_path,
        distortion_level=0,
        distortion_prob=0.0,
    )

    n_total = len(base_dataset)

    if samples_per_level is None:
        samples_per_level = n_total // num_levels

    indices = np.random.permutation(n_total)

    results = {}

    for level in range(num_levels):

        print(f"\nEvaluating distortion level {level} for model {model_name}")

        start = level * samples_per_level
        end = start + samples_per_level

        subset_indices = indices[start:end]

        distorted_dataset = KAZDetectionDataset(
            data_path=data_path,
            distortion_level=level,
            distortion_prob=1.0 if level > 0 else 0.0,
        )

        subset = Subset(distorted_dataset, subset_indices)

        loader = DataLoader(
            subset,
            batch_size=batch_size,
            shuffle=False,
            pin_memory=True,
        )

        total_loss = 0.0
        total_mse = 0.0
        total_mae = 0.0

        num_samples = 0

        with torch.no_grad():
            for images, heatmaps in loader:

                images = images.to(device)
                heatmaps = heatmaps.to(device)

                outputs = model(images)

                if criterion is not None:
                    loss = criterion(outputs, heatmaps)
                    total_loss += loss.item() * images.size(0)

                mse = F.mse_loss(outputs, heatmaps, reduction="mean")
                mae = F.l1_loss(outputs, heatmaps, reduction="mean")

                total_mse += mse.item() * images.size(0)
                total_mae += mae.item() * images.size(0)

                num_samples += images.size(0)

        results[level] = {
            "distortion_level": level,
            "mse": total_mse / num_samples,
            "mae": total_mae / num_samples,
        }

        if criterion is not None:
            results[level]["loss"] = total_loss / num_samples

        print(
            f"Level {level} | "
            f"MSE: {results[level]['mse']:.6f} | "
            f"MAE: {results[level]['mae']:.6f}"
        )

        if criterion is not None:
            print(f"Loss: {results[level]['loss']:.6f}")

    return results

def progressive_testing(data_path, model_path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device} for evaluation.")

    # use either SmallUNet or STNDetector based on model_path
    if "STN_True" in model_path:
        base_model = SmallUNet(in_channels=1, out_channels=1, base_channels=32, final_activation="sigmoid")
        model = STNDetector(base_model, in_channels=1, input=(64, 64))
        print(f"Using STNDetector -> U-Net model for evaluation.")
    else:
        model = SmallUNet(in_channels=1, out_channels=1, base_channels=32, final_activation="sigmoid")
        print(f"Using standard U-Net model for evaluation.")

    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint["model"])

    results = evaluate_model_by_distortion(model, model_path, data_path, device)

    return results

if __name__ == "__main__":
    train = False
    if train:
        progressive_training("datasets_2agents/low_res_few_zombies.npz", output_dir="models_2agents", batch_size=32, use_stn=False, training_steps=None)
        progressive_training("datasets_2agents/low_res_few_zombies.npz", output_dir="models_2agents", batch_size=32, use_stn=True, training_steps=None)
    else:
        model_path_part_1 = "models_2agents/low_res_few_zombies_phase"
        model_path_part_2 = "_STN_False.pt"

        all_results = {}
        for i in range(0, 6):
            print(f"\nEvaluating model: {model_path_part_1}{i}{model_path_part_2}")
            results = progressive_testing("datasets_2agents/low_res_many_zombies.npz", f"{model_path_part_1}{i}{model_path_part_2}")
            all_results[f"{model_path_part_1}{i}{model_path_part_2}"] = results
            for level, metrics in results.items():
                print(
                    f"============================================"
                    f"Model: {model_path_part_1}{i}{model_path_part_2} | "
                    f"Distortion Level {level} | "
                    f"MSE: {metrics['mse']:.6f} | "
                    f"MAE: {metrics['mae']:.6f}"
                    f"============================================"
                )
        best_model_for_each_level = {}
        for level in range(6):
            best_mse = float("inf")
            best_model = None
            for i in range(6):
                model_name = f"{model_path_part_1}{i}{model_path_part_2}"
                mse = all_results[model_name][level]["mse"]
                if mse < best_mse:
                    best_mse = mse
                    best_model = model_name
            best_model_for_each_level[level] = (best_model, best_mse)
        print("\nBest model for each distortion level:")
        for level, (model_name, mse) in best_model_for_each_level.items():
            print(f"Level {level}: {model_name} with MSE {mse:.6f}")


