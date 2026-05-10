import cv2
import torch.nn.functional as F
import torch, torch.nn as nn, torch.optim as optim 
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import Dataset, DataLoader, Subset
import numpy as np
import os
from tqdm import tqdm

def apply_distortions(img: np.ndarray, heatmap: np.ndarray, level: int) -> tuple[np.ndarray, np.ndarray]:
    if level >= 1:
        img = add_stars(img)
    if level >= 2:
        img = add_clouds(img)
    if level >= 3:
        img = color_shift(img)
    if level >= 4:
        img = corrupt_zombie_pixels(img, heatmap)
    if level >= 5:
        img = add_waves(img)
    return img, heatmap

def add_stars(img, density=0.01):
    noisy = img.copy()
    num_stars = int(density * img.size)
    coords = [np.random.randint(0, d, num_stars) for d in img.shape[:2]]
    noisy[coords[0], coords[1]] = 1.0
    return noisy

def add_clouds(img, num_clouds=3, max_radius=50):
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
    gamma = np.random.uniform(0.5, 1.8)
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

def add_waves(img, amplitude=4, frequency=0.05):
    H, W = img.shape[:2]
    map_x = np.tile(np.arange(W), (H, 1)).astype(np.float32)
    map_y = np.tile(np.arange(H), (W, 1)).T.astype(np.float32)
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
    
class SpatialTransformerNetwork(nn.Module):
    def __init__(self, in_channels: int = 1, input_hw: tuple[int, int] = (64, 64)):
        super().__init__()
        H, W = input_hw
 
        self.localization = nn.Sequential(
            nn.Conv2d(in_channels, 16, kernel_size=7, padding=3), 
            nn.InstanceNorm2d(16),                                  
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),                                      
 
            nn.Conv2d(16, 32, kernel_size=5, padding=2),
            nn.InstanceNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),                                       
 
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 4)),                           
        )
 
        self.fc_loc = nn.Sequential(
            nn.Linear(32 * 4 * 4, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(64, 6),
        )
 
        nn.init.zeros_(self.fc_loc[-1].weight)
        self.fc_loc[-1].bias.data.copy_(
            torch.tensor([1, 0, 0,  
                          0, 1, 0],  
                         dtype=torch.float)
        )
 
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xs  = self.localization(x)             
        xs  = xs.flatten(1)                    
        theta = self.fc_loc(xs)               
        theta = theta.view(-1, 2, 3)          
 
        grid = F.affine_grid(theta, x.size(), align_corners=False)
        x    = F.grid_sample(x, grid, align_corners=False,
                             padding_mode="reflection")
        return x
    
class STNDetector(nn.Module):
    def __init__(self, base_model, in_channels=1, input=(64, 64)):
        super().__init__()
        self.stn = SpatialTransformerNetwork(in_channels, input)  # learns to correct waves
        self.detector = base_model

    def forward(self, x):
        x = self.stn(x)       # geometric correction
        return self.detector(x)
    
class ResidualConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.conv1 = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            padding=1,
            bias=False
        )

        self.bn1 = nn.BatchNorm2d(out_channels)

        self.conv2 = nn.Conv2d(
            out_channels,
            out_channels,
            kernel_size=3,
            padding=1,
            bias=False
        )

        self.bn2 = nn.BatchNorm2d(out_channels)

        self.relu = nn.ReLU(inplace=True)

        # Residual projection if channels change
        self.residual = None
        if in_channels != out_channels:
            self.residual = nn.Sequential(
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=1,
                    bias=False
                ),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        identity = x

        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)

        x = self.conv2(x)
        x = self.bn2(x)

        if self.residual is not None:
            identity = self.residual(identity)

        x = x + identity
        x = self.relu(x)

        return x


class DownBlock(nn.Module):
    """
    Conv block + stride-2 downsample
    """
    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.block = ResidualConvBlock(in_channels, out_channels)

        self.pool = nn.MaxPool2d(2)

    def forward(self, x):
        features = self.block(x)
        down = self.pool(features)
        return features, down


class UpBlock(nn.Module):
    def __init__(self, in_channels, skip_channels, out_channels):
        super().__init__()

        self.up = nn.Sequential(
            nn.Upsample(
                scale_factor=2,
                mode="bilinear",
                align_corners=False
            ),
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=1
            )
        )

        self.block = ResidualConvBlock(
            out_channels + skip_channels,
            out_channels
        )

    def forward(self, x, skip):
        x = self.up(x)

        # Handle odd sizes
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(
                x,
                size=skip.shape[-2:],
                mode="bilinear",
                align_corners=False
            )

        x = torch.cat([x, skip], dim=1)

        x = self.block(x)

        return x



class SmallUNet(nn.Module):
    """
    Small U-Net-like encoder-decoder for heatmap prediction.

    Input:
        [B, 1, H, W]

    Output:
        [B, 1, H, W]
    """

    def __init__(self, in_channels=1, out_channels=1, base_channels=32, final_activation="sigmoid"):
        super().__init__()

        # -----------------
        # Encoder
        # -----------------
        self.down1 = DownBlock(in_channels, base_channels)
        self.down2 = DownBlock(base_channels, base_channels * 2)
        self.down3 = DownBlock(base_channels * 2, base_channels * 4)
        self.down4 = DownBlock(base_channels * 4, base_channels * 8)

        # Bottleneck
        self.bottleneck = nn.Sequential(
            ResidualConvBlock(base_channels * 8, base_channels * 16),
            nn.Dropout2d(0.3),
            ResidualConvBlock(base_channels * 16, base_channels * 16),
        )

        # -----------------
        # Decoder
        # -----------------
        self.up4 = UpBlock(
            base_channels * 16,
            base_channels * 8,
            base_channels * 8
        )

        self.up3 = UpBlock(
            base_channels * 8,
            base_channels * 4,
            base_channels * 4
        )

        self.up2 = UpBlock(
            base_channels * 4,
            base_channels * 2,
            base_channels * 2
        )

        self.up1 = UpBlock(
            base_channels * 2,
            base_channels,
            base_channels
        )

        # Final heatmap prediction
        self.final_conv = nn.Conv2d(
            base_channels,
            out_channels,
            kernel_size=1
        )
        self.final_activation = final_activation

    def forward(self, x):
        # Encoder
        s1, x = self.down1(x)
        s2, x = self.down2(x)
        s3, x = self.down3(x)
        s4, x = self.down4(x)

        # Bottleneck
        x = self.bottleneck(x)

        # Decoder
        x = self.up4(x, s4)
        x = self.up3(x, s3)
        x = self.up2(x, s2)
        x = self.up1(x, s1)

        # Final heatmap
        x = self.final_conv(x)
        if self.final_activation == "sigmoid":
            x = torch.sigmoid(x)
        return x
    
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
                 name="phase0_clean"),
            dict(level=1, prob=0.6,  epochs=8,  lr=5e-4,
                 name="phase1_stars"),
            dict(level=2, prob=0.7,  epochs=8,  lr=3e-4,
                 name="phase2_clouds"),
            dict(level=3, prob=0.8,  epochs=8,  lr=2e-4,
                 name="phase3_color"),
            dict(level=4, prob=0.9,  epochs=8,  lr=1e-4,
                 name="phase4_corrupt"),
            dict(level=5, prob=1.0,  epochs=10, lr=5e-5,
                 name="phase5_waves"),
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
        val_loader = DataLoader(val_dataset, batch_size=batch_size, pin_memory=True)  # using same data for val for simplicity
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

        # -------------------------
        # Dataset WITH distortions
        # -------------------------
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
        progressive_training("datasets/low_res_few_zombies.npz", output_dir="models", batch_size=32, use_stn=False, training_steps=None)
        progressive_training("datasets/low_res_few_zombies.npz", output_dir="models", batch_size=32, use_stn=True, training_steps=None)
    else:
        for i in range(0, 6):
            print(f"\nTesting on distortion level {i} for model trained on low_res_few_zombies:")
            results = progressive_testing("datasets/low_res_many_zombies.npz", f"models/low_res_few_zombies_phase{i}_clean_low_res_few_zombies_STN_False.pt")
            for level, metrics in results.items():
                print(
                    f"============================================"
                    f"Model: low_res_few_zombies_phase{i}_clean_low_res_few_zombies_STN_False.pt | "
                    f"Distortion Level {level} | "
                    f"MSE: {metrics['mse']:.6f} | "
                    f"MAE: {metrics['mae']:.6f}"
                    f"============================================"
                )


