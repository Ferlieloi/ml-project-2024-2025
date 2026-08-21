

from torch import nn
import torch
import torch.nn.functional as F
import numpy as np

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
        x = self.stn(x)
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
    def __init__(self, in_channels=1, out_channels=1, base_channels=32, final_activation="sigmoid"):
        super().__init__()

        self.down1 = DownBlock(in_channels, base_channels)
        self.down2 = DownBlock(base_channels, base_channels * 2)
        self.down3 = DownBlock(base_channels * 2, base_channels * 4)
        self.down4 = DownBlock(base_channels * 4, base_channels * 8)

        self.bottleneck = nn.Sequential(
            ResidualConvBlock(base_channels * 8, base_channels * 16),
            nn.Dropout2d(0.3),
            ResidualConvBlock(base_channels * 16, base_channels * 16),
        )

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

        self.final_conv = nn.Conv2d(
            base_channels,
            out_channels,
            kernel_size=1
        )
        self.final_activation = final_activation

    def forward(self, x):
        s1, x = self.down1(x)
        s2, x = self.down2(x)
        s3, x = self.down3(x)
        s4, x = self.down4(x)

        x = self.bottleneck(x)

        x = self.up4(x, s4)
        x = self.up3(x, s3)
        x = self.up2(x, s2)
        x = self.up1(x, s1)

        x = self.final_conv(x)
        if self.final_activation == "sigmoid":
            x = torch.sigmoid(x)
        return x
    

def load_vision_model(checkpoint_path):
    if "True" in checkpoint_path:
        model = STNDetector(SmallUNet(in_channels=1, out_channels=1, base_channels=32), in_channels=1, input=(64, 64))
    else:
        model = SmallUNet(in_channels=1, out_channels=1, base_channels=32)

    state_dict = torch.load(checkpoint_path, map_location="cpu")
    model.load_state_dict(state_dict["model"])
    model.eval()
    return model

def predict_heatmap(model, image):
    device = next(model.parameters()).device
    with torch.inference_mode():
        # Keep detector inference in FP32 because reduced-precision
        # experiments produced unreliable heatmaps.
        input_tensor = (
            torch.from_numpy(image).unsqueeze(0).unsqueeze(0).float().to(device)
        )
        return model(input_tensor)

def extract_player_state(env, agent_id, agents=1):
    for archer in env.unwrapped.archer_list:
        if archer.agent_name == agent_id:
            return archer.vector_state

    return np.zeros(4, dtype=np.float32)
        
def fuse_agent_features(heatmap, state_vector):
    flat_heatmap = heatmap.flatten()
    fused_features = np.concatenate([flat_heatmap, state_vector])
    return fused_features

