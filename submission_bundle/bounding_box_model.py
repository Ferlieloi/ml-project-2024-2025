from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from vision_model import load_vision_model, predict_heatmap
from zombie_features import CENTER, HALF, NUM_ZOMBIE_SLOTS


@dataclass(frozen=True)
class BoundingBox:

    x1: int
    y1: int
    x2: int
    y2: int
    score: float


class ZombieBoundingBoxModel:

    def __init__(
        self,
        checkpoint_path: str | Path | None = None,
        *,
        onnx_path: str | Path | None = None,
        use_onnx: bool = False,
        heatmap_threshold: float = 0.65,
        support_ratio: float = 0.75,
        min_component_size: int = 6,
        peak_kernel_size: int = 5,
        min_peak_distance: int = 4,
        sprite_size: int = 32,
        crop_size: int = 512,
        device: torch.device | None = None,
    ) -> None:
        package_directory = Path(__file__).resolve().parent
        if checkpoint_path is None:
            checkpoint_path = (
                package_directory / "models" / "low_res_few_zombies_phase5_STN_True.pt"
            )

        if onnx_path is None:
            onnx_path = package_directory / "models" / "zombie_detector.onnx"

        self.use_onnx = use_onnx

        self.heatmap_threshold = float(heatmap_threshold)
        self.support_ratio = float(support_ratio)
        self.min_component_size = int(min_component_size)
        self.peak_kernel_size = int(peak_kernel_size)
        self.min_peak_distance = int(min_peak_distance)
        self.sprite_size = int(sprite_size)
        self.crop_size = int(crop_size)

        if self.use_onnx:

            import onnxruntime as ort

            sess_options = ort.SessionOptions()
            sess_options.graph_optimization_level = (
                ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            )

            self.session = ort.InferenceSession(
                str(onnx_path),
                sess_options=sess_options,
                providers=[
                    "CUDAExecutionProvider",
                    "CPUExecutionProvider",
                ],
            )

            self.input_name = self.session.get_inputs()[0].name
            self.output_name = self.session.get_outputs()[0].name

            print("ONNX Runtime providers:")
            print(self.session.get_providers())

            # The torch device is still useful for the
            # post-processing code.
            self.device = torch.device("cpu")

            self.model = None

        else:
            self.device = device or torch.device(
                "cuda" if torch.cuda.is_available() else "cpu"
            )

            self.model = load_vision_model(str(checkpoint_path)).to(self.device)

            self.model.eval()

            self.session = None
            self.input_name = None
            self.output_name = None

        self.max_pool = torch.nn.MaxPool2d(
            kernel_size=self.peak_kernel_size,
            stride=1,
            padding=self.peak_kernel_size // 2,
        ).to(self.device)

    def predict_heatmap(self, image: np.ndarray) -> np.ndarray:
        if self.use_onnx:

            input_tensor = np.asarray(
                image,
                dtype=np.float32,
            )

            if input_tensor.ndim != 2:
                raise ValueError(
                    f"Expected image shape (H, W), " f"got {input_tensor.shape}"
                )

            input_tensor = input_tensor[None, None, :, :]

            output = self.session.run(
                [self.output_name],
                {self.input_name: input_tensor},
            )[0]

            return output[0, 0]

        # ---------------------------------------------------------
        # PyTorch path
        # ---------------------------------------------------------

        return predict_heatmap(self.model, image)

    def find_peak_centers(
        self, heatmap_tensor: torch.Tensor | np.ndarray
    ) -> list[tuple[int, int, float]]:

        if isinstance(heatmap_tensor, np.ndarray):
            heatmap_tensor = torch.from_numpy(heatmap_tensor)

        heatmap_tensor = heatmap_tensor.float()

        if heatmap_tensor.ndim == 2:
            heatmap_tensor = heatmap_tensor.unsqueeze(0).unsqueeze(0)

        elif heatmap_tensor.ndim == 3:
            heatmap_tensor = heatmap_tensor.unsqueeze(0)

        support_threshold = max(
            0.1,
            self.heatmap_threshold * self.support_ratio,
        )

        with torch.inference_mode():

            pooled = self.max_pool(heatmap_tensor)

            local_maxima = (heatmap_tensor >= self.heatmap_threshold) & (
                heatmap_tensor >= pooled
            )

            candidate_coords = torch.nonzero(
                local_maxima.squeeze(),
                as_tuple=False,
            )

            if candidate_coords.numel() == 0:
                return []

            heatmap_2d = heatmap_tensor.squeeze()

            scores = heatmap_2d[
                candidate_coords[:, 0],
                candidate_coords[:, 1],
            ]

            binary_mask = (heatmap_2d >= support_threshold).float()

            component_counts = (
                F.avg_pool2d(
                    binary_mask.unsqueeze(0).unsqueeze(0),
                    kernel_size=3,
                    stride=1,
                    padding=1,
                )
                * 9.0
            )

            candidate_supports = component_counts.squeeze()[
                candidate_coords[:, 0],
                candidate_coords[:, 1],
            ]

        coords_cpu = candidate_coords.cpu().numpy()
        scores_cpu = scores.cpu().numpy()
        supports_cpu = candidate_supports.cpu().numpy()

        order = np.argsort(-scores_cpu)

        accepted_rc: list[tuple[int, int, float]] = []

        for idx in order:

            r, c = coords_cpu[idx]

            score = float(scores_cpu[idx])

            support = float(supports_cpu[idx])

            if support < min(
                self.min_component_size,
                9,
            ):
                continue

            if any(
                abs(r - ar) <= self.min_peak_distance
                and abs(c - ac) <= self.min_peak_distance
                for ar, ac, _ in accepted_rc
            ):
                continue

            accepted_rc.append(
                (
                    int(r),
                    int(c),
                    score,
                )
            )

        return [(c, r, s) for r, c, s in accepted_rc]

    def _has_support(
        self, heatmap_tensor: torch.Tensor, r: int, c: int, support_threshold: float
    ) -> bool:

        mask = heatmap_tensor >= support_threshold
        if not bool(mask[r, c]):
            return False

        visited = torch.zeros_like(mask, dtype=torch.bool)
        stack = [(r, c)]
        component_size = 0
        height, width = heatmap_tensor.shape

        while stack:
            cr, cc = stack.pop()
            if visited[cr, cc] or not bool(mask[cr, cc]):
                continue
            visited[cr, cc] = True
            component_size += 1
            if component_size >= self.min_component_size:
                return True

            for nr in range(max(0, cr - 1), min(height, cr + 2)):
                for nc in range(max(0, cc - 1), min(width, cc + 2)):
                    if not visited[nr, nc] and bool(mask[nr, nc]):
                        stack.append((nr, nc))

        return False

    def centers_to_bounding_boxes(
        self, centers: list[tuple[int, int, float]], image_shape: tuple[int, int]
    ) -> list[BoundingBox]:

        image_h, image_w = image_shape
        box_w = max(1, round(self.sprite_size * image_w / self.crop_size))
        box_h = max(1, round(self.sprite_size * image_h / self.crop_size))

        half_w = box_w // 2
        half_h = box_h // 2

        boxes: list[BoundingBox] = []
        for x, y, score in centers:
            x1 = max(0, x - half_w)
            y1 = max(0, y - half_h)
            x2 = min(image_w, x1 + box_w)
            y2 = min(image_h, y1 + box_h)

            if x2 <= x1:
                x2 = min(image_w, x1 + 1)
            if y2 <= y1:
                y2 = min(image_h, y1 + 1)

            boxes.append(BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2, score=score))

        return boxes

    def predict_bounding_boxes(self, image: np.ndarray) -> list[BoundingBox]:

        heatmap = self.predict_heatmap(image)
        centers = self.find_peak_centers(heatmap)
        # PyTorch returns (N, C, H, W), while the optional ONNX path returns
        # (H, W).  Bounding-box geometry only needs the final spatial axes.
        return self.centers_to_bounding_boxes(centers, tuple(heatmap.shape[-2:]))

    def predict_zombies_timed(
        self, image: np.ndarray
    ) -> list[tuple[float, float, float]]:
        """Detects and sorts zombie centers nearest-first with timing instrumentation."""

        # 1. Forward Pass (GPU)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        heatmap_tensor = self.predict_heatmap(image)
        if self.device.type == "cuda":
            torch.cuda.synchronize()

        # 2. Peak Detection & NMS
        centers = self.find_peak_centers(heatmap_tensor)

        if not centers:
            return []

        # 3. Vectorized Nearest-First Sorting
        centers_arr = np.asarray(centers, dtype=np.float32)
        dx = centers_arr[:, 0] - CENTER
        dy = centers_arr[:, 1] - CENTER
        sq_dist = dx * dx + dy * dy

        sort_idx = np.argsort(sq_dist)[:NUM_ZOMBIE_SLOTS]
        sorted_centers = centers_arr[sort_idx]

        return [(float(x), float(y), float(conf)) for x, y, conf in sorted_centers]

    def __call__(self, image: np.ndarray) -> list[BoundingBox]:
        return self.predict_bounding_boxes(image)
