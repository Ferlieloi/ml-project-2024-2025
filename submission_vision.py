"""Portable FP32 zombie-detection submission."""

import os
from pathlib import Path

import gymnasium
import numpy as np
import torch
from gymnasium import spaces
from pettingzoo.utils import BaseWrapper
from pettingzoo.utils.env import AgentID

from bounding_box_model import ZombieBoundingBoxModel


ENV_SETTINGS = {
    "visual_observation": True,
    "frame_stack": 1,
    "resize_dim": (64, 64),
}

BASE_DIR = Path(__file__).resolve().parent


def _resolve_vision_checkpoint() -> Path:
    configured = os.environ.get("KAZ_VISION_MODEL_PATH")
    candidates = [
        Path(configured).expanduser() if configured else None,
        BASE_DIR / "models" / "low_res_few_zombies_phase5_STN_True.pt",
        BASE_DIR / "low_res_few_zombies_phase5_STN_True.pt",
        BASE_DIR / "models_2agents" / "low_res_few_zombies_phase5_STN_True.pt",
    ]
    for candidate in candidates:
        if candidate is not None and candidate.is_file():
            return candidate.resolve()
    checked = "\n  - ".join(str(path) for path in candidates if path is not None)
    raise FileNotFoundError(f"Could not find the zombie detector. Checked:\n  - {checked}")


class CustomWrapper(BaseWrapper):
    """Convert a visual observation into a sequence of zombie boxes."""

    IMG_SIZE = 64

    def __init__(self, env):
        super().__init__(env)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.detector = ZombieBoundingBoxModel(
            checkpoint_path=_resolve_vision_checkpoint(),
            device=device,
            use_onnx=False,
            heatmap_threshold=float(os.environ.get("KAZ_HEATMAP_THRESHOLD", "0.65")),
        )

    def observation_space(self, agent: AgentID) -> gymnasium.spaces.Space:
        # Each box uses the template's (x1, x2, y1, y2) ordering.
        box_space = spaces.Box(
            low=0,
            high=self.IMG_SIZE,
            shape=(4,),
            dtype=np.int32,
        )
        return spaces.Sequence(box_space)

    def observe(self, agent):
        observation = np.asarray(super().observe(agent), dtype=np.float32)
        image = observation.reshape(self.IMG_SIZE, self.IMG_SIZE)
        if image.max() > 1.0:
            image /= 255.0
        boxes = self.detector.predict_bounding_boxes(image)
        return tuple(
            (int(box.x1), int(box.x2), int(box.y1), int(box.y2))
            for box in boxes
        )
