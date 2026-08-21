import gymnasium
from pettingzoo.utils import BaseWrapper
from pettingzoo.utils.env import AgentID, ObsType
from ray.rllib.algorithms.ppo import torch
import gymnasium
from gymnasium import spaces
import numpy as np
import torch
import os
from bounding_box_model import ZombieBoundingBoxModel

ENV_SETTINGS = {
    "visual_observation": True,  # Set to True if using visual observations
    # the following parameters are only relevant if visual_observation is True
    "frame_stack": 1,  # Number of frames to stack (None for no stacking)
    "resize_dim": (64, 64),  # Tuple (width, height) to resize visual observations
}



class CustomWrapper(BaseWrapper):
    # This is an example of a custom wrapper that flattens the symbolic vector state of the environment
    # Wrapper are useful to inject state pre-processing or feature that does not need to be learned by the agent

    IMG_SIZE = 64
    CHANNELS = 3

    def __init__(self, env):
        super().__init__(env)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        current_dir = os.path.dirname(os.path.abspath(__file__))
        checkpoint_path = os.path.join(current_dir, "models_2agents", "low_res_few_zombies_phase5_STN_True.pt")
        self.detector = ZombieBoundingBoxModel(checkpoint_path=checkpoint_path, device=self.device)


    def observation_space(self, agent: AgentID) -> gymnasium.spaces.Space:
            # Observation is a variable-length sequence of bounding boxes.
            # Each box is represented as a 4-tuple: (x1, x2, y1, y2)
            # Use a Sequence space with a Box element describing one box.
            box_space = spaces.Box(low=0, high=self.IMG_SIZE, shape=(4,), dtype=np.int32)
            return spaces.Sequence(box_space)

    def observe(self, agent):
            obs = super().observe(agent)
            img = obs.reshape(self.IMG_SIZE, self.IMG_SIZE)
            try:
                boxes = self.detector.predict_bounding_boxes(img)
            except Exception:
                boxes = []

            out: list[tuple[int, int, int, int]] = []
            for b in boxes:
                x1, y1, x2, y2 = int(b.x1), int(b.y1), int(b.x2), int(b.y2)
                out.append((x1, x2, y1, y2))

            return out



