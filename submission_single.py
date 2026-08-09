import gymnasium
from pettingzoo.utils import BaseWrapper
from pettingzoo.utils.env import AgentID, ObsType
from ray.rllib.algorithms.ppo import torch
from pathlib import Path
from typing import Callable

import gymnasium
from gymnasium import spaces
from pettingzoo.utils import BaseWrapper
from pettingzoo.utils.env import AgentID, ObsType
from ray.rllib.core.rl_module import MultiRLModule
import numpy as np
import torch
import os
from vision_model import load_vision_model, predict_heatmap, extract_player_state, fuse_agent_features

from utils import create_environment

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
        self.vision_model = load_vision_model(checkpoint_path)
        self.vision_model.to(self.device)
        self.vision_model.eval()
        ys, xs = np.meshgrid(
            np.arange(self.IMG_SIZE),
            np.arange(self.IMG_SIZE),
            indexing="ij"
        )

        cx, cy = self.IMG_SIZE // 2, self.IMG_SIZE // 2

        self.dx = xs - cx
        self.dy = ys - cy

        self.dist = np.sqrt(self.dx**2 + self.dy**2) + 1e-8

        # Static distance prior
        sigma = self.IMG_SIZE / 3
        self.distance_channel = np.exp(-(self.dist ** 2) / (2 * sigma ** 2))

    def observation_space(self, agent: AgentID) -> gymnasium.spaces.Space:

            spatial_size = (
                self.CHANNELS *
                self.IMG_SIZE *
                self.IMG_SIZE
            )

            total_size = spatial_size + 4

            return gymnasium.spaces.Box(
                low=-1,
                high=1,
                shape=(total_size,),
                dtype=np.float32
            )

    def observe(self, agent):
            obs = super().observe(agent)
            player_state = extract_player_state(
                super().unwrapped,
                agent,
                agents=1
            )
            heatmap = predict_heatmap(
                self.vision_model,
                obs.reshape(64, 64)
            ).astype(np.float32)
            heading_x = player_state[2]
            heading_y = player_state[3]
            alignment_channel = (self.dx * heading_x + self.dy * heading_y) / self.dist
            alignment_channel = alignment_channel.astype(np.float32)
            alignment_channel = np.maximum(alignment_channel, 0.0)
            distance_channel = self.distance_channel
            spatial = np.stack([heatmap, alignment_channel, distance_channel], axis=0)
            spatial_flat = spatial.flatten()
            final_obs = np.concatenate([
                spatial_flat,
                player_state
            ]).astype(np.float32)
            return final_obs


class CustomPredictFunction:
    """Function to use to load the trained model and predict the action"""

    def __init__(self, env: gymnasium.Env):
        current_dir = os.path.dirname(os.path.abspath(__file__))
        # Load the agent model from rllib checkpoint
        checkpoint_path = os.path.join(current_dir, "results2", "learner_group", "learner", "rl_module")
        self.modules = MultiRLModule.from_checkpoint(checkpoint_path)

    def __call__(self, observation, agent, *args, **kwargs):
        rl_module = self.modules["shared_policy"]

        obs = np.asarray(observation, dtype=np.float32)

        device = next(rl_module.parameters()).device

        obs_tensor = torch.tensor(
            obs,
            dtype=torch.float32,
            device=device
        ).unsqueeze(0)

        fwd_ins = {
            "obs": obs_tensor
        }

        with torch.no_grad():
            fwd_outputs = rl_module.forward_inference(fwd_ins)

        action_dist_class = rl_module.get_inference_action_dist_cls()

        action_dist = action_dist_class.from_logits(
            fwd_outputs["action_dist_inputs"]
        )

        action = action_dist.sample()[0].cpu().numpy()

        return action

