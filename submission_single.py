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

from utils import create_environment

ENV_SETTINGS = {
    "visual_observation": True,  # Set to True if using visual observations
    # the following parameters are only relevant if visual_observation is True
    "frame_stack": 2,  # Number of frames to stack (None for no stacking)
    "resize_dim": (15, 10),  # Tuple (width, height) to resize visual observations
}


class CustomWrapper(BaseWrapper):
    # This is an example of a custom wrapper that flattens the symbolic vector state of the environment
    # Wrapper are useful to inject state pre-processing or feature that does not need to be learned by the agent

    def observation_space(self, agent: AgentID) -> gymnasium.spaces.Space:
        space = super().observation_space(agent)

        # If the env is returning pixels, convert the flattened space to float32.
        if isinstance(space, gymnasium.spaces.Box) and space.dtype == np.uint8:
            flat_size = int(np.prod(space.shape))
            return gymnasium.spaces.Box(
                low=0.0,
                high=1.0,
                shape=(flat_size,),
                dtype=np.float32,
            )

        return spaces.flatten_space(space)

    def observe(self, agent: AgentID) -> ObsType | None:
        obs = super().observe(agent)
        if obs is None:
            return None

        flat_obs = obs.flatten().astype(np.float32)
        # Normalize pixel observations so Torch gets float input instead of Byte input.
        if flat_obs.max() > 1.0:
            flat_obs = flat_obs / 255.0

        return flat_obs


class CustomPredictFunction(Callable):
    """ This is an example of an instantiation of the CustomPredictFunction that loads a trained RLLib algorithm from
    a checkpoint and extract the policies from it"""

    def __init__(self, env):

        # Here you should load your trained model(s) from a checkpoint in your folder
        best_checkpoint = (Path("results") / "learner_group" / "learner" / "rl_module").resolve()
        self.modules = MultiRLModule.from_checkpoint(best_checkpoint)

    def __call__(self, observation, agent, *args, **kwargs):
        rl_module = self.modules[agent]
        obs = np.asarray(observation, dtype=np.float32)
        if obs.max() > 1.0:
            obs = obs / 255.0

        fwd_ins = {"obs": torch.Tensor(obs).unsqueeze(0)}
        fwd_outputs = rl_module.forward_inference(fwd_ins)
        action_dist_class = rl_module.get_inference_action_dist_cls()
        action_dist = action_dist_class.from_logits(
            fwd_outputs["action_dist_inputs"]
        )
        action = action_dist.sample()[0].numpy()
        return action

