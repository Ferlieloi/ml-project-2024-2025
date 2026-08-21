"""Ground-truth evaluation adapter for isolating policy vs. vision failures.

This file is diagnostic only and is not a tournament submission: the central
evaluation requires visual observations.
"""

import os
from pathlib import Path

import numpy as np
import torch
from ray.rllib.core.rl_module import MultiRLModule

from ground_truth_wrapper import GroundTruthFeatureWrapper as CustomWrapper
from sweep_search import HybridSearchController


ENV_SETTINGS = {
    "visual_observation": False,
    "frame_stack": None,
    "resize_dim": None,
}


def zombie_detected(observation) -> bool:
    obs = np.asarray(observation, dtype=np.float32)
    return any(obs[index] > 0.1 for index in (9, 13, 17))


class CustomPredictFunction:
    def __init__(self, env):
        package_dir = Path(__file__).resolve().parent
        checkpoint_root = Path(
            os.environ.get(
                "KAZ_CHECKPOINT_PATH",
                package_dir / "attack_final_stage1" / "best",
            )
        ).resolve()
        nested = checkpoint_root / "learner_group" / "learner" / "rl_module"
        module_path = nested if nested.exists() else checkpoint_root
        self.modules = MultiRLModule.from_checkpoint(module_path)
        self.search_controller = HybridSearchController()

    def __call__(self, observation, agent, *args, **kwargs):
        obs = np.asarray(observation, dtype=np.float32)
        module = self.modules["shared_policy"]
        device = next(module.parameters()).device
        tensor = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
        with torch.no_grad():
            outputs = module.forward_inference({"obs": tensor})
        action = int(torch.argmax(outputs["action_dist_inputs"], dim=-1)[0].item())
        return self.search_controller.select_action(
            search_state=obs[:6],
            zombie_detected=zombie_detected(obs),
            rl_action=action,
        )
