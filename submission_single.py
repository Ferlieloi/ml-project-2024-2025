import os
from pathlib import Path

from typing import Callable
import time
from attrs import inspect
import gymnasium
import numpy as np
import torch
from gymnasium import spaces
from pettingzoo.utils import BaseWrapper
from pettingzoo.utils.env import AgentID, ObsType
from ray.rllib.core.rl_module import MultiRLModule

from bounding_box_model import ZombieBoundingBoxModel
from timer import Timer
from vision_model import extract_player_state
from zombie_features import build_features, detect_zombies
from ray.rllib.core.rl_module import MultiRLModule

# Adjust this import to match the actual filename you saved the
# HybridSearchController code under (e.g. `from sweep_search import ...`).
from sweep_search import HybridSearchController

ENV_SETTINGS = {
    "visual_observation": True,  # Set to True if using visual observations
    # the following parameters are only relevant if visual_observation is True
    "frame_stack": 1,  # Number of frames to stack (None for no stacking)
    "resize_dim": (64, 64),  # Tuple (width, height) to resize visual observations
}


class CustomWrapper(BaseWrapper):
    """Build a compact 18-dimensional observation from vision-based detections."""

    IMG_SIZE = 64

    def __init__(
        self,
        env,
        timer=None,
        timer_label="single_agent_wrapper",
        timer_summary_every=500,
    ):
        super().__init__(env)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        current_dir = os.path.dirname(os.path.abspath(__file__))
        checkpoint_path = os.path.join(
            current_dir, "models", "low_res_few_zombies_phase5_STN_True.pt"
        )
        self.bbox_model = ZombieBoundingBoxModel(
            checkpoint_path=checkpoint_path, device=self.device, use_onnx=False
        )
        if not self.bbox_model.use_onnx:
            self.bbox_model.model.eval()

        self.observe_count = 0
        self.timer = timer
        self.timer_label = timer_label
        self.timer_summary_every = max(1, int(timer_summary_every))

    def _timed(self, name):
        if self.timer is None:

            class _NullContext:
                def __enter__(self):
                    return None

                def __exit__(self, *args):
                    return False

            return _NullContext()
        return self.timer(f"{self.timer_label}.{name}")

    def observation_space(self, agent: AgentID) -> gymnasium.spaces.Space:
        return gymnasium.spaces.Box(
            low=-1,
            high=1,
            shape=(18,),
            dtype=np.float32,
        )

    def reset(self, seed=None, options=None):
        with self._timed("reset"):
            return super().reset(seed=seed, options=options)

    def step(self, action):
        with self._timed("step_total"):
            with self._timed("step_super"):
                result = super().step(action)
            self.observe_count += 1

            if (
                self.timer is not None
                and self.observe_count % self.timer_summary_every == 0
            ):
                self.timer.print_summary(every_n_steps=self.timer_summary_every)
            return result

    def observe(self, agent):
        with self._timed("observe_total"):
            with self._timed("observe_super"):
                obs = super().observe(agent)

            with self._timed("observe_extract_player"):
                player_state = extract_player_state(
                    super().unwrapped,
                    agent,
                    agents=1,
                )
                if isinstance(player_state, tuple):
                    me_state, _ = player_state
                    player_state = me_state

                player_state = np.asarray(player_state, dtype=np.float32)
                heading_x = float(player_state[2])
                heading_y = float(player_state[3])

            with self._timed("observe_detect_zombies"):
                image = np.asarray(obs, dtype=np.float32).reshape(64, 64)
                if image.max() > 1.0:
                    image /= 255.0
                centers = self.bbox_model.predict_zombies_timed(image)

            with self._timed("observe_build_features"):
                zombie_features = build_features(centers, heading_x, heading_y)
                wall_features = self.get_wall_distances(agent)
                return np.concatenate(
                    (
                        wall_features,
                        zombie_features,
                    )
                ).astype(np.float32)

    def get_wall_distances(self, agent):
        archers = list(self.unwrapped.archer_list)

        if not archers:
            return np.zeros(4, dtype=np.float32)

        archer = next(
            (
                candidate
                for candidate in archers
                if getattr(candidate, "agent_name", None) == agent
            ),
            None,
        )
        if archer is None:
            return np.zeros(4, dtype=np.float32)
        x, y = archer.rect.center
        width = self.unwrapped.screen.get_width()
        height = self.unwrapped.screen.get_height()

        left = x / width
        right = (width - x) / width
        top = y / height
        bottom = (height - y) / height

        return np.array(
            [left, right, top, bottom],
            dtype=np.float32,
        )


def zombie_detected(obs) -> bool:
    obs = np.asarray(obs, dtype=np.float32)

    for slot in range(3):
        confidence_index = 6 + slot * 4 + 3
        if obs[confidence_index] > 0.1:
            return True

    return False


class CustomPredictFunction:
    """Function to use to load the trained model and predict the action"""

    def __init__(self, env: gymnasium.Env):
        current_dir = os.path.dirname(os.path.abspath(__file__))
        checkpoint_root = Path(
            os.environ.get(
                "KAZ_CHECKPOINT_PATH",
                os.path.join(current_dir, "attack_final_stage2", "best"),
            )
        ).resolve()
        nested_module_path = (
            checkpoint_root / "learner_group" / "learner" / "rl_module"
        )
        checkpoint_path = (
            nested_module_path if nested_module_path.exists() else checkpoint_root
        )
        if not checkpoint_path.exists():
            raise FileNotFoundError(
                f"Could not find the RLlib checkpoint at {checkpoint_path}"
            )

        self.modules = MultiRLModule.from_checkpoint(checkpoint_path)
        rl_module = self.modules["shared_policy"]
        first_weight = next(
            value
            for name, value in rl_module.state_dict().items()
            if name.endswith("weight") and value.ndim == 2
        )
        if int(first_weight.shape[1]) != 18:
            raise ValueError(
                f"Checkpoint expects {int(first_weight.shape[1])} observation "
                "features, but the current wrapper emits 18. Select a compatible "
                "checkpoint with KAZ_CHECKPOINT_PATH."
            )

        # Deterministic sweep-search fallback, used whenever no zombie
        # is confidently detected on screen.
        self.search_controllers = {
            agent: HybridSearchController() for agent in env.possible_agents
        }

    def __call__(self, observation, agent, *args, **kwargs):
        rl_module = self.modules["shared_policy"]

        obs = np.asarray(observation, dtype=np.float32)

        # First 6 values of the observation are the geometric search
        # state HybridSearchController expects:
        #   [left, right, top, bottom, heading_x, heading_y]
        search_state = obs[:6]
        has_zombie = zombie_detected(obs)

        device = next(rl_module.parameters()).device

        obs_tensor = torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)

        fwd_ins = {"obs": obs_tensor}

        with torch.no_grad():
            fwd_outputs = rl_module.forward_inference(fwd_ins)

        # Evaluation should be reproducible.  PPO's categorical mode is the
        # argmax action; sampling here made checkpoint comparisons noisy.
        rl_action = int(
            torch.argmax(fwd_outputs["action_dist_inputs"], dim=-1)[0]
            .detach()
            .cpu()
            .item()
        )

        # HybridSearchController owns the switching logic: it runs the
        # deterministic sweep search while no zombie is confidently
        # seen, and hands full control to the RL action once one is
        # confirmed (with a couple of steps of debounce in each
        # direction so detection flicker doesn't cause thrashing).
        return self.search_controllers[agent].select_action(
            search_state=search_state,
            zombie_detected=has_zombie,
            rl_action=rl_action,
        )
