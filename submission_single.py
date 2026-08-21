import os
from pathlib import Path

import gymnasium
import numpy as np
import torch
from pettingzoo.utils import BaseWrapper
from pettingzoo.utils.env import AgentID

from bounding_box_model import ZombieBoundingBoxModel
from vision_model import extract_player_state
from zombie_features import build_features
from ray.rllib.core.rl_module import MultiRLModule

from sweep_search import LEFT, RIGHT, HybridSearchController, SearchConfig

ENV_SETTINGS = {
    "visual_observation": True,  # Set to True if using visual observations
    # the following parameters are only relevant if visual_observation is True
    "frame_stack": 1,  # Number of frames to stack (None for no stacking)
    "resize_dim": (64, 64),  # Tuple (width, height) to resize visual observations
}

BASE_DIR = Path(__file__).resolve().parent


def _env_flag(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() not in {"0", "false", "no", "off"}


def _resolve_vision_checkpoint() -> Path:
    """Find detector weights relative to this submission on any machine."""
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


def _as_module_checkpoint(path: Path) -> Path | None:
    """Accept an RLlib algorithm root or a direct MultiRLModule checkpoint."""
    path = path.resolve()
    nested = path / "learner_group" / "learner" / "rl_module"
    if nested.is_dir():
        return nested
    if (path / "metadata.json").is_file() and (path / "shared_policy").is_dir():
        return path
    return None


def _resolve_policy_checkpoint() -> Path:
    configured = os.environ.get("KAZ_CHECKPOINT_PATH")
    candidates = [
        Path(configured).expanduser() if configured else None,
        BASE_DIR / "models" / "final_rl_module",
        BASE_DIR / "final_rl_module",
        BASE_DIR / "attack_final_stage2" / "best",
        BASE_DIR / "best",
    ]
    for candidate in candidates:
        if candidate is None or not candidate.exists():
            continue
        resolved = _as_module_checkpoint(candidate)
        if resolved is not None:
            return resolved
    checked = "\n  - ".join(str(path) for path in candidates if path is not None)
    raise FileNotFoundError(f"Could not find the RL policy checkpoint. Checked:\n  - {checked}")


class CustomWrapper(BaseWrapper):
    """Build a compact 18-dimensional observation from vision-based detections."""

    IMG_SIZE = 64

    def __init__(
        self,
        env,
        timer=None,
        timer_label="single_agent_wrapper",
        timer_summary_every=500,
        heatmap_threshold=None,
    ):
        super().__init__(env)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if heatmap_threshold is None:
            heatmap_threshold = float(
                os.environ.get("KAZ_HEATMAP_THRESHOLD", "0.45")
            )
        self.bbox_model = ZombieBoundingBoxModel(
            checkpoint_path=_resolve_vision_checkpoint(),
            device=self.device,
            use_onnx=False,
            heatmap_threshold=float(heatmap_threshold),
        )
        if not self.bbox_model.use_onnx:
            self.bbox_model.model.eval()

        self.observe_count = 0
        self.timer = timer
        self.timer_label = timer_label
        self.timer_summary_every = max(1, int(timer_summary_every))
        self.episode_index = 0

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
            self.episode_index += 1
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

    def __init__(
        self,
        env: gymnasium.Env,
        checkpoint_path=None,
        split_sweep=None,
        reset_sweep_each_episode=None,
    ):
        if checkpoint_path is None:
            checkpoint_path = _resolve_policy_checkpoint()
        else:
            checkpoint_path = _as_module_checkpoint(Path(checkpoint_path))
            if checkpoint_path is None:
                raise FileNotFoundError("Invalid RL policy checkpoint")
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
        possible_agents = list(env.possible_agents)
        if split_sweep is None:
            split_sweep = _env_flag("KAZ_SPLIT_SWEEP", True)
        use_split_sweep = len(possible_agents) > 1 and bool(split_sweep)
        self.search_controllers = {}
        for index, agent in enumerate(possible_agents):
            if use_split_sweep:
                initial_direction = LEFT if index % 2 == 0 else RIGHT
                config = SearchConfig(initial_search_direction=initial_direction)
            else:
                config = SearchConfig()
            self.search_controllers[agent] = HybridSearchController(config=config)

        self.env = env
        self._episode_index = getattr(env, "episode_index", None)
        if reset_sweep_each_episode is None:
            reset_sweep_each_episode = _env_flag("KAZ_RESET_SWEEP", True)
        self.reset_sweep_each_episode = bool(reset_sweep_each_episode)

    def __call__(self, observation, agent, *args, **kwargs):
        episode_index = getattr(self.env, "episode_index", None)
        if self.reset_sweep_each_episode and episode_index != self._episode_index:
            for controller in self.search_controllers.values():
                controller.reset()
            self._episode_index = episode_index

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
