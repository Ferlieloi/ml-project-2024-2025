import gymnasium
import numpy as np
from pettingzoo.utils import BaseWrapper
from pettingzoo.utils.env import AgentID

from utils import sprite_to_image_points
from timer import Timer
from zombie_features import build_features


class GroundTruthFeatureWrapper(BaseWrapper):
    """Build RL observations from the true game-state positions instead of vision output."""

    def __init__(
        self,
        env,
        timer=None,
        timer_label="ground_truth_wrapper",
        timer_summary_every=1000,
    ):
        super().__init__(env)
        self.img_size = 64
        self.timer = timer
        self.timer_label = timer_label
        self.timer_summary_every = max(1, int(timer_summary_every))
        self._step_count = 0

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
        return gymnasium.spaces.Box(low=-1.0, high=1.0, shape=(18,), dtype=np.float32)

    def reset(self, seed=None, options=None):
        with self._timed("reset"):
            self._step_count = 0
            return super().reset(seed=seed, options=options)

    def step(self, action):
        with self._timed("step_total"):
            with self._timed("step_super"):
                result = super().step(action)
            self._step_count += 1
            if (
                self.timer is not None
                and self._step_count % self.timer_summary_every == 0
            ):
                self.timer.print_summary(every_n_steps=self.timer_summary_every)

            return result

    def observe(self, agent: AgentID):
        with self._timed("observe_total"):
            with self._timed("observe_get_archer"):
                archer_sprites = getattr(self.unwrapped, "archer_list", [])
                archer_sprite = next(
                    (
                        sprite
                        for sprite in archer_sprites
                        if getattr(sprite, "agent_name", None) == agent
                    ),
                    None,
                )

            if archer_sprite is None:
                with self._timed("observe_empty"):
                    return np.zeros(18, dtype=np.float32)

            with self._timed("observe_heading"):
                state = np.asarray(
                    getattr(archer_sprite, "vector_state", np.zeros(4)),
                    dtype=np.float32,
                )
                heading_x = float(state[2])
                heading_y = float(state[3])

            with self._timed("observe_collect_zombies"):
                zombie_sprites = getattr(self.unwrapped, "zombie_list", [])
                zombie_centers = []
                for zombie in zombie_sprites:
                    rect = getattr(zombie, "rect", None)
                    if rect is not None:
                        zombie_centers.append(rect.center)

            with self._timed("observe_map_points"):
                if zombie_centers:
                    mapped_points = sprite_to_image_points(
                        archer_center=archer_sprite,
                        zombie_centers=zombie_centers,
                        crop_size=512,
                        resize_dim=(self.img_size, self.img_size),
                    )
                    gt_centers = [(float(x), float(y), 1.0) for x, y in mapped_points]
                else:
                    gt_centers = []

            with self._timed("observe_build_features"):
                zombie_features = build_features(gt_centers, heading_x, heading_y)
                wall_features = self.get_wall_distances()
                return np.concatenate(
                    (
                        wall_features,
                        zombie_features,
                    )
                ).astype(np.float32)

    def get_wall_distances(self):
        archers = list(self.unwrapped.archer_list)

        if not archers:
            return np.zeros(4, dtype=np.float32)

        archer = archers[0]

        x, y = archer.rect.center
        width = self.unwrapped.screen.get_width()
        height = self.unwrapped.screen.get_height()

        left = x / width
        right = (width - x) / width
        top = y / height
        bottom = (height - y) / height

        return np.array([left, right, top, bottom], dtype=np.float32)

    import numpy as np


def zombie_detected(obs) -> bool:
    obs = np.asarray(obs, dtype=np.float32)

    for slot in range(3):
        confidence_index = 6 + slot * 4 + 3
        if obs[confidence_index] > 0.1:
            return True

    return False
