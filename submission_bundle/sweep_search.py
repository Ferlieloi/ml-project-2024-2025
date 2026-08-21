from __future__ import annotations

from dataclasses import dataclass
from math import atan2, degrees
from typing import Optional

import numpy as np

# ============================================================
# KAZ ACTIONS
# ============================================================

FORWARD = 0
BACKWARD = 1
LEFT = 2
RIGHT = 3
ATTACK = 4
NOOP = 5


# ============================================================
# SEARCH STATES
# ============================================================

SEARCH_HEIGHT = "HEIGHT"
SEARCH_TURN = "TURN"
SEARCH_FORWARD = "FORWARD"
SEARCH_BACKWARD = "BACKWARD"


# ============================================================
# CONFIGURATION
# ============================================================


@dataclass
class SearchConfig:
    # --------------------------------------------------------
    # Vertical search band.
    #
    # bottom is assumed normalized to [0, 1].
    #
    # Correct height means:
    #     bottom_min <= bottom <= bottom_max
    # --------------------------------------------------------

    bottom_min: float = 0.25
    bottom_max: float = 0.33
    target_bottom: float = 0.29

    # --------------------------------------------------------
    # Desired distance from side walls.
    #
    # During the horizontal sweep we reverse direction when
    # the relevant wall distance becomes <= side_min.
    # --------------------------------------------------------

    side_min: float = 0.19
    side_max: float = 0.22
    target_side: float = 0.205

    # --------------------------------------------------------
    # Number of degrees considered "close enough" to the
    # desired heading.
    #
    # One LEFT/RIGHT action is approximately 10 degrees.
    # --------------------------------------------------------

    turn_tolerance_deg: float = 7.0

    # --------------------------------------------------------
    # Start horizontal sweep by moving right.
    # --------------------------------------------------------

    initial_search_direction: int = RIGHT

    # --------------------------------------------------------
    # Zombie detection hysteresis.
    # --------------------------------------------------------

    # Switch immediately on a confident detection.  The detector already has
    # a high threshold, and delaying combat by a second frame created a
    # train/evaluation mismatch and could move a newly seen target off-screen.
    zombie_confirm_steps: int = 1
    zombie_lost_steps: int = 2


# ============================================================
# HYBRID SEARCH CONTROLLER
# ============================================================


class HybridSearchController:
    """
    Deterministic controller used whenever there is no zombie.

    State machine:

        HEIGHT
           |
           v
        TURN
           |
           v
        FORWARD <------+
           |           |
           v           |
        BACKWARD ------+

    Meaning:

        HEIGHT:
            Get to the allowed vertical band.

        TURN:
            Turn once so that the character faces the chosen
            horizontal sweep direction.

        FORWARD:
            Move forward (UP) until the forward wall is close.

        BACKWARD:
            Move backward (DOWN) until the opposite wall is close.

    IMPORTANT:
        The character does NOT turn around at each wall.

        Example with sweep heading RIGHT:

            facing RIGHT

            UP   -> move right
            DOWN -> move left

        Therefore:

            right wall reached
                -> DOWN
                -> travel back toward left wall

            left wall reached
                -> UP
                -> travel back toward right wall

        The horizontal body heading remains unchanged throughout
        the sweep.

    If the vertical position leaves the allowed band during the
    sweep, the controller immediately returns to HEIGHT.
    """

    def __init__(
        self,
        config: Optional[SearchConfig] = None,
        verbose: bool = False,
    ):
        self.config = config or SearchConfig()
        self.verbose = verbose
        self.reset()

    # ========================================================
    # RESET
    # ========================================================

    def reset(self):
        # RL/search mode.
        self.mode = "SEARCH"

        # Zombie hysteresis.
        self.zombie_seen_count = 0
        self.zombie_lost_count = 0

        # Horizontal sweep direction.
        #
        # IMPORTANT:
        # This is the direction the CHARACTER FACES.
        #
        # It does not change when hitting a wall.
        self.search_direction = self.config.initial_search_direction

        # Explicit search state machine.
        self._search_state = SEARCH_HEIGHT

    # ========================================================
    # PUBLIC ACTION SELECTION
    # ========================================================

    def select_action(
        self,
        search_state,
        zombie_detected: bool,
        rl_action: int,
    ) -> int:

        search_state = np.asarray(
            search_state,
            dtype=np.float32,
        )

        # ----------------------------------------------------
        # Zombie detection hysteresis.
        # ----------------------------------------------------

        if zombie_detected:
            self.zombie_seen_count += 1
            self.zombie_lost_count = 0

        else:
            self.zombie_lost_count += 1
            self.zombie_seen_count = 0

        # ----------------------------------------------------
        # SEARCH -> RL
        # ----------------------------------------------------

        if (
            self.mode == "SEARCH"
            and self.zombie_seen_count >= self.config.zombie_confirm_steps
        ):
            self.mode = "RL"

        # ----------------------------------------------------
        # RL -> SEARCH
        #
        # Re-enter through HEIGHT so that the deterministic
        # controller first establishes the correct vertical
        # position again.
        # ----------------------------------------------------

        elif (
            self.mode == "RL"
            and self.zombie_lost_count >= self.config.zombie_lost_steps
        ):
            self.mode = "SEARCH"
            self._search_state = SEARCH_HEIGHT

        # ----------------------------------------------------
        # RL gets complete control when zombie is detected.
        # ----------------------------------------------------

        if self.mode == "RL":
            return int(rl_action)

        # ----------------------------------------------------
        # Deterministic search.
        # ----------------------------------------------------

        return self.search_action(search_state)

    # ========================================================
    # SEARCH STATE MACHINE
    # ========================================================

    def search_action(self, obs: np.ndarray) -> int:
        """
        obs:

            [left, right, top, bottom, heading_x, heading_y]

        State machine:

            HEIGHT
              |
              v
            TURN
              |
              v
            FORWARD
              |
              v
            BACKWARD
              |
              +------> FORWARD
        """

        bottom = float(obs[3])

        at_correct_height = self.config.bottom_min <= bottom <= self.config.bottom_max

        # ----------------------------------------------------
        # HEIGHT
        #
        # Get to the correct vertical band first.
        # ----------------------------------------------------

        if self._search_state == SEARCH_HEIGHT:

            if at_correct_height:
                self._search_state = SEARCH_TURN

            else:
                return self._height_action(obs)

        # ----------------------------------------------------
        # TURN
        #
        # Turn ONCE to the selected horizontal heading.
        # ----------------------------------------------------

        if self._search_state == SEARCH_TURN:

            # If height has become invalid, return to HEIGHT.
            if not at_correct_height:
                self._search_state = SEARCH_HEIGHT
                return self._height_action(obs)

            action, aligned = self._turn_to_sweep_heading(obs)

            if aligned:
                self._search_state = SEARCH_FORWARD

                # Already facing the desired direction.
                # Start moving immediately.
                return FORWARD

            return action

        # ----------------------------------------------------
        # FORWARD
        #
        # UP means movement in the current facing direction.
        # ----------------------------------------------------

        if self._search_state == SEARCH_FORWARD:

            # Height always has priority.
            if not at_correct_height:
                self._search_state = SEARCH_HEIGHT
                return self._height_action(obs)

            # Reached forward wall.
            if self._at_forward_wall(obs):
                self._search_state = SEARCH_BACKWARD

                # Reverse travel WITHOUT rotating.
                return BACKWARD

            return FORWARD

        # ----------------------------------------------------
        # BACKWARD
        #
        # DOWN means movement opposite the current facing
        # direction.
        # ----------------------------------------------------

        if self._search_state == SEARCH_BACKWARD:

            # Height always has priority.
            if not at_correct_height:
                self._search_state = SEARCH_HEIGHT
                return self._height_action(obs)

            # Reached opposite wall.
            if self._at_backward_wall(obs):
                self._search_state = SEARCH_FORWARD

                # Reverse travel WITHOUT rotating.
                return FORWARD

            return BACKWARD

        # ----------------------------------------------------
        # Safety fallback.
        # ----------------------------------------------------

        self._search_state = SEARCH_HEIGHT

        return self._height_action(obs)

    # ========================================================
    # HEIGHT CONTROL
    # ========================================================

    def _height_action(self, obs: np.ndarray) -> int:
        bottom = float(obs[3])

        # 1. Check if we have reached the correct height band
        if self.config.bottom_min <= bottom <= self.config.bottom_max:
            self._search_state = SEARCH_TURN
            return NOOP

        # 2. Determine world-space intent
        world_target_up = bottom < self.config.bottom_min

        # 3. Get current heading vector (heading_x, heading_y)
        current = np.array([float(obs[4]), float(obs[5])], dtype=np.float32)
        current_norm = float(np.linalg.norm(current))
        if current_norm < 1e-8:
            return NOOP
        current /= current_norm

        # Define what constitutes "facing up" vs "facing down" based on your engine's Y component:
        # If heading_y > 0 means UP, and heading_y < 0 means DOWN.
        is_facing_up = current[1] < 0.0
        desired_facing_up = world_target_up

        if self.verbose:
            direction_name = "UP" if world_target_up else "DOWN"
            print(
                f"[height] bottom={bottom:.3f} target_world={direction_name} heading_y={current[1]:.2f}"
            )

        # 4. If we are already facing the correct vertical direction, move!
        # (If we want to go up and are facing up, or want to go down and are facing down -> press UP)
        # (If we want to go up but are facing down -> press DOWN to back up toward the goal)
        if abs(current[1]) >= np.sin(np.radians(90.0 - self.config.turn_tolerance_deg)):
            if is_facing_up == desired_facing_up:
                return FORWARD
            else:
                return BACKWARD

        # 5. Otherwise, steer the character using heading_x to rotate towards the correct side
        # Since we want heading_y to become positive (for UP) or negative (for DOWN):
        # We check the cross product against the target vector directly.
        target_vec = (
            np.array([0.0, -1.0], dtype=np.float32)
            if world_target_up
            else np.array([0.0, 1.0], dtype=np.float32)
        )
        cross = current[0] * target_vec[1] - current[1] * target_vec[0]

        if cross > 0.0:
            return RIGHT
        elif cross < 0.0:
            return LEFT
        else:
            return RIGHT

    # ========================================================
    # TURN TO HORIZONTAL SWEEP HEADING
    # ========================================================

    def _turn_to_sweep_heading(
        self,
        obs: np.ndarray,
    ):
        """
        Turn until the character faces the selected horizontal
        sweep direction.

        This is called only when entering a horizontal sweep.

        Once aligned, the controller NEVER needs to turn around
        to reverse horizontal travel.
        """

        if self.search_direction == RIGHT:
            target = np.array(
                [1.0, 0.0],
                dtype=np.float32,
            )

            direction_name = "RIGHT"

        else:
            target = np.array(
                [-1.0, 0.0],
                dtype=np.float32,
            )

            direction_name = "LEFT"

        current = np.array(
            [
                float(obs[4]),
                float(obs[5]),
            ],
            dtype=np.float32,
        )

        current_norm = float(np.linalg.norm(current))

        if current_norm < 1e-8:
            return NOOP, False

        current /= current_norm

        angle = self._signed_angle(
            current,
            target,
        )

        if self.verbose:
            print(f"[turn] " f"sweep={direction_name} " f"angle={angle:7.1f}")

        # ----------------------------------------------------
        # Already facing sweep direction.
        # ----------------------------------------------------

        if abs(angle) <= self.config.turn_tolerance_deg:
            return FORWARD, True

        # ----------------------------------------------------
        # Turn toward it.
        # ----------------------------------------------------

        if angle > 0.0:
            return RIGHT, False

        return LEFT, False

    # ========================================================
    # FORWARD WALL DETECTION
    # ========================================================

    def _at_forward_wall(self, obs: np.ndarray) -> bool:
        """
        Determine whether we have reached the wall in the
        current forward travel direction.

        If facing RIGHT:

            UP   -> RIGHT
            DOWN -> LEFT

        If facing LEFT:

            UP   -> LEFT
            DOWN -> RIGHT
        """

        left = float(obs[0])
        right = float(obs[1])

        if self.search_direction == RIGHT:
            return right <= self.config.side_min

        return left <= self.config.side_min

    # ========================================================
    # BACKWARD WALL DETECTION
    # ========================================================

    def _at_backward_wall(self, obs: np.ndarray) -> bool:
        """
        Determine whether we have reached the wall opposite
        the current facing direction.
        """

        left = float(obs[0])
        right = float(obs[1])

        if self.search_direction == RIGHT:
            return left <= self.config.side_min

        return right <= self.config.side_min

    # ========================================================
    # ANGLE UTILITY
    # ========================================================

    @staticmethod
    def _signed_angle(
        current: np.ndarray,
        target: np.ndarray,
    ) -> float:
        """
        Signed angle from current heading to target.

        Positive:
            rotate RIGHT

        Negative:
            rotate LEFT
        """

        cross = current[0] * target[1] - current[1] * target[0]

        dot = current[0] * target[0] + current[1] * target[1]

        return degrees(atan2(cross, dot))
