# environment_debug.py

import numpy as np

from utils import create_environment
from vision_model import extract_player_state
from zombie_features import build_features
from bounding_box_model import ZombieBoundingBoxModel


RESIZE_DIM = (64, 64)


def get_wall_distances(env, player_sprite):
    """
    Returns normalized distances to all walls.

    You may need to adjust these values after inspecting the environment.
    """

    x, y = player_sprite.rect.center

    screen_width = env.unwrapped.screen.get_width()
    screen_height = env.unwrapped.screen.get_height()

    left = x / screen_width
    right = (screen_width - x) / screen_width

    top = y / screen_height
    bottom = (screen_height - y) / screen_height

    return np.array(
        [
            left,
            right,
            top,
            bottom,
        ],
        dtype=np.float32,
    )


def print_environment_state(env, detector):

    obs, reward, termination, truncation, _ = env.last()
    print("\n" + "=" * 80)
    print(f"Agent: {env.agent_selection}")
    print(f"Reward: {reward}")
    print(f"Done: {termination or truncation}")
    print("\nPlayer state:")
    player_state = extract_player_state(
        env.unwrapped,
        env.agent_selection,
        agents=1,
    )

    print(player_state)
    archer = list(env.unwrapped.archer_list)[0]
    print("\nPlayer position:")
    print(f"Center: {archer.rect.center}")
    wall_distances = get_wall_distances(
        env,
        archer,
    )

    print("\nWall distances:")

    print(
        f"left={wall_distances[0]:.3f} "
        f"right={wall_distances[1]:.3f} "
        f"top={wall_distances[2]:.3f} "
        f"bottom={wall_distances[3]:.3f}"
    )

    zombies = env.unwrapped.zombie_list
    print(f"\nVisible zombies: {len(zombies)}")
    for i, zombie in enumerate(zombies):

        print(
            f"Zombie {i}: "
            f"{zombie.rect.center}"
        )

    image = obs.reshape(64, 64)
    centers = detector.predict_zombies_timed(image)
    print("\nVision detections:")
    print(centers)
    heading_x = float(player_state[2])
    heading_y = float(player_state[3])
    features = build_features(
        centers,
        heading_x,
        heading_y,
    )
    print("\n14-dimensional observation:")
    print(features)
    print("=" * 80)


def main():

    detector = ZombieBoundingBoxModel(
        checkpoint_path="models/low_res_few_zombies_phase5_STN_True.pt",
        use_onnx=True,
    )

    env = create_environment(
        num_agents=1,
        max_zombies=1,
        visual_observation=True,
        resize_dim=RESIZE_DIM,
        render_mode="human",
    )

    env.reset(seed=42)

    action_names = {
        0: "UP",
        1: "DOWN",
        2: "LEFT",
        3: "RIGHT",
        4: "ATTACK",
        5: "NOOP",
    }

    while True:
        print_environment_state(env, detector)
        print("\nActions:")

        for k, v in action_names.items():
            print(f"{k}: {v}")

        cmd = input("\nAction (0-5, q to quit): ")

        if cmd == "q":
            break
        try:
            action = int(cmd)
        except ValueError:
            continue
        env.step(action)


if __name__ == "__main__":
    main()