import logging
from os import path
from typing import Optional
import supersuit as ss
from pettingzoo.butterfly import knights_archers_zombies_v10
from pettingzoo.utils import BaseWrapper
import numpy as np
from tqdm import tqdm

logger = logging.getLogger("ml-project")


def sprite_to_image_points(archer_center, zombie_centers, crop_size=512, resize_dim=(40,40)):
    """
    Convert sprite world centers to image pixel coords in resized agent-centered crop.

    - archer_center, zombie_centers: (x,y) in same world coordinates as rect.center
    - crop_size: width==height of agent-centered visual crop (PettingZoo visual obs is 512)
    - resize_dim: (W,H) of the model input
    Returns: list of (x_img, y_img) in resized image pixels (W,H)
    """
    W, H = resize_dim
    half = crop_size / 2.0
    mapped = []
    mapped_flipped = []
    ax, ay = archer_center.rect.topleft

    for (zx, zy) in zombie_centers:
        dx = zx - ax
        dy = zy - ay

        # discard off-screen
        if abs(dx) > half or abs(dy) > half:
            continue

        # map to crop pixels (origin top-left)
        x_crop = dx + half        # 0..crop_size
        y_crop = dy + half        # 0..crop_size

        # scale to resized image
        x_img = x_crop * (W / crop_size)
        y_img = y_crop * (H / crop_size)

        mapped.append((x_img, y_img))

    return mapped 

def create_environment(
    num_agents: int = 1,
    max_cycles: int = 2500,
    render_mode: Optional[str] = None,
    max_zombies: int = 4,
    visual_observation: bool = False,
    frame_stack: Optional[int] = None,
    resize_dim: Optional[tuple[int, int]] = None,
) -> BaseWrapper:
    """
    Create a configured KAZ environment.

    Args:
        num_agents: Number of archer agents (1 or 2)
        max_cycles: Maximum steps before episode truncation
        render_mode: None, "human", or "rgb_array"
        max_zombies: Maximum number of zombies in the arena
        visual_observation: Whether to use pixel observations
        frame_stack: Number of frames to stack (None for no stacking)
        resize_dim: Tuple (width, height) to resize visual observations

    Returns:
        A configured PettingZoo environment
    """
    # Validate parameters
    if not 1 <= num_agents <= 2:
        raise ValueError(
            "Number of agents must be either 1 (one archer) or 2 (two archers)"
        )

    # Create base environment
    env = knights_archers_zombies_v10.env(
        max_cycles=max_cycles,
        num_archers=num_agents,
        num_knights=0,  # Disable knights for archer-only scenario
        max_zombies=max_zombies,
        vector_state=not visual_observation,
        render_mode=render_mode,
    )

    # Handle agent termination
    env = ss.black_death_v3(env)

    # Configure visual observations if needed
    if visual_observation:
        env = ss.color_reduction_v0(env, mode="B")

        if resize_dim is not None:
            env = ss.resize_v1(env, x_size=resize_dim[0], y_size=resize_dim[1])

        if frame_stack is not None and frame_stack > 1:
            env = ss.frame_stack_v1(env, frame_stack)

    logger.info(
        f"Created KAZ environment with {num_agents} agents and max {max_zombies} zombies. "
        f"Observation type: {'visual' if visual_observation else 'vector'}"
    )

    return env

def collect_zombie_detection_data_fixed_zombies(env_visual, num_episodes = 500, max_cycles = 2500, seed = 42, path = None, max_zombies = 4, distortion = None, resize_dim = (40, 40)):
    """
    Collect data for training a zombie detection model.

    Args:
        env_visual: The visual environment to collect data from
        num_episodes: Number of episodes to run for data collection
        max_cycles: Maximum steps per episode
        seed: Random seed for reproducibility
        distortion: Optional distortion function to apply to observations
        resize_dim: Tuple (width, height) to resize visual observations
    Returns:
        A list of (observation, heatmap) pairs for training
    """
    np.random.seed(seed)

    actions = env_visual.action_space("archer_0")  # Sample a random action to initialize the environment
    observations = []
    heatmaps = []
    for episode in range(num_episodes):
        env_visual.reset(seed=seed + episode)  
        for step in range(max_cycles):
            obs_visual, _, termination, truncation, _ = env_visual.last()
            done = termination or truncation
            if done:
                break

            if (step - 1) % 10 == 0:
                # get archer sprite center and all zombie centers from the visual env (world coords)
                archer_sprites = list(env_visual.unwrapped.archer_list)
                if not archer_sprites:
                    continue
                archer_center = archer_sprites[0]
                zombie_centers = [z.rect.center for z in env_visual.unwrapped.zombie_list]

                points = sprite_to_image_points(
                    archer_center=archer_center,
                    zombie_centers=zombie_centers,
                    crop_size=512,            # PettingZoo visual crop default
                    resize_dim=resize_dim
                )
                heatmap = points_to_heatmap(points, image_size=resize_dim, sigma_frac=0.04)
                heatmaps.append(heatmap)
                observations.append(np.array(obs_visual, copy=True))
            
            action = actions.sample()  # Sample a random action
            env_visual.step(action)  # Step the visual environment

    return {"obs": observations, "heatmaps": heatmaps, "extras": (seed, num_episodes, max_zombies, distortion)}

def collect_zombie_detection_data(num_episodes = 50, num_episodes_env = 10, max_cycles = 2500, seed = 42, distortion = None, num_agents = 1, zombie_range = (2, 10), path = None, resize_dim = (40, 40)):
    np.random.seed(seed)
    final_observations = []
    final_heatmaps = []
    extras = []

    for _ in tqdm(range(num_episodes)):
        zombies = np.random.randint(zombie_range[0], zombie_range[1] + 1)  # Sample a random number of zombies for this data collection run
        env_visual = create_environment(num_agents=num_agents, max_zombies=zombies, visual_observation=True, resize_dim=resize_dim)
        result = collect_zombie_detection_data_fixed_zombies(env_visual = env_visual, num_episodes = num_episodes_env, max_cycles = max_cycles, seed = seed, max_zombies = zombies, distortion = distortion, resize_dim = resize_dim)
        final_observations.extend(result["obs"])
        final_heatmaps.extend(result["heatmaps"])
        extras.append(result["extras"])

    save_dict = {
        "images": np.array(final_observations),
        "heatmaps": np.array(final_heatmaps),
        "extras": extras
    }

    if path:
        np.savez_compressed(path, **save_dict)
    return save_dict

def points_to_heatmap(points, image_size, sigma_frac= 0.04):
    W, H = image_size
    sigma = sigma_frac * min(W, H)
    heatmap = np.zeros((H, W), dtype=np.float32)

    if points is None or len(points) == 0:
        return heatmap
    
    xs, ys = np.meshgrid(np.arange(W), np.arange(H))

    for (x, y) in points:
        dist_sq = (xs - x) ** 2 + (ys - y) ** 2
        gaussian = np.exp(-dist_sq / (2 * sigma ** 2))
        heatmap = np.maximum(heatmap, gaussian)
    return heatmap


