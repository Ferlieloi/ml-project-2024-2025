from dataclasses import dataclass, field, asdict
from typing import Optional
import numpy as np
from tqdm import tqdm
import os
from utils import collect_zombie_detection_data

@dataclass
class DatasetConfig:
    name: str
    resize_dim: tuple[int, int]
    zombie_range: tuple[int, int]
    sigma_fraction: float
    num_episodes: int = 600
    num_episodes_env: int = 6
    max_cycles: int = 600
    num_agents: int = 1
    description: str = ""

# Each config yields roughly num_episodes * num_episodes_env * (max_cycles / 20) samples
DATASET_CONFIGS = [
    DatasetConfig(
        name="low_res_few_zombies",
        resize_dim=(64, 64),
        zombie_range=(2, 4),
        sigma_fraction=0.06,
        description="Low resolution, sparse zombies — easier detection task",
    ),
    DatasetConfig(
        name="low_res_many_zombies",
        resize_dim=(64, 64),
        zombie_range=(4, 10),
        sigma_fraction=0.06,
        description="Low resolution, dense zombies — tests crowded scene handling",
    )]

"""
DatasetConfig(
    name="high_res_few_zombies",
    resize_dim=(128, 128),
    zombie_range=(2, 4),
    sigma_fraction=0.06,
    description="High resolution, sparse — more spatial detail, easier task",
),
DatasetConfig(
    name="high_res_many_zombies",
    resize_dim=(128, 128),
    zombie_range=(4, 10),
    sigma_fraction=0.06,
    description="High resolution, dense — most information, hardest task",
),
DatasetConfig(
    name="high_res_tight_sigma",
    resize_dim=(128, 128),
    zombie_range=(2, 10),
    sigma_fraction=0.03,
    description="Tight heatmap blobs — forces precise localisation",
),
DatasetConfig(
    name="high_res_wide_sigma",
    resize_dim=(128, 128),
    zombie_range=(2, 10),
    sigma_fraction=0.10,
    description="Wide heatmap blobs — more forgiving supervision signal",
),
]
"""



def collect_all_datasets(
    configs: list[DatasetConfig] = DATASET_CONFIGS,
    output_dir: str = "datasets",
    seed: int = 42,
    overwrite: bool = False,
) -> dict[str, str]:
    """
    Run data collection for each config and save datasets to disk.

    Args:
        configs:    List of DatasetConfig objects to run.
        output_dir: Directory to save .npz files into.
        seed:       Base random seed (each config gets seed + index so they differ).
        overwrite:  If False, skip configs whose output file already exists.

    Returns:
        Dict mapping config name -> saved file path.
    """
    os.makedirs(output_dir, exist_ok=True)
    saved_paths = {}

    for i, cfg in enumerate(configs):
        out_path = os.path.join(output_dir, f"{cfg.name}.npz")

        if not overwrite and os.path.exists(out_path):
            print(f"[{cfg.name}] Already exists, skipping. (pass overwrite=True to regenerate)")
            saved_paths[cfg.name] = out_path
            continue

        print(f"\n{'='*60}")
        print(f"[{i+1}/{len(configs)}] Collecting: {cfg.name}")
        print(f"  {cfg.description}")
        print(f"  resize_dim={cfg.resize_dim}, zombie_range={cfg.zombie_range}, "
              f"sigma_fraction={cfg.sigma_fraction}")
        approx_samples = cfg.num_episodes * cfg.num_episodes_env * (cfg.max_cycles // 20)
        print(f"  Expected ~{approx_samples:,} samples")
        print(f"{'='*60}")

        config_seed = seed + i * 1000  # ensure datasets don't share episodes

        result = collect_zombie_detection_data(
            num_episodes=cfg.num_episodes,
            num_episodes_env=cfg.num_episodes_env,
            max_cycles=cfg.max_cycles,
            seed=config_seed,
            num_agents=cfg.num_agents,
            zombie_range=cfg.zombie_range,
            resize_dim=cfg.resize_dim,
        )

        # Recompute heatmaps with the config's sigma_fraction
        # (collect_zombie_detection_data uses raw points stored in extras,
        #  so we recompute from the returned heatmaps using the correct sigma)
        heatmaps = _recompute_heatmaps(
            raw_heatmaps=result["heatmaps"],
            images=result["images"],
            resize_dim=cfg.resize_dim,
            sigma_fraction=cfg.sigma_fraction,
        )

        filtered_images, filtered_heatmaps = filter_empty_samples(
        images=result["images"],
        heatmaps=heatmaps,
        keep_empty_fraction=0.7,  # keep only 70% of empty samples
        )

        np.savez_compressed(
            out_path,
            images=filtered_images,
            heatmaps=filtered_heatmaps,
            config=np.array([str(asdict(cfg))]),
        )

        n = len(result["images"])
        print(f"  ✓ Saved {n:,} samples to {out_path}")
        saved_paths[cfg.name] = out_path

    print(f"\nAll done. {len(saved_paths)} datasets in '{output_dir}/'")
    return saved_paths


def _recompute_heatmaps(
    raw_heatmaps: np.ndarray,
    images: np.ndarray,
    resize_dim: tuple[int, int],
    sigma_fraction: float,
) -> np.ndarray:
    """
    Re-derive heatmaps from peak locations using the correct sigma_fraction.
    Works by finding the peak pixel in each stored heatmap and regenerating.
    This is a lightweight workaround since collect_zombie_detection_data 
    doesn't expose raw point coords in its return value.
    """
    sigma = sigma_fraction * min(resize_dim)
    W, H = resize_dim
    xs, ys = np.meshgrid(np.arange(W), np.arange(H))
    threshold = 0.9  # pixels above this are treated as zombie centres

    new_heatmaps = np.zeros_like(raw_heatmaps)
    for idx, hm in enumerate(raw_heatmaps):
        peaks = np.argwhere(hm >= threshold)  # (row, col) pairs
        new_hm = np.zeros((H, W), dtype=np.float32)
        for (row, col) in peaks:
            dist_sq = (xs - col) ** 2 + (ys - row) ** 2
            new_hm = np.maximum(new_hm, np.exp(-dist_sq / (2 * sigma ** 2)))
        new_heatmaps[idx] = new_hm

    return new_heatmaps

def filter_empty_samples(
    images: np.ndarray,
    heatmaps: np.ndarray,
    keep_empty_fraction: float = 0.2,
):
    """
    Keep all samples containing zombies, but only retain a fraction
    of empty samples.

    Args:
        images: ndarray of shape (N, H, W)
        heatmaps: ndarray of shape (N, H, W)
        keep_empty_fraction: fraction of empty samples to keep

    Returns:
        filtered_images, filtered_heatmaps
    """
    rng = np.random.default_rng()

    # A sample is "empty" if its heatmap is essentially all zeros
    has_zombie = heatmaps.max(axis=(1, 2)) > 1e-6
    
    positive_indices = np.where(has_zombie)[0]
    empty_indices = np.where(~has_zombie)[0]

    num_empty_keep = int(len(empty_indices) * keep_empty_fraction)

    kept_empty = rng.choice(
        empty_indices,
        size=num_empty_keep,
        replace=False,
    )

    final_indices = np.concatenate([positive_indices, kept_empty])
    rng.shuffle(final_indices)

    print(
        f"Filtered dataset: "
        f"{len(positive_indices)} positive + "
        f"{len(kept_empty)} empty = "
        f"{len(final_indices)} total samples"
    )

    return images[final_indices], heatmaps[final_indices]


# --- Run it ---
if __name__ == "__main__":
    paths = collect_all_datasets(
        configs=DATASET_CONFIGS,
        output_dir="datasets",
        seed=42,
        overwrite=True,
    )