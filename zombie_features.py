from __future__ import annotations

import numpy as np
import torch

NUM_ZOMBIE_SLOTS = 3
CENTER = 32.0
HALF = 32.0


def detect_zombies(image: np.ndarray, bbox_model) -> list[tuple[float, float, float]]:
    """Detect zombie centers from a 64x64 image and sort them nearest-first."""
    heatmap = bbox_model.predict_heatmap(image)
    centers = bbox_model.find_peak_centers(heatmap)

    if not centers:
        return []

    centers_arr = np.asarray(centers, dtype=np.float32)
    dx = centers_arr[:, 0] - CENTER
    dy = centers_arr[:, 1] - CENTER
    sq_dist = dx * dx + dy * dy

    sort_idx = np.argsort(sq_dist)[:NUM_ZOMBIE_SLOTS]
    sorted_centers = centers_arr[sort_idx]

    return [(float(x), float(y), float(conf)) for x, y, conf in sorted_centers]


def zombie_relative_features(
    px: float, py: float, heading_x: float, heading_y: float
) -> tuple[float, float, float]:
    """Convert a zombie point into egocentric forward/lateral/distance features.

    The game uses image coordinates with the origin at the top-left, so a heading of
    (0, -1) means "up" on screen. We therefore keep the vertical sign consistent with
    that convention so a zombie in front of the agent yields a positive forward value.
    """
    rel_x = (px - CENTER) / HALF
    rel_y = (py - CENTER) / HALF

    forward = rel_x * heading_x + rel_y * heading_y
    lateral = -rel_x * heading_y + rel_y * heading_x
    distance = (rel_x**2 + rel_y**2) ** 0.5
    return float(forward), float(lateral), float(distance)


def build_features(
    zombie_centers: list[tuple[float, float, float]], heading_x: float, heading_y: float
) -> np.ndarray:
    """Build a fixed-length 14-dimensional feature vector from zombie detections."""
    features = np.zeros(14, dtype=np.float32)
    features[0] = heading_x
    features[1] = heading_y

    num_zombies = min(len(zombie_centers), NUM_ZOMBIE_SLOTS)
    if num_zombies == 0:
        return features

    z_matrix = np.asarray(zombie_centers[:num_zombies], dtype=np.float32)
    px = z_matrix[:, 0]
    py = z_matrix[:, 1]
    conf = z_matrix[:, 2]

    rel_x = (px - CENTER) / HALF
    rel_y = (py - CENTER) / HALF

    forward = rel_x * heading_x + rel_y * heading_y
    lateral = -rel_x * heading_y + rel_y * heading_x
    distance = np.sqrt(rel_x * rel_x + rel_y * rel_y)
    for i in range(num_zombies):
        idx = 2 + i * 4
        features[idx : idx + 4] = (forward[i], lateral[i], distance[i], conf[i])

    return features
