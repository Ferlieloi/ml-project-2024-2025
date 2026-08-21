"""
Interactive console controller for the single-agent KAZ environment.

Lets you step the agent one action at a time from the keyboard and prints the
reward you actually received after each move, plus (in ground-truth mode) a
term-by-term breakdown of `reward_seeing_zombie()` so you can see exactly
which part of the shaping produced that number.
"""

import argparse
import numpy as np
import pygame

from ground_truth_wrapper import GroundTruthFeatureWrapper
from submission_single import CustomWrapper
from train_agent_single import RewardShapingWrapper
from utils import create_environment


class ObservationInspector:
    """Manages a secondary window to inspect raw observation data in real-time."""
    
    def __init__(self):
        self.window = None
        self.surface = None
        self.is_open = False

    def toggle(self, obs, is_visual):
        if self.is_open:
            self.close()
        else:
            self.open(obs, is_visual)

    def open(self, obs, is_visual):
        if not pygame.get_init():
            return
        self.is_open = True
        try:
            # Pygame 2.1+ multi-window support
            self.window = pygame.Window("Agent Raw Observation Inspector", (512, 512))
            self.surface = self.window.get_surface()
        except (AttributeError, pygame.error):
            # Fallback window instantiation
            self.surface = pygame.display.set_mode((512, 512))
        self.update(obs, is_visual)

    def close(self):
        if self.window:
            try:
                self.window.destroy()
            except AttributeError:
                pass
            self.window = None
        self.surface = None
        self.is_open = False

    def update(self, obs, is_visual):
        if not self.is_open or self.surface is None or obs is None:
            return

        self.surface.fill((15, 15, 20))

        if is_visual:
            # Render raw pixel observation
            arr = np.asarray(obs)
            
            # Handle shape variants: (C, H, W) -> (H, W, C) or frame stack (N, H, W, C)
            if arr.ndim == 3 and arr.shape[0] in (1, 3, 4):
                arr = np.transpose(arr, (1, 2, 0))
            elif arr.ndim == 4:
                arr = arr[-1]  # Get latest frame
                if arr.shape[0] in (1, 3, 4):
                    arr = np.transpose(arr, (1, 2, 0))

            # Normalize data types to uint8 RGB
            if arr.dtype != np.uint8:
                arr = (arr * 255).astype(np.uint8) if arr.max() <= 1.0 else arr.astype(np.uint8)

            img_surf = pygame.surfarray.make_surface(np.transpose(arr, (1, 0, 2)))
            scaled_surf = pygame.transform.scale(img_surf, (512, 512))
            self.surface.blit(scaled_surf, (0, 0))
        else:
            # Render raw ground-truth feature vector (18 floats)
            font = pygame.font.SysFont("monospace", 15)
            header = font.render("RAW 18-FLOAT OBSERVATION VECTOR:", True, (0, 255, 255))
            self.surface.blit(header, (20, 15))

            arr = np.asarray(obs).flatten()
            labels = [
                "0: Left Dist", "1: Right Dist", "2: Top Dist", "3: Bottom Dist",
                "4: Heading X", "5: Heading Y",
                "6: Z1 Forward", "7: Z1 Lateral", "8: Z1 Distance", "9: Z1 Confidence",
                "10: Z2 Forward", "11: Z2 Lateral", "12: Z2 Distance", "13: Z2 Confidence",
                "14: Z3 Forward", "15: Z3 Lateral", "16: Z3 Distance", "17: Z3 Confidence"
            ]

            for i, val in enumerate(arr):
                lbl = labels[i] if i < len(labels) else f"{i}:"
                text = f"{lbl:<17} = {val:+.4f}"
                color = (200, 200, 100) if i < 4 else ((100, 255, 100) if i < 6 else (255, 150, 150))
                
                txt_surf = font.render(text, True, color)
                self.surface.blit(txt_surf, (20, 45 + i * 24))

        if self.window:
            self.window.flip()
        else:
            pygame.display.flip()


def build_env(use_ground_truth, train_stage, max_zombies, max_cycles):
    """Mirrors train.create_env, minus the ParallelPettingZooEnv wrap at the end."""
    env = create_environment(
        num_agents=1,
        visual_observation=True,
        frame_stack=None if use_ground_truth else 1,
        resize_dim=None if use_ground_truth else (64, 64),
        max_zombies=max_zombies,
        max_cycles=max_cycles,
        train_mode=train_stage,
        render_mode="human",
    )
    if use_ground_truth:
        env = GroundTruthFeatureWrapper(env)
    else:
        env = CustomWrapper(env)
    env = RewardShapingWrapper(env, train_stage=train_stage)
    return env


def draw_agent_radar(surface, obs, crop_size_px=512):
    """Renders the agent's field of view:
    1. Draws a Cyan vision crop box over the main game world matching the 512x512 KAZ FOV.
    2. Draws a Local Viewport HUD in the corner scaled to that vision box.
    """
    if obs is None or len(obs) != 18:
        return

    sw, sh = surface.get_size()
    crop_radius_px = crop_size_px // 2

    # Extract agent true screen position (obs[0] is Left ratio, obs[2] is Top ratio)
    ax_px = int(float(obs[0]) * sw)
    ay_px = int(float(obs[2]) * sh)
    hx, hy = float(obs[4]), float(obs[5])

    # ----------------------------------------------------
    # 1. MAIN SCREEN OVERLAY: True 512x512 Field-of-View
    # ----------------------------------------------------
    world_overlay = pygame.Surface((sw, sh), pygame.SRCALPHA)
    offset_x = -15  
    offset_y = -15  

    crop_rect = pygame.Rect(
        ax_px - crop_radius_px + offset_x,
        ay_px - crop_radius_px + offset_y,
        crop_size_px,
        crop_size_px,
    )
    
    # Draw Vision Box (Cyan)
    pygame.draw.rect(world_overlay, (0, 255, 255, 180), crop_rect, 2)
    
    # Heading vector (Green)
    pygame.draw.line(
        world_overlay,
        (0, 255, 0, 220),
        (ax_px, ay_px),
        (int(ax_px + hx * 20), int(ay_px + hy * 20)),
        3,
    )
    surface.blit(world_overlay, (0, 0))

    # ----------------------------------------------------
    # 2. HUD OVERLAY: Local Agent Viewport (Scaled from 512)
    # ----------------------------------------------------
    hud_size = 220
    padding = 20
    hud_x = sw - hud_size - padding
    hud_y = sh - hud_size - padding

    hud_surf = pygame.Surface((hud_size, hud_size), pygame.SRCALPHA)
    hud_surf.fill((10, 10, 10, 220))

    cx, cy = hud_size // 2, hud_size // 2
    scale = hud_size // 2  # Edge of HUD equals the edge of the 512px box (256px radius)

    left_dist_px = float(obs[0]) * sw
    right_dist_px = float(obs[1]) * sw
    top_dist_px = float(obs[2]) * sh
    bottom_dist_px = float(obs[3]) * sh

    # Draw walls inside HUD ONLY if they cross into the 256px radius
    if left_dist_px < crop_radius_px:
        lx = int(cx - (left_dist_px / crop_radius_px) * scale)
        pygame.draw.line(hud_surf, (200, 200, 200, 200), (lx, 0), (lx, hud_size), 2)

    if right_dist_px < crop_radius_px:
        rx = int(cx + (right_dist_px / crop_radius_px) * scale)
        pygame.draw.line(hud_surf, (200, 200, 200, 200), (rx, 0), (rx, hud_size), 2)

    if top_dist_px < crop_radius_px:
        ty = int(cy - (top_dist_px / crop_radius_px) * scale)
        top_color = (255, 50, 50, 255) if float(obs[2]) < 0.25 else (200, 200, 200, 200)
        pygame.draw.line(hud_surf, top_color, (0, ty), (hud_size, ty), 3 if float(obs[2]) < 0.25 else 2)

    if bottom_dist_px < crop_radius_px:
        by = int(cy + (bottom_dist_px / crop_radius_px) * scale)
        pygame.draw.line(hud_surf, (200, 200, 200, 200), (0, by), (hud_size, by), 2)

    # Draw Zombies
    for slot in range(3):
        start = 6 + slot * 4
        forward = float(obs[start])
        lateral = float(obs[start + 1])
        distance = float(obs[start + 2])
        conf = float(obs[start + 3])

        if conf <= 0.0:
            continue

        # Un-rotate coordinates from agent-centric back to world space 
        # (relative to the HUD frame)
        world_dx = forward * hx - lateral * hy
        world_dy = forward * hy + lateral * hx

        zx = int(cx + world_dx * scale)
        zy = int(cy + world_dy * scale)

        z_color = (255, 50, 50) if distance < 0.15 else ((255, 165, 0) if distance < 0.30 else (50, 200, 255))
        pygame.draw.line(hud_surf, (z_color[0], z_color[1], z_color[2], 120), (cx, cy), (zx, zy), 1)
        pygame.draw.circle(hud_surf, z_color, (zx, zy), int(4 + (conf * 4)))

    # Agent marker in HUD center
    pygame.draw.circle(hud_surf, (0, 255, 0), (cx, cy), 5)
    pygame.draw.line(hud_surf, (0, 255, 0), (cx, cy), (int(cx + hx * 14), int(cy + hy * 14)), 2)
    pygame.draw.rect(hud_surf, (0, 255, 255, 255), hud_surf.get_rect(), 2)

    surface.blit(hud_surf, (hud_x, hud_y))

def run(args):
    env = build_env(
        use_ground_truth=not args.visual,
        train_stage=args.train_stage,
        max_zombies=args.max_zombies,
        max_cycles=args.max_cycles,
    )
    env.reset(seed=args.seed)
    agent = env.agent_selection
    action_space = env.action_space(agent)
    step_num = 0
    obs_current = env.observe(agent)

    inspector = ObservationInspector()

    print(f"agent={agent}  action_space={action_space}  train_stage={args.train_stage}  ground_truth={not args.visual}")
    print("Use keys 0-5 to act. Press 'P' to open Observation Inspector, 'R' to reset, 'Q' to quit.")

    KEY_MAP = {
        pygame.K_0: 0, pygame.K_1: 1, pygame.K_2: 2,
        pygame.K_3: 3, pygame.K_4: 4, pygame.K_5: 5,
        pygame.K_KP0: 0, pygame.K_KP1: 1, pygame.K_KP2: 2,
        pygame.K_KP3: 3, pygame.K_KP4: 4, pygame.K_KP5: 5,
    }

    running = True
    needs_render = True

    while running:
        if needs_render:
            env.render()
            surface = pygame.display.get_surface()
            if surface is not None and not args.visual:
                draw_agent_radar(surface, obs_current)
                pygame.display.flip()
            
            # Keep secondary inspector window in sync
            inspector.update(obs_current, is_visual=args.visual)
            needs_render = False

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
                break

            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_q:
                    running = False
                    break
                elif event.key == pygame.K_p:
                    raw_base_obs = env.unwrapped.observe(agent)
                    inspector.toggle(raw_base_obs, is_visual=True)
                elif event.key == pygame.K_r:
                    env.reset(seed=args.seed)
                    agent = env.agent_selection
                    step_num = 0
                    obs_current = env.observe(agent)
                    needs_render = True
                    print("--- episode reset ---")
                    continue

                if event.key in KEY_MAP:
                    choice = KEY_MAP[event.key]
                    if choice >= action_space.n:
                        continue

                    observation, _, termination, truncation, _ = env.last()
                    if termination or truncation:
                        env.step(None)
                        print("episode ended -- press 'R' to reset, 'Q' to quit")
                        continue

                    env.step(choice)
                    step_num += 1

                    agent = env.agent_selection
                    obs_current = env.observe(agent)
                    reward = env.rewards.get(agent, 0.0)
                    terminated = env.terminations.get(agent, False)
                    truncated = env.truncations.get(agent, False)

                    print(f"\n[step {step_num}] action={choice} -> reward={reward:.4f} "
                          f"terminated={terminated} truncated={truncated}")

                    if not args.visual:
                        RewardShapingWrapper.reward_observation(env, obs_current, choice, explain=True)

                    print(f"left wall={obs_current[0]:.4f} right wall={obs_current[1]:.4f} top wall={obs_current[2]:.4f} bottom wall={obs_current[3]:.4f} "
                          f"heading_x={obs_current[4]:.4f} heading_y={obs_current[5]:.4f}")

                    needs_render = True

    inspector.close()
    env.close()


def parse_args():
    parser = argparse.ArgumentParser(description="Manually control the KAZ agent and inspect shaped rewards")
    parser.add_argument("--train-stage", choices=["dodge", "attack"], default="dodge")
    parser.add_argument("--max-zombies", type=int, default=1)
    parser.add_argument("--max-cycles", type=int, default=700)
    parser.add_argument("--visual", action="store_true",
                        help="Use CustomWrapper (pixel obs) instead of ground-truth features.")
    parser.add_argument("--seed", type=int, default=None)
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())