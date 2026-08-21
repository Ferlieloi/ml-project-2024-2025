import argparse
import json
from datetime import datetime
import os
import tempfile
import warnings
from pathlib import Path
import torch
import numpy as np
import pettingzoo
from pettingzoo.utils import BaseWrapper
from ray.rllib.algorithms.ppo import PPOConfig
from ray.rllib.algorithms.ppo.torch.default_ppo_torch_rl_module import (
    DefaultPPOTorchRLModule,
)
from ray.rllib.core.rl_module import MultiRLModuleSpec, RLModuleSpec
from ray.rllib.env.wrappers.pettingzoo_env import ParallelPettingZooEnv
from ray.tune.registry import register_env
from ray.rllib.core.rl_module.default_model_config import DefaultModelConfig
from ray.rllib.core.columns import Columns
from ground_truth_wrapper import GroundTruthFeatureWrapper
from submission_single import CustomWrapper
from ray.rllib.algorithms.ppo.torch.ppo_torch_learner import PPOTorchLearner
from sweep_search import HybridSearchController
from timer import Timer
from utils import create_environment
import ray

# os.environ["SDL_VIDEODRIVER"] = "dummy"
# os.environ["SDL_AUDIODRIVER"] = "dummy"
warnings.filterwarnings("ignore", category=DeprecationWarning)

ARCHITECTURES = [
    {"type": "mlp", "fcnet_hiddens": [64, 64]},
    {"type": "mlp", "fcnet_hiddens": [128, 128]},
    {"type": "mlp", "fcnet_hiddens": [256, 256]},
    {"type": "mlp", "fcnet_hiddens": [64, 128]},
    {"type": "mlp", "fcnet_hiddens": [128, 64]},
]

"""
Wrapper that adds a small shaping reward for staying alive, 
multiplies default reward for killing a zombie by 5 (making the reward 5), 
and penalizes death(zombie touched agent)/truncation(episode ended due to time limit or zombie hit the bottom edge)
"""


class RewardShapingWrapper(BaseWrapper):
    def __init__(
        self,
        env,
        shaping=None,
        timer=None,
        timer_label="reward_shaping",
        timer_summary_every=1000,
        train_stage="attack",
    ):
        super().__init__(env)
        self.shaping = {
            "death_penalty": True,
            "truncation_penalty": True,
            **(shaping or {}),
        }
        self._step_count = 0
        self.timer = timer
        self.timer_label = timer_label
        self.timer_summary_every = max(1, int(timer_summary_every))
        self.train_stage = train_stage

    def _timed(self, name):
        if self.timer is None:

            class _NullContext:
                def __enter__(self):
                    return None

                def __exit__(self, *args):
                    return False

            return _NullContext()
        return self.timer(f"{self.timer_label}.{name}")

    def reset(self, seed=None, options=None):
        with self._timed("reset"):
            self._step_count = 0
            return super().reset(seed=seed, options=options)

    def step(self, action):
        with self._timed("step_total"):
            self._step_count += 1
            current_agent = self.agent_selection

            """
            with self._timed("step_pre_observe"):
                pre_step_obs = self.observe(current_agent)
            """
            with self._timed("step_super"):
                result = super().step(action)
                observation = self.observe(current_agent)

            with self._timed("step_rewards"):
                # Preserve the environment reward.  The previous implementation
                # multiplied the kill reward and then immediately overwrote it
                # with the shaping reward, so PPO received no signal for kills.
                base_reward = float(self.rewards.get(current_agent, 0.0))
                shaping_reward = self.reward_observation(observation, action)
                self.rewards[current_agent] = 10.0 * base_reward + shaping_reward

                if self.shaping.get("death_penalty") and self.terminations.get(
                    current_agent, False
                ):
                    self.rewards[
                        current_agent
                    ] -= 5  # small penalty for episode termination due to death
                    if self.train_stage == "dodge":
                        self.rewards[
                            current_agent
                        ] -= 5  # extra penalty for death during dodge stage
                elif self.shaping.get("truncation_penalty") and self.truncations.get(
                    current_agent, False
                ):
                    if self.train_stage != "dodge":
                        self.rewards[
                            current_agent
                        ] -= 1  # small penalty for episode truncation

                # dense_reward = dense_reward_from_observation(pre_step_obs, action)
                # self.rewards[current_agent] += dense_reward

            if (
                self.timer is not None
                and self._step_count % self.timer_summary_every == 0
            ):
                self.timer.print_summary(every_n_steps=self.timer_summary_every)

            return result

    def reward_observation(self, observation, action, explain=False):
        obs = np.asarray(observation, dtype=np.float32)
        if obs.size != 18:
            if explain:
                print(
                    f"[Reward Explain] Invalid observation size: {obs.size} (expected 18)"
                )
            return 0.0

        reward = 0.0

        # ----------------------------------------------------
        # Wall Penalty Logic
        # ----------------------------------------------------
        top_wall_dist = float(obs[2])
        threshold = 0.25  # Start penalizing when closer than 25% to the top wall
        if top_wall_dist < threshold:
            penalty = (threshold - top_wall_dist) / threshold
            wall_penalty = -penalty
            reward += wall_penalty
            if explain:
                print(
                    f"[Reward Explain] Top Wall Penalty: {wall_penalty:+.4f} (dist: {top_wall_dist:.3f})"
                )

        # A small combat-step cost makes a faster kill preferable to merely
        # keeping a zombie centered indefinitely.
        combat_step = any(obs[index] > 0.1 for index in (9, 13, 17))
        if combat_step:
            reward -= 0.01

        best_aim_quality = 0.0

        # ----------------------------------------------------
        # Zombie Slots Processing
        # ----------------------------------------------------
        for slot in range(3):
            start = 6 + slot * 4

            forward = float(obs[start])
            lateral = float(obs[start + 1])
            distance = float(obs[start + 2])
            conf = float(obs[start + 3])

            if conf <= 0.0:
                if explain:
                    print(f"[Reward Explain] Slot {slot}: Untracked (conf <= 0.0)")
                continue

            # Cosine alignment is independent of target distance and directly
            # represents whether the archer is facing the zombie.
            aim_quality = max(0.0, forward / max(distance, 1e-6))
            best_aim_quality = max(best_aim_quality, aim_quality)

            dist_reward = 0.0
            if distance < 0.15:
                dist_reward = -0.25
            elif distance < 0.30:
                dist_reward = -0.05

            reward += dist_reward

            aim_bonus = 0.02 * aim_quality
            reward += aim_bonus

            if explain:
                print(
                    f"[Reward Explain] Slot {slot} (conf={conf:.2f}): "
                    f"DIST REWARD={dist_reward:+.4f} (dist={distance:.3f}) | "
                    f"AIM BONUS={aim_bonus:+.4f} (quality={aim_quality:.2f}) | "
                    f"Slot Total={dist_reward + aim_bonus:+.4f}"
                )

        # Shooting while clearly off-target is discouraged.  Aligned shots do
        # not receive a dense bonus: the (now preserved) sparse kill reward is
        # the incentive to fire, which avoids rewarding endless button spam.
        if action is not None and int(action) == 4 and best_aim_quality < 0.90:
            reward -= 0.05
            if explain:
                print(
                    f"[Reward Explain] OFF-TARGET SHOT: -0.0500 "
                    f"(best aim quality={best_aim_quality:.2f})"
                )

        if explain:
            print(f"[Reward Explain] TOTAL REWARD: {reward:+.4f}\n" + "-" * 50)

        return float(reward)


class HybridPPOTorchRLModule(DefaultPPOTorchRLModule):
    """
    Hybrid KAZ policy:

        zombie visible
            -> PPO chooses the action

        no zombie visible
            -> HybridSearchController chooses the action

    PPO is still the neural network being trained.
    """

    def setup(self):
        super().setup()
        self.search_count = 0
        self.combat_count = 0

        self.search_controller = HybridSearchController()

    def _forward_exploration(self, batch, **kwargs):
        # ---------------------------------------------------------
        # 1. Let the normal PPO module calculate its action
        # distribution.
        # ---------------------------------------------------------
        ppo_outputs = super()._forward_exploration(batch, **kwargs)

        obs = batch[Columns.OBS]

        # obs has shape [batch_size, 18]
        #
        # The current environment normally gives us a batch of
        # observations. We handle each observation individually.
        #
        # IMPORTANT:
        # SearchController is stateful, so this simple version is
        # intended for one environment at a time.
        #
        # We'll start with num_envs_per_env_runner=1 below.
        if obs.shape[0] != 1:
            raise RuntimeError(
                "HybridPPOTorchRLModule currently expects one "
                "observation at a time. Set "
                "num_envs_per_env_runner=1."
            )

        obs_np = obs[0].detach().cpu().numpy().astype(np.float32)

        # ---------------------------------------------------------
        # 2. Determine whether a zombie is visible.
        # ---------------------------------------------------------
        has_zombie = any(obs_np[index] > 0.1 for index in (9, 13, 17))

        action_dist_class = self.get_exploration_action_dist_cls()
        action_dist = action_dist_class.from_logits(
            ppo_outputs[Columns.ACTION_DIST_INPUTS]
        )

        # Sample PPO's normal action.
        ppo_action = int(action_dist.sample()[0].detach().cpu().numpy())

        selected_action = self.search_controller.select_action(
            search_state=obs_np[:6],
            zombie_detected=has_zombie,
            rl_action=ppo_action,
        )

        # In combat the controller returns PPO's action unchanged.
        if selected_action == ppo_action and self.search_controller.mode == "RL":
            return ppo_outputs

        logits = torch.full_like(
            ppo_outputs[Columns.ACTION_DIST_INPUTS],
            -torch.inf,
        )

        logits[0, selected_action] = 0.0

        result = dict(ppo_outputs)
        result[Columns.ACTION_DIST_INPUTS] = logits

        return result


class CombatOnlyPPOTorchLearner(PPOTorchLearner):
    """
    PPO learner that only learns from combat observations.

    Zombie visibility is derived from the confidence value in each of the
    three zombie slots, so the controller-only flag is not part of the neural
    network observation.
    """

    def compute_loss_for_module(
        self,
        *,
        module_id,
        config,
        batch,
        fwd_out,
    ):
        obs = batch[Columns.OBS]

        # Works for ordinary [B, 18] batches and also for
        # recurrent [B, T, 18] batches.
        combat_mask = (
            torch.stack(
                (obs[..., 9], obs[..., 13], obs[..., 17]),
                dim=-1,
            ).amax(dim=-1)
            > 0.1
        )

        num_combat_steps = int(combat_mask.sum().detach().cpu().item())

        # No combat transitions in this learner batch.
        #
        # Do not try to calculate PPO over an empty mask because
        # PPOTorchLearner's masked mean would divide by zero.
        if num_combat_steps == 0:
            module = self.module[module_id].unwrapped()

            zero_loss = None

            for parameter in module.parameters():
                term = parameter.sum() * 0.0

                if zero_loss is None:
                    zero_loss = term
                else:
                    zero_loss = zero_loss + term

            if zero_loss is None:
                zero_loss = torch.tensor(
                    0.0,
                    device=obs.device,
                    requires_grad=True,
                )

            total_steps = combat_mask.numel()

            print(
                f"[PPO MASK] total={combat_mask.numel()} "
                f"combat={int(combat_mask.sum())} "
                f"search={int((~combat_mask).sum())}"
            )

            return zero_loss

        # Tell Ray's PPO implementation which timesteps are valid.
        #
        # PPOTorchLearner already understands Columns.LOSS_MASK.
        batch[Columns.LOSS_MASK] = combat_mask

        # Now use Ray's normal PPO loss.
        #
        # Because LOSS_MASK is present, the superclass only includes
        # combat transitions in its policy/value/entropy/KL losses.
        return super().compute_loss_for_module(
            module_id=module_id,
            config=config,
            batch=batch,
            fwd_out=fwd_out,
        )


def create_env(env_config):
    use_ground_truth = env_config.get("use_ground_truth", False)
    wrapper_timing = env_config.get("wrapper_timing", False)
    timer_summary_every = env_config.get("timing_summary_every", 500)
    train_stage = env_config.get("train_stage", "dodge")

    timer = Timer() if wrapper_timing else None

    env = create_environment(
        num_agents=1,
        visual_observation=not use_ground_truth,
        frame_stack=None if use_ground_truth else 1,
        resize_dim=None if use_ground_truth else (64, 64),
        max_zombies=env_config.get("num_zombies", 3),
        max_cycles=env_config.get("max_cycles", 10000),
        train_mode=train_stage,
    )
    if use_ground_truth:
        env = GroundTruthFeatureWrapper(
            env,
            timer=timer,
            timer_label=f"ground_truth_wrapper_{os.getpid()}",
            timer_summary_every=timer_summary_every,
        )
    else:
        env = CustomWrapper(
            env,
            timer=timer,
            timer_label=f"single_agent_wrapper_{os.getpid()}",
            timer_summary_every=timer_summary_every,
        )
    env = RewardShapingWrapper(
        env,
        timer=timer,
        timer_label=f"reward_shaping_wrapper_{os.getpid()}",
        timer_summary_every=timer_summary_every,
        train_stage=train_stage,
    )
    env = ParallelPettingZooEnv(pettingzoo.utils.conversions.aec_to_parallel(env))
    return env


def algo_config(id_env, obs_space, act_space, env_config, hyperparams=None):
    SHARED_POLICY = "shared_policy"
    hyperparams = hyperparams or {}
    defaults = {
        "train_batch_size": 8192,
        "num_epochs": 5,
        "minibatch_size": 1024,
        "lr": 3e-4,
        "gamma": 0.99,
        "entropy_coeff": 0.007,
        "clip_param": 0.2,
        "vf_loss_coeff": 0.5,
        "lambda_": 0.95,
        "vf_clip_param": 10.0,
        "rollout_fragment_length": "auto",
        "num_env_runners": 4,
        "num_envs_per_env_runner": 1,
    }
    defaults.update(hyperparams)

    architecture = hyperparams.get(
        "architecture",
        {"type": "mlp", "fcnet_hiddens": [64, 64]},
    )
    model_type = architecture.get("type", "mlp")
    fcnet_hiddens = architecture.get("fcnet_hiddens", [64, 64])

    if model_type not in ("mlp", "lstm"):
        raise ValueError(f"Unknown architecture type: {model_type}")

    if model_type == "lstm":
        model_config = DefaultModelConfig(
            fcnet_hiddens=fcnet_hiddens,
            fcnet_activation="relu",
            use_lstm=True,
            lstm_cell_size=architecture.get("lstm_cell_size", 64),
            max_seq_len=architecture.get("max_seq_len", 32),
        )
    else:
        model_config = DefaultModelConfig(
            fcnet_hiddens=fcnet_hiddens,
            fcnet_activation="relu",
        )

    return (
        PPOConfig()
        .api_stack(
            enable_rl_module_and_learner=True, enable_env_runner_and_connector_v2=True
        )
        .environment(env=id_env, env_config=env_config, disable_env_checking=True)
        .env_runners(
            num_env_runners=defaults["num_env_runners"],
            num_envs_per_env_runner=defaults["num_envs_per_env_runner"],
            rollout_fragment_length=defaults["rollout_fragment_length"],
            sample_timeout_s=9000,
        )
        .resources(num_gpus=0)
        .multi_agent(
            policies={SHARED_POLICY: (None, obs_space, act_space, {})},
            policy_mapping_fn=lambda agent_id, *args, **kwargs: SHARED_POLICY,
            policies_to_train=[SHARED_POLICY],
        )
        .rl_module(
            rl_module_spec=MultiRLModuleSpec(
                rl_module_specs={
                    SHARED_POLICY: RLModuleSpec(
                        module_class=HybridPPOTorchRLModule,
                        observation_space=obs_space,
                        action_space=act_space,
                        model_config=model_config,
                    )
                }
            )
        )
        .training(
            train_batch_size=defaults["train_batch_size"],
            num_epochs=defaults["num_epochs"],
            minibatch_size=defaults["minibatch_size"],
            lr=defaults["lr"],
            gamma=defaults["gamma"],
            entropy_coeff=defaults["entropy_coeff"],
            clip_param=defaults["clip_param"],
            vf_loss_coeff=defaults["vf_loss_coeff"],
            lambda_=defaults["lambda_"],
            vf_clip_param=defaults["vf_clip_param"],
            learner_class=CombatOnlyPPOTorchLearner,
        )
        .debugging(log_level="WARNING")
    )


def train(
    checkpoint_path=None,
    output_path="results_single",
    max_iterations=500,
    hyperparams=None,
    use_ground_truth=True,
    enable_timing=True,
    timing_summary_every=5,
    num_env_runners=4,
    max_zombies=1,
    train_stage="attack",
    max_cycles=10000,
    peak_window=15,
):
    timer = Timer() if enable_timing else None

    # Windows' system temp directory can accumulate hundreds of Ray sessions;
    # tempfile.mkdtemp() then became the dominant startup cost on this machine.
    # Keep all new transient Ray/log directories in a clean project-local root.
    ray_temp_root = (Path.cwd() / ".ray_tmp").resolve()
    ray_temp_root.mkdir(parents=True, exist_ok=True)
    tempfile.tempdir = str(ray_temp_root)

    # Algorithm.build_algo() creates a Tune log directory under the global
    # ~/ray_results path by default.  That directory contains hundreds of old
    # runs and filesystem checks there can take minutes on Windows.  Override
    # the module-level default with a clean project-local location.
    from ray.tune.trainable import trainable as ray_trainable

    ray_results_root = (Path.cwd() / ".ray_results").resolve()
    ray_results_root.mkdir(parents=True, exist_ok=True)
    ray_trainable.DEFAULT_STORAGE_PATH = str(ray_results_root)

    if timer is not None:
        print(
            f"[timing] Enabled. Summary cadence: every {timing_summary_every} iterations"
        )
        if hyperparams and hyperparams.get("num_env_runners", 4) > 1:
            print(f"[timing] Note: Wrapper timing will be per-worker (see PID labels)")

    if ray.is_initialized():
        ray.shutdown()

    if timer is not None:
        with timer("train.ray_init"):
            ray.init(ignore_reinit_error=True, _temp_dir=str(ray_temp_root))
    else:
        ray.init(ignore_reinit_error=True, _temp_dir=str(ray_temp_root))

    if timer is not None:
        with timer("train.register_env"):
            register_env("knights_archers_zombies_v10", create_env)
    else:
        register_env("knights_archers_zombies_v10", create_env)

    env_config = {
        "num_zombies": max_zombies,
        "max_cycles": max_cycles,
        "use_ground_truth": use_ground_truth,
        "wrapper_timing": enable_timing,
        "timing_summary_every": max(50, timing_summary_every * 100),
        "train_stage": train_stage,
    }

    if timer is not None:
        with timer("train.create_env"):
            env = create_env(env_config)
    else:
        env = create_env(env_config)

    agent = list(env.agents)[0]

    if timer is not None:
        with timer("train.algo_config"):
            config = algo_config(
                "knights_archers_zombies_v10",
                env.observation_space[agent],
                env.action_space[agent],
                env_config=env_config,
                hyperparams=hyperparams,
            )
    else:
        config = algo_config(
            "knights_archers_zombies_v10",
            env.observation_space[agent],
            env.action_space[agent],
            env_config=env_config,
            hyperparams=hyperparams,
        )

    if timer is not None:
        with timer("train.algo_build"):
            algo = config.build_algo()
    else:
        algo = config.build_algo()

    if checkpoint_path and (Path(checkpoint_path) / "algorithm_state.pkl").exists():
        checkpoint_path = Path(checkpoint_path).resolve()
        module_checkpoint = (
            checkpoint_path / "learner_group" / "learner" / "rl_module"
        )
        print(f"Warm-starting policy weights from checkpoint: {checkpoint_path}")
        try:
            # Loading the full Algorithm checkpoint also restores old workers,
            # optimizer state, and environment configuration.  Besides taking
            # several minutes, that is undesirable when moving from the dodge
            # curriculum to the attack task.  Load only the compatible policy
            # weights and start PPO with fresh optimizer state.
            algo.learner_group.load_module_state(
                multi_rl_module_ckpt_dir=str(module_checkpoint)
            )
            algo.env_runner_group.sync_weights(
                from_worker_or_learner_group=algo.learner_group,
                timeout_seconds=30.0,
                inference_only=True,
            )
        except (RuntimeError, ValueError) as e:
            print(
                f"WARNING: checkpoint at {checkpoint_path} is incompatible "
                f"with current architecture/obs space, starting fresh: {e}"
            )
    else:
        print("Starting training from a new model.")

    output_path = Path(output_path).resolve()
    latest_dir = output_path / "latest"
    best_dir = output_path / "best"
    latest_dir.mkdir(parents=True, exist_ok=True)
    best_dir.mkdir(parents=True, exist_ok=True)

    reward_history = []
    best_smoothed_reward = float("-inf")
    for i in range(max_iterations):
        if timer is not None:
            with timer("train.iteration_total"):
                with timer("train.algo_train"):
                    result = algo.train()
        else:
            result = algo.train()

        reward_mean = result.get("env_runners", {}).get("episode_return_mean")
        reward_history.append(reward_mean)

        if i % 5 == 0:
            if timer is not None:
                with timer("train.checkpoint_save"):
                    algo.save(str(output_path))
            else:
                algo.save(str(output_path))

        valid_tail = [
            r for r in reward_history[-peak_window:] if r is not None and np.isfinite(r)
        ]
        if len(valid_tail) >= min(peak_window, i + 1):
            smoothed = sum(valid_tail) / len(valid_tail)
            if smoothed > best_smoothed_reward:
                best_smoothed_reward = smoothed
                algo.save(str(best_dir))

        print(f"iter={i} reward_mean={reward_mean}")

        if timer is not None and (i + 1) % max(1, timing_summary_every) == 0:
            print(f"\n[timing] Iteration {i + 1} summary")
            timer.print_summary(every_n_steps=1)

    algo.save(str(latest_dir))

    if timer is not None:
        with timer("train.ray_shutdown"):
            ray.shutdown()
    else:
        ray.shutdown()

    if timer is not None:
        print("\n[timing] Final summary")
        timer.print_summary(every_n_steps=1)

    valid_rewards = [
        float(r) for r in reward_history if r is not None and np.isfinite(r)
    ]

    tail_window = min(10, len(valid_rewards))
    tail_rewards = valid_rewards[-tail_window:] if tail_window else []
    return {
        "final_reward_mean": valid_rewards[-1] if valid_rewards else None,
        "peak_reward_mean": max(valid_rewards) if valid_rewards else None,
        "tail_reward_mean": (
            float(sum(tail_rewards) / len(tail_rewards)) if tail_rewards else None
        ),
        "reward_history": reward_history,
    }


def parse_args():
    parser = argparse.ArgumentParser(description="Train the single-agent KAZ policy")
    parser.add_argument(
        "--max-iterations",
        type=int,
        default=50,
        help="Number of training iterations per run",
    )
    parser.add_argument(
        "--use-ground-truth",
        action="store_true",
        help="Use the ground-truth wrapper during training",
    )
    parser.add_argument(
        "--disable-timing",
        action="store_true",
        help="Disable Timer-based training instrumentation",
    )
    parser.add_argument(
        "--timing-summary-every",
        type=int,
        default=5,
        help="Print training timing summary every N iterations",
    )
    parser.add_argument(
        "--num-env-runners",
        type=int,
        default=5,
    )
    parser.add_argument(
        "--max-zombies",
        type=int,
        default=1,
    )
    parser.add_argument(
        "--train-stage",
        type=str,
        default="attack",
        choices=["dodge", "attack"],
        help="Specify the training stage: 'dodge' or 'attack'",
    )
    parser.add_argument(
        "--max-cycles",
        type=int,
        default=100000,
        help="Maximum number of cycles (steps) per episode",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Checkpoint to restore and continue training from. Omit to start a new model.",
    )

    parser.add_argument(
        "--output",
        type=str,
        default="results_single",
        help="Directory where checkpoints from this training run will be saved.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    hyperparams = {}

    if args.num_env_runners is not None:
        hyperparams["num_env_runners"] = args.num_env_runners

    print(f"Starting training at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    print("training with hyperparameters:", hyperparams)
    train(
        checkpoint_path=args.checkpoint,
        max_iterations=args.max_iterations,
        use_ground_truth=args.use_ground_truth,
        enable_timing=not args.disable_timing,
        timing_summary_every=max(1, args.timing_summary_every),
        hyperparams=hyperparams,
        max_zombies=args.max_zombies,
        train_stage=args.train_stage,
        max_cycles=args.max_cycles,
        output_path=args.output,
    )
    print(f"Finished training at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
