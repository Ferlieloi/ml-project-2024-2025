import argparse
import json
from datetime import datetime
import os
import warnings
from pathlib import Path

import numpy as np
import pettingzoo
from pettingzoo.utils import BaseWrapper
from ray.rllib.algorithms.ppo import PPOConfig
from ray.rllib.algorithms.ppo.torch.default_ppo_torch_rl_module import DefaultPPOTorchRLModule
from ray.rllib.core.rl_module import MultiRLModuleSpec, RLModuleSpec
from ray.rllib.env.wrappers.pettingzoo_env import ParallelPettingZooEnv
from ray.tune.registry import register_env
from ray.rllib.core.rl_module.default_model_config import DefaultModelConfig

from ground_truth_wrapper import GroundTruthFeatureWrapper
from submission_single import CustomWrapper
from utils import create_environment

os.environ["SDL_VIDEODRIVER"] = "dummy"
os.environ["SDL_AUDIODRIVER"] = "dummy"
warnings.filterwarnings("ignore", category=DeprecationWarning)


def dense_reward_from_observation(observation, action):
    obs = np.asarray(observation, dtype=np.float32)

    if obs.size != 14:
        return 0.0

    reward = 0.0

    for slot in range(3):
        start = 2 + slot * 4

        forward = float(obs[start])
        lateral = float(obs[start + 1])
        distance = float(obs[start + 2])
        conf = float(obs[start + 3])

        if conf <= 0.0:
            continue

        if distance < 1e-6:
            alignment = 1.0
        else:
            alignment = forward / distance

        alignment = max(0.0, alignment)

        slot_reward = 0.05 * conf * alignment
        reward += slot_reward

    return float(reward)


class RewardShapingWrapper(BaseWrapper):
    def __init__(self, env, shaping=None):
        super().__init__(env)
        self.shaping = {"death_penalty": False, "truncation_penalty": False, **(shaping or {})}
        self._step_count = 0

    def reset(self, seed=None, options=None):
        self._step_count = 0
        return super().reset(seed=seed, options=options)

    def step(self, action):
        self._step_count += 1
        current_agent = self.agent_selection
        pre_step_obs = self.observe(current_agent)
        super().step(action)

        if current_agent not in self.rewards:
            self.rewards[current_agent] = 0.0

        if self.shaping.get("death_penalty") and self.terminations.get(current_agent, False):
            self.rewards[current_agent] -= 20.0
        if self.shaping.get("truncation_penalty") and self.truncations.get(current_agent, False):
            self.rewards[current_agent] -= 10.0

        #dense_reward = dense_reward_from_observation(pre_step_obs, action)
        #self.rewards[current_agent] += dense_reward

        return self.observe(current_agent)


def create_env(env_config):
    use_ground_truth = env_config.get("use_ground_truth", False)
    env = create_environment(
        num_agents=1,
        visual_observation=not use_ground_truth,
        frame_stack=None if use_ground_truth else 1,
        resize_dim=None if use_ground_truth else (64, 64),
        max_zombies=env_config.get("num_zombies", 3),
        max_cycles=env_config.get("max_cycles", 2500),
    )
    if use_ground_truth:
        env = GroundTruthFeatureWrapper(env)
    else:
        env = CustomWrapper(env)
    env = RewardShapingWrapper(env)
    env = ParallelPettingZooEnv(pettingzoo.utils.conversions.aec_to_parallel(env))
    return env


def algo_config(id_env, obs_space, act_space, hyperparams=None):
    SHARED_POLICY = "shared_policy"
    hyperparams = hyperparams or {}
    defaults = {
        "train_batch_size": 1024,
        "num_sgd_iter": 5,
        "minibatch_size": 256,
        "lr": 3e-4,
        "gamma": 0.99,
        "entropy_coeff": 0.01,
        "clip_param": 0.2,
        "vf_loss_coeff": 0.5,
        "lambda_": 0.95,
        "vf_clip_param": 10.0,
        "rollout_fragment_length": 512,
        "num_env_runners": 1,
    }
    defaults.update(hyperparams)

    return (
        PPOConfig()
        .api_stack(enable_rl_module_and_learner=True, enable_env_runner_and_connector_v2=True)
        .environment(env=id_env, disable_env_checking=True)
        .env_runners(
            num_env_runners=defaults["num_env_runners"],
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
                        module_class=DefaultPPOTorchRLModule,
                        observation_space=obs_space,
                        action_space=act_space,
                        model_config=DefaultModelConfig(fcnet_hiddens=[64, 64], fcnet_activation="relu"),
                    )
                }
            )
        )
        .training(
            train_batch_size=defaults["train_batch_size"],
            num_sgd_iter=defaults["num_sgd_iter"],
            minibatch_size=defaults["minibatch_size"],
            lr=defaults["lr"],
            gamma=defaults["gamma"],
            entropy_coeff=defaults["entropy_coeff"],
            clip_param=defaults["clip_param"],
            vf_loss_coeff=defaults["vf_loss_coeff"],
            lambda_=defaults["lambda_"],
            vf_clip_param=defaults["vf_clip_param"],
        )
        .debugging(log_level="WARNING")
    )


def train(checkpoint_path, max_iterations=500, hyperparams=None, use_ground_truth=True):
    import ray

    if ray.is_initialized():
        ray.shutdown()
    ray.init(ignore_reinit_error=True)
    register_env("knights_archers_zombies_v10", create_env)
    env = create_env({"num_zombies": 3, "max_cycles": 2500, "use_ground_truth": use_ground_truth})
    agent = list(env.agents)[0]
    config = algo_config("knights_archers_zombies_v10", env.observation_space[agent], env.action_space[agent], hyperparams=hyperparams)
    algo = config.build()

    reward_history = []
    for i in range(max_iterations):
        result = algo.train()
        reward_mean = result["env_runners"].get("episode_return_mean")
        reward_history.append(reward_mean)
        if i % 5 == 0:
            algo.save(str(checkpoint_path))
        print(f"iter={i} reward_mean={reward_mean}")

    ray.shutdown()
    tail_window = min(10, len(reward_history))
    tail_rewards = reward_history[-tail_window:] if tail_window else []
    return {
        "final_reward_mean": reward_history[-1] if reward_history else None,
        "peak_reward_mean": max(reward_history) if reward_history else None,
        "tail_reward_mean": float(sum(tail_rewards) / len(tail_rewards)) if tail_rewards else None,
        "reward_history": reward_history,
    }


def build_sweep_configs():
    return [
        {"name": "baseline", "lr": 3e-4, "entropy_coeff": 0.01, "num_sgd_iter": 5, "minibatch_size": 256, "train_batch_size": 1024},
        {"name": "lower_entropy_0005", "lr": 3e-4, "entropy_coeff": 0.0005, "num_sgd_iter": 5, "minibatch_size": 256, "train_batch_size": 1024},
        {"name": "lower_entropy_001", "lr": 3e-4, "entropy_coeff": 0.001, "num_sgd_iter": 5, "minibatch_size": 256, "train_batch_size": 1024},
        {"name": "lower_entropy_002", "lr": 3e-4, "entropy_coeff": 0.002, "num_sgd_iter": 5, "minibatch_size": 256, "train_batch_size": 1024},
        {"name": "lower_entropy_more_updates", "lr": 3e-4, "entropy_coeff": 0.001, "num_sgd_iter": 7, "minibatch_size": 256, "train_batch_size": 1024},
        {"name": "lower_entropy_smaller_batches", "lr": 3e-4, "entropy_coeff": 0.001, "num_sgd_iter": 5, "minibatch_size": 128, "train_batch_size": 512},
        {"name": "lower_entropy_lower_lr", "lr": 1e-4, "entropy_coeff": 0.001, "num_sgd_iter": 5, "minibatch_size": 256, "train_batch_size": 1024},
        {"name": "lower_entropy_low_lr_small_batches", "lr": 1e-4, "entropy_coeff": 0.001, "num_sgd_iter": 3, "minibatch_size": 128, "train_batch_size": 512},
    ]


def run_hyperparameter_sweep(base_dir, max_iterations=50, use_ground_truth=False):
    base_dir = Path(base_dir)
    base_dir.mkdir(parents=True, exist_ok=True)

    screen_iterations = min(max_iterations, max(10, max_iterations // 2))
    finalist_count = min(3, len(build_sweep_configs()))

    screen_results = []
    for config in build_sweep_configs():
        config = dict(config)
        name = config.pop("name")
        run_dir = base_dir / "screen" / name
        run_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n=== Screening sweep candidate: {name} ===")
        metrics = train(
            checkpoint_path=str(run_dir.resolve()),
            max_iterations=screen_iterations,
            hyperparams=config,
            use_ground_truth=use_ground_truth,
        )
        screen_results.append({"name": name, "config": config, **metrics})

    shortlist = sorted(
        screen_results,
        key=lambda item: (item["tail_reward_mean"], item["peak_reward_mean"]),
        reverse=True,
    )[:finalist_count]

    print("\nScreening shortlist:")
    print(json.dumps([{ "name": item["name"], "tail_reward_mean": item["tail_reward_mean"], "peak_reward_mean": item["peak_reward_mean"] } for item in shortlist], indent=2))

    results = []
    for item in shortlist:
        name = item["name"]
        run_dir = base_dir / "final" / name
        run_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n=== Refining sweep candidate: {name} ===")
        metrics = train(
            checkpoint_path=str(run_dir.resolve()),
            max_iterations=max_iterations,
            hyperparams=item["config"],
            use_ground_truth=use_ground_truth,
        )
        results.append({"name": name, **item["config"], **metrics})

    summary = {
        "screen_iterations": screen_iterations,
        "final_iterations": max_iterations,
        "screen_results": screen_results,
        "final_results": results,
    }
    with open(base_dir / "sweep_summary.json", "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    best = max(results, key=lambda item: (item["tail_reward_mean"], item["peak_reward_mean"]))
    print("\nBest sweep result (ranked by tail reward, then peak reward):")
    print(json.dumps(best, indent=2))
    return best


def parse_args():
    parser = argparse.ArgumentParser(description="Train the single-agent KAZ policy")
    parser.add_argument("--sweep", action="store_true", help="Run a small hyperparameter sweep")
    parser.add_argument("--max-iterations", type=int, default=50, help="Number of training iterations per run")
    parser.add_argument("--sweep-dir", default="results_single_sweep", help="Directory for sweep outputs")
    parser.add_argument("--use-ground-truth", action="store_true", help="Use the ground-truth wrapper during training")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    print(f"Starting training at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    if args.sweep:
        run_hyperparameter_sweep(args.sweep_dir, max_iterations=args.max_iterations, use_ground_truth=args.use_ground_truth)
    else:
        train(str(Path("results_single").resolve()), max_iterations=args.max_iterations, use_ground_truth=args.use_ground_truth)
    print(f"Finished training at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
