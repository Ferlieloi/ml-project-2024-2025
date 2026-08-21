"""
hyperparameter_search.py

PPO hyperparameter search for KAZ single-agent dodge training.

All trials use exactly the same environment/training conditions:

    - ground-truth observations
    - dodge training stage
    - 5 environment runners
    - 4 zombies
    - timing disabled

This is important because the dodge reward depends on how many zombies
are present. Therefore max_zombies is FIXED across every trial.

Example:

    python hyperparameter_search.py \
        --training-script train_agent_single.py \
        --hours 24 \
        --max-zombies 4 \
        --iterations-per-trial 50
"""

import argparse
import importlib.util
import json
import random
import statistics
import time
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# Fixed experimental conditions
# ---------------------------------------------------------------------------

SEEDS = [42, 123, 999]

# These MUST stay fixed during the hyperparameter search.
USE_GROUND_TRUTH = True
ENABLE_TIMING = False
NUM_ENV_RUNNERS = 5
TRAIN_STAGE = "attack"


# ---------------------------------------------------------------------------
# Hyperparameter search space
# ---------------------------------------------------------------------------

SEARCH_SPACE = {
    "lr": [5e-5, 1e-4, 2e-4, 3e-4, 5e-4],
    "entropy_coeff": [0.0, 1e-4, 5e-4, 1e-3, 2e-3],
    "gamma": [0.98, 0.99, 0.995],
    "lambda_": [0.93, 0.95, 0.97],
    "clip_param": [0.1, 0.15, 0.2],
    "num_epochs": [3, 5, 7],
    "minibatch_size": [256, 512, 1024],
    "train_batch_size": [4096, 8192, 16384],
}
# Architecture candidates. These are intentionally explicit rather than
# randomly generating arbitrary networks, so the search remains manageable.
ARCHITECTURES = [
    {"type": "mlp", "fcnet_hiddens": [64, 64]},
    {"type": "mlp", "fcnet_hiddens": [128, 128]},
    {"type": "mlp", "fcnet_hiddens": [256, 256]},
    {"type": "mlp", "fcnet_hiddens": [64, 128]},
    {"type": "mlp", "fcnet_hiddens": [128, 64]},
]

# ---------------------------------------------------------------------------
# Module loading
# ---------------------------------------------------------------------------


def load_module(path):
    path = Path(path).resolve()

    spec = importlib.util.spec_from_file_location(
        "trainmod",
        path,
    )

    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load training script: {path}")

    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    return mod


# ---------------------------------------------------------------------------
# Hyperparameter sampling
# ---------------------------------------------------------------------------


def sample_cfg(rng):
    """
    Sample one random hyperparameter configuration.

    Reject configurations where minibatch_size > train_batch_size.
    """

    while True:
        cfg = {key: rng.choice(values) for key, values in SEARCH_SPACE.items()}

        cfg["architecture"] = rng.choice(ARCHITECTURES)

        if cfg["minibatch_size"] <= cfg["train_batch_size"]:
            return cfg


# ---------------------------------------------------------------------------
# Reward scoring
# ---------------------------------------------------------------------------


def score(hist):
    """
    Robustly score a reward history.

    Ignores:
        - None
        - NaN
        - +inf
        - -inf

    Returns a very low score if there are no valid reward values.
    """

    if not hist:
        return -1e9

    valid = []

    for x in hist:
        if x is None:
            continue

        try:
            value = float(x)
        except (TypeError, ValueError):
            continue

        if not np.isfinite(value):
            continue

        valid.append(value)

    if not valid:
        return -1e9

    arr = np.asarray(valid, dtype=np.float64)

    # Last 50 VALID observations.
    tail = arr[-min(50, len(arr)) :]

    if len(tail) == 0:
        return -1e9

    # EMA over at most the last 20 valid observations.
    ema_window = min(20, len(tail))
    ema_data = tail[-ema_window:]

    alpha = 2.0 / (ema_window + 1)

    ema = float(ema_data[0])

    for x in ema_data[1:]:
        ema = alpha * float(x) + (1.0 - alpha) * ema

    median = float(np.median(tail))
    percentile_90 = float(np.percentile(tail, 90))

    score_value = 0.4 * ema + 0.4 * median + 0.2 * percentile_90

    # Final safety check.
    if not np.isfinite(score_value):
        return -1e9

    return float(score_value)


# ---------------------------------------------------------------------------
# Evaluate one hyperparameter configuration
# ---------------------------------------------------------------------------


def eval_cfg(
    mod,
    cfg,
    iterations,
    outdir,
    max_zombies,
):
    vals = []

    for seed in SEEDS:
        print()
        print("=" * 80)
        print(f"Seed {seed}")
        print(f"Config: {cfg}")
        print(f"max_zombies={max_zombies}")
        print(f"num_env_runners={NUM_ENV_RUNNERS}")
        print(f"train_stage={TRAIN_STAGE}")
        print(f"use_ground_truth={USE_GROUND_TRUTH}")
        print(f"enable_timing={ENABLE_TIMING}")
        print("=" * 80)

        random.seed(seed)
        np.random.seed(seed)

        seed_dir = outdir / f"seed_{seed}"
        seed_dir.mkdir(parents=True, exist_ok=True)

        trial_hyperparams = dict(cfg)
        trial_hyperparams["num_env_runners"] = NUM_ENV_RUNNERS

        try:
            res = mod.train(
                checkpoint_path=str(seed_dir.resolve()),
                output_path=str(seed_dir.resolve()),
                max_iterations=iterations,
                hyperparams=trial_hyperparams,
                use_ground_truth=USE_GROUND_TRUTH,
                enable_timing=ENABLE_TIMING,
                num_env_runners=NUM_ENV_RUNNERS,
                max_zombies=max_zombies,
                train_stage=TRAIN_STAGE,
            )
        except Exception as exc:
            print(
                f"WARNING: training failed for seed {seed}: "
                f"{type(exc).__name__}: {exc}"
            )

            # Treat a failed seed as a very bad result rather than
            # killing the entire hyperparameter search.
            vals.append(-1e9)
            continue

        reward_history = res.get("reward_history", [])

        run_score = score(reward_history)

        if not np.isfinite(run_score):
            run_score = -1e9

        vals.append(run_score)

        print(
            f"seed={seed} "
            f"score={run_score:.6f} "
            f"final_reward={res.get('final_reward_mean')} "
            f"peak_reward={res.get('peak_reward_mean')} "
            f"tail_reward={res.get('tail_reward_mean')}"
        )

    if not vals:
        return -1e9, []

    # statistics.median is safe here because we have already converted
    # every failed/invalid run to a finite value.
    median_score = float(statistics.median(vals))

    if not np.isfinite(median_score):
        median_score = -1e9

    return median_score, vals


# ---------------------------------------------------------------------------
# Main search
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(
        description="PPO hyperparameter search for KAZ dodge training"
    )

    parser.add_argument(
        "--training-script",
        default="train_agent_single.py",
        help="Training script containing train()",
    )

    parser.add_argument(
        "--hours",
        type=float,
        default=24,
        help="Maximum search time in hours",
    )

    parser.add_argument(
        "--results",
        default="dodge_hyperparameter_search",
        help="Directory for search results",
    )

    parser.add_argument(
        "--max-zombies",
        type=int,
        default=4,
        help=(
            "FIXED number of zombies for every trial. "
            "Do not change between trials because it changes the "
            "maximum possible dodge reward."
        ),
    )

    parser.add_argument(
        "--iterations-per-trial",
        type=int,
        default=30,
        help="Training iterations for each seed/configuration",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=2027,
        help="Random seed used to sample hyperparameter configurations",
    )

    args = parser.parse_args()

    if args.max_zombies < 1:
        raise ValueError("--max-zombies must be >= 1")

    if args.iterations_per_trial < 1:
        raise ValueError("--iterations-per-trial must be >= 1")

    # The search itself is deterministic.
    random.seed(args.seed)
    np.random.seed(args.seed)
    search_rng = random.Random(args.seed)

    mod = load_module(args.training_script)

    outdir = Path(args.results)
    outdir.mkdir(parents=True, exist_ok=True)

    # Save the fixed experimental conditions so the results are
    # self-documenting.
    search_config = {
        "use_ground_truth": USE_GROUND_TRUTH,
        "enable_timing": ENABLE_TIMING,
        "num_env_runners": NUM_ENV_RUNNERS,
        "train_stage": TRAIN_STAGE,
        "max_zombies": args.max_zombies,
        "seeds": SEEDS,
        "iterations_per_trial": args.iterations_per_trial,
        "search_space": SEARCH_SPACE,
        "architectures": ARCHITECTURES,
    }

    with open(
        outdir / "search_config.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(search_config, f, indent=2)

    best_score = -1e9
    best_cfg = None
    best_seed_scores = None
    best_trial = None

    all_results = []

    end_time = time.time() + args.hours * 3600

    trial = 0

    print("=" * 80)
    print("KAZ DODGE PPO HYPERPARAMETER SEARCH")
    print("=" * 80)
    print()
    print("Fixed conditions:")
    print(f"  training stage : {TRAIN_STAGE}")
    print(f"  ground truth   : {USE_GROUND_TRUTH}")
    print(f"  timing         : {ENABLE_TIMING}")
    print(f"  env runners    : {NUM_ENV_RUNNERS}")
    print(f"  max zombies    : {args.max_zombies}")
    print(f"  seeds          : {SEEDS}")
    print(f"  iterations     : {args.iterations_per_trial}")
    print()
    print(f"Search time: {args.hours} hours")
    print("=" * 80)

    while time.time() < end_time:
        trial += 1

        cfg = sample_cfg(search_rng)

        trial_dir = outdir / f"trial_{trial}"
        trial_dir.mkdir(parents=True, exist_ok=True)

        print()
        print()
        print("#" * 80)
        print(f"# TRIAL {trial}")
        print("#" * 80)
        print(json.dumps(cfg, indent=2))

        trial_start = time.time()

        median_score, seed_scores = eval_cfg(
            mod=mod,
            cfg=cfg,
            iterations=args.iterations_per_trial,
            outdir=trial_dir,
            max_zombies=args.max_zombies,
        )

        elapsed = time.time() - trial_start

        result = {
            "trial": trial,
            "score": median_score,
            "seed_scores": seed_scores,
            "config": cfg,
            # Fixed conditions are stored with every result.
            "use_ground_truth": USE_GROUND_TRUTH,
            "enable_timing": ENABLE_TIMING,
            "num_env_runners": NUM_ENV_RUNNERS,
            "max_zombies": args.max_zombies,
            "train_stage": TRAIN_STAGE,
            "iterations": args.iterations_per_trial,
            "elapsed_seconds": elapsed,
        }

        all_results.append(result)

        # Save all results after every trial so a long search can be
        # interrupted without losing previous results.
        with open(
            outdir / "all_results.json",
            "w",
            encoding="utf-8",
        ) as f:
            json.dump(all_results, f, indent=2)

        if median_score > best_score:
            best_score = median_score
            best_cfg = cfg
            best_seed_scores = seed_scores
            best_trial = trial

            best_result = {
                "trial": trial,
                "score": best_score,
                "seed_scores": best_seed_scores,
                "config": best_cfg,
                "use_ground_truth": USE_GROUND_TRUTH,
                "enable_timing": ENABLE_TIMING,
                "num_env_runners": NUM_ENV_RUNNERS,
                "max_zombies": args.max_zombies,
                "train_stage": TRAIN_STAGE,
                "iterations": args.iterations_per_trial,
            }

            with open(
                outdir / "best.json",
                "w",
                encoding="utf-8",
            ) as f:
                json.dump(best_result, f, indent=2)

            print()
            print("NEW BEST CONFIGURATION")
            print(json.dumps(best_result, indent=2))

        else:
            print()
            print(
                f"Trial {trial}: "
                f"score={median_score:.6f}, "
                f"best={best_score:.6f}"
            )

    # -----------------------------------------------------------------------
    # Search finished
    # -----------------------------------------------------------------------

    print()
    print("=" * 80)
    print("HYPERPARAMETER SEARCH FINISHED")
    print("=" * 80)

    if best_cfg is None:
        print("No completed trials.")
        return

    print()
    print(f"Best trial: {best_trial}")
    print(f"Best score: {best_score:.6f}")
    print(f"Seed scores: {best_seed_scores}")
    print()
    print("Best hyperparameters:")
    print(json.dumps(best_cfg, indent=2))

    print()
    print("Fixed training conditions:")
    print(f"  use_ground_truth = {USE_GROUND_TRUTH}")
    print(f"  enable_timing    = {ENABLE_TIMING}")
    print(f"  num_env_runners  = {NUM_ENV_RUNNERS}")
    print(f"  max_zombies      = {args.max_zombies}")
    print(f"  train_stage      = {TRAIN_STAGE}")

    print()
    print(f"Results saved to: {outdir.resolve()}")


if __name__ == "__main__":
    main()
