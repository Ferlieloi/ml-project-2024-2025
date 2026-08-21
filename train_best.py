import json
from pathlib import Path

from train_agent_single import train


# start --> dodge_finetune_(001 - 003)
# dodge_finetune_003 --> dodge_aim_finetune_001



BEST_FILE = Path("dodge_hyperparameter_search/best.json")

# Where the new training run will be saved.
OUTPUT_DIR = Path("dodge_new_finetune_001")

# Existing checkpoint to continue from.
#
# Set to None to train a completely new model.
CHECKPOINT_DIR = Path("dodge_new")


MAX_ITERATIONS = 200
MAX_ZOMBIES = 3
NUM_ENV_RUNNERS = 5


# ---------------------------------------------------------------------------
# Manual overrides
# ---------------------------------------------------------------------------
#
# Values here override the corresponding values from best.json.
#
# Leave this empty to use the best.json configuration unchanged.
#
MANUAL_OVERRIDES = {
    "lr": 0.0001,
    "target_kl": 0.01,
    "entropy_coeff": 0.01,
    # "num_epochs": 10,
    # "minibatch_size": 256,
    "train_batch_size": 8192,
    # "gamma": 0.99,
    # "clip_param": 0.2,
    # "vf_loss_coeff": 0.5,
    # "lambda_": 0.95,
    # "vf_clip_param": 10.0,
    #
    # You can also change the architecture, although changing architecture
    # when continuing from an existing checkpoint may not be compatible.
    #
    # "architecture": {
    #     "type": "mlp",
    #     "fcnet_hiddens": [128, 128],
    # },
}


class BestModelTrainer:
    """Loads the best search result and trains it under fixed conditions."""

    def __init__(
        self,
        best_file,
        checkpoint_dir=None,
        output_dir="results_single",
    ):
        self.best_file = Path(best_file)
        self.checkpoint_dir = (
            Path(checkpoint_dir) if checkpoint_dir is not None else None
        )
        self.output_dir = Path(output_dir)

    def load_best_config(self):
        with self.best_file.open("r", encoding="utf-8") as f:
            result = json.load(f)

        return dict(result["config"])

    def get_hyperparams(self):
        # Start with the values produced by the hyperparameter search.
        hyperparams = self.load_best_config()

        # Manually specified values take precedence.
        hyperparams.update(MANUAL_OVERRIDES)

        # Keep the experimental environment settings fixed.
        hyperparams["num_env_runners"] = NUM_ENV_RUNNERS

        return hyperparams

    def train(self):
        hyperparams = self.get_hyperparams()

        print("Training configuration:")
        print(json.dumps(hyperparams, indent=2))
        print()

        print(f"checkpoint = {self.checkpoint_dir}")
        print(f"output = {self.output_dir}")
        print(f"max_zombies = {MAX_ZOMBIES}")
        print("train_stage = dodge")
        print("use_ground_truth = True")
        print("timing = disabled")
        print()

        return train(
            checkpoint_path=(
                str(self.checkpoint_dir.resolve())
                if self.checkpoint_dir is not None
                else None
            ),
            output_path=str(self.output_dir.resolve()),
            max_iterations=MAX_ITERATIONS,
            hyperparams=hyperparams,
            use_ground_truth=True,
            enable_timing=False,
            num_env_runners=NUM_ENV_RUNNERS,
            max_zombies=MAX_ZOMBIES,
            train_stage="dodge",
        )


if __name__ == "__main__":
    trainer = BestModelTrainer(
        best_file=BEST_FILE,
        checkpoint_dir=CHECKPOINT_DIR,
        output_dir=OUTPUT_DIR,
    )
    trainer.train()