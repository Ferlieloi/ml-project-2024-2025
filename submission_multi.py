"""Portable two-archer tournament entry point."""

from pathlib import Path

from submission_single import (
    ENV_SETTINGS,
    CustomPredictFunction as _SinglePredictFunction,
    CustomWrapper as _SingleWrapper,
    _as_module_checkpoint,
)

BASE_DIR = Path(__file__).resolve().parent


def _resolve_multi_checkpoint() -> Path:
    candidates = [
        BASE_DIR / "models" / "final_rl_module_multi",
        BASE_DIR / "final_rl_module_multi",
        BASE_DIR / "attack_final_stage2" / "best",
    ]
    for candidate in candidates:
        if candidate.exists():
            resolved = _as_module_checkpoint(candidate)
            if resolved is not None:
                return resolved
    checked = "\n  - ".join(str(path) for path in candidates)
    raise FileNotFoundError(f"Could not find the multi-agent policy. Checked:\n  - {checked}")


class CustomWrapper(_SingleWrapper):
    """Use the detector threshold selected by multi-agent evaluation."""

    def __init__(self, env):
        super().__init__(env, heatmap_threshold=0.65)


class CustomPredictFunction(_SinglePredictFunction):
    """Load the separately selected shared policy for two archers."""

    def __init__(self, env):
        super().__init__(
            env,
            checkpoint_path=_resolve_multi_checkpoint(),
            split_sweep=False,
            reset_sweep_each_episode=False,
        )


__all__ = ["ENV_SETTINGS", "CustomWrapper", "CustomPredictFunction"]
