# KAZ submission bundle

This folder is self-contained for the project environment. Keep the Python
files and the `models` directory together when copying it to the departmental
computer. No absolute paths are used.

## Entry points

- `submission_single.py`: one-archer gameplay submission. Uses the stage-2
  `latest` policy, FP32 PyTorch detection, heatmap threshold 0.45 and an
  episode-reset sweep controller.
- `submission_multi.py`: two-archer gameplay submission. Uses the separately
  selected stage-2 `best` shared policy and heatmap threshold 0.65. The tested
  original sweep is retained because opposite initial directions reduced the
  official evaluator reward.
- `submission_vision.py`: bounding-box submission. Uses FP32 PyTorch detection
  and threshold 0.65.

## Required model files

- `models/low_res_few_zombies_phase5_STN_True.pt`
- `models/final_rl_module/`
- `models/final_rl_module_multi/`

The original training checkpoint trees are not needed for inference.

## Local verification commands

Run these from this folder in the project environment:

```powershell
python evaluation.py --load submission_single.py --episodes 10 --seed 4242 --agents 1 --max-zombies 3 --quiet
python evaluation.py --load submission_multi.py --episodes 10 --seed 4242 --agents 2 --max-zombies 3 --quiet
```

Expected results on the current machine are approximately 4.90 for the single
submission and 6.20 total for the multi submission. Exact speed depends on the
available GPU. Both submissions use the original evaluator reward.

Optional overrides for diagnostics are `KAZ_CHECKPOINT_PATH`,
`KAZ_VISION_MODEL_PATH`, `KAZ_HEATMAP_THRESHOLD`, `KAZ_SPLIT_SWEEP` and
`KAZ_RESET_SWEEP`. They are not required for the packaged defaults.

