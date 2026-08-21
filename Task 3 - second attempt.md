# 3. Knights-Archers-Zombies (Task 3)

## Research questions and final design

The second attempt investigated three questions:

1. Can perception be separated from control so that PPO trains quickly without losing the visual-input requirement at evaluation?
2. Can curriculum learning and a deterministic search controller make the sparse aiming-and-shooting problem learnable?
3. How robustly does the detector transfer from clean to distorted observations?

The final system uses the required pixel observations during evaluation, but converts each frame into the same compact state representation that is constructed from ground truth during fast RL training.

## Perception and observation representation

The observation is resized to 64 x 64 grayscale. A spatial transformer network (STN), followed by a small U-Net, predicts a heatmap of zombie centres. Local heatmap peaks are converted to bounding boxes. The centre and peak score of each detection become a position-confidence pair.

For reinforcement learning, detections are sorted by distance and encoded into an 18-value feature vector. `GroundTruthFeatureWrapper` constructs the same representation directly from simulator state during training, avoiding a detector forward pass at every environment step.

| Feature group | Values | Count |
|---|---|---:|
| Position | Normalised distance to the left, right, top and bottom walls | 4 |
| Heading | Archer heading x and y components | 2 |
| Three nearest visible zombies | Forward offset, lateral offset, distance and confidence per zombie | 12 |
| **Total** | Fixed-size vector; missing zombie slots are zero | **18** |

A temporary nineteenth “zombie detected” value was removed for compatibility with earlier 18-input checkpoints. Whether combat mode should be active is instead derived from the three existing confidence values.

The final visual evaluation path explicitly constructs `ZombieBoundingBoxModel` with `use_onnx=False`. Detector inference remains in PyTorch FP32. The unsuccessful reduced-precision ONNX experiment, as well as CUDA float16 autocast, is not used in the final system.

## Controller and policy

When no zombie is visible, `HybridSearchController` performs a repeatable sweep. It runs laterally while turning, reverses at the wall and continues scanning. A single positive detection enters combat immediately, while two consecutive missing detections are required to return to search. This small amount of hysteresis reduces switching caused by detection flicker.

Whenever a zombie is visible, PPO has full control over the six discrete actions. A custom `PPOTorchRLModule` inserts the search action into the action logits, and a custom `PPOTorchLearner` masks search-only timesteps. PPO therefore learns aiming and shooting instead of having to imitate the hard-coded sweep. Separate controller state is maintained for each archer, while both archers share one policy.

The policy is an MLP with 128- and 64-unit ReLU layers, a six-logit action head and a scalar value head. Actions are selected with argmax during evaluation.

The final reward used only during training preserves ten times the original KAZ reward and adds:

- -5 for death;
- -1 for truncation;
- -0.01 per step while a zombie is visible;
- up to +0.02 for cosine aim alignment;
- -0.05 for an off-target shot;
- additional penalties when a zombie is dangerously close.

The official evaluation results below use the original environment reward, not this shaped training return.

## Training strategy and implementation changes

The initial direct CNN/heatmap policy needed approximately six minutes per PPO iteration and remained unstable. Replacing the visual tensor with constructed features and using ground truth during RL training reduced this to approximately 5–30 seconds per iteration, depending on batch size.

The first curriculum used a dummy environment without shooting or truncation. Rewards for seeing and facing a zombie taught some orientation behaviour. Later phases reduced the zombie count, enabled shooting, restored truncation and increased the difficulty again. Exploration still dominated the task, which motivated the hybrid sweep/PPO controller.

Hyperparameter searches covered learning rate, entropy, GAE lambda, PPO epochs, minibatch size, train batch size and MLP width. Their attack-stage scores had to be treated cautiously after two implementation errors were found: the shaped reward overwrote the base kill reward, and trial checkpoints were written to a shared directory. Both problems were corrected before final fine-tuning.

Policy weights were warm-started without restoring the old optimiser or environment state. Stage 1 used one zombie and a train batch size of 4096. Stage 2 increased the environment to three zombies and the batch size to 8192.

## Vision experiments

The detector was trained on approximately 55,000 observations saved every ten environment steps from games with two random archers and two to four zombies. Six curriculum phases progressively added stars, clouds, colour shift, corrupted zombie pixels and wave distortion.

On a held-out clean set of 5,560 images, precision was 96.3% and recall was 91.9%. With every listed distortion applied, precision was 77.4% and recall was 74.6%. A prediction counted as correct when the true zombie centre fell inside its predicted bounding box.

| Distortion level | STN + U-Net MSE | U-Net MSE |
|---|---:|---:|
| 0: none | 0.000428 | 0.000581 |
| 1 | 0.000897 | 0.000761 |
| 2 | 0.000947 | 0.000916 |
| 3 | 0.000947 | 0.000936 |
| 4 | 0.000964 | 0.001071 |
| 5: all, including waves | 0.000966 | 0.001017 |

The STN improves distortion levels 0, 4 and 5, but is slightly worse at levels 1–3. Its benefit is therefore small rather than universal. These results support the 64 x 64 heatmap approach, while also showing that visual transfer remains the main performance bottleneck.

## Agent evaluation

All rows below use unseen episode seeds generated from master seed 4242 and the original KAZ reward. Results with different zombie limits are not compared directly. The ground-truth wrapper is a diagnostic upper bound for control; the visual wrapper is the actual end-to-end system.

| Agent / checkpoint | Input | Zombies | Episodes | Mean reward | Mean steps |
|---|---|---:|---:|---:|---:|
| Random baseline | Pixels | 3 | 50 | 1.80 | 178.9 |
| Rotate-and-shoot heuristic | Pixels | 3 | 50 | 4.86 | 270.0 |
| Stage 1b combat policy | Ground truth | 1 | 30 | 5.30 | 685.1 |
| Stage 1b combat policy | Vision, FP32 | 3 | 10 | 2.40 | 195.8 |
| Stage 2 `best` control diagnostic | Ground truth | 3 | 30 | 5.93 | 323.9 |
| Final single submission, stage 2 `latest` | Vision, FP32 | 3 | 30 | 3.83 | 252.7 |
| Final single, second seed set | Vision, FP32 | 3 | 20 | 3.00 | 219.6 |
| Final multi submission, stage 2 `best` | Vision, FP32 | 3 | 10 | 6.20 total | 571.6 |

The ground-truth result shows that the learned policy can aim and shoot once reliable target features are present. Earlier dodge-only checkpoints scored 0 in short attack evaluations, whereas the best control checkpoint averages 5.93 with three zombies. The final single-agent checkpoint averaged 3.50 across the two visual validation sets (50 episodes total). A final ten-episode package smoke test scored 4.90, but the larger validation shows that it does not consistently beat the rotate-and-shoot heuristic. This gap is consistent with missed or unstable detections changing both the target coordinates and the switch between sweep and PPO.

In the two-archer smoke test, the shared policy scored 3.30 and 2.90 per archer. This verifies that the multi-agent wrapper and shared checkpoint execute, but it is not evidence of learned cooperation because training focused on one archer.

The learning statistics also show why evaluation must be separated from shaping. Stage 1b shaped return rose from 7.48 at iteration 0 to a peak of 124.24, with a mean of 68.23 over its last ten iterations. After increasing to three zombies, stage 2 started at 30.14, peaked at 88.60, ended at 68.42 and averaged 49.41 over its last ten iterations. A final 20-iteration, four-zombie fine-tune ended at a shaped return of 64.09, but was rejected because official visual evaluation became worse for two- and four-zombie games. Checkpoints and hyperparameters were therefore selected using the project evaluator rather than shaped training return.

## Late failure analysis and conclusions

For roughly two weeks, rising ground-truth training scores appeared not to produce better gameplay. The main reason was an invalid evaluation path: a reduced-precision detector experiment severely degraded zombie detection, while training used exact simulator features. The agent was therefore effectively blind only during evaluation. The overwritten kill reward, an 18/19-input mismatch and stale checkpoint selection added further noise. A debugging overlay that visualises the field of view, detected targets and every reward component was essential for separating perception, control and scoring errors.

The final answer to the research questions is mixed. Separating perception from control made PPO training more than an order of magnitude faster and produced a controller that can exploit accurate target coordinates. Curriculum learning alone did not solve search, but combining deterministic search with learned combat did. The detector exceeds the requested 75% clean-image detection target and remains useful under heavy distortions, but false negatives and localisation noise still limit the end-to-end game score. With more time, the next priorities would be detector calibration, domain-randomised vision fine-tuning and longer shared-policy training with two archers.

## Reproducibility

Final stage-2 PPO settings:

- five environment runners;
- train batch size 8192;
- minibatch size 512;
- five epochs;
- learning rate 2e-4;
- gamma 0.99;
- GAE lambda 0.97;
- PPO clip 0.20;
- entropy coefficient 0.003.

Stage 1b used train batch size 4096, learning rate 3e-4 and entropy coefficient 0.005. Training starts from `attack_final_stage1b/best` and writes `attack_final_stage2/best` and `attack_final_stage2/latest`. Official evaluator tests selected `latest` for the single submission and `best` for the multi submission. Gameplay uses detector thresholds 0.45 and 0.65 respectively; the bounding-box-only submission also uses 0.65. The portable policy checkpoints are stored in `models/final_rl_module` and `models/final_rl_module_multi`.

The relevant entry points are:

- `train_agent_single.py`: PPO training and reward shaping;
- `ground_truth_wrapper.py`: fast constructed observations;
- `submission_single.py`: final visual evaluation;
- `sweep_search.py`: hybrid search controller;
- `hyperparameter_search.py`: parameter search;
- `debug_reward.py`: visual debugging overlay;
- `evaluation.py`: seeded evaluation.

The detector weights are stored in `models/low_res_few_zombies_phase5_STN_True.pt`.
