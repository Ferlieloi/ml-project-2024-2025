# Official evaluator results

All gameplay values below were produced by the project's `evaluation.py`,
which accumulates the original PettingZoo KAZ reward. The training reward
wrapper was not used.

## Final packaged smoke tests

| Submission | Agents | Max zombies | Episodes | Master seed | Mean reward |
|---|---:|---:|---:|---:|---:|
| `submission_single.py` | 1 | 3 | 10 | 4242 | 4.90 |
| `submission_multi.py` | 2 | 3 | 10 | 4242 | 6.20 total |

The multi-agent per-agent means were 3.30 for `archer_0` and 2.90 for
`archer_1`.

## Model-selection evidence

- Stage-2 `latest` was chosen for the single submission. Across two max-zombie-3
  validation sets (50 episodes total), it averaged about 3.50 versus 3.24 for
  stage-2 `best`.
- A 20-iteration stage-3 fine-tune with four zombies was tested but rejected.
  It improved one seed set but was worse for max-zombie-2 and max-zombie-4
  evaluations, making it less robust to the hidden tournament configuration.
- Detector threshold 0.45 narrowly beat 0.65 for gameplay over 30 matched
  episodes (3.37 versus 3.33). The vision-only submission retains 0.65 to
  protect bounding-box precision.
- Opposite initial sweep directions were tested and rejected: 5.40 versus 6.20
  for the original multi-agent sweep configuration on ten matched episodes.

