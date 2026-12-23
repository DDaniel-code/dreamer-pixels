# Put back in the simulator, is the agent's belief right?

[`results/imagination_gap`](../imagination_gap/README.md) compared two numbers from the training logs. This is the direct test. Every saved checkpoint that has a value function plays 8 real episodes, and for the states of those episodes we compare the real discounted return with what the agent believed at that moment. It is inference only: no training.

Interactive page: [`docs/dream_vs_real/index.html`](../../docs/dream_vs_real/index.html) (open it in a browser; English and Chinese).

## What we found

74 checkpoints from 45 runs (66 on `cartpole-swingup`, 8 on `walker-walk`), saved after 300, 600 and 1,000 episodes.

- **The value function is mostly right.** Leaving the diverged run aside (72 checkpoints), it is 0.97 times the real value (median; range 0.69 to 1.61), within 20% for 61 and within 10% for 42. The mean error is 11% after 300 episodes, 15% after 600 and 3% after 1,000.
- **It is more often too low than too high.** For 59 of the 72 checkpoints the gap is larger than twice its standard error over the 8 episodes: 38 below the real value, 21 above.
- **In the diverged run the world model is fine and only the value function is broken.** `delta_walker_h5_s2` after 600 episodes: the value function says 1.8e11, the real value is 4.0, and a 200-step rollout of the same world model with the same policy says 4.3. After 300 episodes: 1.9e10, 2.9 and 3.4.
- **A long rollout is a slightly worse estimate than the value function in healthy runs.** 200 imagined steps, reward predictions only: 0.94 times the real value (median), within 20% for 58 of 72.
- **The diverged run is easy to catch from the inside, ordinary errors are not.** The difference between the value function and the long rollout is 1.8e11 for the diverged run and at most 54 for every other checkpoint. Over the 72 other checkpoints, the rank correlation between a signal and the size of the value function's error is 0.32 at best (value against long rollout), 0.28 for the one-step consistency of the value, 0.26 for the spread of rollouts, 0.20 for the re-encoding check and -0.04 for the model's own predicted uncertainty. With 72 points, ±0.23 is what chance gives.
- **Signals that only look at the world model do not see the diverged run.** Of 74 checkpoints, its rollout spread is the second lowest and its re-encoding error is in the lowest fifth.
- **Open loop, a specific future is lost within a few dozen steps.** With the real actions replayed inside the model and no observations, the error of the predicted reward (range 0 to 2 per step) is 0.03 after 1 step, 0.08 after 15 and 0.47 after 50 on `cartpole-swingup`; on `walker-walk` it is 0.03, 0.45 and 1.77 (6 checkpoints from 2 runs).

## How the divergence starts

The diverged run's early checkpoints were not saved, so two short runs were added on `walker-walk` with the same seed (2): one with horizon 5, the setting of the diverged run, and one with horizon 15, the default. Each saved 12 checkpoints during its first 50 training episodes (after 1, 2, 3, 4, 5, 6, 8, 10, 15, 20, 30 and 50), and each checkpoint was measured like all the others. These 24 checkpoints are in [`onset.csv`](onset.csv) and are not part of any number above.

| training episodes | horizon 5: value | real | 200-step rollout | horizon 15: value | real | 200-step rollout |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 59.8 | 5.3 | 6.3 | 57.9 | 4.6 | 17.7 |
| 3 | 92.2 | 4.1 | 11.2 | 21.4 | 19.2 | 36.9 |
| 4 | 517 | 4.4 | 5.2 | 30.0 | 2.7 | 14.5 |
| 10 | 3.2e4 | 4.3 | 4.8 | 15.7 | 4.9 | 6.1 |
| 50 | 1.6e7 | 7.2 | 6.1 | 83.7 | 59.7 | 78.1 |

- **Both runs start out too high, and only one comes back.** After one training episode both value functions say about 58 to 60 where the real value is about 5. With horizon 15 the value comes back near the real one (83.7 against 59.7 after 50 episodes, and the agent scores 294). With horizon 5 it passes the bound of 200 at the checkpoint after 4 episodes and grows to 1.6e7 after 50, while the real value stays between 4.1 and 7.2.
- **The world model is not what breaks.** The 200-step rollout of the horizon-5 run stays between 0.7 and 11.9 for all 12 checkpoints.
- **The bound catches it within a few episodes.** The check from `results/imagination_gap` (logged imagined return above 200 for two episodes in a row) fires at training episode 5 and never in the horizon-15 run. The one-step mismatch of the value is 1.83 after 3 episodes, one checkpoint before the bound is passed and already above the largest value among the 72 healthy checkpoints (1.65), though only slightly; in the horizon-15 run it never exceeds 1.23.
- This is one seed. The original `delta_walker_h5_s2` also diverged (above the bound from its second episode on), and it is the only other horizon-5 run on `walker-walk`. Why horizon 5 is fragile was not tested. One fact that may matter: with 5 imagined steps the rewards make up about 5% of the training target (about 14% with 15), and the rest is the value function's own output.

## How it is measured

- Each checkpoint plays 8 episodes of 500 agent steps with actions sampled from its policy, no added exploration noise, and fixed simulator seeds. Only the first 350 states of each episode are used.
- The real value of a state is the discounted sum (γ = 0.99) of the rewards that followed. Past the end of the episode the reward is assumed to continue at the rate of the last 50 steps; this part carries 6% of the weight on average and at most 22%.
- Three beliefs are computed at each real state: the value function; the λ-return used in training (the run's own horizon, bootstrapped with the value function); and the mean of 4 rollouts of 200 imagined steps that use reward predictions only, with the same rule for what lies beyond.
- Signals the agent can compute alone: the difference between value function and long rollout; the one-step mismatch `|V(s) − (r + γ V(s'))|` along an imagined path; the spread of the 4 rollouts; the KL divergence between an imagined state and the state obtained by decoding it to an image and encoding that image again; the model's predicted standard deviation for the next state.

## Limits

- Eight episodes per checkpoint. The standard error of the gap is about 1 (median) on a scale of 0 to 200.
- One diverged run in the main set, two checkpoints, both from long after the value had exploded. Its start is shown with a second run of the same settings and seed, not with the original run.
- The comparison of horizon 5 and horizon 15 in the first 50 episodes is one pair of runs with one seed.
- Only runs whose checkpoints were kept: 45 of the 65 runs in `results/imagination_gap`.
- Ten signal/target pairs were tried on 72 points. Read the best ones with care.
- The `walker-walk` open-loop curve rests on 6 checkpoints from 2 runs.

## Files

- [`dream_vs_real.csv`](dream_vs_real.csv): one row per checkpoint saved after 300 episodes or later.
- [`onset.csv`](onset.csv): the same columns for the 24 checkpoints of the first 50 episodes.
- `onset_logs/<run>.csv`: the training logs of the two short runs (return and imagined return per episode).
- `raw/<run>@<episode>.json` and `.npz`: the summary and the per-state arrays for each checkpoint.
- [`../../scripts/dream_vs_real.py`](../../scripts/dream_vs_real.py): the measurement. It needs the training script and the checkpoints, which are not in this repository.
- [`../../scripts/dream_vs_real_report.py`](../../scripts/dream_vs_real_report.py): rebuilds both CSVs and the page's data file from `raw/` and `onset_logs/`.
