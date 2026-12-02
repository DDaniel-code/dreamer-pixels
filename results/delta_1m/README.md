# Delta runs: Dreamer V1 to 1M environment steps

Dreamer V1 trained from pixels on DeepMind Control `cartpole-swingup` for 1,000 agent episodes (1,022,040 environment steps) on NCSA Delta A40 GPUs, 2026-11-29 and 2026-11-30.
H=30 seeds 1 and 2 and H=5 seed 2 ran on AWS A10G GPUs on 2026-12-01 with the same script, settings and package versions (see Setup).
How the runs were launched is described in [`cluster/delta`](../../cluster/delta).

## Results

Mean ± sample standard deviation of the return over ten evaluation episodes (environment seeds 1000–1009, no exploration noise), at three points of each run.

| Run | Training seed | 0.32M steps | 0.62M steps | 1.02M steps |
|---|---|---|---|---|
| Baseline (H=15) | 0 | 403.2 ± 38.0 | 794.2 ± 4.6 | 869.5 ± 0.6 |
| Baseline (H=15) | 1 | 420.2 ± 36.0 | 822.7 ± 29.8 | 854.3 ± 1.3 |
| Baseline (H=15) | 2 | 544.7 ± 8.3 | 670.2 ± 49.4 | 866.8 ± 6.6 |
| Imagination horizon 5 | 0 | 465.5 ± 66.9 | 789.0 ± 4.1 | 865.3 ± 5.2 |
| Imagination horizon 5 | 1 | 461.8 ± 17.8 | 818.5 ± 58.2 | 818.6 ± 2.4 |
| Imagination horizon 5 | 2 | 205.2 ± 32.0 | 466.2 ± 19.2 | 786.3 ± 1.9 |
| Imagination horizon 30 | 0 | 423.1 ± 28.6 | 658.3 ± 30.8 | 794.5 ± 1.1 |
| Imagination horizon 30 | 1 | 391.6 ± 20.1 | 769.2 ± 2.5 | 784.5 ± 2.4 |
| Imagination horizon 30 | 2 | 75.2 ± 0.8 | 250.2 ± 38.9 | 557.3 ± 28.7 |

Across the three independent baseline training seeds (mean ± sample standard deviation of the three per-seed means):

| Environment steps | Baseline return | Range |
|---|---|---|
| 0.32M | 456.0 ± 77.3 | 403.2 – 544.7 |
| 0.62M | 762.4 ± 81.1 | 670.2 – 822.7 |
| 1.02M | 863.5 ± 8.1 | 854.3 – 869.5 |

For reference, the paper's learning curve for this task is at about 800 after 1M steps, and a uniform-random policy scores 59.5 (five episodes).

![Learning curves](figures/learning_curves.png)

What these runs do and do not show:

- The baseline reaches the paper's level, and the three seeds end within 16 points of each other. The spread is much larger earlier in training (77 to 81 points at 0.32M and 0.62M steps).
- H=5: seed 0 ends inside the baseline range (865.3); seeds 1 and 2 end 36 and 68 points below the lowest baseline seed (818.6 and 786.3). Three seeds give 823.4 ± 39.7, 40 points under the baseline mean, with a spread five times the baseline's. Seed 2 was slower than the other two from the start (205.2 at 0.32M steps against 465.5 and 461.8) but improved steadily.
- H=30: all three seeds end below every baseline seed (794.5, 784.5 and 557.3; three seeds give 712.1 ± 134.2, about 151 points under the baseline mean). The size of the gap differs a lot between seeds: the best H=30 seed is 60 points under the lowest baseline seed, the worst 297 points.
- H=30 seed 2 learned late. Its return stayed at about 75 (the random policy scores 59.5) for the first 300 agent episodes, then rose slowly, and it was still rising when the run ended: the mean training return was 394.5 over episodes 801–900 and 493.6 over episodes 901–1000. Its value at 1.02M steps is therefore not a converged value. Seeds 0 and 1 had levelled off (769.2 → 784.5 for seed 1 between 0.62M and 1.02M steps).
- No baseline or H=5 run stayed at the random level this long (H=5 seed 2 was slow but improved from the first episodes). One late run out of three does not show that a long horizon causes it.
- The two slowest runs are both training seed 2 and both ran on AWS. Runs with the same training seed start from the same 20 random episodes (their `random_returns.json` files are identical) and differ from the world-model pretraining onwards. Neither the shared starting data nor the hardware explains the slow runs on its own: baseline seed 2 started from the same episodes and was the fastest baseline run at 0.32M steps, and H=30 seed 1 also ran on AWS and was not slow. These runs cannot separate the causes further.
- The horizon comparison is not a tested difference. Both changed horizons have a lower mean than the baseline at 1.02M steps and a much larger spread between seeds. For H=30 all three seeds are below all three baseline seeds, which is the strongest result three seeds per group can give, and a two-sided rank test on it still has p = 0.10. For H=5 two of three seeds are below the baseline range. What the runs do show is that the default H=15 gave the most consistent result across seeds.

## Open-loop prediction

Does the learned latent model predict several steps ahead without seeing images?
Each trained world model is given 5 frames, then predicts the next 45 agent steps (90 simulator steps) from the recorded actions alone.
Predicted frames and rewards are compared with the recorded ones.
Test data are episodes collected by the other four training runs (20 per run, evenly spaced over training), so none of the 800 test windows per model was in that model's replay buffer.

Mean over the three baseline models at 1.02M steps. Image error is the mean squared error per pixel, in units of 10⁻³, with pixel values in [0, 1]. Reward error is the absolute error; the reward per agent step lies in [0, 2].

| Prediction step | Image: open loop | Image: repeat last frame | Image: sees every frame | Reward: open loop | Reward: repeat last reward | Reward: sees every frame |
|---|---|---|---|---|---|---|
| 1 | 0.06 | 0.43 | 0.03 | 0.024 | 0.075 | 0.022 |
| 5 | 0.33 | 1.20 | 0.03 | 0.030 | 0.154 | 0.018 |
| 15 | 1.27 | 2.25 | 0.03 | 0.076 | 0.360 | 0.016 |
| 30 | 2.35 | 2.63 | 0.04 | 0.214 | 0.528 | 0.016 |
| 45 | 2.94 | 2.71 | 0.04 | 0.395 | 0.514 | 0.015 |

Per model, open loop only:

| Model (run @ agent episodes) | Image error, step 15 | Image error, step 30 | Reward error, step 15 | Reward error, step 30 |
|---|---|---|---|---|
| Baseline seed 0 @ 300 | 1.61 | 2.55 | 0.151 | 0.444 |
| Baseline seed 0 @ 600 | 1.43 | 2.48 | 0.095 | 0.308 |
| Baseline seed 0 @ 1000 | 1.18 | 2.24 | 0.065 | 0.193 |
| Baseline seed 1 @ 1000 | 1.45 | 2.72 | 0.089 | 0.233 |
| Baseline seed 2 @ 1000 | 1.17 | 2.10 | 0.074 | 0.215 |
| H=5 seed 0 @ 1000 | 1.50 | 2.78 | 0.080 | 0.251 |
| H=30 seed 0 @ 1000 | 1.10 | 2.07 | 0.077 | 0.195 |

![Open-loop prediction error](prediction/open_loop_error.png)

- Within the baseline imagination horizon of 15 steps the model is clearly better than repeating the last observation: the reward error is about a fifth of that reference, the image error a bit over half.
- The error grows with the prediction length. The reward error at step 30 is 2.8 times the error at step 15, and from step 37 on the predicted frames are no closer to the recorded ones than the last seen frame is.
- The same model gets better as training goes on (baseline seed 0 at 300, 600 and 1,000 episodes).
- The models trained with H=5 and H=30 are close to the range of the three baseline seeds, with one seed each. These numbers do not show that the horizon setting changes the quality of the world model.
- Limits of this measurement: the pixel error punishes a sharp pole drawn at a slightly wrong angle as much as a missing pole; each window uses a single sample of the latent state; the recorded actions come from other runs' policies, not from the policy being trained inside imagination.

## Setup

- Task: `cartpole-swingup`, 64×64 RGB, action repeat 2, 1,000 environment steps per episode.
- Code: the team's own PyTorch implementation of Dreamer V1, run unchanged (see [`cluster/delta`](../../cluster/delta/README.md)).
- Model and optimisation: RSSM with 200 deterministic and 30 stochastic units, batch 50 × 50, world-model learning rate 6e-4, actor and value learning rate 8e-5, free nats 3, discount 0.99, λ 0.95, 100 updates per collected episode, exploration noise 0.3. The full settings of each run are in its `run_config.json`.
- Environment steps include the 20 initial random episodes (20,040 steps).
- Software: Python 3.11, torch 2.8.0+cu128, dm_control 1.0.52, mujoco 4.0.1.
- Hardware: NVIDIA A40 on Delta for all runs except `delta_h30_s1`, `delta_h30_s2` and `delta_h5_s2`, which ran on AWS `g5.xlarge` instances (NVIDIA A10G, Python 3.11.0rc1, same torch, dm_control and mujoco versions, same three training stages). The training script file was byte-identical. Results on different GPUs are not bit-for-bit comparable; the difference is treated as part of the seed-to-seed variation.
- Every run is trained as three separate processes (to 300, 600 and 1,000 agent episodes), each continuing from the saved checkpoint and replay episodes of the one before. For `delta_h30_s2` the third process ran on a second instance, started 70 minutes after the second process ended, from the same saved files.

## Known differences from the reference implementation

Found by reading the training script against `danijar/dreamer@56d4d44`:

| Aspect | These runs | Reference |
|---|---|---|
| Actor initial action standard deviation | about 1 (`softplus(raw + 0.54)`) | 5 |
| Data before agent training | 20 random episodes, then 6,744 world-model-only updates | 5,000 random steps, then 100 updates |
| Evaluation during training | one episode every 5 training episodes | separate evaluation episodes at a fixed step interval |

The actor initialisation is tested directly by the `initstd5` runs listed below.

## Files

- `summary.csv`: one row per run and evaluation stage.
- `summary_by_seed.csv`: mean and spread across training seeds for each experiment and stage.
- `figures/learning_curves.png`: training and evaluation return against environment steps.
- `prediction/open_loop_summary.csv`: open-loop prediction errors with standard errors at steps 1, 5, 15, 30 and 45; `prediction/open_loop_curves.json` has every step. Produced by `scripts/open_loop_prediction.py`.
- `runs/<run>/`:
  - `run_config.json`: every setting of the run.
  - `dreamer_returns.csv`: return of every training episode and of the single evaluation episode run every 5 episodes.
  - `final_eval_ep300.json`, `final_eval_ep600.json`, `final_eval_ep1000.json`: the ten-episode evaluations, with per-episode returns.
  - `world_model_losses.csv`: image, reward and KL losses during world-model pretraining.
  - `random_returns.json`: uniform-random policy returns.

The tables and figure are regenerated with `python scripts/summarize_delta_runs.py`.
Checkpoints, replay episodes and job logs are kept on the cluster (or, for the AWS runs, in private storage) and are not in this repository.

## Runs not finished yet

Submitted on 2026-11-29 and not finished when this record was last updated (2026-12-01). `walker` seeds 0 and 1 are running on Delta, and the others are waiting in the Slurm queue:

| Experiment | Training seeds | Change from the baseline |
|---|---|---|
| `noise06` | 0, 1, 2 | exploration noise 0.6 |
| `aug` | 0, 1, 2 | random-shift augmentation of training batches |
| `initstd5` | 0, 1, 2 | actor initial standard deviation 5, as in the reference |
| `walker` | 0, 1, 2 | task `walker-walk` |
