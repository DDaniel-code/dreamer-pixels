# Delta runs: Dreamer V1 to 1M environment steps

Dreamer V1 trained from pixels on DeepMind Control `cartpole-swingup` (and, as a second task, `walker-walk`) for 1,000 agent episodes (1,022,040 environment steps) on NCSA Delta A40 GPUs, 2026-11-29 and 2026-11-30.
H=30 seeds 1 and 2, H=5 seed 2 and walker-walk seed 2, exploration-noise seed 0, augmentation seeds 0 and 2 and a baseline control run with seed 2 ran on AWS A10G GPUs on 2026-12-01 and 2026-12-02 with the same script, settings and package versions (see Setup).
How the runs were launched is described in [`cluster/delta`](../../cluster/delta).

## Results on cartpole-swingup

Mean ± sample standard deviation of the return over ten evaluation episodes (environment seeds 1000–1009, no exploration noise), at three points of each run.

| Run | Training seed | 0.32M steps | 0.62M steps | 1.02M steps |
|---|---|---|---|---|
| Baseline (H=15) | 0 | 403.2 ± 38.0 | 794.2 ± 4.6 | 869.5 ± 0.6 |
| Baseline (H=15) | 1 | 420.2 ± 36.0 | 822.7 ± 29.8 | 854.3 ± 1.3 |
| Baseline (H=15) | 2 | 544.7 ± 8.3 | 670.2 ± 49.4 | 866.8 ± 6.6 |
| Baseline (H=15), control on an A10G GPU | 2 | 416.1 ± 14.8 | 779.2 ± 8.1 | 867.0 ± 10.2 |
| Imagination horizon 5 | 0 | 465.5 ± 66.9 | 789.0 ± 4.1 | 865.3 ± 5.2 |
| Imagination horizon 5 | 1 | 461.8 ± 17.8 | 818.5 ± 58.2 | 818.6 ± 2.4 |
| Imagination horizon 5 | 2 | 205.2 ± 32.0 | 466.2 ± 19.2 | 786.3 ± 1.9 |
| Imagination horizon 30 | 0 | 423.1 ± 28.6 | 658.3 ± 30.8 | 794.5 ± 1.1 |
| Imagination horizon 30 | 1 | 391.6 ± 20.1 | 769.2 ± 2.5 | 784.5 ± 2.4 |
| Imagination horizon 30 | 2 | 75.2 ± 0.8 | 250.2 ± 38.9 | 557.3 ± 28.7 |

Across the three independent baseline training seeds (mean ± sample standard deviation of the three per-seed means; the control run repeats seed 2 on another GPU and is not included):

| Environment steps | Baseline return | Range |
|---|---|---|
| 0.32M | 456.0 ± 77.3 | 403.2 – 544.7 |
| 0.62M | 762.4 ± 81.1 | 670.2 – 822.7 |
| 1.02M | 863.5 ± 8.1 | 854.3 – 869.5 |

The reference implementation's published scores for this task (`scores/dreamer.json` in `danijar/dreamer`, five seeds, at the recorded steps closest to ours):

| Environment steps | Reference return | Range |
|---|---|---|
| 0.305M | 506.4 ± 339.8 | 98.8 – 849.9 |
| 0.605M | 766.6 ± 146.4 | 529.7 – 866.5 |
| 1.005M | 855.3 ± 11.8 | 840.0 – 870.5 |

Both step counts are simulator steps (agent steps × action repeat 2). A uniform-random policy scores 59.5 (five episodes).

![Learning curves](figures/learning_curves.png)

What these runs do and do not show:

- The baseline matches the reference implementation at 1M steps: 863.5 ± 8.1 over three seeds against 855.3 ± 11.8 over five, and all three of our seeds lie inside the reference range. The means at the two earlier points are also close (456.0 against 506.4, 762.4 against 766.6). The spread between seeds is much larger early in training in both, and larger in the reference than in ours.
- H=5: seed 0 ends inside the baseline range (865.3); seeds 1 and 2 end 36 and 68 points below the lowest baseline seed (818.6 and 786.3). Three seeds give 823.4 ± 39.7, 40 points under the baseline mean, with a spread five times the baseline's. Seed 2 was slower than the other two from the start (205.2 at 0.32M steps against 465.5 and 461.8) but improved steadily.
- H=30: all three seeds end below every baseline seed (794.5, 784.5 and 557.3; three seeds give 712.1 ± 134.2, about 151 points under the baseline mean). The size of the gap differs a lot between seeds: the best H=30 seed is 60 points under the lowest baseline seed, the worst 297 points.
- H=30 seed 2 learned late. Its return stayed at about 75 (the random policy scores 59.5) for the first 300 agent episodes, then rose slowly, and it was still rising when the run ended: the mean training return was 394.5 over episodes 801–900 and 493.6 over episodes 901–1000. Its value at 1.02M steps is therefore not a converged value. Seeds 0 and 1 had levelled off (769.2 → 784.5 for seed 1 between 0.62M and 1.02M steps).
- None of our baseline or H=5 runs stayed at the random level this long (H=5 seed 2 was slow but improved from the first episodes). Late starts do occur with the default horizon in the reference scores: two of its five seeds are at 98.8 and 185.2 at 0.305M steps, and both reach 840 or more by 1.005M steps. One late run out of three therefore does not show that a long horizon causes it.
- The two slowest runs are both training seed 2 and both ran on AWS. Runs with the same training seed start from the same 20 random episodes (their `random_returns.json` files are identical) and differ from the world-model pretraining onwards. Neither the shared starting data nor the hardware explains the slow runs on its own: baseline seed 2 started from the same episodes and was the fastest baseline run at 0.32M steps, and H=30 seed 1 also ran on AWS and was not slow. A control run with the baseline settings and seed 2 on an A10G (`delta_basea10g_s2`, same `run_config.json` and same starting episodes as baseline seed 2) was not slow either: it scores 416.1, 779.2 and 867.0 at the three points, inside the range of the three A40 baseline runs at 0.32M and 0.62M steps, and ends at 867.0 against 866.8 for the same seed on the A40. So this seed on this GPU does not by itself produce a late start; the plateaus longer than 50 episodes appear only in runs with a changed setting (see "When learning starts on cartpole-swingup").
- The horizon comparison is not a tested difference. Both changed horizons have a lower mean than the baseline at 1.02M steps and a much larger spread between seeds. For H=30 all three seeds are below all three baseline seeds, which is the strongest result three seeds per group can give, and a two-sided rank test on it still has p = 0.10. For H=5 two of three seeds are below the baseline range. What the runs do show is that the default H=15 gave the most consistent result across seeds.

## Other settings on cartpole-swingup

Each changes one setting of the baseline. Evaluation as above.

| Run | Training seed | 0.32M steps | 0.62M steps | 1.02M steps |
|---|---|---|---|---|
| Actor initial standard deviation 5 | 0 | 220.0 ± 24.1 | 424.3 ± 92.2 | 434.0 ± 44.7 |
| Actor initial standard deviation 5 | 1 | 408.4 ± 4.8 | 591.9 ± 13.2 | 680.2 ± 109.8 |
| Actor initial standard deviation 5 | 2 | 452.2 ± 17.6 | 522.0 ± 21.8 | 867.1 ± 2.8 |
| Three seeds (mean ± sample standard deviation) | | 360.2 ± 123.4 | 512.7 ± 84.2 | 660.4 ± 217.2 |
| Exploration noise 0.6 | 0 | 574.7 ± 3.9 | 796.0 ± 22.4 | 865.9 ± 8.9 |
| Exploration noise 0.6 | 1 | 327.3 ± 26.0 | 611.4 ± 74.0 | 753.7 ± 1.6 |
| Exploration noise 0.6 | 2 | 345.0 ± 32.9 | 645.1 ± 142.7 | 636.9 ± 104.9 |
| Three seeds (mean ± sample standard deviation) | | 415.7 ± 138.0 | 684.2 ± 98.3 | 752.2 ± 114.5 |
| Random-shift augmentation | 0 | 145.2 ± 12.2 | 408.5 ± 23.6 | 863.8 ± 1.9 |
| Random-shift augmentation | 1 | 502.9 ± 6.7 | 549.9 ± 64.8 | 629.5 ± 209.9 |
| Random-shift augmentation | 2 | 75.2 ± 0.8 | 75.2 ± 0.8 | 75.2 ± 0.8 |
| Three seeds (mean ± sample standard deviation) | | 241.1 ± 229.4 | 344.5 ± 243.7 | 522.8 ± 405.0 |
| Baseline, three seeds | | 456.0 ± 77.3 | 762.4 ± 81.1 | 863.5 ± 8.1 |

![Learning curves for the other settings](figures/learning_curves_settings.png)

Actor initial standard deviation 5 (`initstd5`): the reference implementation starts the actor with an action standard deviation of 5, ours with about 1 (see "Known differences from the reference implementation"). These runs set ours to 5 and change nothing else.

- The result is worse and far less consistent than our default: one seed reaches the baseline level (867.1), the other two end at 434.0 and 680.2. All three baseline seeds end between 854.3 and 869.5.
- At 0.62M steps all three seeds are below every baseline seed (424.3 – 591.9 against 670.2 – 822.7).
- For seeds 0 and 1 the evaluation without exploration noise scores lower than the noisy training episodes at the end of training (434.0 against a mean of 584 over training episodes 901–1000 for seed 0, 680.2 against 725 for seed 1), and their ten evaluation episodes vary widely. For seed 2 and for every baseline run the evaluation scores higher than training.
- So this difference from the reference does not explain why our baseline matches the reference scores, and adopting the reference value alone makes our implementation worse. The value interacts with other parts of the actor or of the training schedule that differ between the two implementations; we have not identified which.
- The setting is passed to the training script as an environment variable and is not written to `run_config.json`, so the `run_config.json` files of these runs are identical to the baseline's.

Exploration noise 0.6 (`noise06`): the standard deviation of the Gaussian noise added to actions while collecting data is 0.6 instead of 0.3.

- One seed reaches the baseline level (865.9) and is ahead of the baseline mean at all three points. The other two end below every baseline seed (753.7 and 636.9 against 854.3 – 869.5) and are behind the baseline mean at 0.32M and 0.62M steps. Over three seeds the result is 752.2 ± 114.5 against 863.5 ± 8.1: lower on average and far less consistent, as with the other changed settings.
- Seed 1 ends with a consistent policy (ten evaluation episodes between 751 and 756) at a lower level than the baseline. Seed 2 does not improve between 0.62M and 1.02M steps and its evaluation episodes range from 426 to 709.
- The noisy training episodes at the end of training average 730 (seed 0), 659 (seed 1) and 654 (seed 2) over episodes 901–1000, against 779 – 789 for the baseline. Lower training returns are expected with more noise; the evaluation scores above are without noise.

Random-shift augmentation (`aug`): the image batches used for training are shifted by a random number of pixels.

- Seed 1 ends at 629.5 ± 209.9. The ten evaluation episodes at 1.02M steps fall into two groups, five between 413 and 442 and five between 811 and 847, so the policy succeeds from some starting states and not from others. Its training episodes 901–1000 average 756.
- Seed 0 learns slowly (145.2 at 0.32M steps and 408.5 at 0.62M, below every baseline seed at both points) and then reaches the baseline level (863.8 ± 1.9). Its training episodes 901–1000 average 541, far below its evaluation score.
- Seed 2 never learns: the evaluation is 75.2 ± 0.8 at all three points with episode returns that agree to within 0.001, and the training return stays at 73 for all 1,000 episodes. Its world model trains (image loss falls from 24.8 to 1.7 during pretraining, as for the other two seeds), and its imagined return falls from 16 to 9 over the first 500 episodes while it rises in the runs that learn. See "When learning starts on cartpole-swingup".
- The three seeds end at 863.8, 629.5 and 75.2. With one run that never starts, the mean (522.8 ± 405.0) says little; what the three runs show is that this setting did not make training more reliable.

## When learning starts on cartpole-swingup

Before the agent improves, its training return sits on a plateau, at about 73 with the default exploration noise in the runs that do not improve from the first episodes (a uniform-random policy scores 59.5). The table gives the first training episode from which ten consecutive episodes average above 100 (`startup.csv`), sorted by that episode.

| Run | GPU | Learning visible from episode | 0.32M steps | 1.02M steps |
|---|---|---|---|---|
| Baseline, seed 0 | A40 | 1 | 403.2 | 869.5 |
| Actor initial standard deviation 5, seed 2 | A40 | 2 | 452.2 | 867.1 |
| Exploration noise 0.6, seed 0 | A10G | 4 | 574.7 | 865.9 |
| Baseline, seed 2, control | A10G | 5 | 416.1 | 867.0 |
| Baseline, seed 2 | A40 | 7 | 544.7 | 866.8 |
| Actor initial standard deviation 5, seed 1 | A40 | 7 | 408.4 | 680.2 |
| H=5, seed 0 | A40 | 10 | 465.5 | 865.3 |
| H=5, seed 1 | A40 | 10 | 461.8 | 818.6 |
| H=30, seed 0 | A40 | 18 | 423.1 | 794.5 |
| Actor initial standard deviation 5, seed 0 | A40 | 21 | 220.0 | 434.0 |
| H=30, seed 1 | A10G | 29 | 391.6 | 784.5 |
| Augmentation, seed 1 | A40 | 36 | 502.9 | 629.5 |
| Baseline, seed 1 | A40 | 39 | 420.2 | 854.3 |
| Augmentation, seed 0 | A10G | 49 | 145.2 | 863.8 |
| H=5, seed 2 | A10G | 53 | 205.2 | 786.3 |
| Exploration noise 0.6, seed 1 | A40 | 69 | 327.3 | 753.7 |
| Exploration noise 0.6, seed 2 | A40 | 104 | 345.0 | 636.9 |
| H=30, seed 2 | A10G | 297 | 75.2 | 557.3 |
| Augmentation, seed 2 | A10G | never | 75.2 | 75.2 |

- The length of the plateau varies from 1 to 297 episodes, and one run never leaves it. The two runs that were still on the plateau at 0.32M steps (H=30 seed 2 and augmentation seed 2) score the same there, 75.2 ± 0.8, with ten episode returns that agree to within 0.001, which is what a policy that ignores the image and repeats one action would give.
- A long plateau lowers the early scores but does not by itself decide the final one: augmentation seed 0 and H=5 seed 2 start around episode 50 and end at 863.8 and 786.3, while actor-standard-deviation seed 0 starts at episode 21 and ends at 434.0.
- The reference scores show the same kind of late start at the default settings (two of five seeds at 98.8 and 185.2 at 0.305M steps).
- The two longest plateaus are both on the AWS A10G runs with training seed 2. All four A10G runs with seed 2 (H=5, H=30, augmentation, walker-walk) are behind both other seeds of the same setting at 0.32M steps. Of the three A40 runs with seed 2, two are ahead of both other seeds at that point (baseline, actor standard deviation) and one is between them (exploration noise 0.6). Each of those four runs also changes a setting or the task. The control run with the baseline settings and seed 2 on an A10G starts at episode 5 (episode 7 on the A40) and ends at 867.0, so the late starts are not an effect of this GPU with this seed. With three seeds per setting we cannot say whether the changed settings make a late start more likely or whether these four were chance. Fifteen more seeds of the default settings and of augmentation, run to 300 episodes, are in [`../startup`](../startup/README.md): 0 of 19 default runs and 4 of 18 augmentation runs show no learning within 300 episodes.
- The saved training episodes confirm that a stuck run repeats one action: its policy outputs one end of the action range in every step, and most runs start that way before they leave it. See [`../startup`](../startup/README.md).

## Results on walker-walk

A second task, run with the baseline settings unchanged (H=15, exploration noise 0.3, same network sizes and learning rates). Evaluation as above.

| Run | Training seed | 0.32M steps | 0.62M steps | 1.02M steps |
|---|---|---|---|---|
| walker-walk | 0 | 889.4 ± 60.2 | 932.1 ± 34.7 | 967.0 ± 17.4 |
| walker-walk | 1 | 929.1 ± 49.1 | 966.9 ± 14.1 | 977.4 ± 8.8 |
| walker-walk | 2 | 696.0 ± 69.4 | 971.3 ± 16.1 | 959.2 ± 24.9 |
| Three seeds (mean ± sample standard deviation) | | 838.1 ± 124.7 | 956.8 ± 21.5 | 967.9 ± 9.1 |
| Reference scores, five seeds | | 722.8 ± 93.5 (0.305M) | 925.0 ± 22.3 (0.605M) | 955.6 ± 13.2 (1.005M) |

A uniform-random policy scores 43.3 on this task (five episodes). The reference range is 621.5 – 823.2 at 0.305M steps and 940.5 – 971.0 at 1.005M steps.

![Learning curves on walker-walk](figures/learning_curves_walker.png)

- All three seeds reach the reference level at 1M steps: 967.9 ± 9.1 over three seeds against 955.6 ± 13.2 over five. Seeds 0 and 2 are inside the reference range and seed 1 is 6 points above its top.
- Early in training seeds 0 and 1 are ahead of every reference seed (889.4 and 929.1 at 0.32M steps against a reference maximum of 823.2 at 0.305M); seed 2 (696.0) is inside the reference range. With three seeds this does not show that our implementation learns this task faster than the reference.
- Seed 2 ran on an AWS A10G GPU, seeds 0 and 1 on Delta A40 GPUs.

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

- Tasks: `cartpole-swingup` and `walker-walk`, 64×64 RGB, action repeat 2, 1,000 environment steps per episode.
- Code: the team's own PyTorch implementation of Dreamer V1, run unchanged (see [`cluster/delta`](../../cluster/delta/README.md)).
- Model and optimisation: RSSM with 200 deterministic and 30 stochastic units, batch 50 × 50, world-model learning rate 6e-4, actor and value learning rate 8e-5, free nats 3, discount 0.99, λ 0.95, 100 updates per collected episode, exploration noise 0.3. The full settings of each run are in its `run_config.json`.
- Environment steps include the 20 initial random episodes (20,040 steps).
- Software: Python 3.11, torch 2.8.0+cu128, dm_control 1.0.52, mujoco 4.0.1.
- Hardware: NVIDIA A40 on Delta for all runs except `delta_h30_s1`, `delta_h30_s2`, `delta_h5_s2`, `delta_walker_s2`, `delta_noise06_s0`, `delta_aug_s0`, `delta_aug_s2` and the control run `delta_basea10g_s2`, which ran on AWS `g5.xlarge` instances (NVIDIA A10G, Python 3.11.0rc1, same torch, dm_control and mujoco versions, same three training stages). The training script file was byte-identical. Results on different GPUs are not bit-for-bit comparable; the difference is treated as part of the seed-to-seed variation.
- Every run is trained as three separate processes (to 300, 600 and 1,000 agent episodes), each continuing from the saved checkpoint and replay episodes of the one before. For `delta_h30_s2` the third process ran on a second instance, started 70 minutes after the second process ended, from the same saved files.

## Known differences from the reference implementation

Found by reading the training script against `danijar/dreamer@56d4d44`:

| Aspect | These runs | Reference |
|---|---|---|
| Actor initial action standard deviation | about 1 (`softplus(raw + 0.54)`) | 5 |
| Adam epsilon of the actor and value optimizers | 10⁻⁴, the value PlaNet uses | TensorFlow default, 10⁻⁷ |
| Data before agent training | 20 random episodes, then 6,744 world-model-only updates | 5,000 random steps, then 100 updates |
| Evaluation during training | one episode every 5 training episodes | separate evaluation episodes at a fixed step interval |

The actor initialisation is tested directly by the `initstd5` runs (see "Other settings on cartpole-swingup"). The epsilon was found later, when measuring the gradients of stuck runs ([`../actor_gradient`](../actor_gradient/README.md)); its effect has not been tested.

## Files

- `summary.csv`: one row per run and evaluation stage.
- `summary_by_seed.csv`: mean and spread across training seeds for each experiment and stage.
- `startup.csv`: for each cartpole-swingup run, the first training episode from which ten episodes average above 100.
- `figures/learning_curves.png` (imagination horizons), `figures/learning_curves_settings.png` (other changed settings), `figures/learning_curves_walker.png` (walker-walk): training and evaluation return against environment steps.
- `prediction/open_loop_summary.csv`: open-loop prediction errors with standard errors at steps 1, 5, 15, 30 and 45; `prediction/open_loop_curves.json` has every step. Produced by `scripts/open_loop_prediction.py`.
- `runs/<run>/`:
  - `run_config.json`: every setting of the run.
  - `dreamer_returns.csv`: return of every training episode and of the single evaluation episode run every 5 episodes.
  - `final_eval_ep300.json`, `final_eval_ep600.json`, `final_eval_ep1000.json`: the ten-episode evaluations, with per-episode returns.
  - `world_model_losses.csv`: image, reward and KL losses during world-model pretraining.
  - `random_returns.json`: uniform-random policy returns.

The tables and figure are regenerated with `python scripts/summarize_delta_runs.py`.
Checkpoints, replay episodes and job logs are kept on the cluster (or, for the AWS runs, in private storage) and are not in this repository.
