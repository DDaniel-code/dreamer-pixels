# Why some runs start late: the policy pinned at an action bound

In the 1M-step runs ([`../delta_1m`](../delta_1m/README.md)) the training return of some runs sits at about 73 for a long time before it rises, and one run with random-shift augmentation never left that level. Two follow-ups look at this on cartpole-swingup:

1. the actions in the saved training episodes of stuck and normal runs;
2. fifteen more training seeds each for the default settings and for augmentation (six, later nine more), run to 300 episodes (0.32M environment steps), to see whether augmentation makes a run more likely to get stuck.

## Summary

- A stuck run is a policy that outputs one end of the action range in every step. In the three stuck runs the action is at the bound in 50% of all steps (the other 50% are the exploration noise pointing inwards), in every one of the 300 to 1,000 agent episodes.
- Almost every run starts this way: in 13 of the 15 runs we looked at, the first agent episode already has a mean action beyond ±0.8. Runs differ in whether and when they leave the bound.
- With the default settings 0 of 19 runs were still stuck at 300 episodes. With augmentation 4 of 18 were. Fisher's exact test gives p = 0.046 for this difference over all runs, but p = 0.22 for the thirty runs made to test it (0 of 15 against 3 of 15), so it points to augmentation making the problem more likely but does not establish it.
- Whether a stuck run can be freed is tested in [`../fix_test`](../fix_test/README.md).
- Why a run stays at the bound is measured in [`../actor_gradient`](../actor_gradient/README.md), from the saved checkpoints: the gradient that reaches the actor's parameters is five to six orders of magnitude smaller than in a learning run and below the optimizer's epsilon in every parameter.

## What a stuck run does

The first 20 episodes of every run use uniform-random actions; the agent acts from episode file 20 on. Training actions are the policy's sampled output plus Gaussian noise of standard deviation 0.3, clipped to [-1, 1].

| Run | Episode files | Mean action | Standard deviation | Steps at +1 | Steps at -1 | Range of per-episode mean action | Mean return |
|---|---|---|---|---|---|---|---|
| Augmentation, seed 2 (never learns) | 20-39 | -0.877 | 0.181 | 0.0% | 49.9% | -0.889 to -0.862 | 73.1 |
| | 40-319 | -0.878 | 0.180 | 0.0% | 49.9% | -0.903 to -0.850 | 73.3 |
| | 320-1019 | -0.878 | 0.180 | 0.0% | 49.9% | -0.900 to -0.856 | 73.2 |
| Augmentation, seed 6 (stuck at 300 episodes) | 20-319 | +0.878 | 0.180 | 49.8% | 0.0% | +0.859 to +0.900 | 73.4 |
| Augmentation, seed 7 (stuck at 300 episodes) | 20-319 | +0.878 | 0.180 | 49.9% | 0.0% | +0.854 to +0.902 | 73.3 |
| Augmentation, seed 0 (learns from episode 49) | 20-39 | +0.876 | 0.181 | 49.2% | 0.0% | +0.859 to +0.887 | 73.6 |
| | 40-119 | -0.044 | 0.297 | 23.7% | 26.1% | -0.885 to +0.890 | 118.9 |
| | 620-1019 | -0.001 | 0.808 | 18.2% | 18.5% | -0.024 to +0.021 | 480.2 |
| Default, seed 2, control (learns from episode 5) | 20-39 | -0.554 | 0.468 | 8.3% | 39.9% | -0.889 to +0.410 | 121.6 |
| | 620-1019 | 0.000 | 0.561 | 5.4% | 5.9% | -0.043 to +0.016 | 707.4 |

- A constant output of -1 plus the exploration noise, clipped, has mean -0.880 and standard deviation 0.175, and is at -1 in half of the steps. The stuck runs match this (mean ±0.878, standard deviation 0.180, 49.8% to 49.9% at the bound). From the fraction at the bound, the policy's output is within about 0.002 of the bound on average.
- The return on the plateau, 73, is what this constant action earns. In evaluation, without noise, the same runs score 74.8 (at +1) or 75.2 (at -1) with ten episode returns that agree to within 0.001. H=30 seed 2 in the 1M-step runs scored 75.2 at 0.32M steps with the same ten returns as augmentation seed 2, so it was at -1 at that point.
- Both bounds occur: augmentation seeds 0, 6 and 7 are at +1, seed 2 at -1.
- At an output within 0.002 of the bound the slope of tanh is below 0.5%, so the gradient that reaches the policy network through the action is small. This would explain why a run can stay there, and the gradients measured afterwards from the saved checkpoints agree with it ([`../actor_gradient`](../actor_gradient/README.md)). It does not explain why most runs leave the bound within a few episodes.

Augmentation seed 14 of the later runs shows the same picture in all 300 of its agent episodes: mean action -0.879, at -1 in 50.0% of the steps, per-episode means between -0.899 and -0.857. It is not in the two action files, which cover the first 19 runs.

Action statistics of the first 20 agent episodes of all 15 runs with saved episodes are in `actions_first_episodes.csv`. In 13 of them the first agent episode has a mean action beyond ±0.8; the two exceptions are default seed 3 (+0.17) and augmentation seed 5 (+0.75).

## Default settings against augmentation, first 300 episodes

"Learning visible from" is the first training episode from which ten consecutive episodes average above 100. Runs with seeds 0 to 2 are the 1M-step runs, cut at 300 episodes; seeds 3 to 17 are new and stop at 300 episodes. Evaluation is the mean of ten episodes at 0.32M environment steps.

| Training seed | Default: learning visible from | Default: evaluation | Augmentation: learning visible from | Augmentation: evaluation |
|---|---|---|---|---|
| 0 | 1 | 403.2 | 49 | 145.2 |
| 1 | 39 | 420.2 | 36 | 502.9 |
| 2 | 7 | 544.7 | not within 300 (nor 1,000) | 75.2 |
| 2, control | 5 | 416.1 | | |
| 3 | 10 | 506.8 | 1 | 504.3 |
| 4 | 15 | 532.2 | 1 | 609.0 |
| 5 | 11 | 466.8 | 7 | 338.7 |
| 6 | 1 | 560.4 | not within 300 | 74.8 |
| 7 | 7 | 444.6 | not within 300 | 74.8 |
| 8 | 4 | 450.0 | 9 | 503.1 |
| 9 | 3 | 582.7 | 10 | 532.0 |
| 10 | 28 | 314.6 | 1 | 570.1 |
| 11 | 4 | 503.5 | 1 | 562.7 |
| 12 | 44 | 433.2 | 2 | 477.8 |
| 13 | 19 | 430.8 | 118 | 347.6 |
| 14 | 24 | 577.6 | not within 300 | 75.3 |
| 15 | 1 | 558.3 | 1 | 573.6 |
| 16 | 13 | 413.3 | 1 | 721.5 |
| 17 | 7 | 492.8 | 7 | 556.7 |
| Runs not learning within 300 episodes | 0 of 19 | | 4 of 18 | |

![Training return over the first 300 episodes](figures/startup_curves.png)

- All 19 default runs learn within 44 episodes. Thirteen of the 18 augmentation runs learn within 49 episodes and one more from episode 118; the other four show no learning in 300 episodes.
- Fisher's exact test on 0 of 19 against 4 of 18 gives p = 0.046 (0.10 without the control run, which repeats seed 2). The seeds 0 to 2 are the runs that raised the question, so the fair test is the thirty new runs: 0 of 15 against 3 of 15, p = 0.22. The nine seeds added last contributed one stuck augmentation run and no stuck default run. The direction is the same in every set, and the evidence is not strong enough to call the difference established.
- When an augmentation run does start, it is not behind: the twelve new augmentation runs that learn score 524.8 ± 105.2 at 0.32M steps, the fifteen new default runs 484.5 ± 73.3 (mean ± sample standard deviation across seeds).
- The same seed gives different outcomes under the two settings (seeds 2, 6, 7 and 14), so the seed alone does not decide whether a run gets stuck.

## Setup

- Same training code and settings as the 1M-step runs (`run_config.json` in each run directory), stopped after 300 episodes. The two groups differ only in the augmentation switch.
- The runs with seeds 3 to 8 ran on AWS A10G GPUs, those with seeds 9 to 17 on A40 GPUs on NCSA Delta. The 1M-step runs ran on A40 and A10G GPUs as listed in [`../delta_1m`](../delta_1m/README.md); the control run there shows the default settings with seed 2 behave the same on both.
- The action statistics use the training episodes saved during each run (501 steps per episode, one action dimension). The episodes are not in this repository.

## Files

- `startup_300.csv`: one row per run with the first episode at which learning is visible and the evaluation at 300 episodes.
- `actions_first_episodes.csv`: action statistics of the first 20 agent episodes of each run with saved episodes.
- `actions_by_block.csv`: action statistics over blocks of episodes, for the runs of which all episodes were read.
- `figures/startup_curves.png`: training return of all 37 runs over the first 300 episodes.
- `runs/<run>/`: logs of the thirty new runs, in the same format as `../delta_1m/runs/<run>/`.

The table and figure are regenerated with `python scripts/startup_experiment.py`; the two action files need the saved episodes (`--episodes DIR`).
