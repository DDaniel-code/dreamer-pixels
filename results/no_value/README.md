# Training the actor without the value function

Dreamer's actor maximises a return made of two parts: the rewards the world model predicts for the imagined steps, and a value network's estimate of everything after the last imagined step. This experiment removes the second part. The actor is trained on the discounted sum of the predicted rewards within the imagination horizon and nothing else, with horizons of 5 and 15 steps on cartpole-swingup, and with horizon 15 on walker-walk.

## Summary

- On cartpole-swingup, without the value function the agent learns much less. At 0.62M environment steps it scores 170.6 ± 37.1 with horizon 5 and 296.6 ± 17.0 with horizon 15, against 691.2 ± 195.5 and 762.4 ± 81.1 with the value function.
- In both horizons and at both evaluation points, every run without the value function is below every run with it.
- Without the value function the runs stop improving early: the evaluation does not rise between 0.32M and 0.62M steps (158.6 → 170.6 and 304.4 → 296.6), while the runs with the value function gain about 300 points in the same interval.
- Without the value function the horizon matters more: all three runs with horizon 15 score above all three with horizon 5. With the value function the two horizons overlap.
- On walker-walk the value function makes no visible difference at horizon 15: 911.9 ± 96.7 without it against 956.8 ± 21.5 with it at 0.62M steps, and the training returns of the two groups overlap throughout. What the value function contributes therefore depends on the task.
- Three training seeds per group, and the runs stop at 0.62M steps, not 1M.

## Results

Mean of ten evaluation episodes (environment seeds 1000–1009, no exploration noise) per run. Group rows give the mean ± sample standard deviation of the three per-seed means. The runs with the value function are the 1M-step runs from [`../delta_1m`](../delta_1m/README.md), read at the same two points.

| Horizon | Value function | Training seed | 0.32M steps | 0.62M steps |
|---|---|---|---|---|
| 5 | yes | 0 | 465.5 | 789.0 |
| 5 | yes | 1 | 461.8 | 818.5 |
| 5 | yes | 2 | 205.2 | 466.2 |
| 5 | yes | all | 377.5 ± 149.2 | 691.2 ± 195.5 |
| 5 | no | 0 | 145.5 | 201.5 |
| 5 | no | 1 | 193.7 | 129.4 |
| 5 | no | 2 | 136.6 | 180.9 |
| 5 | no | all | 158.6 ± 30.7 | 170.6 ± 37.1 |
| 15 | yes | 0 | 403.2 | 794.2 |
| 15 | yes | 1 | 420.2 | 822.7 |
| 15 | yes | 2 | 544.7 | 670.2 |
| 15 | yes | all | 456.0 ± 77.3 | 762.4 ± 81.1 |
| 15 | no | 0 | 297.5 | 277.3 |
| 15 | no | 1 | 314.2 | 302.8 |
| 15 | no | 2 | 301.6 | 309.7 |
| 15 | no | all | 304.4 ± 8.7 | 296.6 ± 17.0 |

A uniform-random policy scores 59.5, and a policy that holds one end of the action range scores about 75 (see [`../startup`](../startup/README.md)).

![Training return with and without the value function](figures/no_value_curves.png)

- The separation is complete in each of the four comparisons (two horizons, two points), which is the strongest result three seeds per group can give; a two-sided rank test on one such comparison has p = 0.10. The gap at 0.62M steps is 521 points for horizon 5 and 466 for horizon 15, larger than the spread between seeds in any of the four groups.
- The training returns show the same picture. Averaged over training episodes 501–600, the runs without the value function are at 160.5 (horizon 5) and 325.4 (horizon 15), close to their averages over episodes 201–300 (163.6 and 304.6). With the value function the same averages rise from 362.1 to 574.4 and from 439.6 to 680.1.
- The runs without the value function are above the level of a constant action, so they learn something. The highest return of any single training episode among them is 593; runs with the value function pass 800 within the same 600 episodes in five of six cases.
- This agrees in direction with the "no value" comparison in the Dreamer paper (Hafner et al., 2020), which reports that the value function makes the agent better at every horizon tested and less sensitive to the horizon. We did not test longer horizons, so we cannot say how much of the gap a longer horizon would close.

## walker-walk

Same comparison on walker-walk with horizon 15. The runs with the value function are the three walker-walk runs from [`../delta_1m`](../delta_1m/README.md), read at the same two points.

| Value function | Training seed | 0.32M steps | 0.62M steps |
|---|---|---|---|
| yes | 0 | 889.4 | 932.1 |
| yes | 1 | 929.1 | 966.9 |
| yes | 2 | 696.0 | 971.3 |
| yes | all | 838.1 ± 124.7 | 956.8 ± 21.5 |
| no | 0 | 745.6 | 979.8 |
| no | 1 | 941.8 | 954.8 |
| no | 2 | 948.2 | 801.1 |
| no | all | 878.6 ± 115.2 | 911.9 ± 96.7 |

- The two groups overlap at both points, and the highest single score at 0.62M steps (979.8) is a run without the value function. The reference implementation's score at 1M steps is 955.6 ± 13.2.
- Averaged over training episodes 501–600, the runs without the value function are at 914.6, 896.9 and 908.4, the runs with it at 907.8, 939.6 and 916.4.
- The one low evaluation, 801.1 for seed 2, has all ten episodes between 705 and 925, while the same run's training episodes 501–600 average 908.4. Runs with the value function have such dips too (seed 0 scored 84 in one of its evaluations during training, see the learning curves in `../delta_1m`), so we do not read it as an effect of removing the value function.
- A possible reason for the difference between the tasks, which we did not test: walker-walk pays reward in every step for standing upright and moving forward, so the rewards of 15 imagined steps already separate good from bad actions. In cartpole-swingup the pole has to be swung up through states with low reward before the high reward is reached, which takes longer than 15 steps to pay off.

## Setup

- The training script is the one used for the 1M-step runs with one added switch. With the switch on, the actor's target is computed with every value estimate set to zero and λ = 1, which leaves the discounted sum of the predicted rewards of the imagined steps. The value network is still trained but nothing uses it. With the switch off the script is unchanged.
- All other settings are those of the 1M-step runs: the `run_config.json` of each run differs from its counterpart only in the switch and in the number of episodes (600 instead of 1,000). Runs with the same training seed start from the same 20 random episodes.
- The three walker-walk runs without the value function ran on A40 GPUs on NCSA Delta; their counterparts ran on A40 GPUs (seeds 0 and 1) and an A10G (seed 2).
- The six cartpole-swingup runs without the value function ran on AWS A10G GPUs. Their counterparts ran on A40 GPUs, except horizon 5 seed 2, which ran on an A10G; the control run in [`../delta_1m`](../delta_1m/README.md) shows the default settings behave the same on both.

## Files

- `no_value.csv`: one row per run with the evaluation at 300 and 600 episodes.
- `figures/no_value_curves.png`: training return of the eighteen runs over the first 600 episodes.
- `runs/<run>/`: logs of the nine runs without the value function, in the same format as `../delta_1m/runs/<run>/`.

The table and figure are regenerated with `python scripts/no_value_experiment.py`.
