# Can a stuck run be freed? Smaller Adam epsilon against a penalty on the actor's output

A stuck run outputs one end of the action range in every step ([`../startup`](../startup/README.md)), and the gradient that reaches its actor is below the optimizer's epsilon in every parameter ([`../actor_gradient`](../actor_gradient/README.md)). This suggests two repairs: make the epsilon smaller, so that the small gradient moves the parameters again, or add a term to the actor's loss whose gradient does not pass through the squashing. This experiment tries both on the three stuck runs we have.

## Summary

- Each of the three stuck augmentation runs (training seeds 2, 6 and 7) was resumed from its 300-episode checkpoint and trained to 600 episodes four times: unchanged, with the actor's Adam epsilon set to 1e-7, with epsilon 1e-8, and with a penalty of 1e-3 on the actor's output before the squashing.
- With the penalty all three runs learn from the first episode after the resume and end highest in every seed: 411.1, 278.9 and 416.7 at 600 episodes, against 75.2, 149.0 and 258.0 unchanged.
- A smaller epsilon does not give a clear gain. All six runs leave the plateau within 300 episodes, but so do two of the three unchanged runs, and the final scores (144.2 to 279.5) are close to those of the two unchanged runs that left on their own (149.0 and 258.0).
- The runs differ in what the actor does after it leaves. With the penalty the output before the squashing stays near 4. In every other run that leaves, it grows to between 42 and 690, so the policy still sits at the action bounds and switches between them.
- Three runs per arm, one task, and only runs that were already stuck. Whether the penalty prevents a run from getting stuck, and what it does to a run that learns normally, was not tested.

## Results

Evaluation is the mean of ten episodes without exploration noise at 600 episodes (0.62M environment steps). "Learning visible from" is the first training episode after the resume from which ten consecutive episodes average above 100. "Episodes at one bound" counts the 300 resumed episodes whose mean action is beyond ±0.85; a constant bound action with the exploration noise gives ±0.88.

| Arm | Training seed | Evaluation at 600 | Learning visible from | Episodes at one bound | Output before squashing: first / last / largest |
|---|---|---|---|---|---|
| No change | 2 | 75.2 | not within 600 | 300 | 16 / 16 / 17 |
| | 6 | 149.0 | 440 | 170 | 15 / 71 / 78 |
| | 7 | 258.0 | 374 | 79 | 11 / 51 / 73 |
| | all | 160.8 ± 92.0 | | | |
| Adam epsilon 1e-7 | 2 | 177.9 | 515 | 220 | 19 / 361 / 361 |
| | 6 | 144.2 | 411 | 113 | 4 / 94 / 111 |
| | 7 | 279.5 | 301 | 0 | 3 / 124 / 479 |
| | all | 200.5 ± 70.4 | | | |
| Adam epsilon 1e-8 | 2 | 181.1 | 428 | 144 | 21 / 363 / 690 |
| | 6 | 174.6 | 433 | 149 | 19 / 36 / 42 |
| | 7 | 220.0 | 301 | 4 | 5 / 121 / 172 |
| | all | 191.9 ± 24.5 | | | |
| Output penalty 1e-3 | 2 | 411.1 | 301 | 3 | 4 / 4 / 5 |
| | 6 | 278.9 | 301 | 8 | 2 / 4 / 6 |
| | 7 | 416.7 | 301 | 0 | 2 / 3 / 5 |
| | all | 368.9 ± 78.0 | | | |

The last column is the mean absolute value of the actor's mean output before the two tanh squashings, at the first and the last resumed episode and at its largest. Group rows give the mean ± sample standard deviation of the three runs.

![Training return and the actor's output, episodes 300 to 600](figures/fix_test_curves.png)

- **Penalty.** The output drops from 11 to 16 (the stuck checkpoints) to below 5 within the first episode and stays there. The return rises above the plateau at once in all three seeds. The penalty run is the best of the four arms in every seed, by 104 to 230 points over the next best.
- **Smaller epsilon.** In seed 7 both epsilon runs leave the plateau at once, 73 episodes before the unchanged run. In seed 6 they leave 7 and 29 episodes before it, and in seed 2 they leave at episodes 515 and 428 while the unchanged run never does. So a smaller epsilon makes the actor move, as the gradient measurement predicted, but the output then grows to hundreds instead of returning to the range where tanh has a slope, and the scores at 600 episodes are not above those of unchanged runs that left by themselves.
- **Unchanged runs.** Two of the three leave the plateau by themselves between episodes 374 and 440, which is later than any run in the startup experiment. Being stuck at 300 episodes is therefore not permanent in every case; seed 2 has now stayed for 1,000 episodes in the original run and 600 in this one.
- **How far behind.** The penalty runs have learned for 300 episodes at the end. Augmentation runs that were never stuck score 496.1 ± 140.0 after their first 300 episodes (14 runs, [`../startup`](../startup/README.md)); the penalty runs are at 368.9 ± 78.0, lower but within that range.

## Setup

- The training script is the one used for the 1M-step runs with two added switches, both off by default. `ACTOR_ADAM_EPS` replaces the epsilon of the actor's Adam optimizer (the script uses 1e-4 for all optimizers; the reference implementation uses TensorFlow's default of 1e-7). `RAW_MEAN_PENALTY` adds c · mean(m²) to the actor's loss, where m is the actor's mean output before the two tanh squashings over all imagined steps, so its gradient does not pass through them. Nothing else changes: world model, value function, exploration noise and augmentation are as in the stuck run.
- Every run starts from a copy of the stuck run at 300 episodes: its checkpoint with the optimizer states, its 320 saved episodes and its logs. The first 300 rows of each `dreamer_returns.csv` are therefore those of the source run (`delta_aug_s2`, `startup_aug_s6`, `startup_aug_s7`).
- The script also records, for every resumed episode, the norm of the actor's gradient before clipping and the output before the squashing at the last update, and the mean action of the episode (`actor_diag.csv`).
- All twelve runs ran on A40 GPUs on NCSA Delta.

## Files

- `fix_test.csv`: one row per run with the columns of the table above.
- `figures/fix_test_curves.png`: training return and the actor's output before the squashing for the twelve runs.
- `runs/<run>/`: settings, returns, the evaluation at 600 episodes and `actor_diag.csv` of each run.

The table and figure are regenerated with `python scripts/fix_test_experiment.py`.
