# walker-walk with an imagination horizon of 5 steps

On cartpole-swingup a horizon of 5 steps learns about as well as the default of 15 (see [`../delta_1m`](../delta_1m/README.md)). On walker-walk it does not learn at all: the value network's estimates grow without bound from the first episodes, and the agent stays below a random policy. This folder has the two runs we made to check this and to test where it comes from.

## Summary

- With horizon 5 and the value function, the imagined return passes the largest value a return can have (200) in the second or third episode and keeps growing, to 1.8e11 after 600 episodes. The evaluation return is 18.1 at 0.62M steps; a uniform-random policy scores 43.
- This happened in all three runs with these settings: our run with training seed 2 here, and two runs with seeds 0 and 1 made by a teammate with the same script.
- With horizon 5 and no value function (the actor maximises the sum of the 5 imagined rewards) nothing diverges and the agent learns a little: 267.8 at 0.62M steps. So the failure comes from the value estimate, not from the short horizon alone.
- With horizon 15 the same value network stays at the bound: the three runs reach 956.8 ± 21.5 at 0.62M steps. One of them overshot to 829 at episode 26 and came back within a few episodes.
- One run per setting here, and three runs in total with horizon 5 and the value function. We did not test a remedy.

## Results

Mean of ten evaluation episodes (environment seeds 1000–1009, no exploration noise). "First above 200" is the first training episode whose imagined return, averaged over the batch, is above 200. The horizon-15 rows are the runs from [`../delta_1m`](../delta_1m/README.md) and [`../no_value`](../no_value/README.md), read at the same two points.

| Horizon | Value function | Training seed | 0.32M steps | 0.62M steps | First above 200 | Episodes above 200, of 600 | Largest imagined return |
|---|---|---|---|---|---|---|---|
| 5 | yes | 2 | 17.1 | 18.1 | 2 | 599 | 1.9e11 |
| 5 | no | 0 | 187.6 | 267.8 | never | 0 | 1.7 |
| 15 | yes | 0 | 889.4 | 932.1 | 26 | 4 | 829 |
| 15 | yes | 1 | 929.1 | 966.9 | never | 0 | 199.9 |
| 15 | yes | 2 | 696.0 | 971.3 | 598 | 2 | 201.7 |
| 15 | no | 0 | 745.6 | 979.8 | never | 0 | 14.2 |
| 15 | no | 1 | 941.8 | 954.8 | never | 0 | 14.2 |
| 15 | no | 2 | 948.2 | 801.1 | never | 0 | 14.4 |

Runs made by a teammate with the same training script (byte-identical file), on other hardware. Their logs are in the team's private repository and are not copied here.

| Horizon | Value function | Training seed | Episodes | Evaluation | First above 200 | Largest imagined return |
|---|---|---|---|---|---|---|
| 5 | yes | 0 | stopped at 281 | 22 to 26 in the last five evaluations during training | 3 | 1.2e10 |
| 5 | yes | 1 | 1,000 | 25.4 ± 3.0 | 3 | 1.5e11 |
| 30 | yes | 0 | 1,000 | 964.4 ± 17.3 | 611 | 200.8 |

![Imagined return and training return on walker-walk](figures/walker_h5_curves.png)

- **Why 200 is a bound.** The reward of walker-walk is at most 1 per environment step, so at most 2 per agent step with action repeat 2. With discount 0.99 no return can exceed 2 / (1 − 0.99) = 200. A value estimate above that is wrong whatever the policy does.
- **Horizon 5 with the value function.** In our run the imagined return is 56 in the first episode, 201 in the second, 711 in the third and 5,755 in the sixth; it is 2.5e8 at episode 100 and 1.8e11 at episode 600. The training return stays near 21 throughout (20.6 over episodes 201–300, 21.0 over 501–600). The 120 evaluations during training average 19.3. The two runs of the teammate follow the same course.
- **Horizon 5 without the value function.** The quantity logged as imagined return is then an average of reward sums over at most 5 steps and stays below 2, so nothing can run away. The training return rises from 188.1 (episodes 201–300) to 236.9 (501–600). The run is far below the horizon-15 runs, which is expected: five steps of predicted reward are a short view.
- **Horizon 15 and 30.** The estimates settle just below 200 and touch it late in training, when the agent collects close to the full reward. The overshoot to 829 in one run at episode 26 shows the same tendency at horizon 15, but there it is corrected.
- **Not the hardware.** The three failing runs were on two kinds of GPU (NVIDIA L4 for seeds 0 and 1, A10G for seed 2), and the horizon-30 run that learns normally used the same software as the two L4 runs.
- **A likely mechanism, not tested.** The value network is trained towards targets built from its own predictions, and the actor is trained to reach states where the predicted value is high. With 5 imagined steps almost all of the target is the network's own estimate: the imagined rewards can contribute at most 10 of a possible 200, against 28 with 15 steps and 52 with 30. An overestimate then feeds back almost in full. Dreamer V1 has no slowly updated copy of the value network to damp this; later versions add one. On cartpole-swingup the same horizon learns normally, so the task matters too.

## Setup

- Both runs: walker-walk, horizon 5, 600 agent episodes (0.62M environment steps) in two stages with an evaluation after each, AWS `g5.xlarge` (NVIDIA A10G), 2026-12-08, same package versions as the other runs.
- `delta_walker_h5_s2` uses the training script of the 1M-step walker-walk runs with `HORIZON=5`. `delta_novalue_walker_h5_s0` uses the script of [`../no_value`](../no_value/README.md) with the value function switched off. Apart from the horizon, the `run_config.json` of each run is identical to its horizon-15 counterpart.

## Files

- `walker_h5.csv`: one row per run in the first table.
- `figures/walker_h5_curves.png`: imagined return (log scale) and training return of the eight runs.
- `runs/<run>/`: logs of the two runs, in the same format as `../delta_1m/runs/<run>/`.

The table and figure are regenerated with `python scripts/walker_h5_experiment.py`.
