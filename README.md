# Dreamer from Pixels — CMU 11-785

A reproduction of Dreamer V1 (Hafner et al., 2020) from pixel observations on the DeepMind Control Suite, for the CMU 11-785 course project. Dreamer learns a world model from images and trains its policy on trajectories imagined inside that model. We wrote our own PyTorch implementation, checked it against the published scores, and then tested which settings matter and why some runs fail to learn.

## Main result

Our implementation reaches the reference implementation's scores at 1M environment steps on both tasks we ran.

| Task | Ours, 3 training seeds, 1.02M steps | Reference, 5 seeds, 1.005M steps |
|---|---|---|
| `cartpole-swingup` | 863.5 ± 8.1 | 855.3 ± 11.8 |
| `walker-walk` | 967.9 ± 9.1 | 955.6 ± 13.2 |

64x64 RGB observations, action repeat 2. Each run is evaluated on ten episodes without exploration noise; the table gives the mean ± sample standard deviation of the per-seed means. Reference values are the scores published with `danijar/dreamer`.

![Learning curves on cartpole-swingup](results/delta_1m/figures/learning_curves.png)

Tables for every run, the walker-walk curves and a test of the world model's open-loop predictions are in [`results/delta_1m`](results/delta_1m/README.md).

## Experiments

The experiments below are on `cartpole-swingup`. Together with the walker-walk runs the project has 40 training runs.

| Question | Finding | Details |
|---|---|---|
| Does the imagination horizon matter? | The default of 15 steps gives the highest and most consistent result: 863.5 ± 8.1, against 823.4 ± 39.7 with 5 steps and 712.1 ± 134.2 with 30. With three seeds per group the difference is not established. | [`results/delta_1m`](results/delta_1m/README.md) |
| Do other settings help? | Exploration noise 0.6, random-shift image augmentation and the reference's initial action standard deviation of 5 all end lower on average and vary far more between seeds than the default. | [`results/delta_1m`](results/delta_1m/README.md#other-settings-on-cartpole-swingup) |
| What does the value function contribute? | Without it the agent stalls at 296.6 ± 17.0 (horizon 15) and 170.6 ± 37.1 (horizon 5) at 0.62M steps, against 762.4 ± 81.1 and 691.2 ± 195.5 with it. Every run without it is below every run with it. | [`results/no_value`](results/no_value/README.md) |
| Why do some runs start late or never? | A stuck run outputs one end of the action range in every step. Almost every run begins this way and most leave within a few episodes. With augmentation 3 of 9 runs were still stuck after 300 episodes, with the default settings 0 of 10 (p = 0.09). | [`results/startup`](results/startup/README.md) |
| Why does a stuck run stay stuck? | The gradient that reaches the actor's parameters is five to six orders of magnitude smaller than in a learning run and below the optimizer's epsilon in every parameter, so the actor no longer moves, although the run's own world model predicts more reward for other actions. | [`results/actor_gradient`](results/actor_gradient/README.md) |

Without the value function:

![Training return with and without the value function](results/no_value/figures/no_value_curves.png)

Runs that do not start:

![Training return over the first 300 episodes](results/startup/figures/startup_curves.png)

What reaches the actor in those runs:

![Gradient before and after the squashing, and per parameter](results/actor_gradient/figures/actor_gradient.png)

## Limits

- Three training seeds per setting in the 1M-step runs. Differences between settings are reported with their spread and are mostly not statistically established.
- The comparison between augmentation and the default settings rests on 19 runs; on the 12 runs made to test it, the difference has p = 0.23.
- The gradient measurement describes the state of a stuck run. It does not show how a run gets there, and whether a smaller optimizer epsilon or a penalty on the actor's output frees a stuck run has not been tested yet.
- The experiments on settings were run on one task.

## Repository layout

| Path | Contents |
|---|---|
| `results/delta_1m/` | 1M-step runs: baseline, horizons, other settings, walker-walk, open-loop prediction |
| `results/no_value/` | Actor trained without the value function |
| `results/startup/` | Runs that start late: action statistics and 12 more runs to 300 episodes |
| `results/actor_gradient/` | Gradient of the actor's loss in saved checkpoints of stuck and learning runs |
| `scripts/` | Scripts that build the tables and figures above from the run logs |
| `cluster/delta/` | Slurm job script and instructions for the runs on NCSA Delta |
| `midterm/` | First phase of the project: Kaggle runs with an existing PyTorch port, midterm report |

Each results folder has a README with the full tables, the setup and a list of its files, and a `runs/<run>/` folder with the settings, the return of every training episode and the evaluations of each run. Checkpoints and replay episodes are not in the repository.

The training code is the team's own PyTorch implementation of Dreamer V1. It lives in the team's private repository; [`cluster/delta`](cluster/delta/README.md) records the version and how it was run, and [`results/delta_1m`](results/delta_1m/README.md#known-differences-from-the-reference-implementation) lists its known differences from the reference implementation. Runs were made on NVIDIA A40 GPUs on NCSA Delta and on A10G GPUs on AWS.

## Rebuilding the tables and figures

The scripts read the logs under `results/` and need `numpy` and `matplotlib`. Run them from the repository root:

```bash
python scripts/summarize_delta_runs.py     # results/delta_1m: tables and learning curves
python scripts/no_value_experiment.py      # results/no_value
python scripts/startup_experiment.py       # results/startup
python scripts/actor_gradient_table.py     # results/actor_gradient
```

`scripts/open_loop_prediction.py` and `scripts/actor_gradient_diagnosis.py` produce the open-loop prediction errors and the gradient measurements. They need the training script, checkpoints and saved episodes, which are not in this repository.

## Midterm phase

Before the team implementation existed, the project ran an existing PyTorch port of Dreamer V1 on Kaggle T4 GPUs: one training seed, 322.1 ± 9.7 at 0.33M environment steps. The report, notebooks, run records and scripts of that phase are in [`midterm/`](midterm/README.md).

## Sources

- Paper: Hafner, Lillicrap, Ba and Norouzi, "Dream to Control: Learning Behaviors by Latent Imagination", ICLR 2020, https://arxiv.org/abs/1912.01603
- Reference implementation and published scores: https://github.com/danijar/dreamer
- Environments: https://github.com/google-deepmind/dm_control
- PyTorch port used in the midterm phase: https://github.com/juliusfrost/dreamer-pytorch (MIT licence)
