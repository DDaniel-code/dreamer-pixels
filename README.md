# Dreamer from Pixels — CMU 11-785

A reproduction of Dreamer V1 (Hafner et al., 2020) from pixel observations on the DeepMind Control Suite, for the CMU 11-785 course project. Dreamer learns a world model from images and trains its policy on trajectories imagined inside that model. We wrote our own PyTorch implementation, checked it against the published scores, and then tested which settings matter and why some runs fail to learn.

![Dreamer on one page: episodes from the real environment train a world model (encoder, RSSM, decoder and reward); the value network and the actor learn inside imagined latent states, and the actor then acts in the real environment](docs/overview.svg)

## Main result

Our implementation reaches the reference implementation's scores at 1M environment steps on both tasks we ran.

| Task | Ours, 3 training seeds, 1.02M steps | Reference, 5 seeds, 1.005M steps |
|---|---|---|
| `cartpole-swingup` | 863.5 ± 8.1 | 855.3 ± 11.8 |
| `walker-walk` | 967.9 ± 9.1 | 955.6 ± 13.2 |

64x64 RGB observations, action repeat 2. Each run is evaluated on ten episodes without exploration noise; the table gives the mean ± sample standard deviation of the per-seed means. Reference values are the scores published with `danijar/dreamer`.

![Learning curves on cartpole-swingup](results/delta_1m/figures/learning_curves.png)

Tables for every run, the walker-walk curves and a test of the world model's open-loop predictions are in [`results/delta_1m`](results/delta_1m/README.md).

## System architecture

The drawing at the top is the short version of the agent; the two below show every part.

The agent, as trained:

![The agent: environment and replay, a world model, and behaviour learned in imagination](docs/architecture-agent.svg)

The experiment system around it:

![The experiment system: launch, train, analyse, publish](docs/architecture-system.svg)

The training script is the team's own PyTorch code and lives in a private repository, so it is drawn dashed. This repository holds the Slurm job scripts (`cluster/delta/`), the run logs and results (`results/`), the analysis scripts (`scripts/`) and the pages (`docs/`); checkpoints and saved episodes stay on the cluster.

## Experiments

The experiments below are on `cartpole-swingup` unless a row says otherwise. The project has 63 training runs, and 12 more that resume a stuck run.

| Question | Finding | Details |
|---|---|---|
| Does the imagination horizon matter? | The default of 15 steps gives the highest and most consistent result: 863.5 ± 8.1, against 823.4 ± 39.7 with 5 steps and 712.1 ± 134.2 with 30. With three seeds per group the difference is not established. | [`results/delta_1m`](results/delta_1m/README.md) |
| Do other settings help? | Exploration noise 0.6, random-shift image augmentation and the reference's initial action standard deviation of 5 all end lower on average and vary far more between seeds than the default. | [`results/delta_1m`](results/delta_1m/README.md#other-settings-on-cartpole-swingup) |
| What does the value function contribute? | Without it the agent stalls at 296.6 ± 17.0 (horizon 15) and 170.6 ± 37.1 (horizon 5) at 0.62M steps, against 762.4 ± 81.1 and 691.2 ± 195.5 with it. Every run without it is below every run with it. On `walker-walk` it makes no visible difference at horizon 15: 911.9 ± 96.7 without it, 956.8 ± 21.5 with it. | [`results/no_value`](results/no_value/README.md) |
| Does a short horizon work on `walker-walk`? | No. With 5 imagined steps the value estimate passes the largest possible return (200) within three episodes and grows to 1e10 and beyond; the agent scores 18 to 25, below a random policy (43), in all three runs (one here, two by a teammate). Without the value function the same horizon reaches 267.8 at 0.62M steps, so the failure comes from the value estimate. With 15 steps the task is solved (967.9 ± 9.1). | [`results/walker_h5`](results/walker_h5/README.md) |
| Why do some runs start late or never? | A stuck run outputs one end of the action range in every step. Almost every run begins this way and most leave within a few episodes. With augmentation 4 of 18 runs were still stuck after 300 episodes, with the default settings 0 of 19 (p = 0.046 over all runs, p = 0.22 on the 30 runs made to test it). | [`results/startup`](results/startup/README.md) |
| Why does a stuck run stay stuck? | The gradient that reaches the actor's parameters is five to six orders of magnitude smaller than in a learning run and below the optimizer's epsilon in every parameter, so the actor no longer moves, although the run's own world model predicts more reward for other actions. | [`results/actor_gradient`](results/actor_gradient/README.md) |
| Can a stuck run be freed? | A penalty on the actor's output before the squashing frees all three stuck runs at once; they reach 368.9 ± 78.0 after 300 more episodes, against 160.8 ± 92.0 unchanged. Lowering the actor's Adam epsilon from 1e-4 to 1e-7 or 1e-8 makes the actor move but gives no clear gain (200.5 ± 70.4 and 191.9 ± 24.5). | [`results/fix_test`](results/fix_test/README.md) |
| Does the agent's imagined return match what it earns? | When a run learns, yes: over the 59 runs that learn, the imagined value at the end is 0.94 times the earned one (median), and 51 are within 20%. Stuck runs do not overestimate (0.59 to 0.66). Only the horizon-5 `walker-walk` run does, from episode 2 on. "Above the largest possible value" alone also flags four healthy runs; requiring two episodes in a row flags only the failing one. From existing logs, no new training. | [`results/imagination_gap`](results/imagination_gap/README.md) |
| Put back in the simulator, is the agent's belief right? | Mostly. 74 saved checkpoints each play 8 real episodes. Leaving the diverged run aside, the value function is 0.97 times the real discounted return (median) and within 20% for 61 of 72 checkpoints; it is more often too low than too high. In the diverged `walker-walk` run the value function says 1.8e11 where the real value is 4.0, and a 200-step rollout of the same world model says 4.3: the world model is fine and only the value function is broken. A second run with the same settings and seed, saved 12 times during its first 50 training episodes, passes the bound of 200 after 4 episodes, while a horizon-15 run with the same seed starts just as high and comes back. Comparing the value with a long rollout catches that run, but no signal the agent can compute ranks ordinary errors of 10 to 40% well (best rank correlation with the value's error: 0.32). | [`results/dream_vs_real`](results/dream_vs_real/README.md) |

Without the value function:

![Training return with and without the value function](results/no_value/figures/no_value_curves.png)

Runs that do not start:

![Training return over the first 300 episodes](results/startup/figures/startup_curves.png)

What reaches the actor in those runs:

![Gradient before and after the squashing, and per parameter](results/actor_gradient/figures/actor_gradient.png)

Stuck runs resumed with a change to the actor's training:

![Training return and the actor's output, episodes 300 to 600](results/fix_test/figures/fix_test_curves.png)

Horizon 5 on `walker-walk`:

![Imagined return and training return on walker-walk](results/walker_h5/figures/walker_h5_curves.png)

## Limits

- Three training seeds per setting in the 1M-step runs. Differences between settings are reported with their spread and are mostly not statistically established.
- The comparison between augmentation and the default settings rests on 37 runs; on the 30 runs made to test it, the difference has p = 0.22.
- The gradient measurement describes the state of a stuck run. It does not show how a run gets there. The repair test has three runs per arm, all of them already stuck; whether the penalty prevents a run from getting stuck, and what it costs a run that learns normally, was not tested.
- The experiments on settings were run on one task. The value function was removed on two tasks; on the second, three runs at horizon 15 and one at horizon 5.
- The failure of horizon 5 on `walker-walk` is observed in three runs. Its cause is narrowed to the value estimate by one run without the value function; no remedy was tested.

## Repository layout

| Path | Contents |
|---|---|
| `results/delta_1m/` | 1M-step runs: baseline, horizons, other settings, walker-walk, open-loop prediction |
| `results/no_value/` | Actor trained without the value function |
| `results/startup/` | Runs that start late: action statistics and 30 more runs to 300 episodes |
| `results/actor_gradient/` | Gradient of the actor's loss in saved checkpoints of stuck and learning runs |
| `results/fix_test/` | Stuck runs resumed with a smaller Adam epsilon or a penalty on the actor's output |
| `results/walker_h5/` | `walker-walk` with horizon 5: the value estimate diverges; the same horizon without the value function |
| `results/imagination_gap/` | Imagined return against earned return for every run with a value function |
| `results/dream_vs_real/` | Saved checkpoints played in the simulator: real discounted return against the value function and long imagined rollouts |
| `scripts/` | Scripts that build the tables and figures above from the run logs |
| `docs/` | Interactive pages for `results/imagination_gap` and `results/dream_vs_real` (open `docs/imagination_gap/index.html` or `docs/dream_vs_real/index.html` in a browser), and a short write-up of both in English and Chinese (`docs/writeup/index.html`). Published at https://ddaniel-code.github.io/dreamer-pixels/ |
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
python scripts/fix_test_experiment.py      # results/fix_test
python scripts/walker_h5_experiment.py     # results/walker_h5
python scripts/imagination_gap.py          # results/imagination_gap and docs/imagination_gap/data.js
python scripts/dream_vs_real_report.py     # results/dream_vs_real and docs/dream_vs_real/data.js (needs numpy)
```

`scripts/open_loop_prediction.py`, `scripts/actor_gradient_diagnosis.py` and `scripts/dream_vs_real.py` produce the open-loop prediction errors, the gradient measurements and the per-checkpoint files in `results/dream_vs_real/raw/`. They need the training script, checkpoints and saved episodes, which are not in this repository.

## Midterm phase

Before the team implementation existed, the project ran an existing PyTorch port of Dreamer V1 on Kaggle T4 GPUs: one training seed, 322.1 ± 9.7 at 0.33M environment steps. The report, notebooks, run records and scripts of that phase are in [`midterm/`](midterm/README.md).

## Sources

- Paper: Hafner, Lillicrap, Ba and Norouzi, "Dream to Control: Learning Behaviors by Latent Imagination", ICLR 2020, https://arxiv.org/abs/1912.01603
- Reference implementation and published scores: https://github.com/danijar/dreamer
- Environments: https://github.com/google-deepmind/dm_control
- PyTorch port used in the midterm phase: https://github.com/juliusfrost/dreamer-pytorch (MIT licence)
