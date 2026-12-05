# Dreamer from Pixels — CMU 11-785

Reproduction of Dreamer V1 (Hafner et al., 2019) from pixel observations on the DeepMind Control Suite, for the CMU 11-785 course project.

## Results

`cartpole-swingup`, 64x64 RGB, action repeat 2. Returns are means over ten evaluation episodes (environment seeds 1000-1009).

| Phase | Implementation | Hardware | Training seeds | Environment steps | Evaluation return |
|---|---|---|---|---|---|
| Final | Team PyTorch implementation | NCSA Delta, A40 | 3 | 1.02M | 863.5 ± 8.1 across seeds (854.3, 866.8, 869.5) |
| Midterm | `juliusfrost/dreamer-pytorch` | Kaggle, T4 | 1 | 0.33M | 322.1 ± 9.7 across evaluation episodes |
| Midterm | `juliusfrost/dreamer-pytorch` | Kaggle, T4 | 1 | 0.10M | 181.7 ± 27.6 across evaluation episodes |

The reference implementation's published scores for this task are 855.3 ± 11.8 over five seeds at 1.005M steps.
On a second task, `walker-walk`, three training seeds reach 967.9 ± 9.1 at 1.02M steps (reference: 955.6 ± 13.2).
Full tables, learning curves and per-run logs are in [`results/delta_1m`](results/delta_1m/README.md).
Some runs start late or never start. In those the policy outputs one end of the action range in every step; with random-shift augmentation 3 of 9 runs were still stuck there after 300 episodes, against 0 of 10 with the default settings ([`results/startup`](results/startup/README.md)).
In the saved checkpoints of the stuck runs the gradient that reaches the actor's parameters is five to six orders of magnitude smaller than in a learning run and below the optimizer's epsilon in every parameter, so the actor no longer moves, although the run's own world model predicts more reward for other actions ([`results/actor_gradient`](results/actor_gradient/README.md)).
Without the value function, with the actor trained only on the predicted rewards of the imagined steps, the agent stalls at 170.6 ± 37.1 (horizon 5) and 296.6 ± 17.0 (horizon 15) at 0.62M steps, against 691.2 ± 195.5 and 762.4 ± 81.1 with it ([`results/no_value`](results/no_value/README.md)).

## Repository layout

| Path | Contents |
|---|---|
| `results/delta_1m/` | Final-phase runs on Delta: results tables, learning curves, per-run logs |
| `results/startup/` | Follow-up on late starts: action statistics of stuck runs, 12 more runs to 300 episodes |
| `results/actor_gradient/` | Gradient of the actor's loss in saved checkpoints of stuck and learning runs |
| `results/no_value/` | Actor trained without the value function: 6 runs to 600 episodes, horizons 5 and 15 |
| `cluster/delta/` | Slurm job script and instructions used for the Delta runs |
| `results/seed0_300k/`, `results/seed2_100k/`, `results/teammate_seed1/` | Midterm-phase Kaggle evidence |
| `notebooks/` | Kaggle notebooks of the midterm phase |
| `scripts/` | Kaggle runners, notebook builders, figure and summary scripts |
| `docs/` | Reproduction protocol, implementation notes, dated Kaggle run records, midterm report source |
| `output/pdf/` | Midterm report and additional-material PDFs with their LaTeX sources and figures |
| `configs/`, `tests/` | Reference configuration record and repository checks |

## Midterm phase: Kaggle runs with the upstream PyTorch port

- The active Kaggle route is the maintained PyTorch Dreamer V1 implementation at `juliusfrost/dreamer-pytorch@ccea6ae4a397a94c328891bd78e81d52dd156cb6`, with its pinned `rlpyt` submodule at `f04f23db1eb7b5915d88401fca67869968a07a37`. The upstream repository is in maintenance mode and is MIT-licensed; its `LICENSE` file is retained in the Kaggle checkout.
- The earlier TensorFlow 2 route at `danijar/dreamer@56d4d444dfd0582b0e79dab80aebbea74c0ce40d` was tried first and abandoned: its Kaggle recovery stopped because the isolated TensorFlow process could not enumerate the system-visible T4 GPUs. Its notebooks, runner and run records were removed from the tree (see [Removed files](docs/removed_files.md)).
- First validation task: DeepMind Control Suite `cartpole_swingup` with pixel observations.
- Later tasks: `walker_walk` and `ball_in_cup catch`.
- The Kaggle experiments in this section were separately bounded single-seed runs. They did not use a
  cluster; the later cluster runs are described under Results above.
- The active PyTorch route passed its cartpole_swingup gate: pixel/reset/action-repeat
  checks, ten real updates, parameter-change checks, checkpoint save, and
  fresh-process evaluation. It then completed one 100,000-environment-step
  baseline; paper-level reproduction is still not claimed.
- The completed 2026-10-23 Kaggle 100k-environment-step record is in
  `docs/kaggle_100k_baseline_2026-10-23.md`. It is a single-seed bounded
  baseline, not a full paper reproduction. The earlier 3,000-decision-step
  pilot remains historical evidence in `docs/kaggle_pytorch_baseline_2026-10-23.md`.
- The independent 2026-10-25 overnight run used the same seed-0 route and
  reached 330,732 environment steps and 16,500 optimizer updates before its
  wall-clock limit. Its final evaluation was 322.0840 +/- 9.6868 on ten
  episodes, versus 73.7413 +/- 2.3887 for its formal pre-update snapshot and
  45.6311 +/- 37.4796 for the random control. The run did not reach the
  500,000-environment-step target and is not concatenated with the 100k run.
  The verified local artifacts are described in `OVERNIGHT_RESULT.md` and
  `docs/HANDOFF.md`.

## Upstream sources and licensing

If upstream code is reused, this project preserves the original authorship and the upstream license recorded with that source. The active PyTorch checkout is MIT-licensed; this repository does not relicense copied upstream code. Upstream source should be obtained at the fixed commit recorded in `docs/pytorch_pilot.md`. New documentation, checks, and configuration in this repository are maintained by this project.

Upstream:

- Paper: https://arxiv.org/abs/1912.01603
- Original implementation: https://github.com/google-research/dreamer
- TensorFlow 2 reference implementation: https://github.com/danijar/dreamer
- Environment: https://github.com/google-deepmind/dm_control

## Local preparation

The local machine is Apple Silicon macOS with Python 3.14.6 available through Conda. The active Kaggle run uses the fixed PyTorch Dreamer V1 source and the existing Kaggle PyTorch/CUDA environment; it does not reinstall PyTorch. Formal runs should use a Linux GPU environment, with CUDA, driver, and Python versions recorded.

Run the dependency-free environment check first:

```bash
python3 scripts/env_check.py
python3 -m pytest -q
```

The project-local probe environment can be created with:

```bash
/opt/anaconda3/bin/python3 -m venv .venv
.venv/bin/python -m pip install dm-control imageio pillow numpy pyyaml
```

The probe entry point is intentionally short and uses a random policy:

```bash
.venv/bin/python scripts/random_rollout.py --max-env-steps 200
```

This command is an observation/rendering check only. On macOS, MuJoCo pixel
rendering may require a working graphical backend; the current machine has not
passed that check. The original Dreamer V1 training environment remains a
Linux/GPU target and is not replaced by this modern environment probe.

The active Kaggle pilot retrieves the pinned PyTorch source and its `rlpyt` submodule, then uses the upstream `Dreamer` algorithm, agent, replay buffer, RSSM, and DMC wrappers through `scripts/kaggle_pytorch_pilot.py`. It does not reinstall PyTorch or rewrite the algorithm. A small runtime shim records the `TanhBijector` domain/codomain compatibility needed by newer PyTorch distributions.

For a future Linux GPU preflight, use the author's training entry point:

```bash
python3 -m dreamer.scripts.train --logdir ./logdir/cartpole_swingup \
  --params '{defaults: [dreamer], tasks: [cartpole_swingup]}'
```

This command has not yet been verified locally or on the cluster and should not be used to submit a long-running job directly.

## Documentation

- [Delta 1M-step results](results/delta_1m/README.md)
- [Why some runs start late](results/startup/README.md)
- [What reaches the actor in a stuck run](results/actor_gradient/README.md)
- [Training the actor without the value function](results/no_value/README.md)
- [Running on NCSA Delta](cluster/delta/README.md)
- [Reproduction protocol](docs/reproduction_protocol.md)
- [Implementation differences](docs/implementation_differences.md)
- [Paper-to-code map](docs/paper_to_code.md)
- [Cluster setup checklist](docs/cluster_setup.md)
- [Midterm report](docs/midterm_report.md)
- [Midterm report PDF](output/pdf/dreamer_pixels_midterm_report.pdf)
- [Overnight result](OVERNIGHT_RESULT.md)
- [Long-run configuration audit](docs/long_baseline_config_2026-10-24.md)
- [Handoff record](docs/HANDOFF.md)
- [Removed files](docs/removed_files.md)
