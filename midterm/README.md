# Midterm phase: Kaggle runs with the upstream PyTorch port

Everything in this folder belongs to the first phase of the project (October 2026). It used an existing PyTorch port of Dreamer V1 on Kaggle T4 GPUs, one training seed at a time, and stopped well short of 1M environment steps. The final-phase results, with the team's own implementation, are described in the [top-level README](../README.md).

Paths inside these documents and scripts are relative to this folder.

## Results

`cartpole-swingup`, 64x64 RGB, action repeat 2, ten evaluation episodes (environment seeds 1000-1009).

| Run | Training seed | Environment steps | Evaluation return |
|---|---|---|---|
| Overnight run, at shutdown | 0 | 0.33M | 322.1 ± 9.7 |
| Overnight run, 300k checkpoint | 0 | 0.30M | 258.4 ± 38.0 |
| 100k baseline | 0 | 0.10M | 181.7 ± 27.6 |

The ± is the sample standard deviation over the ten evaluation episodes of one run, not over training seeds. For comparison, the overnight run's snapshot before any update scored 73.7 ± 2.4 and a random policy 45.6 ± 37.5.

## What was done

- Code: `juliusfrost/dreamer-pytorch@ccea6ae4a397a94c328891bd78e81d52dd156cb6` with its pinned `rlpyt` submodule at `f04f23db1eb7b5915d88401fca67869968a07a37`, used through `scripts/kaggle_pytorch_pilot.py` without changes to the algorithm. A small runtime shim records the `TanhBijector` domain and codomain that newer PyTorch versions require.
- An earlier attempt with the TensorFlow 2 implementation `danijar/dreamer@56d4d444dfd0582b0e79dab80aebbea74c0ce40d` was abandoned because its isolated TensorFlow process could not see the Kaggle GPUs. Its files were removed ([`docs/removed_files.md`](docs/removed_files.md)).
- A gate run checked pixels, resets, action repeat, ten real updates, parameter changes, checkpoint saving and evaluation in a fresh process, before a 100,000-step baseline ([`docs/kaggle_100k_baseline_2026-10-23.md`](docs/kaggle_100k_baseline_2026-10-23.md)).
- An overnight run with the same seed reached 330,732 environment steps before its wall-clock limit; the 500,000-step target was not reached ([`OVERNIGHT_RESULT.md`](OVERNIGHT_RESULT.md)). It is a separate run and is not joined to the 100k run.
- Runs with training seeds 1 and 2 are recorded in [`results/teammate_seed1`](results/teammate_seed1/README.md) (reported by a teammate, raw files not available) and [`results/seed2_100k`](results/seed2_100k/README.md) (only the executed notebook could be recovered).

Upstream code keeps its original authorship and licence; this repository does not relicense it.

## Contents

| Path | Contents |
|---|---|
| `output/pdf/` | Midterm report and additional-material PDFs with their LaTeX sources and figures |
| `results/` | Evidence for the three Kaggle runs |
| `docs/` | Reproduction protocol, implementation notes, dated run records, handoff notes |
| `notebooks/` | The Kaggle notebooks as run |
| `scripts/` | Kaggle runner, notebook builders, figure scripts, environment checks |
| `configs/` | Reference configuration record |
| `tests/` | Checks on these documents and on the runner |

Documents:

- [Midterm report (PDF)](output/pdf/dreamer_pixels_midterm_report.pdf) and its [Markdown source](docs/midterm_report.md)
- [Overnight result](OVERNIGHT_RESULT.md)
- [Reproduction protocol](docs/reproduction_protocol.md)
- [Implementation differences](docs/implementation_differences.md)
- [Paper-to-code map](docs/paper_to_code.md)
- [Long-run configuration audit](docs/long_baseline_config_2026-10-24.md)
- [Cluster setup checklist](docs/cluster_setup.md), written before cluster access
- [Handoff record](docs/HANDOFF.md)

## Checks

From the repository root:

```bash
python3 -m pytest -q
```

From this folder, the environment check and a short random-policy rollout (the rollout needs `dm-control`, `imageio`, `pillow`, `numpy` and `pyyaml`, and a machine on which MuJoCo can render):

```bash
python3 scripts/env_check.py
python3 scripts/random_rollout.py --max-env-steps 200
```
