# Running on NCSA Delta

How the 1M-step runs recorded in [`results/delta_1m`](../../results/delta_1m) were produced.
Site-specific values (Slurm account, user paths) are passed in at submission time and are not stored here.

## Files

| File | Purpose |
|---|---|
| `train_staged.sbatch` | One training run on one A40. Trains to 300, 600 and 1000 agent episodes and keeps the 10-episode evaluation, return curve and checkpoint of each stage. |
| `status.sh` | Read-only overview: failed jobs, queue counts, latest episode of each running job, every stage evaluation so far. |

The copies used for the recorded runs had the account and paths written in directly; the logic is the same.

## Environment

Built once on a login node, on top of the cluster's PyTorch module:

```bash
module load pytorch-conda/2.8            # Python 3.11, torch 2.8.0+cu128
python -m venv --system-site-packages "$DREAMER_VENV"
source "$DREAMER_VENV/bin/activate"
pip install dm_control==1.0.52 mujoco==4.0.1 dm-env==2.0 labmaze==1.0.6
```

MuJoCo renders headless on the A40 nodes with `MUJOCO_GL=egl`.

## Training script

The runs use the team's own PyTorch implementation of Dreamer V1 (`dreamer_aws.py`, team repository commit `ca16d53`), run unchanged.
It lives in the team's private repository and is not copied into this repository.
It reads `SEED`, `EPISODES`, `HORIZON`, `EXPL_NOISE` and `AUG` from the environment, takes the run name as its argument, writes to `runs/<run>/` and resumes if that folder already exists.

The walker-walk and actor-initialisation runs use a copy of the same script with two extra optional settings, `DOMAIN`/`TASK` and `ACTOR_RAW_INIT_STD`; with those unset it behaves identically to the original.

## Submitting

From the runs directory:

```bash
export DREAMER_SCRIPT=<path>/dreamer_aws.py DREAMER_VENV=<path>/envs/dreamer
mkdir -p slurm
sbatch --account=<account> --partition=gpuA40x4 --job-name=delta_base_s0 \
       --export=ALL,RUN=delta_base_s0,SEED=0 cluster/delta/train_staged.sbatch
```

Runs are named `delta_<experiment>_s<seed>`:

| Experiment | Extra `--export` settings |
|---|---|
| `base` | none (horizon 15, exploration noise 0.3, no augmentation) |
| `h5`, `h30` | `HORIZON=5`, `HORIZON=30` (`h30` needs `--time=18:00:00`) |
| `noise06` | `EXPL_NOISE=0.6` |
| `aug` | `AUG=1` |
| `walker` | `DOMAIN=walker,TASK=walk` |
| `initstd5` | `ACTOR_RAW_INIT_STD=4.9933` |

## Cost

One baseline run to 1.02M environment steps took 5 h 38 min on an A40 (H=5: 4 h 45 min, H=30: 7 h 01 min).
