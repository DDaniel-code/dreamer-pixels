#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=slurm/%x_%j.out
#
# One Dreamer V1 training run on a single A40, evaluated at 300, 600 and 1000
# agent episodes (about 0.32M, 0.62M and 1.02M environment steps).
#
# Submit from the runs directory (it must contain a slurm/ folder):
#   sbatch --account=<slurm account> --partition=gpuA40x4 --job-name=<run> \
#          --export=ALL,RUN=<run>,SEED=<n>[,HORIZON=..,EXPL_NOISE=..,AUG=..] train_staged.sbatch
#
# Required environment:
#   DREAMER_SCRIPT  path to the training script (see README.md in this folder)
#   DREAMER_VENV    path to the Python virtual environment
# Submitting the same command again resumes the run from its last checkpoint.
source /etc/profile
module load pytorch-conda/2.8 >/dev/null 2>&1
source "${DREAMER_VENV:?}/bin/activate"
export MUJOCO_GL=egl PYTHONUNBUFFERED=1
export SEED=${SEED:?} HORIZON=${HORIZON:-15} EXPL_NOISE=${EXPL_NOISE:-0.3} AUG=${AUG:-0}
export DOMAIN=${DOMAIN:-cartpole} TASK=${TASK:-swingup}
[ -n "$ACTOR_RAW_INIT_STD" ] && export ACTOR_RAW_INIT_STD
SCRIPT=${DREAMER_SCRIPT:?}

echo "== $RUN task=$DOMAIN-$TASK seed=$SEED horizon=$HORIZON noise=$EXPL_NOISE aug=$AUG | $(hostname) | $(date)"
for E in 300 600 1000; do
  echo "== stage EPISODES=$E $(date)"
  EPISODES=$E python "$SCRIPT" "$RUN" || { echo "STAGE FAILED"; exit 1; }
  L=runs/$RUN/logs
  D=$(python -c "import json;print(json.load(open('$L/final_eval.json'))['episodes_done'])")
  # Keep each stage's evaluation, curve and checkpoint; the script overwrites the unsuffixed files.
  cp "$L/final_eval.json" "$L/final_eval_ep$D.json"
  cp "runs/$RUN/figures/return_curve.png" "runs/$RUN/figures/return_curve_ep$D.png"
  cp "runs/$RUN/checkpoints/dreamer_full.pt" "runs/$RUN/checkpoints/dreamer_full_ep$D.pt"
done
echo "== all stages done $(date)"
