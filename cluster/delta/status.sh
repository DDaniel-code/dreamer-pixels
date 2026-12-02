#!/bin/bash
# Read-only status of the runs. Run it from the runs directory on a login node.
echo "TIME $(date '+%F %T %Z')"
# Jobs that ended in any state other than COMPLETED (failed, timed out, cancelled).
sacct -u "$USER" -X -S "${SINCE:-now-7days}" -n -P -o JobID,JobName,State,Elapsed 2>/dev/null \
  | grep -E '\|delta_' | grep -vE 'RUNNING|PENDING|COMPLETED' | sed 's/^/BAD /'
grep -lE "STAGE FAILED|Traceback" slurm/delta_*.out 2>/dev/null | sed 's/^/BADLOG /'
echo "QUEUE R=$(squeue -u "$USER" -h -t R -o %j | grep -c '^delta_') PD=$(squeue -u "$USER" -h -t PD -o %j | grep -c '^delta_')"
squeue -u "$USER" -h -t R -o "%j %M" | grep '^delta_' | while read -r job elapsed; do
  log=$(ls slurm/"${job}"_*.out 2>/dev/null | tail -1)
  echo "RUN $job elapsed=$elapsed $(grep -E '^ep ' "$log" 2>/dev/null | tail -1 | cut -c1-58)"
done
python3 - <<'PY'
import glob
import json

for path in sorted(glob.glob("runs/delta_*/logs/final_eval_ep*.json")):
    r = json.load(open(path))
    print("EVAL", path.split("/")[1], r["episodes_done"], r["env_steps"], round(r["mean"], 1), round(r["std"], 1))
PY
