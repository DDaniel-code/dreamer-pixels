"""Collects the per-checkpoint files written by actor_gradient_diagnosis.py into one table.

Reads results/actor_gradient/per_checkpoint/<run>_ep<E>.json and writes results/actor_gradient/summary.csv.

Usage:
    python scripts/actor_gradient_table.py
"""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "results" / "actor_gradient"
RUNS = ["delta_aug_s2", "startup_aug_s6", "startup_aug_s7", "delta_aug_s0", "delta_basea10g_s2"]
STUCK = {"delta_aug_s2", "startup_aug_s6", "startup_aug_s7"}
COLUMNS = [  # (column in summary.csv, key in the json file)
    ("output_before_squashing_mean", "raw_mean_mean"),
    ("output_before_squashing_abs_mean", "raw_mean_abs"),
    ("deterministic_action_mean", "det_action_mean"),
    ("fraction_states_action_beyond_0.99", "frac_det_action_beyond_0p99"),
    ("policy_std", "policy_std"),
    ("slope_output_to_action_median", "factor_median"),
    ("grad_wrt_action_abs", "grad_action_abs"),
    ("grad_wrt_output_abs", "grad_raw_mean_abs"),
    ("actor_param_grad_norm", "actor_param_grad_norm"),
    ("actor_param_grad_abs_median", "actor_param_grad_abs_median"),
    ("fraction_params_grad_below_adam_eps", "frac_params_grad_below_adam_eps"),
    ("adam_step_over_lr_median", "adam_step_over_lr_median"),
]
POLICIES = [("actor", "actor"), ("minus1", "constant_minus1"), ("zero", "constant_0"), ("plus1", "constant_plus1"),
            ("uniform", "uniform_random")]


def main():
    rows = []
    for run in RUNS:
        for path in sorted(ROOT.glob(f"per_checkpoint/{run}_ep*.json"), key=lambda p: int(p.stem.rsplit("ep", 1)[1])):
            d = json.loads(path.read_text())
            row = {"run": run, "stuck": int(run in STUCK), "agent_episodes": d["agent_episodes"]}
            row.update({name: f"{d[key]:.4g}" for name, key in COLUMNS})
            row.update({f"imagined_reward_per_step_{name}": f"{d['imag_reward_mean'][key]:.4f}" for key, name in POLICIES})
            rows.append(row)
    with (ROOT / "summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} rows to {ROOT / 'summary.csv'}")


if __name__ == "__main__":
    main()
