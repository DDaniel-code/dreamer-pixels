"""Collects the per-checkpoint files written by actor_gradient_diagnosis.py into one table and one figure.

Reads results/actor_gradient/per_checkpoint/<run>_ep<E>.json and writes
  results/actor_gradient/summary.csv                  one row per checkpoint
  results/actor_gradient/figures/actor_gradient.png   gradient before and after the squashing, and per parameter

Usage:
    python scripts/actor_gradient_table.py
"""
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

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
# Same colours as the other figures: blue for the default settings, orange for augmentation; dashed for stuck runs.
STYLE = {"delta_basea10g_s2": ("#1f77b4", "-", "default settings, seed 2 (learning)"),
         "delta_aug_s0": ("#ff7f0e", "-", "augmentation, seed 0 (learning)"),
         "delta_aug_s2": ("#ff7f0e", "--", "augmentation, seeds 2, 6, 7 (stuck)"),
         "startup_aug_s6": ("#ff7f0e", "--", None), "startup_aug_s7": ("#ff7f0e", "--", None)}
SHORT = {"delta_basea10g_s2": "default\nseed 2", "delta_aug_s0": "aug.\nseed 0", "delta_aug_s2": "aug.\nseed 2",
         "startup_aug_s6": "aug.\nseed 6", "startup_aug_s7": "aug.\nseed 7"}
ADAM_EPS = 1e-4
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
    figure(rows)


def figure(rows):
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.4), gridspec_kw={"width_ratios": [1, 1.5]})
    seen = set()
    for row in rows:
        colour, dash, label = STYLE[row["run"]]
        left.plot([0, 1], [float(row["grad_wrt_action_abs"]), float(row["grad_wrt_output_abs"])], color=colour, ls=dash,
                  lw=1.6, marker="o", ms=6, mfc=colour if dash == "-" else "white", mec=colour,
                  label=label if label and label not in seen else None)
        seen.add(label)
    left.set_yscale("log")
    left.set_xticks([0, 1], ["at the imagined action", "at the actor's output\n(back through the two tanh)"])
    left.set_xlim(-0.35, 1.35)
    left.set_ylabel("gradient of the actor's loss per imagined step")
    left.set_title("The squashing removes the gradient in stuck runs")
    left.grid(alpha=0.3)
    left.legend(fontsize=8.5, loc="lower left")

    for i, row in enumerate(rows):
        colour, dash, _ = STYLE[row["run"]]
        right.plot(i, float(row["actor_param_grad_abs_median"]), "o", ms=8, mfc=colour if dash == "-" else "white",
                   mec=colour, mew=1.6)
    right.axhline(ADAM_EPS, color="k", ls=":", lw=1)
    right.text(-0.35, ADAM_EPS * 1.4, "Adam epsilon, 10$^{-4}$", ha="left", va="bottom", fontsize=9)
    right.set_yscale("log")
    right.set_ylim(1e-10, 1e-2)
    right.set_xticks(range(len(rows)), [f"{SHORT[r['run']]}\n{r['agent_episodes']}" for r in rows], fontsize=8)
    right.set_xlim(-0.5, len(rows) - 0.5)
    right.set_xlabel("checkpoint: setting, training seed, agent episodes")
    right.set_ylabel("median absolute gradient of an actor parameter")
    right.set_title("Stuck runs: parameter gradients far below Adam's epsilon")
    right.grid(alpha=0.3)
    fig.tight_layout()
    (ROOT / "figures").mkdir(exist_ok=True)
    fig.savefig(ROOT / "figures" / "actor_gradient.png", dpi=160)
    plt.close(fig)
    print(f"wrote {ROOT / 'figures' / 'actor_gradient.png'}")


if __name__ == "__main__":
    main()
