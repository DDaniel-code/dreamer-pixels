"""walker-walk with an imagination horizon of 5 steps: the value estimate grows without bound and the agent does not learn.

Reads results/walker_h5/runs/ (delta_walker_h5_s2: horizon 5 with the value function; delta_novalue_walker_h5_s0:
horizon 5 without it; 600 episodes each) and, for comparison, the horizon-15 runs under results/delta_1m/runs/
(delta_walker_s<seed>) and results/no_value/runs/ (novalue_walker_h15_s<seed>), and writes
  results/walker_h5/walker_h5.csv                 one row per run: evaluations, and how the imagined return behaves
  results/walker_h5/figures/walker_h5_curves.png  imagined return and training return over 600 episodes

Usage:
    python scripts/walker_h5_experiment.py
"""
import argparse
import csv
import json
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

SMOOTH = 20  # training-return moving average, in episodes
STAGES = (300, 600)
BOUND = 200.0  # largest possible return: reward at most 2 per agent step (action repeat 2), discount 0.99
# (label, horizon, value function, folder under the repository's results/, run prefix, seeds, colour)
GROUPS = (("horizon 5, with value function", 5, True, "walker_h5", "delta_walker_h5", (2,), "#d62728"),
          ("horizon 5, reward sum only", 5, False, "walker_h5", "delta_novalue_walker_h5", (0,), "#ff7f0e"),
          ("horizon 15, with value function", 15, True, "delta_1m", "delta_walker", (0, 1, 2), "#1f77b4"),
          ("horizon 15, reward sum only", 15, False, "no_value", "novalue_walker_h15", (0, 1, 2), "#7f7f7f"))


def load(run_dir):
    with (run_dir / "dreamer_returns.csv").open() as handle:
        rows = [row for row in csv.DictReader(handle) if row["kind"] == "train"][:max(STAGES)]
    imagined = [float(row["imag_return"]) for row in rows]
    over = [i + 1 for i, value in enumerate(imagined) if value > BOUND]
    evals = {stage: json.loads((run_dir / f"final_eval_ep{stage}.json").read_text())["mean"] for stage in STAGES}
    return {"returns": [float(row["return"]) for row in rows], "imagined": imagined, "evals": evals,
            "first_over": over[0] if over else None, "episodes_over": len(over)}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()
    out = args.results / "walker_h5"
    runs = [{"run": f"{prefix}_s{seed}", "label": label, "horizon": horizon, "value": value, "seed": seed,
             "colour": colour, **load(args.results / folder / "runs" / f"{prefix}_s{seed}")}
            for label, horizon, value, folder, prefix, seeds, colour in GROUPS for seed in seeds]
    with (out / "walker_h5.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["run", "horizon", "value_function", "train_seed"] + [f"eval_return_at_{s}" for s in STAGES] +
                        ["first_episode_imagined_return_above_200", "episodes_above_200_of_600",
                         "max_imagined_return", "imagined_return_at_600", "train_return_episodes_501_600"])
        for run in runs:
            writer.writerow([run["run"], run["horizon"], "yes" if run["value"] else "no", run["seed"]] +
                            [f"{run['evals'][s]:.1f}" for s in STAGES] +
                            [run["first_over"] or "", run["episodes_over"], f"{max(run['imagined']):.4g}",
                             f"{run['imagined'][-1]:.4g}", f"{statistics.mean(run['returns'][500:600]):.1f}"])
            print(run["run"], {s: round(v, 1) for s, v in run["evals"].items()}, "first above bound:", run["first_over"],
                  "episodes above:", run["episodes_over"], f"max {max(run['imagined']):.4g}")
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(8, 7.5), sharex=True)
    seen = set()
    for run in runs:
        label = None if run["label"] in seen else run["label"]
        seen.add(run["label"])
        width = 1.6 if run["horizon"] == 5 else 1.0
        top.plot(np.arange(1, len(run["imagined"]) + 1), run["imagined"], color=run["colour"], lw=width, alpha=0.85)
        ys = np.convolve(run["returns"], np.ones(SMOOTH) / SMOOTH, mode="valid")
        bottom.plot(np.arange(SMOOTH, SMOOTH + len(ys)), ys, color=run["colour"], lw=width, alpha=0.85, label=label)
    top.axhline(BOUND, color="black", ls="--", lw=1)
    top.text(595, BOUND * 1.5, "largest possible return (200)", ha="right", fontsize=8)
    top.set_yscale("log")
    top.set_ylabel("imagined return (mean over the batch)")
    bottom.set_ylabel(f"training return ({SMOOTH}-episode moving average)")
    bottom.set_xlabel("training episode")
    bottom.set_xlim(0, max(STAGES))
    bottom.set_ylim(0, 1000)
    bottom.legend(loc="center right", fontsize=8)
    for ax in (top, bottom):
        ax.grid(alpha=0.3)
    fig.suptitle("walker-walk: with 5 imagined steps the value estimate grows without bound")
    fig.tight_layout()
    (out / "figures").mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "figures" / "walker_h5_curves.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    main()
