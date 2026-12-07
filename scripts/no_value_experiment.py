"""Actor trained without a value function: reward sum over the imagined steps only.

Reads results/no_value/runs/<run>/ (cartpole-swingup: novalue_h<H>_s<seed> at horizons 5 and 15; walker-walk:
novalue_walker_h15_s<seed>; 600 episodes each) and the runs with a value function under results/delta_1m/runs/
(delta_h5_s<seed>, delta_base_s<seed>, delta_walker_s<seed>), and writes
  results/no_value/no_value.csv                 evaluation return of every run at 300 and 600 episodes
  results/no_value/figures/no_value_curves.png  training return, with and without the value function

Usage:
    python scripts/no_value_experiment.py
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
# (task, horizon, runs with the value function, runs without it)
GROUPS = (("cartpole-swingup", 5, "delta_h5", "novalue_h5"),
          ("cartpole-swingup", 15, "delta_base", "novalue_h15"),
          ("walker-walk", 15, "delta_walker", "novalue_walker_h15"))


def load(run_dir):
    with (run_dir / "dreamer_returns.csv").open() as handle:
        returns = [float(row["return"]) for row in csv.DictReader(handle) if row["kind"] == "train"]
    evals = {}
    for stage in STAGES:
        path = run_dir / f"final_eval_ep{stage}.json"
        if path.exists():
            evals[stage] = json.loads(path.read_text())["mean"]
    return {"returns": returns[:max(STAGES)], "evals": evals}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=Path("results/no_value"))
    parser.add_argument("--long-root", type=Path, default=Path("results/delta_1m"))
    args = parser.parse_args()
    runs = []
    for task, horizon, with_value, without_value in GROUPS:
        for seed in (0, 1, 2):
            for value, run_dir in ((True, args.long_root / "runs" / f"{with_value}_s{seed}"),
                                   (False, args.root / "runs" / f"{without_value}_s{seed}")):
                if (run_dir / "dreamer_returns.csv").exists():
                    runs.append({"run": run_dir.name, "task": task, "horizon": horizon, "seed": seed, "value": value,
                                 **load(run_dir)})
    with (args.root / "no_value.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["run", "task", "horizon", "value_function", "train_seed"] +
                        [f"eval_return_at_{s}" for s in STAGES])
        for run in runs:
            writer.writerow([run["run"], run["task"], run["horizon"], "yes" if run["value"] else "no", run["seed"]] +
                            [f"{run['evals'][s]:.1f}" if s in run["evals"] else "" for s in STAGES])
    fig, axes = plt.subplots(1, len(GROUPS), figsize=(6 * len(GROUPS), 4.2), sharey=True)
    for ax, (task, horizon, _, _) in zip(axes, GROUPS):
        for value, colour, label in ((True, "#1f77b4", "with value function"), (False, "#d62728", "reward sum only")):
            group = [run for run in runs if (run["task"], run["horizon"], run["value"]) == (task, horizon, value)]
            for i, run in enumerate(group):
                ys = np.convolve(run["returns"], np.ones(SMOOTH) / SMOOTH, mode="valid")
                ax.plot(np.arange(SMOOTH, SMOOTH + len(ys)), ys, color=colour, lw=1.4, alpha=0.85,
                        label=label if i == 0 else None)
            for stage in STAGES:
                scores = [run["evals"][stage] for run in group if stage in run["evals"]]
                if len(scores) > 1:
                    print(f"{task} H={horizon} value={value} at {stage} episodes: {statistics.mean(scores):.1f} ± "
                          f"{statistics.stdev(scores):.1f} {[round(s, 1) for s in scores]}")
        ax.set_title(f"{task}, imagination horizon {horizon}")
        ax.set_xlabel("training episode")
        ax.set_xlim(0, max(STAGES))
        ax.set_ylim(0, 1000)
        ax.grid(alpha=0.3)
        ax.legend(loc="upper left" if task.startswith("cartpole") else "lower right")
    axes[0].set_ylabel(f"training return ({SMOOTH}-episode moving average)")
    fig.suptitle("Dreamer V1 from pixels: actor trained with and without the value function")
    fig.tight_layout()
    (args.root / "figures").mkdir(parents=True, exist_ok=True)
    fig.savefig(args.root / "figures" / "no_value_curves.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    main()
