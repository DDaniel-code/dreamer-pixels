"""Stuck runs resumed with a change to the actor's training: does a smaller Adam epsilon or an output penalty free them?

Reads results/fix_test/runs/fix_<arm>_aug_s<seed>/ (arms ctrl, eps1e7, eps1e8, pen; each resumes the 300-episode
checkpoint of a stuck augmentation run and trains to 600 episodes) and writes
  results/fix_test/fix_test.csv                one row per run: evaluation at 600 episodes, when learning becomes
                                               visible, and the actor's output before the squashing
  results/fix_test/figures/fix_test_curves.png training return and the actor's output, episodes 300 to 600

Usage:
    python scripts/fix_test_experiment.py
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

WINDOW, LEVEL = 10, 100.0  # learning is visible once this many training episodes average above this return
START = 300  # episodes already trained in the checkpoint each run resumes
PINNED = 0.85  # an episode whose mean action is beyond this is at one bound (a constant bound action gives 0.88)
ARMS = (("ctrl", "no change", "#7f7f7f"), ("eps1e7", "actor Adam epsilon 1e-7", "#1f77b4"),
        ("eps1e8", "actor Adam epsilon 1e-8", "#17becf"), ("pen", "output penalty 1e-3", "#d62728"))
SEEDS = (2, 6, 7)


def load(run_dir):
    with (run_dir / "dreamer_returns.csv").open() as handle:
        returns = [float(row["return"]) for row in csv.DictReader(handle) if row["kind"] == "train"]
    with (run_dir / "actor_diag.csv").open() as handle:
        diag = [{key: float(value) for key, value in row.items()} for row in csv.DictReader(handle)]
    resumed = returns[START:]
    first = next((START + i + 1 for i in range(len(resumed) - WINDOW + 1)
                  if statistics.mean(resumed[i:i + WINDOW]) > LEVEL), None)
    return {"returns": returns, "diag": diag, "first_episode": first,
            "eval_600": json.loads((run_dir / "final_eval_ep600.json").read_text())["mean"],
            "pinned": sum(abs(row["action_mean"]) > PINNED for row in diag),
            "raw_first": diag[0]["raw_mean_abs"], "raw_last": diag[-1]["raw_mean_abs"],
            "raw_max": max(row["raw_mean_abs"] for row in diag)}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=Path("results/fix_test"))
    args = parser.parse_args()
    runs = {(arm, seed): load(args.root / "runs" / f"fix_{arm}_aug_s{seed}") for arm, _, _ in ARMS for seed in SEEDS}
    with (args.root / "fix_test.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["run", "arm", "train_seed", "eval_return_at_600", "learning_visible_from_episode",
                         "episodes_301_600_at_one_bound", "raw_mean_abs_at_301", "raw_mean_abs_at_600",
                         "raw_mean_abs_max"])
        for (arm, seed), run in runs.items():
            writer.writerow([f"fix_{arm}_aug_s{seed}", arm, seed, f"{run['eval_600']:.1f}", run["first_episode"] or "",
                             run["pinned"], f"{run['raw_first']:.1f}", f"{run['raw_last']:.1f}", f"{run['raw_max']:.1f}"])
    for arm, label, _ in ARMS:
        scores = [runs[arm, seed]["eval_600"] for seed in SEEDS]
        print(f"{label}: {statistics.mean(scores):.1f} ± {statistics.stdev(scores):.1f} {[round(s, 1) for s in scores]}")
    fig, axes = plt.subplots(2, len(SEEDS), figsize=(5 * len(SEEDS), 7), sharex=True, sharey="row")
    for column, seed in enumerate(SEEDS):
        for arm, label, colour in ARMS:
            run = runs[arm, seed]
            ys = np.convolve(run["returns"][START - WINDOW + 1:], np.ones(WINDOW) / WINDOW, mode="valid")
            axes[0, column].plot(np.arange(START + 1, START + 1 + len(ys)), ys, color=colour, lw=1.4, label=label)
            axes[1, column].plot([row["episode"] for row in run["diag"]], [row["raw_mean_abs"] for row in run["diag"]],
                                 color=colour, lw=1.2)
        axes[0, column].set_title(f"augmentation, training seed {seed}")
        axes[0, column].set_ylim(0, 600)
        axes[1, column].set_yscale("log")
        axes[1, column].set_xlabel("training episode")
        axes[1, column].set_xlim(START, 600)
        for ax in axes[:, column]:
            ax.grid(alpha=0.3)
    axes[0, 0].set_ylabel(f"training return ({WINDOW}-episode moving average)")
    axes[1, 0].set_ylabel("mean |actor output before squashing|")
    axes[0, 0].legend(loc="upper left", fontsize=8)
    fig.suptitle("Stuck runs resumed at episode 300 with a change to the actor's training")
    fig.tight_layout()
    (args.root / "figures").mkdir(parents=True, exist_ok=True)
    fig.savefig(args.root / "figures" / "fix_test_curves.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    main()
