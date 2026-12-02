"""Summarise the Delta 1M-step runs: results table and learning curves.

Reads the per-run logs under results/delta_1m/runs/<run>/ and writes
  results/delta_1m/summary.csv            one row per run and evaluation stage
  results/delta_1m/summary_by_seed.csv    mean and spread across training seeds
  results/delta_1m/startup.csv            cartpole-swingup: first episode at which learning is visible
  results/delta_1m/figures/learning_curves.png            cartpole-swingup, imagination horizons
  results/delta_1m/figures/learning_curves_settings.png   cartpole-swingup, other changed settings
  results/delta_1m/figures/learning_curves_walker.png     walker-walk runs

Usage:
    python scripts/summarize_delta_runs.py [--root results/delta_1m]
"""
import argparse
import collections
import csv
import json
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# Experiment name (the middle part of delta_<experiment>_s<seed>) -> colour, legend label.
STYLE = {
    "base": ("#1f77b4", "H=15 (baseline)"),
    "h5": ("#2ca02c", "H=5"),
    "h30": ("#d62728", "H=30"),
    "noise06": ("#9467bd", "exploration noise 0.6"),
    "aug": ("#ff7f0e", "random-shift augmentation"),
    "initstd5": ("#8c564b", "actor init std 5"),
    "walker": ("#17becf", "walker-walk"),
}
# Mean over the five seeds at 1,005,000 environment steps in scores/dreamer.json of danijar/dreamer.
REFERENCE_1M = {"cartpole-swingup": 855.3, "walker-walk": 955.6}
SMOOTH = 20  # training-return moving average, in episodes
STARTUP_WINDOW, STARTUP_RETURN = 10, 100.0  # learning is visible once this many episodes average above this


def split_name(run):
    _, experiment, seed = run.split("_")
    return experiment, int(seed.lstrip("s"))


def load_runs(root):
    runs = {}
    for run_dir in sorted((root / "runs").iterdir()):
        evals = sorted(run_dir.glob("final_eval_ep*.json"), key=lambda p: int(p.stem.split("ep")[-1]))
        if not evals:
            continue
        with (run_dir / "dreamer_returns.csv").open() as handle:
            rows = list(csv.DictReader(handle))
        runs[run_dir.name] = {"rows": rows, "evals": [json.loads(p.read_text()) for p in evals]}
    return runs


def write_tables(root, runs):
    by_stage = collections.defaultdict(list)
    with (root / "summary.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["run", "experiment", "train_seed", "agent_episodes", "env_steps", "eval_mean", "eval_std"])
        for run, data in runs.items():
            experiment, seed = split_name(run)
            for ev in data["evals"]:
                writer.writerow([run, experiment, seed, ev["episodes_done"], ev["env_steps"],
                                 f"{ev['mean']:.1f}", f"{ev['std']:.1f}"])
                by_stage[(experiment, ev["env_steps"])].append(ev["mean"])
    with (root / "summary_by_seed.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["experiment", "env_steps", "train_seeds", "mean_over_seeds", "std_over_seeds", "min", "max"])
        for (experiment, steps), means in sorted(by_stage.items()):
            spread = f"{statistics.stdev(means):.1f}" if len(means) > 1 else ""
            writer.writerow([experiment, steps, len(means), f"{statistics.mean(means):.1f}", spread,
                             f"{min(means):.1f}", f"{max(means):.1f}"])


def write_startup(root, runs):
    """First training episode from which STARTUP_WINDOW episodes average above STARTUP_RETURN (cartpole-swingup)."""
    with (root / "startup.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["run", "experiment", "train_seed", "first_episode", "mean_return_first_5_episodes"])
        for run, data in runs.items():
            experiment, seed = split_name(run)
            if experiment == "walker":
                continue
            returns = [float(row["return"]) for row in data["rows"] if row["kind"] == "train"]
            first = next((i + 1 for i in range(len(returns) - STARTUP_WINDOW + 1)
                          if statistics.mean(returns[i:i + STARTUP_WINDOW]) > STARTUP_RETURN), "")
            writer.writerow([run, experiment, seed, first, f"{statistics.mean(returns[:5]):.1f}"])


def plot_curves(root, runs, task, filename, experiments):
    """One figure for the listed experiments (the middle part of the run name) of one task."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    labelled = set()
    for run, data in runs.items():
        experiment, _ = split_name(run)
        if experiment not in experiments:
            continue
        colour, label = STYLE.get(experiment, ("gray", experiment))
        for ax, kind in zip(axes, ("train", "eval")):
            xs = np.array([float(r["env_steps"]) for r in data["rows"] if r["kind"] == kind])
            ys = np.array([float(r["return"]) for r in data["rows"] if r["kind"] == kind])
            if kind == "train" and len(ys) >= SMOOTH:
                ys = np.convolve(ys, np.ones(SMOOTH) / SMOOTH, mode="valid")
                xs = xs[SMOOTH - 1:]
            ax.plot(xs / 1e6, ys, color=colour, lw=1.4, alpha=0.85,
                    label=None if (experiment, kind) in labelled else label)
            labelled.add((experiment, kind))
    if not labelled:
        plt.close(fig)
        return
    reference = REFERENCE_1M[task]
    axes[0].set_title(f"Training episodes, with exploration noise ({SMOOTH}-episode moving average)")
    axes[1].set_title("Single evaluation episode every 5 training episodes")
    for ax in axes:
        ax.axhline(reference, color="k", ls=":", lw=1,
                   label=f"reference implementation at 1M steps ({reference:.0f})")
        ax.set_xlabel("environment steps (millions)")
        ax.set_ylabel("episode return")
        ax.set_ylim(0, 1000)
        ax.grid(alpha=0.3)
        ax.legend(loc="lower right")
    fig.suptitle(f"Dreamer V1 on {task} from pixels")
    fig.tight_layout()
    out = root / "figures"
    out.mkdir(exist_ok=True)
    fig.savefig(out / filename, dpi=140)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=Path("results/delta_1m"))
    args = parser.parse_args()
    runs = load_runs(args.root)
    write_tables(args.root, runs)
    write_startup(args.root, runs)
    plot_curves(args.root, runs, "cartpole-swingup", "learning_curves.png", ("base", "h5", "h30"))
    plot_curves(args.root, runs, "cartpole-swingup", "learning_curves_settings.png",
                ("base", "initstd5", "noise06", "aug"))
    plot_curves(args.root, runs, "walker-walk", "learning_curves_walker.png", ("walker",))
    print(f"{len(runs)} runs summarised under {args.root}")


if __name__ == "__main__":
    main()
