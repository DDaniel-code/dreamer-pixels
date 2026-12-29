"""Start of learning on cartpole-swingup: default settings against random-shift augmentation.

Reads the 300-episode runs under results/startup/runs/<run>/ and the 1M-step runs' results/delta_1m/startup.csv,
and writes
  results/startup/startup_300.csv              one row per run: first episode at which learning is visible
  results/startup/figures/startup_curves.png   training return of every run over the first 300 episodes
With --episodes DIR (saved training episodes, DIR/<run>/cartpole_swingup/ep_*.npz, not in this repository) it also writes
  results/startup/actions_first_episodes.csv   action statistics of the first 20 agent episodes of each run
  results/startup/actions_by_block.csv         action statistics over blocks of episodes for runs with all episodes

Usage:
    python scripts/startup_experiment.py [--episodes DIR]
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
RANDOM_EPISODES = 20  # episodes collected with uniform-random actions before the agent acts
BLOCKS = [(0, 20), (20, 40), (40, 120), (120, 320), (320, 620), (620, 1020)]
COLOURS = {"base": "#1f77b4", "aug": "#ff7f0e"}
LABELS = {"base": "default settings", "aug": "random-shift augmentation"}


def first_episode(returns):
    return next((i + 1 for i in range(len(returns) - WINDOW + 1)
                 if statistics.mean(returns[i:i + WINDOW]) > LEVEL), None)


def train_returns(path):
    with path.open() as handle:
        return [float(row["return"]) for row in csv.DictReader(handle) if row["kind"] == "train"]


def collect(root, long_root):
    """Rows for the 300-episode runs, then for the baseline and augmentation runs of the 1M-step set."""
    rows = []
    for run_dir in sorted((root / "runs").iterdir()):
        returns = train_returns(run_dir / "dreamer_returns.csv")
        evaluation = json.loads((run_dir / "final_eval_ep300.json").read_text())
        rows.append({"run": run_dir.name, "setting": "aug" if "_aug_" in run_dir.name else "base",
                     "train_seed": evaluation["seed"], "episodes_run": len(returns), "returns": returns[:300],
                     "first_episode": first_episode(returns), "eval_300": evaluation["mean"]})
    for run_dir in sorted((long_root / "runs").iterdir()):
        experiment = run_dir.name.split("_")[1]
        if experiment not in ("base", "basea10g", "aug"):
            continue
        returns = train_returns(run_dir / "dreamer_returns.csv")
        evaluation = json.loads((run_dir / "final_eval_ep300.json").read_text())
        first = first_episode(returns)
        rows.append({"run": run_dir.name, "setting": "aug" if experiment == "aug" else "base",
                     "train_seed": evaluation["seed"], "episodes_run": len(returns), "returns": returns[:300],
                     "first_episode": first if first is not None and first <= 300 - WINDOW + 1 else None,
                     "eval_300": evaluation["mean"]})
    return rows


def write_table(root, rows):
    with (root / "startup_300.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["run", "setting", "train_seed", "episodes_run", "first_episode_within_300", "eval_return_at_300"])
        for row in rows:
            writer.writerow([row["run"], row["setting"], row["train_seed"], row["episodes_run"],
                             row["first_episode"] or "", f"{row['eval_300']:.1f}"])


def plot(root, rows):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    for ax, setting in zip(axes, ("base", "aug")):
        group = [row for row in rows if row["setting"] == setting]
        stuck = sum(row["first_episode"] is None for row in group)
        for row in group:
            ys = np.convolve(row["returns"], np.ones(WINDOW) / WINDOW, mode="valid")
            ax.plot(np.arange(WINDOW, WINDOW + len(ys)), ys, color=COLOURS[setting], lw=1.3, alpha=0.8,
                    ls="-" if row["first_episode"] is not None else "--")
        ax.axhline(LEVEL, color="k", ls=":", lw=1)
        ax.set_title(f"{LABELS[setting]}: {stuck} of {len(group)} runs not learning (dashed)")
        ax.set_xlabel("training episode")
        ax.set_xlim(0, 300)
        ax.set_ylim(0, 800)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel(f"training return ({WINDOW}-episode moving average)")
    fig.suptitle("Dreamer V1 on cartpole-swingup from pixels: first 300 training episodes")
    fig.tight_layout()
    (root / "figures").mkdir(exist_ok=True)
    fig.savefig(root / "figures" / "startup_curves.png", dpi=140)
    plt.close(fig)


def episode_stats(path):
    data = np.load(path, allow_pickle=False)
    action = data["action"][:, 0]
    return {"mean": action.mean(), "std": action.std(), "at_plus_1": (action >= 1.0).mean(),
            "at_minus_1": (action <= -1.0).mean(), "return": float(data["reward"].sum())}


def write_actions(root, episodes_dir):
    first, blocks = [], []
    for run_dir in sorted(p for p in episodes_dir.iterdir() if p.is_dir()):
        files = sorted(run_dir.glob("cartpole_swingup/ep_*.npz"))
        stats = {int(f.stem.split("_")[1]): episode_stats(f) for f in files}
        agent = [stats[i] for i in range(RANDOM_EPISODES, 2 * RANDOM_EPISODES) if i in stats]
        if len(agent) == RANDOM_EPISODES:
            saturated = [abs(s["mean"]) > 0.8 for s in agent]
            first.append([run_dir.name, sum(saturated),
                          next((i for i, s in enumerate(saturated) if not s), RANDOM_EPISODES),
                          f"{agent[0]['mean']:+.3f}"] + [f"{np.mean([s[k] for s in agent]):.3f}"
                                                         for k in ("mean", "std", "at_plus_1", "at_minus_1", "return")])
        if len(stats) < 300 or sorted(stats) != list(range(len(stats))):
            continue  # block statistics need every episode of the run
        for low, high in BLOCKS:
            block = [stats[i] for i in range(low, min(high, len(stats)))]
            if block:
                means = [s["mean"] for s in block]
                blocks.append([run_dir.name, low, low + len(block) - 1] +
                              [f"{np.mean([s[k] for s in block]):.4f}" for k in ("mean", "std", "at_plus_1", "at_minus_1")] +
                              [f"{min(means):+.3f}", f"{max(means):+.3f}", f"{np.mean([s['return'] for s in block]):.1f}"])
    with (root / "actions_first_episodes.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["run", "saturated_episodes_of_first_20", "agent_episodes_before_first_unsaturated",
                         "mean_action_first_agent_episode", "mean_action", "std_action", "fraction_at_plus_1",
                         "fraction_at_minus_1", "mean_return"])
        writer.writerows(first)
    with (root / "actions_by_block.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["run", "first_episode_file", "last_episode_file", "mean_action", "std_action",
                         "fraction_at_plus_1", "fraction_at_minus_1", "min_episode_mean_action",
                         "max_episode_mean_action", "mean_return"])
        writer.writerows(blocks)
    return len(first), len(blocks)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=Path("results/startup"))
    parser.add_argument("--long-root", type=Path, default=Path("results/delta_1m"))
    parser.add_argument("--episodes", type=Path, help="directory with saved training episodes of the runs")
    args = parser.parse_args()
    rows = collect(args.root, args.long_root)
    write_table(args.root, rows)
    plot(args.root, rows)
    for setting in ("base", "aug"):
        group = [row for row in rows if row["setting"] == setting]
        print(setting, len(group), "runs,", sum(row["first_episode"] is None for row in group), "not learning within 300 episodes")
    if args.episodes:
        print("action statistics: %d runs, %d blocks" % write_actions(args.root, args.episodes))


if __name__ == "__main__":
    main()
