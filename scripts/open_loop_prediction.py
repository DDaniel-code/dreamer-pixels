"""Open-loop prediction error of the trained world models on held-out episodes.

For every window of 50 agent steps the model sees the first 5 frames (posterior
filtering), then predicts the next 45 steps from the recorded actions alone.
The predicted frames and rewards are compared with the recorded ones.

Held-out data: a model is only tested on episodes collected by the *other*
training runs, so none of the test frames were in its replay buffer.

The model classes are taken from the training script at run time (it is not
part of this repository), so the architecture is exactly the one that was
trained.

Usage:
    python scripts/open_loop_prediction.py --train-script path/to/dreamer_aws.py \
        --runs-root path/to/runs --out results/delta_1m/prediction
"""
import argparse
import ast
import csv
import json
from pathlib import Path

import numpy as np

try:  # not needed for --replot
    import torch
    import torch.distributions as td
    import torch.nn as nn
    import torch.nn.functional as F
    no_grad = torch.no_grad
except ImportError:
    torch = None
    no_grad = lambda: (lambda fn: fn)

CONTEXT, HORIZON = 5, 45
WINDOW = CONTEXT + HORIZON
MODEL_CLASSES = ("Encoder", "Decoder", "MLP", "RSSM", "WorldModel")
# label -> (run, checkpoint file)
MODELS = {
    "base_s0@300": ("delta_base_s0", "dreamer_full_ep300.pt"),
    "base_s0@600": ("delta_base_s0", "dreamer_full_ep600.pt"),
    "base_s0@1000": ("delta_base_s0", "dreamer_full_ep1000.pt"),
    "base_s1@1000": ("delta_base_s1", "dreamer_full_ep1000.pt"),
    "base_s2@1000": ("delta_base_s2", "dreamer_full_ep1000.pt"),
    "h5_s0@1000": ("delta_h5_s0", "dreamer_full_ep1000.pt"),
    "h30_s0@1000": ("delta_h30_s0", "dreamer_full_ep1000.pt"),
}
REPORT_STEPS = (1, 5, 15, 30, 45)


def load_model_classes(script, device):
    """Execute only the model class definitions of the training script."""
    tree = ast.parse(Path(script).read_text())
    nodes = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name in MODEL_CLASSES]
    missing = set(MODEL_CLASSES) - {n.name for n in nodes}
    if missing:
        raise SystemExit(f"classes not found in {script}: {sorted(missing)}")
    namespace = {"torch": torch, "nn": nn, "F": F, "td": td, "np": np, "DEVICE": device}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(script), "exec"), namespace)
    return namespace["WorldModel"]


def load_windows(episode_files):
    """Cut every episode into non-overlapping 50-step windows."""
    images, actions, rewards = [], [], []
    for path in episode_files:
        with np.load(path) as ep:
            n = len(ep["reward"]) // WINDOW
            for k in range(n):
                sl = slice(k * WINDOW, (k + 1) * WINDOW)
                images.append(ep["image"][sl]); actions.append(ep["action"][sl]); rewards.append(ep["reward"][sl])
    return np.stack(images), np.stack(actions), np.stack(rewards)


@no_grad()
def evaluate(model, images, actions, rewards, device, batch=100):
    """Per-step squared image error and absolute reward error, each of shape (windows, HORIZON)."""
    out = {k: [] for k in ("open_img", "post_img", "copy_img", "open_rew", "post_rew", "copy_rew")}
    for i in range(0, len(images), batch):
        img = torch.as_tensor(images[i:i + batch], device=device).float() / 255.0 - 0.5
        img = img.permute(0, 1, 4, 2, 3).contiguous()
        act = torch.as_tensor(actions[i:i + batch], device=device)
        rew = torch.as_tensor(rewards[i:i + batch], device=device)
        embeds = model.encoder(img)
        # Posterior over the whole window: the model sees every frame (lower bound on the error).
        h, z, _, _ = model.rssm.observe(embeds, act)
        feat_post = torch.cat([h, z], -1)[:, CONTEXT:]
        # Open loop: only the first CONTEXT frames are seen, then actions alone.
        h0, z0 = h[:, CONTEXT - 1], z[:, CONTEXT - 1]
        hs, zs = model.rssm.imagine_open_loop(h0, z0, act[:, CONTEXT:])
        feat_open = torch.cat([hs, zs], -1)
        target_img, target_rew = img[:, CONTEXT:], rew[:, CONTEXT:]
        mse = lambda pred: ((pred - target_img) ** 2).mean(dim=[2, 3, 4])
        out["open_img"].append(mse(model.decoder(feat_open)))
        out["post_img"].append(mse(model.decoder(feat_post)))
        out["copy_img"].append(mse(img[:, CONTEXT - 1:CONTEXT].expand_as(target_img)))
        out["open_rew"].append((model.reward(feat_open).squeeze(-1) - target_rew).abs())
        out["post_rew"].append((model.reward(feat_post).squeeze(-1) - target_rew).abs())
        out["copy_rew"].append((rew[:, CONTEXT - 1:CONTEXT] - target_rew).abs())
    return {k: torch.cat(v).cpu().numpy() for k, v in out.items()}


def plot(results, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    steps = np.arange(1, HORIZON + 1)
    colours = {"base_s0@300": "#9ecae1", "base_s0@600": "#4292c6", "base_s0@1000": "#1f77b4",
               "base_s1@1000": "#1f77b4", "base_s2@1000": "#1f77b4",
               "h5_s0@1000": "#2ca02c", "h30_s0@1000": "#d62728"}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for ax, key, ylabel, title in (
            (axes[0], "img", "mean squared error per pixel", "Image error (pixel values in [0, 1])"),
            (axes[1], "rew", "absolute error", "Reward error (reward per agent step is in [0, 2])")):
        for label, res in results.items():
            ax.plot(steps, res[f"open_{key}"], color=colours[label], lw=1.5, label=f"open loop, {label}")
        ref = results["base_s0@1000"]
        ax.plot(steps, ref[f"post_{key}"], color="k", ls="--", lw=1.2, label="model sees every frame (base_s0@1000)")
        ax.plot(steps, ref[f"copy_{key}"], color="gray", ls=":", lw=1.2, label="repeat the last seen frame / reward")
        ax.set_xlabel(f"prediction step after {CONTEXT} context frames (1 step = 2 simulator steps)")
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.3)
    axes[0].set_yscale("log")
    axes[0].legend(fontsize=7, loc="lower right")
    fig.suptitle("Open-loop prediction on held-out cartpole-swingup episodes", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_dir / "open_loop_error.png", dpi=140)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--train-script", type=Path)
    parser.add_argument("--runs-root", type=Path)
    parser.add_argument("--out", type=Path, default=Path("results/delta_1m/prediction"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--replot", action="store_true", help="only redraw the figure from the saved curves")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    curves_path = args.out / "open_loop_curves.json"
    if args.replot:
        plot(json.loads(curves_path.read_text()), args.out)
        return

    if torch is None:
        raise SystemExit("PyTorch is required unless --replot is given")
    if not (args.train_script and args.runs_root):
        parser.error("--train-script and --runs-root are required unless --replot is given")
    device = torch.device("cpu")
    WorldModel = load_model_classes(args.train_script, device)
    runs = sorted({run for run, _ in MODELS.values()})
    episodes = {run: sorted((args.runs_root / run / "episodes").glob("*/ep_*.npz")) for run in runs}

    results, rows = {}, []
    for label, (run, ckpt) in MODELS.items():
        torch.manual_seed(args.seed)
        cfg = json.loads((args.runs_root / run / "logs" / "config.json").read_text())
        state = torch.load(args.runs_root / run / "checkpoints" / ckpt, map_location=device)["model"]
        action_dim = state["rssm.img_in.weight"].shape[1] - cfg["stoch"]
        model = WorldModel(action_dim, cfg).to(device).eval()
        model.load_state_dict(state)
        test_files = [f for other in runs if other != run for f in episodes[other]]
        errors = evaluate(model, *load_windows(test_files), device)
        n = len(errors["open_img"])
        results[label] = {k: v.mean(0).tolist() for k, v in errors.items()}
        for step in REPORT_STEPS:
            row = [label, len(test_files), n, step]
            for key in ("open_img", "post_img", "copy_img", "open_rew", "post_rew", "copy_rew"):
                col = errors[key][:, step - 1]
                row += [f"{col.mean():.5f}", f"{col.std(ddof=1) / np.sqrt(n):.5f}"]
            rows.append(row)
        print(f"{label}: {len(test_files)} episodes, {n} windows, open-loop image error at step 45 = "
              f"{errors['open_img'][:, -1].mean():.5f}", flush=True)

    curves_path.write_text(json.dumps(results))
    with (args.out / "open_loop_summary.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        header = ["model", "test_episodes", "windows", "step"]
        for key in ("open_img", "post_img", "copy_img", "open_rew", "post_rew", "copy_rew"):
            header += [key, f"{key}_sem"]
        writer.writerow(header)
        writer.writerows(rows)
    try:
        plot(results, args.out)
    except ImportError:
        print("matplotlib not available here; rerun with --replot in an environment that has it")


if __name__ == "__main__":
    main()
