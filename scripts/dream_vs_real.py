"""Play the same situations in the world model and in the simulator, and compare.

For every saved checkpoint (world model + actor + value function) this script
  1. plays a few real episodes with the checkpoint's own policy and keeps the latent state,
     the action and the reward at every step;
  2. computes what each visited state was really worth (the discounted sum of the rewards
     that followed);
  3. asks the agent what it believed at the same states:
       - the value function,
       - the lambda-return of a short imagined rollout, exactly as in training,
       - a long imagined rollout that uses the model and the policy only (no value function);
  4. replays the real actions inside the model (open loop) and compares the predicted rewards
     with the real ones;
  5. records signals the agent could compute on its own, without the simulator: whether the
     belief is above the largest possible value, how inconsistent the value function is along
     an imagined rollout, how much repeated rollouts disagree, the model's own stated
     uncertainty, and how surprised the model is by its own decoded images.

Nothing is trained. The model classes are taken from the training script at run time (it is
not part of this repository), so the architecture is exactly the one that was trained.

Usage:
    python scripts/dream_vs_real.py --train-script path/to/train.py --runs-root path/to/runs \
        --out path/to/out [--episodes 8] [--shard 0 --shards 3] [--only RUN ...] [--limit N]

Writes, per checkpoint, <out>/<run>@<episodes>.npz (per-state arrays) and .json (summary).
A checkpoint whose .json exists is skipped, so the same command continues an interrupted job.
"""
import argparse
import ast
import glob
import json
import os
import re
import time
import zlib
from pathlib import Path

import numpy as np
import torch
import torch.distributions as td
import torch.nn as nn
import torch.nn.functional as F

CLASSES = ("DMCEnv", "Encoder", "Decoder", "MLP", "RSSM", "WorldModel", "Actor")
LONG = 200          # steps of the long imagined rollout (model + policy only)
OPEN = 50           # steps of the open-loop replay of real actions
SAMPLES = 4         # repeated rollouts, for the disagreement signal
TAIL = 50           # steps used to estimate the reward rate beyond the end of a rollout
ENV_SEED0 = 2000    # evaluation in the repository uses seeds 1000-1009; these are different
# Runs trained with a non-default initial action noise read it from the environment.
RAW_INIT_STD = {"initstd5": "4.9933"}


def load_classes(script, device):
    """Execute only the class definitions of the training script."""
    from dm_control import suite
    tree = ast.parse(Path(script).read_text())
    nodes = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name in CLASSES]
    missing = set(CLASSES) - {n.name for n in nodes}
    if missing:
        raise SystemExit(f"classes not found in {script}: {sorted(missing)}")
    ns = {"os": os, "torch": torch, "nn": nn, "F": F, "td": td, "np": np, "DEVICE": device, "suite": suite}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(script), "exec"), ns)
    return ns


def lambda_returns(rewards, values, gamma, lam):
    """Same recursion as in training. rewards, values: (H+1, N) -> (H, N)."""
    ret = values[-1]
    out = []
    for t in reversed(range(rewards.shape[0] - 1)):
        ret = rewards[t + 1] + gamma * ((1 - lam) * values[t + 1] + lam * ret)
        out.append(ret)
    return torch.stack(out[::-1])


@torch.no_grad()
def play(env, model, actor, device):
    """One real episode with the sampled policy (no extra exploration noise): the policy the
    value function describes. Returns latent states (T, F), actions (T, A), rewards (T,),
    where rewards[t] is the reward that followed actions[t]."""
    img = env.reset()
    h, z = model.rssm.initial(1)
    prev_a = torch.zeros(1, env.action_dim, device=device)
    hs, zs, acts, rews = [], [], [], []
    done = False
    while not done:
        x = torch.as_tensor(np.ascontiguousarray(img), device=device).float().div(255).sub(0.5).permute(2, 0, 1)[None, None]
        h, z, _, _ = model.rssm.obs_step(h, z, prev_a, model.encoder(x)[:, 0])
        a = actor(torch.cat([h, z], -1), deterministic=False)
        img, r, done = env.step(a[0].cpu().numpy().astype(np.float32))
        hs.append(h[0]); zs.append(z[0]); acts.append(a[0]); rews.append(r)
        prev_a = a
    return torch.stack(hs), torch.stack(zs), torch.stack(acts), torch.tensor(rews, device=device, dtype=torch.float32)


def real_value(rews, gamma):
    """Discounted return that really followed each step. The episode stops at a time limit the
    agent does not know about, so the part beyond the end is filled in with the reward rate of
    the last TAIL steps. Returns (with the fill-in, without it)."""
    T = len(rews)
    plain = np.zeros(T)
    acc = 0.0
    for t in reversed(range(T)):
        acc = rews[t] + gamma * acc
        plain[t] = acc
    rate = rews[-TAIL:].mean()
    filled = plain + gamma ** (T - np.arange(T)) * rate / (1 - gamma)
    return filled, plain


@torch.no_grad()
def imagine(model, actor, value, h, z, steps):
    """Closed-loop rollout with the policy. Returns states (steps+1, N, F), the model's stated
    uncertainty per step (steps, N), predicted rewards and values (steps+1, N)."""
    feats, pstd = [torch.cat([h, z], -1)], []
    for _ in range(steps):
        a = actor(feats[-1])
        h, z, _, ps = model.rssm.img_step(h, z, a)
        feats.append(torch.cat([h, z], -1)); pstd.append(ps.mean(-1))
    feats = torch.stack(feats)
    return feats, torch.stack(pstd), model.reward(feats).squeeze(-1), value(feats).squeeze(-1)


@torch.no_grad()
def reencode_surprise(model, feats, deter):
    """Decode imagined states to images, encode the images again, and measure how far the
    resulting posterior is from the prior it came from (KL, summed over the latent). feats (H, N, F)."""
    f = feats.permute(1, 0, 2).contiguous()                     # (N, H, F)
    e = model.encoder(model.decoder(f))                          # (N, H, E)
    hk = f[..., :deter]
    pm, ps = model.rssm._stats(model.rssm.prior_net(hk))
    qm, qs = model.rssm._stats(model.rssm.post_net(torch.cat([hk, e], -1)))
    return td.kl_divergence(td.Normal(qm, qs), td.Normal(pm, ps)).sum(-1).mean(1)   # (N,)


@torch.no_grad()
def evaluate_checkpoint(path, cfg, ns, device, episodes, seed):
    C, AC = cfg["cfg"], cfg["ac"]
    gamma, lam, H = AC["gamma"], AC["lam"], AC["horizon"]
    torch.manual_seed(seed); np.random.seed(seed)
    env0 = ns["DMCEnv"](C["domain"], C["task"], seed=ENV_SEED0)
    feat_dim = C["deter"] + C["stoch"]
    model = ns["WorldModel"](env0.action_dim, C).to(device)
    actor = ns["Actor"](feat_dim, env0.action_dim).to(device)
    value = ns["MLP"](feat_dim, 1, hidden=400, layers=3).to(device)
    ck = torch.load(path, map_location=device)
    model.load_state_dict(ck["model"]); actor.load_state_dict(ck["actor"]); value.load_state_dict(ck["value"])
    model.eval(); actor.eval(); value.eval()

    keys = ("reward", "real_value", "real_value_plain", "value", "lam0", "lam_mean", "dream", "dream_std",
            "td_gap", "prior_std", "reencode_kl", "open_err", "open_std")
    per = {k: [] for k in keys}
    open_signed = np.zeros(OPEN); open_abs = np.zeros(OPEN); open_n = 0
    returns = []
    disc_long = gamma ** torch.arange(LONG, device=device, dtype=torch.float32)
    disc_open = gamma ** torch.arange(OPEN, device=device, dtype=torch.float32)

    for i in range(episodes):
        env = env0 if i == 0 else ns["DMCEnv"](C["domain"], C["task"], seed=ENV_SEED0 + i)
        h, z, acts, rews = play(env, model, actor, device)
        T = len(rews)
        r_np = rews.cpu().numpy().astype(np.float64)
        filled, plain = real_value(r_np, gamma)
        returns.append(float(r_np.sum()))

        # Belief as in training: H imagined steps, bootstrapped with the value function.
        feats, pstd, rew, val = imagine(model, actor, value, h, z, H)
        lr = lambda_returns(rew, val, gamma, lam)
        td_gap = (val[:-1] - (rew[1:] + gamma * val[1:])).abs().mean(0)
        kl = reencode_surprise(model, feats[1:], C["deter"])

        # Long rollouts with the model and the policy only; the value function is not used.
        dreams = []
        for _ in range(SAMPLES):
            _, _, rew_l, _ = imagine(model, actor, value, h, z, LONG)
            dreams.append((disc_long[:, None] * rew_l[1:]).sum(0) + gamma ** LONG * rew_l[-TAIL:].mean(0) / (1 - gamma))
        dreams = torch.stack(dreams)

        # Open loop: the real actions replayed inside the model from each real state.
        n = T - OPEN + 1
        idx = torch.arange(n, device=device)[:, None] + torch.arange(OPEN, device=device)[None]
        a_win, r_win = acts[idx], rews[idx]                                   # (n, OPEN, A), (n, OPEN)
        sums = []
        err_mean = torch.zeros(n, OPEN, device=device)
        for _ in range(SAMPLES):
            hs, zs = model.rssm.imagine_open_loop(h[:n], z[:n], a_win)
            pred = model.reward(torch.cat([hs, zs], -1)).squeeze(-1)
            err_mean += (pred - r_win) / SAMPLES
            sums.append((disc_open * pred).sum(1))
        sums = torch.stack(sums)
        open_signed += err_mean.sum(0).cpu().numpy(); open_abs += err_mean.abs().sum(0).cpu().numpy(); open_n += n
        pad = lambda x: np.concatenate([x.cpu().numpy(), np.full(T - n, np.nan)])

        vals = dict(reward=r_np, real_value=filled, real_value_plain=plain, value=val[0], lam0=lr[0], lam_mean=lr.mean(0),
                    dream=dreams.mean(0), dream_std=dreams.std(0), td_gap=td_gap, prior_std=pstd.mean(0), reencode_kl=kl,
                    open_err=pad((disc_open * err_mean).sum(1)), open_std=pad(sums.std(0)))
        for k, v in vals.items():
            per[k].append(np.asarray(v.cpu().numpy() if torch.is_tensor(v) else v, dtype=np.float32))

    arrays = {k: np.stack(v) for k, v in per.items()}
    arrays["open_signed_by_step"] = (open_signed / open_n).astype(np.float32)
    arrays["open_abs_by_step"] = (open_abs / open_n).astype(np.float32)
    bound = 2.0 / (1 - gamma)                      # action repeat 2, reward per simulator step at most 1
    early = slice(0, arrays["reward"].shape[1] - 150)    # states far enough from the time limit
    m = lambda k: float(arrays[k][:, early].mean())
    summary = dict(
        episodes_done=int(ck.get("episodes_done", -1)), task=f"{C['domain']}-{C['task']}", horizon=H,
        train_seed=C["seed"], eval_episodes=episodes, bound=bound,
        real_return_mean=float(np.mean(returns)), real_return_std=float(np.std(returns)),
        real_value=m("real_value"), value=m("value"), lam0=m("lam0"), lam_mean=m("lam_mean"), dream=m("dream"),
        value_median=float(np.median(arrays["value"][:, early])),
        frac_value_above_bound=float((arrays["value"][:, early] > bound).mean()),
        frac_lam_above_bound=float((arrays["lam0"][:, early] > bound).mean()),
        td_gap=m("td_gap"), prior_std=m("prior_std"), reencode_kl=m("reencode_kl"), dream_std=m("dream_std"),
        open_signed_step=[float(arrays["open_signed_by_step"][s - 1]) for s in (1, 5, 15, 30, 50)],
        open_abs_step=[float(arrays["open_abs_by_step"][s - 1]) for s in (1, 5, 15, 30, 50)],
    )
    return arrays, summary


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--train-script", type=Path, required=True)
    p.add_argument("--runs-root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--episodes", type=int, default=8)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--only", nargs="*", help="run names to include (default: all)")
    p.add_argument("--limit", type=int, default=0, help="stop after this many checkpoints (0 = no limit)")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ns = load_classes(args.train_script, device)
    args.out.mkdir(parents=True, exist_ok=True)

    jobs = []
    for path in sorted(glob.glob(str(args.runs_root / "*" / "checkpoints" / "dreamer_full_ep*.pt"))):
        run = Path(path).parts[-3]
        cfg_path = Path(path).parents[1] / "logs" / "run_config.json"
        if run.startswith("smoke") or not cfg_path.exists() or (args.only and run not in args.only):
            continue
        cfg = json.loads(cfg_path.read_text())
        if cfg.get("no_value"):
            continue
        ep = int(re.search(r"ep(\d+)\.pt$", path).group(1))
        jobs.append((run, ep, path, cfg))
    # Shard by a hash of the name, so the split does not change when checkpoints are added.
    jobs = [j for j in jobs if zlib.crc32(f"{j[0]}@{j[1]}".encode()) % args.shards == args.shard]
    print(f"device {device} | {len(jobs)} checkpoints in shard {args.shard} of {args.shards}", flush=True)

    done = 0
    for run, ep, path, cfg in jobs:
        label = f"{run}@{ep}"
        if (args.out / f"{label}.json").exists():
            continue
        for key, raw in RAW_INIT_STD.items():
            if key in run:
                os.environ["ACTOR_RAW_INIT_STD"] = raw
                break
        else:
            os.environ.pop("ACTOR_RAW_INIT_STD", None)
        t0 = time.time()
        arrays, summary = evaluate_checkpoint(path, cfg, ns, device, args.episodes, args.seed)
        summary = dict(run=run, checkpoint_episode=ep, **summary, seconds=round(time.time() - t0, 1))
        np.savez_compressed(args.out / f"{label}.tmp.npz", **arrays)
        os.replace(args.out / f"{label}.tmp.npz", args.out / f"{label}.npz")
        (args.out / f"{label}.json").write_text(json.dumps(summary, indent=1))
        print(f"{label:34s} return {summary['real_return_mean']:7.1f} | real value {summary['real_value']:7.1f} | "
              f"value {summary['value']:10.4g} | lambda {summary['lam0']:10.4g} | dream {summary['dream']:7.1f} | "
              f"{summary['seconds']:.0f}s", flush=True)
        done += 1
        if args.limit and done >= args.limit:
            break
    print(f"finished {done} checkpoints", flush=True)


if __name__ == "__main__":
    main()
