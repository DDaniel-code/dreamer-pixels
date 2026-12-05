"""Actor-gradient diagnosis for saved Dreamer checkpoints (CPU, no training).

For one checkpoint it repeats the actor part of a training step on real replay sequences and measures

  * where the actor's output sits (raw mean, squashed mean, action, fraction at the bound);
  * the gradient of the actor loss with respect to the imagined actions (what the world model and the
    value function "ask for") and with respect to the actor's raw mean output (what reaches the actor);
  * the local factor between the two, da/d(raw mean) = (1 - a^2) * (1 - tanh^2(raw mean / 5));
  * the size of the actor's parameter gradient, and the step Adam would take given the optimizer
    state stored in the checkpoint;
  * the imagined return of the actor against constant actions -1, 0, +1 and uniform random actions
    from the same start states.

Usage:
  python actor_gradient_diagnosis.py <training_script.py> <checkpoint.pt> <episode_dir> <agent_episodes>
         [--aug] [--horizon 15] [--seeds 3] [--out result.json]

The model classes are read from the training script (only the class and function definitions are
executed, not the script itself).
"""
import argparse, ast, json, os, sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributions as td

WANTED = {"Encoder", "Decoder", "MLP", "RSSM", "WorldModel", "Actor", "lambda_returns", "random_shift"}


def load_definitions(script):
    """Execute only the CFG assignment and the wanted class/function definitions of the training script."""
    tree = ast.parse(open(script).read())
    keep = []
    for node in tree.body:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in WANTED:
            keep.append(node)
        elif isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "CFG" for t in node.targets):
            keep.append(node)
    ns = dict(torch=torch, nn=nn, F=F, td=td, np=np, os=os, DEVICE=torch.device("cpu"))
    exec(compile(ast.Module(body=keep, type_ignores=[]), script, "exec"), ns)
    missing = WANTED - set(ns)
    assert not missing, f"not found in {script}: {missing}"
    return ns


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("script"); ap.add_argument("checkpoint"); ap.add_argument("episode_dir")
    ap.add_argument("agent_episodes", type=int, help="agent episodes done at this checkpoint (300, 600, 1000)")
    ap.add_argument("--aug", action="store_true", help="the run trained with random-shift augmentation")
    ap.add_argument("--horizon", type=int, default=15)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--episodes_used", type=int, default=8)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    ns = load_definitions(args.script)
    CFG = ns["CFG"]
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    assert ck["episodes_done"] == args.agent_episodes, (ck["episodes_done"], args.agent_episodes)
    feat_dim = CFG["deter"] + CFG["stoch"]
    model = ns["WorldModel"](1, CFG); model.load_state_dict(ck["model"])
    actor = ns["Actor"](feat_dim, 1); actor.load_state_dict(ck["actor"])
    value = ns["MLP"](feat_dim, 1, hidden=400, layers=3); value.load_state_dict(ck["value"])
    for p in list(model.parameters()) + list(value.parameters()):
        p.requires_grad_(False)

    # Replay: episodes spread evenly over the buffer as it was at this checkpoint (20 random + agent episodes).
    idx = [int(round(x)) for x in np.linspace(0, 19 + args.agent_episodes, args.episodes_used)]
    eps = []
    for i in idx:
        with np.load(os.path.join(args.episode_dir, f"ep_{i:04d}.npz")) as z:
            eps.append({k: z[k] for k in z.files})

    gamma, lam, H = 0.99, 0.95, args.horizon
    rows = []
    for seed in range(args.seeds):
        np.random.seed(seed); torch.manual_seed(seed)
        B, T = CFG["batch_size"], CFG["seq_len"]
        imgs, acts = [], []
        for _ in range(B):
            ep = eps[np.random.randint(len(eps))]
            s = np.random.randint(0, len(ep["reward"]) - T + 1)
            imgs.append(ep["image"][s:s + T]); acts.append(ep["action"][s:s + T])
        imgs = (torch.as_tensor(np.stack(imgs)).float() / 255.0 - 0.5).permute(0, 1, 4, 2, 3).contiguous()
        if args.aug:
            imgs = ns["random_shift"](imgs)
        acts = torch.as_tensor(np.stack(acts))
        with torch.no_grad():
            h, z, _, _ = model.rssm.observe(model.encoder(imgs), acts)
        h0 = h.reshape(-1, CFG["deter"]); z0 = z.reshape(-1, CFG["stoch"])
        N = h0.shape[0]

        # --- the actor part of train_step, with the actor's forward pass written out so that the
        #     intermediate tensors can be inspected (same formulas as Actor.forward) ---
        hh, zz = h0, z0
        feats = [torch.cat([hh, zz], -1)]
        raw_means, stds, actions = [], [], []
        for _ in range(H):
            raw_mean, raw_std = actor.net(feats[-1].detach()).chunk(2, -1)
            std = F.softplus(raw_std + float(os.environ.get("ACTOR_RAW_INIT_STD", 0.54))) + 1e-4
            a = torch.tanh(5 * torch.tanh(raw_mean / 5) + std * torch.randn_like(std))
            raw_mean.retain_grad(); a.retain_grad()
            hh, zz, _, _ = model.rssm.img_step(hh, zz, a)
            feats.append(torch.cat([hh, zz], -1))
            raw_means.append(raw_mean); stds.append(std); actions.append(a)
        feats = torch.stack(feats)
        im_rewards = model.reward(feats).squeeze(-1)
        im_values = value(feats).squeeze(-1)
        returns = ns["lambda_returns"](im_rewards, im_values, gamma, lam)
        discount = (gamma ** torch.arange(H)).unsqueeze(1)
        actor_loss = -(discount * returns).mean()
        actor.zero_grad(set_to_none=True)
        actor_loss.backward()

        scale = H * N   # the loss is a mean over H*N terms; report gradients per imagined step
        raw = torch.stack(raw_means).detach().squeeze(-1)                 # (H, N)
        act = torch.stack(actions).detach().squeeze(-1)
        std = torch.stack(stds).detach().squeeze(-1)
        g_a = torch.stack([a.grad for a in actions]).squeeze(-1) * scale
        g_raw = torch.stack([m.grad for m in raw_means]).squeeze(-1) * scale
        det_action = torch.tanh(5 * torch.tanh(raw / 5))                  # the action used at evaluation
        side = torch.sign(det_action)
        factor = (1 - act ** 2) * (1 - torch.tanh(raw / 5) ** 2)          # da / d(raw mean)
        factor_det = (1 - det_action ** 2) * (1 - torch.tanh(raw / 5) ** 2)
        # Gradient descent changes a by -g_a: positive "outward" means it pushes further into the bound.
        outward_a = (-g_a * side)
        pg = torch.cat([p.grad.reshape(-1) for p in actor.parameters()])

        # Step Adam would take with the optimizer state saved in the checkpoint (bias correction ~1 by now).
        st = ck["actor_opt"]["state"]; lr = ck["actor_opt"]["param_groups"][0]["lr"]
        adam_eps = ck["actor_opt"]["param_groups"][0]["eps"]
        m = torch.cat([s["exp_avg"].reshape(-1) for s in st.values()])
        v = torch.cat([s["exp_avg_sq"].reshape(-1) for s in st.values()])
        adam_step = lr * m.abs() / (v.sqrt() + adam_eps)

        # Imagined return of fixed action sequences from the same start states (no gradient).
        def imagined(policy):
            with torch.no_grad():
                hh, zz = h0, z0; fs = [torch.cat([hh, zz], -1)]
                for _ in range(H):
                    hh, zz, _, _ = model.rssm.img_step(hh, zz, policy(fs[-1]))
                    fs.append(torch.cat([hh, zz], -1))
                fs = torch.stack(fs)
                ret = ns["lambda_returns"](model.reward(fs).squeeze(-1), value(fs).squeeze(-1), gamma, lam)
                return float((discount * ret).sum(0).mean()), float(model.reward(fs).squeeze(-1)[1:].mean())
        const = lambda c: (lambda f: torch.full((f.shape[0], 1), float(c)))
        alt = {"actor": imagined(lambda f: actor(f)), "minus1": imagined(const(-1)), "zero": imagined(const(0)),
               "plus1": imagined(const(1)), "uniform": imagined(lambda f: torch.rand(f.shape[0], 1) * 2 - 1)}

        rows.append(dict(
            raw_mean_abs=float(raw.abs().mean()), raw_mean_mean=float(raw.mean()),
            det_action_mean=float(det_action.mean()), det_action_abs=float(det_action.abs().mean()),
            frac_det_action_beyond_0p99=float((det_action.abs() > 0.99).float().mean()),
            policy_std=float(std.mean()),
            factor_median=float(factor.median()), factor_mean=float(factor.mean()),
            factor_det_median=float(factor_det.median()),
            grad_action_abs=float(g_a.abs().mean()), grad_raw_mean_abs=float(g_raw.abs().mean()),
            outward_fraction=float((outward_a > 0).float().mean()), outward_mean=float(outward_a.mean()),
            actor_param_grad_norm=float(pg.norm()), actor_param_grad_abs_median=float(pg.abs().median()),
            frac_params_grad_below_adam_eps=float((pg.abs() < adam_eps).float().mean()),
            adam_step_over_lr_median=float((adam_step / lr).median()), adam_step_over_lr_mean=float((adam_step / lr).mean()),
            saved_grad_rms=float(v.sqrt().mean()),
            imag_return_sum={k: x[0] for k, x in alt.items()}, imag_reward_mean={k: x[1] for k, x in alt.items()},
        ))

    def avg(key):
        vals = [r[key] for r in rows]
        if isinstance(vals[0], dict):
            return {k: float(np.mean([v[k] for v in vals])) for k in vals[0]}
        return float(np.mean(vals))
    out = dict(checkpoint=os.path.basename(args.checkpoint), agent_episodes=args.agent_episodes, aug=args.aug,
               horizon=H, start_states=N, noise_seeds=args.seeds, episodes_used=idx,
               **{k: avg(k) for k in rows[0]})
    print(json.dumps(out, indent=1))
    if args.out:
        json.dump(out, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
