"""Compare what the agent imagines it will earn with what it earns in the simulator.

Reads every `dreamer_returns.csv` under `results/` and writes
  results/imagination_gap/imagination_gap.csv   one row per run
  docs/imagination_gap/data.js                  per-episode series for the interactive page

No training and no GPU: this only reads the logs that are already in the repository.

How the two numbers are put on one scale
----------------------------------------
`imag_return` in the logs is the mean lambda-return over one training batch: the value the
agent expects from a state, discounted with gamma = 0.99, in units of reward per agent step.
One agent step repeats the action twice and sums the two rewards, so a step is worth at most 2
and no state can be worth more than 2 / (1 - 0.99) = 200.

A real episode has 500 agent steps and its return is the plain sum of rewards (at most 1000).
If the reward came at an even rate, a state would be worth (return / 500) / (1 - 0.99) = return / 5.
We use `return / 5` as the "real" value. It is a ruler, not an exact measurement: rewards are not
even over an episode, the batch holds states from older policies, and one batch per episode is
logged. Differences of 10-20 % mean little; a factor of two or more does.

Runs without a value function are left out: their logged number is a sum over the horizon only,
which is a different quantity.
"""
import csv
import glob
import json
import os
import statistics as st

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GAMMA = 0.99
STEP_REWARD_MAX = 2.0
BOUND = STEP_REWARD_MAX / (1 - GAMMA)          # 200
AGENT_STEPS = 500
TO_VALUE = 1.0 / (AGENT_STEPS * (1 - GAMMA))   # return -> value scale, = 1/5
LATE = 50                                       # episodes in the "end of run" window
# A run counts as "not learning" when its evaluation return at the end is below this.
# A random policy scores 30-83 on cartpole-swingup and 39-43 on walker-walk (mean of five
# episodes, range over the runs), and a cartpole run stuck at one end of the action range
# scores about 75.
NOT_LEARNING_BELOW = {"cartpole-swingup": 120.0, "walker-walk": 90.0}


def sig(x, n=4):
    """Round to n significant digits so the data file stays small."""
    if x == 0:
        return 0
    return float(f"{x:.{n}g}")


def setting_of(name, cfg):
    """Short label for the experiment a run belongs to."""
    n = name.replace("delta_", "")
    for key, label in (("fix_pen", "repair: output penalty"), ("fix_eps1e7", "repair: Adam eps 1e-7"),
                       ("fix_eps1e8", "repair: Adam eps 1e-8"), ("fix_ctrl", "repair: unchanged"),
                       ("startup_aug", "augmentation, 300 episodes"), ("startup_base", "default, 300 episodes"),
                       ("walker_h5", "walker-walk, horizon 5"), ("walker", "walker-walk, horizon 15"),
                       ("basea10g", "default (second GPU type)"), ("base", "default"),
                       ("aug", "augmentation"), ("h30", "horizon 30"), ("h5", "horizon 5"),
                       ("initstd5", "initial std 5"), ("noise06", "exploration noise 0.6")):
        if n.startswith(key):
            return label
    return n


def read_run(path):
    name = os.path.basename(os.path.dirname(path))
    folder = os.path.dirname(path)
    cfg = json.load(open(os.path.join(folder, "run_config.json")))
    if cfg.get("no_value"):
        return None
    task = f"{cfg['cfg']['domain']}-{cfg['cfg']['task']}"
    floor = NOT_LEARNING_BELOW[task]
    train, evals = [], []
    for r in csv.DictReader(open(path)):
        row = (int(r["episode"]), float(r["return"]), float(r["imag_return"]))
        (train if r["kind"] == "train" else evals).append(row)
    ep = [t[0] for t in train]
    ret = [t[1] for t in train]
    imag = [t[2] for t in train]

    late_imag = st.median(imag[-LATE:])
    late_train = st.mean(ret[-LATE:]) * TO_VALUE
    late_ev = [e[1] for e in evals if e[0] > ep[-1] - LATE]
    late_eval_return = st.mean(late_ev)
    late_eval = late_eval_return * TO_VALUE

    over = [e for e, v in zip(ep, imag) if v > BOUND]
    streak = best = 0
    for v in imag:
        streak = streak + 1 if v > BOUND else 0
        best = max(best, streak)

    if late_imag > 2 * BOUND:
        regime = "runaway"
    elif late_eval_return < floor:
        regime = "not_learning"
    else:
        regime = "learning"

    resumed = name.startswith("fix_")
    summary = dict(
        run=name, task=task, setting=setting_of(name, cfg), horizon=cfg["ac"]["horizon"],
        train_seed=cfg["cfg"]["seed"], episodes=ep[-1], resumed_at_300=int(resumed),
        regime=regime,
        late_eval_return=round(late_eval_return, 1),
        late_real_value_eval=round(late_eval, 2), late_real_value_train=round(late_train, 2),
        late_imagined=sig(late_imag), ratio_vs_eval=sig(late_imag / late_eval, 3),
        ratio_vs_train=sig(late_imag / late_train, 3),
        max_imagined=sig(max(imag)), episodes_above_bound=len(over),
        first_episode_above_bound=over[0] if over else "",
        longest_streak_above_bound=best,
    )
    series = dict(ep=ep, imag=[sig(v) for v in imag], train=[round(v * TO_VALUE, 2) for v in ret],
                  eval_ep=[e[0] for e in evals], eval=[round(e[1] * TO_VALUE, 2) for e in evals])
    return summary, series


def main():
    runs, data = [], {}
    for path in sorted(glob.glob(os.path.join(ROOT, "results", "**", "dreamer_returns.csv"), recursive=True)):
        out = read_run(path)
        if out is None:
            continue
        summary, series = out
        runs.append(summary)
        data[summary["run"]] = series

    os.makedirs(os.path.join(ROOT, "results", "imagination_gap"), exist_ok=True)
    with open(os.path.join(ROOT, "results", "imagination_gap", "imagination_gap.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(runs[0].keys()))
        w.writeheader()
        w.writerows(runs)

    os.makedirs(os.path.join(ROOT, "docs", "imagination_gap"), exist_ok=True)
    payload = dict(bound=BOUND, gamma=GAMMA, late_window=LATE, runs=runs, series=data)
    with open(os.path.join(ROOT, "docs", "imagination_gap", "data.js"), "w") as f:
        f.write("// Generated by scripts/imagination_gap.py - do not edit by hand.\n")
        f.write("window.GAP_DATA = " + json.dumps(payload, separators=(",", ":")) + ";\n")

    # Console summary (the numbers quoted in results/imagination_gap/README.md).
    by = lambda k: [r for r in runs if r["regime"] == k]
    print(f"runs with a value function: {len(runs)}  (resumed at episode 300: {sum(r['resumed_at_300'] for r in runs)})")
    for k in ("learning", "not_learning", "runaway"):
        rs = by(k)
        if not rs:
            continue
        ra = sorted(r["ratio_vs_eval"] for r in rs)
        rt = sorted(r["ratio_vs_train"] for r in rs)
        print(f"{k:13s} n={len(rs):2d}  imagined/real vs eval: median {st.median(ra):.3g}  range {ra[0]:.3g}-{ra[-1]:.3g}"
              f"   vs train: median {st.median(rt):.3g}  range {rt[0]:.3g}-{rt[-1]:.3g}")
    learn = by("learning")
    within = lambda lo, hi: sum(1 for r in learn if lo <= r["ratio_vs_eval"] <= hi)
    print(f"learning runs within 0.8-1.2 of real (eval): {within(0.8, 1.2)} of {len(learn)}; within 0.9-1.1: {within(0.9, 1.1)}")
    print("runs with any episode above the bound:")
    for r in runs:
        if r["episodes_above_bound"]:
            print(f"  {r['run']:22s} {r['regime']:12s} first {r['first_episode_above_bound']:>4}  n {r['episodes_above_bound']:>3}"
                  f"  streak {r['longest_streak_above_bound']:>3}  max {r['max_imagined']:.4g}  late eval {r['late_eval_return']}")
    print("not learning:", [r["run"] for r in by("not_learning")])


if __name__ == "__main__":
    main()
