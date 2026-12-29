"""Turn the output of dream_vs_real.py into one table and the data file of the page.

    python scripts/dream_vs_real_report.py

Reads  results/dream_vs_real/raw/<run>@<episode>.{json,npz}
       results/dream_vs_real/onset_logs/<run>.csv  training logs of the two short "onset" runs
Writes results/dream_vs_real/dream_vs_real.csv   one row per checkpoint saved at 300 episodes or later
       results/dream_vs_real/onset.csv           one row per checkpoint of the first 50 episodes
       docs/dream_vs_real/data.js                what docs/dream_vs_real/index.html draws

The checkpoints of the first 50 episodes come from two extra runs made to watch the runaway value
start. They are kept apart: none of the summary numbers of the main table include them.

Needs numpy. Every number is an average over the states of the real episodes that are at least
150 steps away from the time limit, so that the real discounted return is known almost exactly.
"""
import csv
import glob
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "results" / "dream_vs_real" / "raw"
CSV_OUT = ROOT / "results" / "dream_vs_real" / "dream_vs_real.csv"
ONSET_OUT = ROOT / "results" / "dream_vs_real" / "onset.csv"
ONSET_LOGS = ROOT / "results" / "dream_vs_real" / "onset_logs"
JS_OUT = ROOT / "docs" / "dream_vs_real" / "data.js"

KEEP = 350          # states used per episode (500 agent steps, minus the last 150)
STRIDE = 5          # the page shows every 5th step of the first real episode
LOW_SCORE = {"cartpole-swingup": 120.0, "walker-walk": 90.0}   # same limits as imagination_gap.py
MAIN_FROM = 300     # checkpoints saved earlier than this belong to the onset runs


def sig(x, n=4):
    """Round to n significant digits so the data file stays small."""
    x = float(x)
    return 0.0 if x == 0 or not np.isfinite(x) else float(f"{x:.{n}g}")


def spearman(a, b):
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    return float(np.corrcoef(ra, rb)[0, 1])


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def alarm_episode(run, bound=200.0):
    """First training episode at which the logged imagined return has been above the bound twice in a row."""
    with (ONSET_LOGS / f"{run}.csv").open() as f:
        imag = [float(r["imag_return"]) for r in csv.DictReader(f) if r["kind"] == "train"]
    return next((i + 1 for i in range(1, len(imag)) if imag[i] > bound and imag[i - 1] > bound), None)


def main():
    rows, onset, series, open_abs, open_signed = [], [], {}, {}, {}
    for path in sorted(glob.glob(str(RAW / "*.json"))):
        s = json.loads(Path(path).read_text())
        d = np.load(path[:-5] + ".npz")
        E = slice(0, KEEP)
        real, value, dream = d["real_value"][:, E], d["value"][:, E], d["dream"][:, E]
        gap_ep = (value - real).mean(1)          # one number per real episode
        dgap_ep = (dream - real).mean(1)
        n = len(gap_ep)
        label = f"{s['run']}@{s['checkpoint_episode']}"
        if s["value"] > 2 * s["bound"]:
            regime = "runaway"
        elif s["real_return_mean"] < LOW_SCORE[s["task"]]:
            regime = "not_learning"
        else:
            regime = "learning"
        row = dict(
            checkpoint=label, run=s["run"], episode=s["checkpoint_episode"], task=s["task"], horizon=s["horizon"],
            train_seed=s["train_seed"], regime=regime, real_episodes=n,
            real_return=sig(s["real_return_mean"]), real_value=sig(real.mean()),
            value=sig(value.mean()), lambda_return=sig(d["lam0"][:, E].mean()), dream=sig(dream.mean()),
            value_gap=sig(gap_ep.mean()), value_gap_se=sig(gap_ep.std(ddof=1) / np.sqrt(n)),
            dream_gap=sig(dgap_ep.mean()), dream_gap_se=sig(dgap_ep.std(ddof=1) / np.sqrt(n)),
            share_of_states_above_bound=sig(s["frac_value_above_bound"]),
            sig_value_vs_dream=sig(abs(value.mean() - dream.mean())),
            sig_td_gap=sig(d["td_gap"][:, E].mean()),
            sig_dream_spread=sig(d["dream_std"][:, E].mean()),
            sig_reencode_kl=sig(d["reencode_kl"][:, E].mean()),
            sig_prior_std=sig(d["prior_std"][:, E].mean()),
            open_abs_step1=sig(d["open_abs_by_step"][0]), open_abs_step15=sig(d["open_abs_by_step"][14]),
            open_abs_step50=sig(d["open_abs_by_step"][49]),
        )
        if s["checkpoint_episode"] < MAIN_FROM:
            onset.append(row)
            continue
        rows.append(row)
        idx = np.arange(0, KEEP, STRIDE)
        series[label] = dict(step=idx.tolist(), real=[sig(x) for x in d["real_value"][0, idx]],
                             value=[sig(x) for x in d["value"][0, idx]], dream=[sig(x) for x in d["dream"][0, idx]])
        if regime != "runaway":      # a walker that never walks earns about 0, which is trivial to predict
            open_abs.setdefault(s["task"], []).append(d["open_abs_by_step"])
            open_signed.setdefault(s["task"], []).append(d["open_signed_by_step"])

    write_csv(CSV_OUT, rows)
    onset.sort(key=lambda r: (r["horizon"], r["episode"]))
    onset_runs = []
    for run in dict.fromkeys(r["run"] for r in onset):
        cks = [r for r in onset if r["run"] == run]
        onset_runs.append(dict(run=run, task=cks[0]["task"], horizon=cks[0]["horizon"], train_seed=cks[0]["train_seed"],
                               alarm_episode=alarm_episode(run), checkpoints=cks))
    if onset:
        write_csv(ONSET_OUT, onset)

    drift = {}
    for task, a in open_abs.items():
        a, g = np.array(a), np.array(open_signed[task])
        drift[task] = dict(n=len(a), median=[sig(x) for x in np.median(a, 0)],
                           q25=[sig(x) for x in np.percentile(a, 25, 0)], q75=[sig(x) for x in np.percentile(a, 75, 0)],
                           signed=[sig(x) for x in np.median(g, 0)])
    data = dict(bound=200, keep=KEEP, checkpoints=rows, series=series, drift=drift, onset=onset_runs)
    JS_OUT.parent.mkdir(parents=True, exist_ok=True)
    JS_OUT.write_text("window.DVR_DATA = " + json.dumps(data, separators=(",", ":")) + ";\n")

    # The numbers quoted on the page and in the README.
    ok = [r for r in rows if r["regime"] != "runaway"]
    q = np.array([r["value"] / r["real_value"] for r in ok])
    qd = np.array([r["dream"] / r["real_value"] for r in ok])
    print(f"{len(rows)} checkpoints from {len({r['run'] for r in rows})} runs; {len(ok)} without runaway value")
    print(f"value / real: median {np.median(q):.3f}, range {q.min():.2f}-{q.max():.2f}, "
          f"within 20%: {int(((q >= 0.8) & (q <= 1.2)).sum())}, within 10%: {int(((q >= 0.9) & (q <= 1.1)).sum())}")
    print(f"dream / real: median {np.median(qd):.3f}, range {qd.min():.2f}-{qd.max():.2f}, "
          f"within 20%: {int(((qd >= 0.8) & (qd <= 1.2)).sum())}, within 10%: {int(((qd >= 0.9) & (qd <= 1.1)).sum())}")
    over = sum(r["value_gap"] > 2 * r["value_gap_se"] for r in ok)
    under = sum(r["value_gap"] < -2 * r["value_gap_se"] for r in ok)
    print(f"value gap beyond 2 standard errors: {over} above reality, {under} below, {len(ok) - over - under} neither")
    for ep in sorted({r["episode"] for r in ok}):
        s = [r for r in ok if r["episode"] == ep]
        print(f"  episode {ep}: {len(s)} checkpoints, mean |value - real| / real = "
              f"{np.mean([abs(r['value_gap']) / r['real_value'] for r in s]):.3f}")
    for r in rows:
        if r["regime"] == "runaway":
            print(f"runaway {r['checkpoint']}: real {r['real_value']}, value {r['value']:.4g}, dream {r['dream']}, "
                  f"states above the bound {r['share_of_states_above_bound']:.0%}")
    print("rank correlation over the checkpoints without runaway value (signal against the size of the gap):")
    for k in ("sig_value_vs_dream", "sig_td_gap", "sig_dream_spread", "sig_reencode_kl", "sig_prior_std"):
        x = np.array([r[k] for r in ok])
        print(f"  {k:20s} value gap {spearman(x, np.abs([r['value_gap'] for r in ok])):+.2f}   "
              f"dream gap {spearman(x, np.abs([r['dream_gap'] for r in ok])):+.2f}")
    for task, v in drift.items():
        m = v["median"]
        print(f"open loop, {task} ({v['n']} checkpoints): reward error after 1 / 5 / 15 / 30 / 50 steps = "
              f"{m[0]:.3f} / {m[4]:.3f} / {m[14]:.3f} / {m[29]:.3f} / {m[49]:.3f}")
    for o in onset_runs:
        print(f"onset {o['run']} (horizon {o['horizon']}): ceiling alarm at episode {o['alarm_episode']}")
        for r in o["checkpoints"]:
            print(f"  episode {r['episode']:3d}: score {r['real_return']:6.1f} | real {r['real_value']:6.2f} | value {r['value']:10.4g} | "
                  f"dream {r['dream']:6.2f} | above bound {r['share_of_states_above_bound']:.0%} | td gap {r['sig_td_gap']:.3g}")
    print(f"wrote {CSV_OUT.relative_to(ROOT)} and {JS_OUT.relative_to(ROOT)} ({JS_OUT.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
