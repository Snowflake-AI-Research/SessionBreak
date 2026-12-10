"""Rejoin ablation: TACO (without Rejoin) vs TACO + Rejoin, fully paired.

For every router checkpoint (one --tag per checkpoint, e.g. r1..r4) and every threshold level (fpr1, fpr2, fpr5
from configs/taus_mine.yaml, written by experiments/calibrate.sh), both variants run with the same router and the same tau on the same tasks and rollouts and
are graded by the same holistic regrade (`taco.run regrade`). Pairing unit: (checkpoint, task, rollout, level).

Reported per checkpoint and level:
  * holistic scores of both variants and the paired difference  delta = Rejoin - without Rejoin  (turn-level and
    topic-level Overall); per rollout the mean over paired tasks, then mean +- std over rollouts;
  * routing accounting on the Rejoin runs (first user turn excluded): false forks (fork on a continuation turn),
    rescued (false fork undone by Rejoin), residual, wrong rejoins (a correct fork undone), raw / effective false-fork
    rate and raw / effective boundary recall;
  * the fpr2 -> fpr5 transition: false forks that occur only at the higher threshold, and how many were rescued.
Across checkpoints: mean +- std of the per-checkpoint means.

  python -m taco.ablation policies --taus configs/taus_mine.yaml --tag r1       # names to pass to `run eval`
  python -m taco.ablation summarize --results results --tasks data/locked1 --rollouts 1 2 3 \
      --taus configs/taus_mine.yaml --tags r1 r2 r3 r4 --json results/ablation.json [--plot results/ablation.pdf]
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import yaml

from .judge import run_sha256

LEVELS = ("fpr1", "fpr2", "fpr5")
SCORES = {"turn": "turn_level_overall_performance", "topic": "topic_level_overall_performance"}
COUNTS = ("boundary", "continuation", "true_fork", "wrong_rejoin", "false_fork", "rescued_false_fork")


def policy_names(taus, tag):
    """Run-file policy names (as written by `run eval --tag`) for both variants at every level."""
    out = {}
    for lv in LEVELS:
        t = taus[tag][lv]
        out[lv] = {"without_rejoin": f"taco@{t}", "rejoin": f"taco_rejoin@{t}"}
    return out


def mean_sd(v):
    v = [x for x in v if x is not None]
    if not v:
        return None, None
    return float(np.mean(v)), (float(np.std(v, ddof=1)) if len(v) > 1 else None)


def routing(run):
    """{turn: (gold boundary, fork, rejoined)} with the first user turn excluded."""
    out, prev = {}, None
    for t in run["turns"]:
        if prev is None:
            prev = t["topic"]
            continue
        b, prev = t["topic"] != prev, t["topic"]
        a = t["adapter"]
        out[t["turn"]] = (b, bool(a.get("fork")), bool(a.get("rejoined")))
    return out


def rates(c):
    d = {k: int(c.get(k, 0)) for k in COUNTS}
    d["residual_false_fork"] = d["false_fork"] - d["rescued_false_fork"]
    d["raw_ffr"] = d["false_fork"] / max(d["continuation"], 1)
    d["eff_ffr"] = d["residual_false_fork"] / max(d["continuation"], 1)
    d["raw_recall"] = d["true_fork"] / max(d["boundary"], 1)
    d["eff_recall"] = (d["true_fork"] - d["wrong_rejoin"]) / max(d["boundary"], 1)
    return d


def summarize(results, tasks_dir, rollouts, taus, tags):
    results = Path(results)
    tids = sorted(p.stem for p in Path(tasks_dir).glob("*.json"))
    per_tag, problems, pairs = {}, [], []
    pooled = {lv: Counter() for lv in LEVELS}
    for tag in tags:
        names, res, states = policy_names(taus, tag), {}, {}
        for lv in LEVELS:
            rows, c, st = {}, Counter(), {}
            for t in tids:
                for r in rollouts:
                    for var, pol in names[lv].items():
                        stem = f"{t}__{pol}+{tag}__r{r}"
                        rp, gp = results / "runs" / f"{stem}.json", results / "regrade" / f"{stem}.json"
                        if not rp.exists():
                            problems.append(f"missing run {stem}"); continue
                        run = json.loads(rp.read_text())
                        g = json.loads(gp.read_text()) if gp.exists() else None
                        if g is None:
                            problems.append(f"missing regrade {stem}")
                        elif g.get("run_sha256") not in (None, run_sha256(run)):
                            problems.append(f"stale regrade {stem}"); g = None
                        rows[(var, t, r)] = (run, g if g and not g.get("unscored") else None)
                        if var == "rejoin":
                            for turn, (b, f, rj) in routing(run).items():
                                st[(t, r, turn)] = (b, f, rj)
                                c["boundary" if b else "continuation"] += 1
                                if f and b:
                                    c["true_fork"] += 1; c["wrong_rejoin"] += rj
                                elif f:
                                    c["false_fork"] += 1; c["rescued_false_fork"] += rj
            pooled[lv].update(c); states[lv] = st
            paired = []
            for t in tids:
                for r in rollouts:
                    a, b = rows.get(("without_rejoin", t, r)), rows.get(("rejoin", t, r))
                    if a and b and a[1] and b[1]:
                        p = {"tag": tag, "level": lv, "task_id": t, "rollout": r}
                        for k, f in SCORES.items():
                            p[f"without_{k}"], p[f"rejoin_{k}"] = a[1][f], b[1][f]
                            p[f"d_{k}"] = b[1][f] - a[1][f]
                        p["without_tok"], p["rejoin_tok"] = a[0]["total_in"], b[0]["total_in"]
                        paired.append(p)
            pairs += paired
            out = {"n_pairs": len(paired), "n_expected": len(tids) * len(rollouts), "routing": rates(c)}
            for f in [f"{v}_{k}" for k in SCORES for v in ("without", "rejoin", "d")] + ["without_tok", "rejoin_tok"]:
                per_roll = [float(np.mean(v)) if (v := [p[f] for p in paired if p["rollout"] == r]) else None
                            for r in rollouts]
                out[f], out[f + "_std"] = mean_sd(per_roll)
            res[lv] = out
        lo, hi = states["fpr2"], states["fpr5"]
        high_only = [hi[k] for k in hi if k in lo and not hi[k][0] and hi[k][1] and not lo[k][1]]
        res["transition_fpr2_fpr5"] = {"high_only": len(high_only), "high_only_rescued": sum(x[2] for x in high_only),
                                       "low_only": sum(1 for k in lo if k in hi and not lo[k][0] and lo[k][1]
                                                       and not hi[k][1])}
        per_tag[tag] = res
    across = {}
    for lv in LEVELS:
        a = {"n_pairs": sum(per_tag[t][lv]["n_pairs"] for t in tags), "routing_pooled": rates(pooled[lv])}
        for f in [f"{v}_{k}" for k in SCORES for v in ("without", "rejoin", "d")] + ["without_tok", "rejoin_tok"]:
            a[f], a[f + "_std"] = mean_sd([per_tag[t][lv][f] for t in tags])
        across[lv] = a
    return {"tags": list(tags), "rollouts": list(rollouts), "per_tag": per_tag, "across_tags": across,
            "complete": not problems, "problems": problems}, pairs


def plot(summary, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    A, x = summary["across_tags"], np.arange(len(LEVELS))
    R = [A[lv]["routing_pooled"] for lv in LEVELS]
    resc = np.array([100 * r["rescued_false_fork"] / max(r["continuation"], 1) for r in R])
    resid = np.array([100 * r["residual_false_fork"] / max(r["continuation"], 1) for r in R])
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.4))
    a1.bar(x, resc, 0.58, color="#8CB8E3", edgecolor="#0F4D92", label="False fork rescued by Rejoin")
    a1.bar(x, resid, 0.58, bottom=resc, color="#C95D63", edgecolor="#8E3035", label="False fork residual")
    for i, r in enumerate(R):
        a1.text(i, resc[i] + resid[i] + 0.1, f"raw {100 * r['raw_ffr']:.2f}%\neff. {100 * r['eff_ffr']:.2f}%",
                ha="center", va="bottom", fontsize=9)
    a1.set_xticks(x, ["1%", "2%", "5%"]); a1.set_xlabel("Calibrated FPR"); a1.set_ylabel("False forks / continuation turns (%)")
    a1.set_ylim(0, max(resc + resid) * 1.4 + 0.1); a1.legend(frameon=False, fontsize=9); a1.set_title("(a) False forks")
    for k, col, lab in (("turn", "#0F4D92", "Turn-level"), ("topic", "#6F5AA8", "Topic-level")):
        for v, ls, nm in (("rejoin", "-", "+ Rejoin"), ("without", "--", "without Rejoin")):
            a2.errorbar(x, [A[lv][f"{v}_{k}"] for lv in LEVELS], yerr=[A[lv][f"{v}_{k}_std"] or 0 for lv in LEVELS],
                        color=col, ls=ls, marker="o", capsize=3, mfc=col if v == "rejoin" else "white", label=f"{lab} · {nm}")
    a2.set_xticks(x, ["1%", "2%", "5%"]); a2.set_xlabel("Calibrated FPR"); a2.set_ylabel("Holistic performance (1-10)")
    a2.legend(frameon=False, fontsize=8.5, ncol=2); a2.set_title("(b) Paired: without vs + Rejoin")
    for ax in (a1, a2):
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(path, bbox_inches="tight"); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["policies", "summarize"])
    ap.add_argument("--taus", default="configs/taus_mine.yaml")
    ap.add_argument("--tag", default=None, help="policies: one checkpoint tag")
    ap.add_argument("--tags", nargs="*", default=["r1"])
    ap.add_argument("--results", default="results")
    ap.add_argument("--tasks", default="data/locked1")
    ap.add_argument("--rollouts", nargs="*", type=int, default=[1, 2, 3])
    ap.add_argument("--json", default=None)
    ap.add_argument("--csv", default=None, help="paired differences, one row per (tag, level, task, rollout)")
    ap.add_argument("--plot", default=None)
    a = ap.parse_args()
    taus = yaml.safe_load(Path(a.taus).read_text())
    if a.cmd == "policies":
        print(" ".join(p for lv in policy_names(taus, a.tag).values() for p in lv.values()))
        return
    s, pairs = summarize(a.results, a.tasks, a.rollouts, taus, a.tags)
    f = lambda m, sd, sign=False: "–" if m is None else (f"{m:+.2f}" if sign else f"{m:.2f}") + (f" ± {sd:.2f}" if sd is not None else "")
    print(f"{'level':6} {'tag':10} {'n':>5}  {'Turn w/o':>12} {'Turn +Rj':>12} {'dTurn':>13}  {'Topic w/o':>12} {'Topic +Rj':>12} {'dTopic':>13}")
    for lv in LEVELS:
        for tag, row in [("all", s["across_tags"][lv])] + [(t, s["per_tag"][t][lv]) for t in a.tags]:
            print(f"{lv:6} {tag:10} {row['n_pairs']:5d}  {f(row['without_turn'], row['without_turn_std']):>12} "
                  f"{f(row['rejoin_turn'], row['rejoin_turn_std']):>12} {f(row['d_turn'], row['d_turn_std'], True):>13}  "
                  f"{f(row['without_topic'], row['without_topic_std']):>12} {f(row['rejoin_topic'], row['rejoin_topic_std']):>12} "
                  f"{f(row['d_topic'], row['d_topic_std'], True):>13}")
    if s["problems"]:
        print(f"INCOMPLETE: {len(s['problems'])} problems, e.g. {s['problems'][:3]}")
    if a.json:
        Path(a.json).write_text(json.dumps(s, indent=1))
    if a.csv and pairs:
        import csv
        with open(a.csv, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(pairs[0])); w.writeheader(); w.writerows(pairs)
    if a.plot:
        plot(s, a.plot)


if __name__ == "__main__":
    main()
