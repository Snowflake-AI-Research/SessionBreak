"""Budget sensitivity, topic-boundary detection, latency and holistic-regrade summaries for one task set.

  python -m taco.sensitivity --results results --tasks data/locked1 --rollouts 1 2 3 \\
      --policies fifo@2048 fifo fifo@8192 acon@2048 acon acon@8192 taco@<tau> prompting [--json out.json]

Boundary detection treats a policy's history action before a turn as a predicted topic boundary: `triggered`
(budget policies compressed / truncated / pruned) or `fork` (branching policies). Positive = the gold topic differs
from the previous turn; the first turn of every task is excluded; exact-turn matching. Counts are pooled (micro) over
the set's tasks within each rollout, then reported as mean ± std over rollouts. no-skill precision = share of gold
boundaries among scored turns. Latency = per-turn end-to-end seconds (adapter + router + all agent calls + search,
provider queueing and backoff included). Regrade columns need `taco.run regrade`.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def rollout_stats(results, tasks, pol, r):
    c = {"tp": 0, "fp": 0, "fn": 0, "cont": 0}
    tok, lat, whole, final, turn_lvl, topic_lvl = [], [], [], [], [], []
    n = 0
    for t in tasks:
        stem = f"{t}__{pol}__r{r}.json"
        rp = results / "runs" / stem
        if not rp.exists():
            continue
        n += 1
        run = json.loads(rp.read_text())
        for prev, tu in zip(run["turns"], run["turns"][1:]):
            a = tu["adapter"]
            pos, pred = tu["topic"] != prev["topic"], bool(a.get("fork", a.get("triggered")))
            c["tp"] += pos and pred; c["fp"] += (not pos) and pred; c["fn"] += pos and not pred; c["cont"] += not pos
        tok.append(run["total_in"]); lat += [tu["latency_s"] for tu in run["turns"]]
        jp, gp = results / "judge" / stem, results / "regrade" / stem
        if jp.exists():
            j = json.loads(jp.read_text())
            whole.append(j["whole"]["performance"]); final.append(j["final"]["performance"])
        if gp.exists():
            g = json.loads(gp.read_text())
            if not g["unscored"]:
                turn_lvl.append(g["turn_level_overall_performance"]); topic_lvl.append(g["topic_level_overall_performance"])
    pos, pp = c["tp"] + c["fn"], c["tp"] + c["fp"]
    mean = lambda v, k: float(np.mean(v)) if len(v) == k else None  # only complete rollouts get a value
    return {"n_runs": n, **{k: c[k] for k in ("tp", "fp", "fn")},
            "precision": c["tp"] / pp if pp else None, "recall": c["tp"] / pos if pos else None,
            "p_cont": c["fp"] / c["cont"] if c["cont"] else None, "tok": float(np.mean(tok)) if tok else None,
            "latency_mean": float(np.mean(lat)) if lat else None,
            "latency_p50": float(np.percentile(lat, 50)) if lat else None,
            "latency_p90": float(np.percentile(lat, 90)) if lat else None,
            "whole": mean(whole, len(tasks)), "final": mean(final, len(tasks)),
            "turn_level": mean(turn_lvl, len(tasks)), "topic_level": mean(topic_lvl, len(tasks))}


KEYS = ("whole", "final", "turn_level", "topic_level", "precision", "recall", "p_cont", "tok",
        "latency_mean", "latency_p50", "latency_p90")


def summarize(results, tasks, pol, rollouts):
    per = {r: rollout_stats(results, tasks, pol, r) for r in rollouts}
    out = {"policy": pol, "complete": all(per[r]["n_runs"] == len(tasks) for r in rollouts), "per_rollout": per}
    for k in KEYS:
        v = [per[r][k] for r in rollouts if per[r][k] is not None]
        out[k] = float(np.mean(v)) if v else None
        out[k + "_std"] = float(np.std(v, ddof=1)) if len(v) == len(rollouts) > 1 else None
    out["delta"] = out["recall"] - out["p_cont"] if out["recall"] is not None and out["p_cont"] is not None else None
    return out


def no_skill(tasks_dir):
    pos = n = 0
    for tp in Path(tasks_dir).glob("*.json"):
        tk = json.loads(tp.read_text())["turns"]
        n += len(tk) - 1; pos += sum(a["topic"] != b["topic"] for a, b in zip(tk, tk[1:]))
    return pos / n


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", required=True)
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--policies", nargs="+", required=True)
    ap.add_argument("--rollouts", nargs="+", type=int, default=[1, 2, 3])
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    results, tasks = Path(a.results), sorted(p.stem for p in Path(a.tasks).glob("*.json"))
    rows = [summarize(results, tasks, p, a.rollouts) for p in a.policies]
    f = lambda r, k, d=2: "–" if r[k] is None else (f"{r[k]:.{d}f}" + (f" ± {r[k + '_std']:.{d}f}" if r.get(k + "_std") is not None else ""))
    ns = no_skill(a.tasks)
    print(f"no-skill precision = {ns:.3f}\n")
    print("| Policy | Whole | Final | Turn-level | Topic-level | Tokens/task | Precision | Recall | P(action|cont.) | "
          "Latency/turn s (mean, p50, p90) |\n|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        tok = "–" if r["tok"] is None else f"{r['tok'] / 1e6:.2f}M"
        lat = "–" if r["latency_mean"] is None else f"{r['latency_mean']:.1f}, {r['latency_p50']:.1f}, {r['latency_p90']:.1f}"
        print(f"| {r['policy']}{'' if r['complete'] else ' (incomplete)'} | {f(r, 'whole')} | {f(r, 'final')} | "
              f"{f(r, 'turn_level')} | {f(r, 'topic_level')} | {tok} | {f(r, 'precision', 3)} | {f(r, 'recall', 3)} | "
              f"{f(r, 'p_cont', 3)} | {lat} |")
    if a.json:
        Path(a.json).write_text(json.dumps({"no_skill_precision": ns, "rows": rows}, indent=1))


if __name__ == "__main__":
    main()
