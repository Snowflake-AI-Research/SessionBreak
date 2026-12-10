"""Summarize judged runs into the two result tables (mean ± std, no bootstrap) and routing quality.

  Table A  one task set, rollouts 1..3          -> mean ± std over the 3 rollouts (agent rollout noise)
  Table B  three task sets, rollout 1 each      -> mean ± std over the 3 sets (benchmark-instance variation)
Each unit is the mean over that set's tasks of the per-run Performance (median of 3 judge calls).
Tokens/task = agent input tokens (incl. cache reads); adapter tokens (compressor, router) are not counted.

  python -m taco.summarize --results results --set L1=data/locked1 --set L2=data/locked2 --set L3=data/locked3 \\
      --table-a L1 --table-b L1 L2 L3 \\
      --merge "TACO FPR2%=taco@<tau_r1>+r1,taco@<tau_r2>+r2"
--merge averages the per-policy A/B means of several policies (e.g. router checkpoints) and reports mean ± std
across them.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

KINDS = ["same_goal_new_entity", "same_entity_new_goal", "plain", "hard_cont", "easy_cont"]


def load(results, sets):
    """cell[(policy, set, rollout)] = list of (whole, final, agent_tokens); routing[policy][kind] = [forks, n]."""
    cell, routing, set_of = defaultdict(list), defaultdict(lambda: defaultdict(lambda: [0, 0])), {}
    for s, d in sets.items():
        for tp in Path(d).glob("*.json"):
            set_of[tp.stem] = (s, json.loads(tp.read_text()))
    for jp in (Path(results) / "judge").glob("*.json"):
        parts = jp.stem.split("__")
        if len(parts) != 3:
            continue
        task_id, pol, r = parts
        if task_id not in set_of:
            continue
        s, task = set_of[task_id]
        j = json.loads(jp.read_text())
        run = json.loads((Path(results) / "runs" / jp.name).read_text())
        cell[(pol, s, int(r[1:]))].append((j["whole"]["performance"], j["final"]["performance"], run["total_in"]))
        for i, t in enumerate(run["turns"][1:], 1):
            a = t.get("adapter", {})
            if "fork" in a:
                tt = task["turns"][i]
                k = tt.get("boundary") or ("hard_cont" if tt.get("hard_continuation") else "easy_cont")
                routing[pol][k][0] += int(a["fork"]); routing[pol][k][1] += 1
    return cell, routing, {s: sum(1 for v in set_of.values() if v[0] == s) for s in sets}


def unit(cell, n_tasks, pol, s, r):
    v = cell.get((pol, s, r), [])
    if len(v) < n_tasks[s]:
        return None
    a = np.array(v)
    return a[:, 0].mean(), a[:, 1].mean(), a[:, 2].mean()


def table(cell, n_tasks, pol, units):
    xs = [unit(cell, n_tasks, pol, s, r) for s, r in units]
    if any(x is None for x in xs):
        return None
    a = np.array(xs)
    return {"whole": a[:, 0].mean(), "whole_std": a[:, 0].std(ddof=1), "final": a[:, 1].mean(),
            "final_std": a[:, 1].std(ddof=1), "tok": a[:, 2].mean(), "units": a[:, :2].round(3).tolist()}


def fmt(t):
    return "–" if t is None else f"{t['whole']:.2f} ± {t['whole_std']:.2f} | {t['final']:.2f} ± {t['final_std']:.2f} | {t['tok']/1e6:.2f}M"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", required=True)
    ap.add_argument("--set", action="append", required=True, help="NAME=tasks_dir")
    ap.add_argument("--table-a", required=True, help="set name for Table A (rollouts 1-3)")
    ap.add_argument("--table-b", nargs=3, required=True, help="three set names for Table B (rollout 1)")
    ap.add_argument("--merge", action="append", default=[], help="LABEL=pol1,pol2,...")
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    sets = dict(x.split("=", 1) for x in a.set)
    cell, routing, n_tasks = load(a.results, sets)
    A_units = [(a.table_a, r) for r in (1, 2, 3)]
    B_units = [(s, 1) for s in a.table_b]
    pols = sorted({k[0] for k in cell})
    rows = {p: {"A": table(cell, n_tasks, p, A_units), "B": table(cell, n_tasks, p, B_units)} for p in pols}
    print("| Policy | Table A: Whole \\| Final \\| tokens/task | Table B: Whole \\| Final \\| tokens/task |\n|---|---|---|")
    for p in pols:
        print(f"| {p} | {fmt(rows[p]['A'])} | {fmt(rows[p]['B'])} |")
    merged = {}
    for m in a.merge:
        label, members = m.split("=", 1)
        members = members.split(",")
        merged[label] = {}
        for T in ("A", "B"):
            xs = [rows.get(p, {}).get(T) for p in members]
            if any(x is None for x in xs):
                merged[label][T] = None; continue
            merged[label][T] = {k: float(np.mean([x[k] for x in xs])) for k in ("whole", "final", "tok")}
            merged[label][T].update(whole_std=float(np.std([x["whole"] for x in xs], ddof=1)) if len(xs) > 1 else 0.0,
                                    final_std=float(np.std([x["final"] for x in xs], ddof=1)) if len(xs) > 1 else 0.0)
        print(f"| {label} (mean ± std over {len(members)} policies) | {fmt(merged[label]['A'])} | {fmt(merged[label]['B'])} |")
    print("\nFork rate by gold boundary type (recall on boundaries, false-fork rate on continuations):")
    print("| Policy | " + " | ".join(KINDS) + " |\n|---|" + "---|" * len(KINDS))
    for p, d in sorted(routing.items()):
        print(f"| {p} | " + " | ".join(f"{d[k][0] / d[k][1]:.3f}" if d[k][1] else "–" for k in KINDS) + " |")
    if a.json:
        Path(a.json).write_text(json.dumps({"rows": rows, "merged": merged,
                                            "routing": {p: {k: d[k] for k in KINDS} for p, d in routing.items()}},
                                           indent=1, default=float))


if __name__ == "__main__":
    main()
