"""Calibrate TACO thresholds on the alignment set (never on the locked sets).

For every turn t >= 2 of every alignment task, the router scores the GOLD active branch (the previous topic's turns,
with answers from an `oracle` run) plus the new request. Only the margins on RELATED (continuation) turns are used:
tau at false-fork budget f (1%, 2%, 5%) is the Neyman-Pearson order statistic of these margins (Tong et al., 2018),
so that the false-fork rate stays <= f with probability >= 1 - delta (default delta = 0.05).

  python -m taco.run eval --tasks data/alignment --policies oracle --out results_alignment   # answers
  python -m taco.router serve --ckpt /path/to/router --queue queues/router &                # router
  python -m taco.calibrate --tasks data/alignment --runs results_alignment/runs --out taus.json
"""
from __future__ import annotations

import argparse
import json
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from . import fqueue
from .config import ROUTER_QUEUE


def np_threshold(scores, eps, delta):
    """k-th smallest score, k the smallest rank with P(Binomial(n, 1 - eps) >= k) <= delta. FORK iff margin > tau
    then keeps the false-fork rate <= eps with probability >= 1 - delta."""
    s = np.sort(np.asarray(scores, dtype=float)); n = len(s)
    j = np.arange(n + 1)
    logpmf = (np.array([math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) for i in j])
              + j * math.log1p(-eps) + (n - j) * math.log(eps))
    tail = np.exp(np.logaddexp.accumulate(logpmf[::-1])[::-1])  # tail[k] = P(Binomial >= k)
    ok = np.nonzero(tail[1:] <= delta)[0]
    if not len(ok):
        raise ValueError(f"{n} RELATED turns are too few for eps={eps}, delta={delta}; "
                         f"need at least {math.ceil(math.log(delta) / math.log1p(-eps))}")
    return float(s[ok[0]])


def auc(pos, neg):
    allv = np.concatenate([pos, neg]); rk = allv.argsort().argsort() + 1
    return float((rk[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--runs", required=True, help="directory with <task>__oracle__r1.json runs")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--delta", type=float, default=0.05, help="allowed probability of exceeding the false-fork budget")
    a = ap.parse_args()
    jobs = []
    for tp in sorted(Path(a.tasks).glob("*.json")):
        task = json.loads(tp.read_text())
        answers = [x["answer"] for x in json.loads((Path(a.runs) / f"{tp.stem}__oracle__r1.json").read_text())["turns"]]
        turns = task["turns"]
        for i in range(1, len(turns)):
            prev = turns[i - 1]["topic"]
            idx = [k for k in range(i) if turns[k]["topic"] == prev]
            jobs.append(({"questions": [turns[k]["user"] for k in idx] + [turns[i]["user"]],
                          "answers": [answers[k] for k in idx]}, turns[i]["topic"] != prev))
    with ThreadPoolExecutor(a.workers) as ex:
        margins = list(ex.map(lambda j: fqueue.call(ROUTER_QUEUE, j[0])["margin"], jobs))
    m = np.array(margins); y = np.array([j[1] for j in jobs])
    out = {f"fpr{int(f * 100)}": round(np_threshold(m[~y], f, a.delta), 4) for f in (0.01, 0.02, 0.05)}
    out.update(auc=auc(m[y], m[~y]), n_turns=int(len(m)), n_boundaries=int(y.sum()))
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
