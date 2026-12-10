#!/usr/bin/env bash
# Ablation (post-hoc): TACO without Rejoin vs TACO + Rejoin, same router, same tau, same tasks and
# rollouts (locked1 x rollouts 1-3, every router checkpoint and FPR level), both graded by the holistic regrade.
source "$(dirname "$0")/common.sh"
eval_taco taco data/locked1 1 2 3            # without Rejoin
eval_taco taco_rejoin data/locked1 1 2 3     # + Rejoin (reused if main.sh already ran it)
python -m taco.run regrade --tasks data/locked1 --out "$RESULTS" --workers "$JUDGE_WORKERS"
python -m taco.ablation summarize --results "$RESULTS" --tasks data/locked1 --rollouts 1 2 3 --taus "$TAUS" \
  --tags $SEEDS --json "$RESULTS/summary_ablation_rejoin.json" --csv "$RESULTS/ablation_rejoin_pairs.csv" \
  --plot "$RESULTS/ablation_rejoin.pdf"
