#!/usr/bin/env bash
# Budget sensitivity (post-hoc): the four budget baselines at 2,048 and 8,192 tokens on locked1, rollouts 1-3
# (4,096 is reused from main.sh), plus topic-boundary precision/recall of every policy's history actions.
source "$(dirname "$0")/common.sh"
B=""; R=""
for p in fifo retrieval acon longllmlingua; do B="$B $p@2048 $p@8192"; R="$R $p@2048 $p $p@8192"; done
python -m taco.run eval --tasks data/locked1 --policies $B --rollouts 1 2 3 --out "$RESULTS" --workers "$WORKERS"
CB=""; for s in $SEEDS; do for lv in $LEVELS; do CB="$CB taco_rejoin@$(tau "$s" "$lv")+$s"; done; done
python -m taco.sensitivity --results "$RESULTS" --tasks data/locked1 --rollouts 1 2 3 \
  --policies $R prompting prompting_taco oracle $CB --json "$RESULTS/summary_budget_sweep.json"
