#!/usr/bin/env bash
# Holistic regrade (turn-level and topic-level Overall, 3 judge calls per run) and end-to-end latency of every run
# on the alignment set and on locked1 (rollouts 1-3). Run main.sh (and an alignment eval) first.
# Tip: set judge.tpm in configs/default.yaml (or TACO_JUDGE_TPM) to stay under the judge model's rate limit.
source "$(dirname "$0")/common.sh"
ALIGN_RESULTS="${ALIGN_RESULTS:-results_alignment}"
python -m taco.run eval --tasks data/alignment --policies $BASELINES --out "$ALIGN_RESULTS" --workers "$WORKERS"
RESULTS="$ALIGN_RESULTS" eval_taco taco_rejoin data/alignment 1
python -m taco.run regrade --tasks data/alignment --out "$ALIGN_RESULTS" --workers "$JUDGE_WORKERS"
python -m taco.run regrade --tasks data/locked1 --out "$RESULTS" --workers "$JUDGE_WORKERS"
CB=""; for s in $SEEDS; do for lv in $LEVELS; do CB="$CB taco_rejoin@$(tau "$s" "$lv")+$s"; done; done
python -m taco.sensitivity --results "$ALIGN_RESULTS" --tasks data/alignment --rollouts 1 \
  --policies $BASELINES $CB --json "$ALIGN_RESULTS/summary_regrade_latency.json"
python -m taco.sensitivity --results "$RESULTS" --tasks data/locked1 --rollouts 1 2 3 \
  --policies $BASELINES $CB --json "$RESULTS/summary_regrade_latency.json"
