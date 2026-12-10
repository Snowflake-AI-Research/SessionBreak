#!/usr/bin/env bash
# Main results (Table A: locked1 x rollouts 1-3; Table B: locked1/2/3 x rollout 1), Whole / Final performance.
# Baselines plus TACO + Rejoin for every router checkpoint and calibrated FPR level.
source "$(dirname "$0")/common.sh"
python -m taco.run eval --tasks data/locked1 --policies $BASELINES --rollouts 1 2 3 --out "$RESULTS" --workers "$WORKERS"
for s in locked2 locked3; do
  python -m taco.run eval --tasks "data/$s" --policies $BASELINES --rollouts 1 --out "$RESULTS" --workers "$WORKERS"
done
eval_taco taco_rejoin data/locked1 1 2 3
eval_taco taco_rejoin data/locked2 1
eval_taco taco_rejoin data/locked3 1

MERGE=()
for lv in $LEVELS; do
  m=""; for s in $SEEDS; do m="$m,taco_rejoin@$(tau "$s" "$lv")+$s"; done
  MERGE+=(--merge "TACO $lv=${m#,}")
done
python -m taco.summarize --results "$RESULTS" \
  --set L1=data/locked1 --set L2=data/locked2 --set L3=data/locked3 --table-a L1 --table-b L1 L2 L3 \
  "${MERGE[@]}" --json "$RESULTS/summary_main.json"
