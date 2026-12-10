#!/usr/bin/env bash
# Calibrate TACO thresholds on the alignment set for each router checkpoint (never on the locked sets).
# Needs the router servers running: python -m taco.router serve --ckpt <ckpt_of_seed> --queue queues/router_<seed>
# Writes configs/taus_mine/<seed>.json and merges them into configs/taus_mine.yaml; then use TAUS=configs/taus_mine.yaml.
source "$(dirname "$0")/common.sh"
python -m taco.run eval --tasks data/alignment --policies oracle --out results_alignment --workers "$WORKERS"
mkdir -p configs/taus_mine
for s in $SEEDS; do
  TACO_ROUTER_QUEUE="$(queue_of "$s")" python -m taco.calibrate --tasks data/alignment \
    --runs results_alignment/runs --out "configs/taus_mine/$s.json"
done
python - "$SEEDS" <<'PY'
import json, sys, yaml
seeds = sys.argv[1].split()
taus = {s: json.load(open(f"configs/taus_mine/{s}.json")) for s in seeds}
open("configs/taus_mine.yaml", "w").write(yaml.safe_dump(taus, sort_keys=False))
print("wrote configs/taus_mine.yaml")
PY
