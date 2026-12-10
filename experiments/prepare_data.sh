#!/usr/bin/env bash
# Build the four benchmark task sets (79 tasks each, T = 2..80) from their public seeds in configs/default.yaml,
# and optionally run the boundary-difficulty audits. Rerun to retry failed tasks; finished tasks are skipped.
source "$(dirname "$0")/common.sh"
for s in alignment locked1 locked2 locked3; do
  python -m taco.generate --set "$s" --out "data/$s" --workers 8
done
if [ "${AUDIT:-0}" = 1 ]; then
  for s in locked1 locked2 locked3; do python -m taco.run audit --tasks "data/$s" --out "$RESULTS"; done
fi
