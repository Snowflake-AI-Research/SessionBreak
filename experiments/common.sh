# Shared settings for the experiment entry points. Source it; every variable can be overridden from the shell.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
WORKERS="${WORKERS:-10}"              # agent-side parallel runs
JUDGE_WORKERS="${JUDGE_WORKERS:-6}"   # judge-side parallel runs (size to the judge model's rate limit)
TAUS="${TAUS:-configs/taus_mine.yaml}" # thresholds of your router checkpoints, written by experiments/calibrate.sh
SEEDS="${SEEDS:-r1}"                   # router checkpoint tags (one router server + queue per tag); the paper used four
LEVELS="${LEVELS:-fpr1 fpr2 fpr5}"
RESULTS="${RESULTS:-results}"
BASELINES="full fifo retrieval acon longllmlingua prompting prompting_taco oracle"

tau() {  # tau <seed> <level>
  python -c "import sys,yaml; print(yaml.safe_load(open('$TAUS'))[sys.argv[1]][sys.argv[2]])" "$1" "$2"
}
queue_of() { echo "queues/router_$1"; }  # one router server per checkpoint: taco.router serve --queue queues/router_<seed>

# eval_taco <kind> <tasks> <rollouts...>   kind = taco_rejoin (method) | taco (without Rejoin)
eval_taco() {
  local kind=$1 tasks=$2; shift 2
  for s in $SEEDS; do
    local P=""
    for lv in $LEVELS; do P="$P $kind@$(tau "$s" "$lv")"; done
    TACO_ROUTER_QUEUE="$(queue_of "$s")" python -m taco.run eval --tasks "$tasks" --policies $P \
      --tag "$s" --rollouts "$@" --out "$RESULTS" --workers "$WORKERS"
  done
}
