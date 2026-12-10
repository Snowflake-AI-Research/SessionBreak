"""All tunable settings in one place.

Values come from configs/default.yaml (or the YAML file in TACO_CONFIG); any single value can then be
overridden with an environment variable, e.g. TACO_BUDGET=8192 or TACO_AGENT_MODEL=claude-sonnet-5-5.
"""
from __future__ import annotations

import os
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]
CONFIG_PATH = Path(os.environ.get("TACO_CONFIG", REPO / "configs" / "default.yaml"))
CFG = yaml.safe_load(CONFIG_PATH.read_text()) if CONFIG_PATH.exists() else {}


def _get(env, path, default, cast=str):
    if env in os.environ:
        return cast(os.environ[env])
    node = CFG
    for k in path.split("."):
        if not isinstance(node, dict) or k not in node:
            return default
        node = node[k]
    return cast(node)


# Models (Anthropic API model ids)
AGENT_MODEL = _get("TACO_AGENT_MODEL", "models.agent", "claude-sonnet-5-5")      # shared ReAct RAG agent
JUDGE_MODEL = _get("TACO_JUDGE_MODEL", "models.judge", "claude-opus-5-5")        # judge (3 calls per packet)
GEN_MODEL = _get("TACO_GEN_MODEL", "models.generator", "claude-opus-5-5")        # benchmark generator
ADAPTER_MODEL = _get("TACO_ADAPTER_MODEL", "models.adapter", "claude-haiku-5-5")  # ACON compressor, Prompting

# Agent
AGENT_MAX_TOKENS = _get("TACO_AGENT_MAX_TOKENS", "agent.max_tokens", 16384, int)
MAX_STEPS = _get("TACO_MAX_STEPS", "agent.max_steps", 5, int)     # tool calls per user turn
TOP_K = _get("TACO_TOP_K", "agent.top_k", 3, int)                 # BM25 documents per search

# History budget shared by FIFO / Retrieval / ACON compression / LongLLMLingua
BUDGET = _get("TACO_BUDGET", "history.budget", 4096, int)
BUDGET_TOKENIZER = _get("TACO_BUDGET_TOKENIZER", "history.budget_tokenizer", "Qwen/Qwen3-8B")
RETRIEVAL_K = _get("TACO_RETRIEVAL_K", "history.retrieval_k", 4, int)
RETRIEVAL_MODEL = _get("TACO_RETRIEVAL_MODEL", "history.retrieval_model", "BAAI/bge-base-en-v1.5")

# GPU-side servers (router and LongLLMLingua) talk to the agents through file queues on a shared filesystem
ROUTER_MAX_LEN = _get("TACO_ROUTER_MAX_LEN", "router.max_len", 20480, int)
ROUTER_QUEUE = _get("TACO_ROUTER_QUEUE", "router.queue", "queues/router")
PRUNE_QUEUE = _get("TACO_PRUNE_QUEUE", "prune.queue", "queues/prune")

# Judge
JUDGE_CALLS = _get("TACO_JUDGE_CALLS", "judge.n_calls", 3, int)
UNSTABLE_RANGE = _get("TACO_UNSTABLE_RANGE", "judge.unstable_range", 2, int)
JUDGE_TPM = _get("TACO_JUDGE_TPM", "judge.tpm", 0, int)                    # 0 = no client-side budget
JUDGE_TPM_CACHE_WEIGHT = _get("TACO_JUDGE_TPM_CACHE_WEIGHT", "judge.tpm_cache_weight", 0.1, float)

# Public seeds of the task sets
SET_SEEDS = {k: int(v) for k, v in (CFG.get("sets") or {}).items()} or {
    "alignment": 20261201, "locked1": 20261211, "locked2": 20261212, "locked3": 20261213}
_gen = CFG.get("generation") or {}
BOUNDARY_WEIGHTS = _gen.get("boundary_weights") or {"same_goal_new_entity": 0.35, "same_entity_new_goal": 0.35,
                                                    "plain": 0.30}
P_HARD_CONT = float(_gen.get("p_hard_continuation", 0.4))
