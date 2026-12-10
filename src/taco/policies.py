"""Conversation-history policies and the shared ReAct RAG agent loop.

Every policy uses the same agent model, system prompt, search tool (BM25 top-k), step limit and decoding; only the
history the agent sees before each user turn differs.

  full           No management: every earlier turn (including tool calls and results).
  fifo           If history > BUDGET: the most recent interaction blocks that fit BUDGET.
  retrieval      If history > BUDGET: last block + top-4 older blocks by embedding similarity to the new request
                 (bge-base-en-v1.5), within BUDGET (ACON's retrieval baseline: retrieve 4, keep the last turn).
  acon           ACON history compression with the official prompt (prompts/acon), rule=reset, keep last turn,
                 summary capped at BUDGET; compressor = ADAPTER_MODEL.
  longllmlingua  LongLLMLingua (question-aware) over older blocks, last block kept, target = BUDGET - last block
                 (served by taco.prune).
  prompting      ADAPTER_MODEL decides RELATED/UNRELATED each turn with a generic prompt -> CONTINUE/FORK.
  prompting_taco   Same, but with the TACO router's task definition and Question/Answer input.
  taco@T   TACO router margin > T -> FORK (served by taco.router; T from taco.calibrate).
  taco_rejoin@T
                 TACO + Rejoin: same router, same T, same state machine. On a FORK turn the agent also gets a
                 `recall_previous_thread` tool whose description carries a one-line title of the branch frozen on
                 this turn; calling it undoes the fork (the turn is answered again on the restored branch). Only the
                 branch frozen on this very turn can be recalled. `taco@T` is the without-Rejoin ablation.
  oracle         Gold-branch reset at true topic boundaries (upper bound; also used for threshold calibration).

Any budget policy also accepts an explicit budget, `<policy>@<tokens>` (e.g. fifo@2048, acon@8192), for the budget
sensitivity sweep; the bare name uses BUDGET from config.

Budget policies keep the raw history while it fits BUDGET; above BUDGET they work on text-only interaction blocks
(user text + final answer; tool traces dropped, evidence stays searchable). Branching policies (prompting*,
taco, oracle) share one CONTINUE/FORK state machine: FORK freezes the active branch and starts a new one from
the root (system prompt + tools); old branches are never shown again.
"""
from __future__ import annotations

import copy
import json
import time
from pathlib import Path

from . import config as C
from .bm25 import BM25
from .llm import call, text_of
from .router import build_qa_text

PROMPTS = Path(__file__).resolve().parent / "prompts"
TOOLS = [{
    "name": "search_docs",
    "description": "Search the organization's internal knowledge base (wikis, runbooks, tickets, configs, policies). "
                   "Returns the top 3 matching documents with their IDs.",
    "input_schema": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]},
}]
_tok = None


def ntok(x) -> int:
    global _tok
    if _tok is None:
        from tokenizers import Tokenizer
        _tok = Tokenizer.from_pretrained(C.BUDGET_TOKENIZER)
    s = x if isinstance(x, str) else json.dumps(x, ensure_ascii=False)
    return len(_tok.encode(s).ids)


def truncate(s, max_tok):
    if max_tok <= 0:
        return ""
    while ntok(s) > max_tok:
        s = s[: int(len(s) * 0.9)]
    return s


def root_system(task):
    return (f"You are the workplace AI assistant for {task['org']}, helping {task['user']}.\n"
            "You have a search_docs tool over the internal knowledge base. Use it to ground every concrete fact "
            "(names, numbers, settings, limits) and cite document IDs like [D012]. Do not invent values that are not "
            "in the documents or the conversation. Answer concisely and give the concrete deliverable requested.")


def text_block(b):
    return [{"role": "user", "content": b["user"]}, {"role": "assistant", "content": b["answer"] or "(no answer)"}]


def flat(blocks, raw=True):
    out = []
    for b in blocks:
        out += b["msgs"] if raw else text_block(b)
    return out


def block_text(b):
    return f"USER:\n{b['user']}\n\nASSISTANT:\n{b['answer']}"


def last_only(blocks):
    b = dict(blocks[-1]); b["answer"] = truncate(b["answer"], C.BUDGET - ntok(b["user"]) - 16)
    return b


# ---------------------------------------------------------------- policies
class Policy:
    def __init__(self, task):
        self.task, self.blocks = task, []
        self.cost = {"in": 0, "out": 0, "calls": 0, "sec": 0.0}  # adapter-side cost (not agent tokens)

    def observe(self, block):
        self.blocks.append(block)

    def _charge(self, r, t0):
        self.cost["sec"] += time.time() - t0; self.cost["calls"] += 1
        self.cost["in"] += r.usage.input_tokens; self.cost["out"] += r.usage.output_tokens


class Full(Policy):
    def context(self, turn, req):
        return flat(self.blocks), {}


class Fifo(Policy):
    def context(self, turn, req):
        raw = flat(self.blocks)
        if ntok(raw) <= C.BUDGET:
            return raw, {"triggered": False}
        keep, used = [], 0
        for b in reversed(self.blocks):
            t = ntok(text_block(b))
            if used + t > C.BUDGET:
                break
            keep.insert(0, b); used += t
        keep = keep or [last_only(self.blocks)]
        return flat(keep, raw=False), {"triggered": True, "kept_turns": [b["turn"] for b in keep]}


class Retrieval(Policy):
    K = C.RETRIEVAL_K
    _model, _cache = None, {}

    def emb(self, texts):
        import numpy as np
        if Retrieval._model is None:
            from sentence_transformers import SentenceTransformer
            Retrieval._model = SentenceTransformer(C.RETRIEVAL_MODEL, device="cpu")
        todo = [t for t in texts if t not in Retrieval._cache]
        for t, v in zip(todo, Retrieval._model.encode(todo, normalize_embeddings=True) if todo else []):
            Retrieval._cache[t] = v
        return np.stack([Retrieval._cache[t] for t in texts])

    def context(self, turn, req):
        raw = flat(self.blocks)
        if ntok(raw) <= C.BUDGET:
            return raw, {"triggered": False}
        last, older = self.blocks[-1], self.blocks[:-1]
        used, picked = ntok(text_block(last)), []
        if older:
            q = self.emb(["Represent this sentence for searching relevant passages: " + req])[0]
            sims = self.emb([block_text(b) for b in older]) @ q
            for i in sims.argsort()[::-1][: self.K]:
                t = ntok(text_block(older[i]))
                if used + t <= C.BUDGET:
                    picked.append(int(i)); used += t
        keep = [older[i] for i in sorted(picked)] + [last]
        if ntok(text_block(last)) > C.BUDGET:
            keep = [last_only(self.blocks)]
        return flat(keep, raw=False), {"triggered": True, "kept_turns": [b["turn"] for b in keep]}


class Acon(Policy):
    """ACON history compression (official prompt, history_summary_rule=reset, preserve_last_k_turns=1)."""

    def __init__(self, task):
        super().__init__(task)
        from jinja2 import Template
        self.sys_prompt = (PROMPTS / "acon/system_prompt.jinja").read_text()
        self.tmpl = Template((PROMPTS / "acon/prompt_history_v2.jinja").read_text())
        self.summary, self.pending = None, []

    def observe(self, block):
        super().observe(block)
        self.pending.append(block)

    def msgs(self):
        out = []
        if self.summary:
            out += [{"role": "user", "content": f"<HISTORY_SUMMARY>\n{self.summary}\n</HISTORY_SUMMARY>"},
                    {"role": "assistant", "content": "Understood. I will use this summary of our earlier conversation."}]
        return out + flat(self.pending, raw=self.summary is None)

    def context(self, turn, req):
        older = self.pending[:-1]
        if not older or ntok(self.msgs()) <= C.BUDGET:
            return self.msgs(), {"triggered": False}
        prompt = self.tmpl.render(task=req, prev_summary=self.summary or "", history="\n\n".join(block_text(b) for b in older))
        t0 = time.time()
        r = call(C.ADAPTER_MODEL, [{"role": "user", "content": prompt}], system=self.sys_prompt, max_tokens=16000)
        self._charge(r, t0)
        self.summary = truncate(text_of(r), C.BUDGET)
        self.pending = self.pending[-1:]
        return self.msgs(), {"triggered": True, "summary_tokens": ntok(self.summary)}


class LongLLMLingua(Policy):
    def context(self, turn, req):
        from . import fqueue
        raw = flat(self.blocks)
        if ntok(raw) <= C.BUDGET:
            return raw, {"triggered": False}
        last, older = self.blocks[-1], self.blocks[:-1]
        if not older:
            return text_block(last_only(self.blocks)), {"triggered": True, "empty_contexts": True}
        t0 = time.time()
        d = fqueue.call(C.PRUNE_QUEUE, {"contexts": [block_text(b) for b in older], "question": req,
                                         "target_token": max(C.BUDGET - ntok(text_block(last)), 256)})
        self.cost["sec"] += time.time() - t0; self.cost["calls"] += 1; self.cost["in"] += d.get("origin_tokens") or 0
        msgs = [{"role": "user", "content": f"<EARLIER_CONVERSATION compressed>\n{d['compressed_prompt']}\n</EARLIER_CONVERSATION>"},
                {"role": "assistant", "content": "Understood."}] + text_block(last)
        return msgs, {"triggered": True, "compressed_tokens": ntok(d["compressed_prompt"]), "retries": d.get("retries"),
                      "truncated": d.get("truncated")}


class Branching(Policy):
    """CONTINUE/FORK state machine shared by prompting, prompting_taco, taco and oracle."""

    def __init__(self, task):
        super().__init__(task)
        self.active, self.n_branch = [], 1

    def observe(self, block):
        super().observe(block)
        self.active.append(block)

    def context(self, turn, req):
        info = {}
        if self.active:
            fork, info = self.decide(turn, req)
            if fork:
                self.active, self.n_branch = [], self.n_branch + 1
        info["branch"], info["fork"] = self.n_branch, bool(info.get("fork"))
        return flat(self.active), info


def _label(txt):
    t = txt.upper()
    return "UNRELATED" if "UNRELATED" in t else "RELATED" if "RELATED" in t else "INVALID"


PROMPTING_TEMPLATE = """You manage conversation context for an AI assistant. Below is the current conversation thread and the
user's new message. Answer RELATED if the new message needs the earlier thread to be answered correctly, UNRELATED if
it can be answered on its own without it. Reply with one word: RELATED or UNRELATED.

Current thread:
{hist}

New message:
{cur}"""

PROMPTING_TACO_SYSTEM = """You are given a multi-turn conversation between a user and a coding/analysis assistant, written as numbered Questions (from the user) and Answers (from the assistant). The LAST line is a new Question with no answer yet.

Decide whether the LAST question is RELATED to any of the previous turns in the same conversation.

- RELATED: it is a follow-up that depends on, refers to, or continues the earlier context (e.g., references like "it", "that", or "the error above"; asks to modify, continue, or explain prior work; or is clearly the same task or topic as an earlier turn).
- UNRELATED: it starts a completely new, self-contained topic that does not depend on anything earlier.

Answer with a single word: RELATED or UNRELATED."""


class Prompting(Branching):
    def decide(self, turn, req):
        hist = "\n\n".join(block_text(b) for b in self.active)
        t0 = time.time()
        r = call(C.ADAPTER_MODEL, [{"role": "user", "content": PROMPTING_TEMPLATE.format(hist=hist, cur=req)}], max_tokens=2000)
        self._charge(r, t0)
        lab = _label(text_of(r))
        return lab == "UNRELATED", {"label": lab, "fork": lab == "UNRELATED"}


class PromptingTaco(Branching):
    def decide(self, turn, req):
        qa = build_qa_text([b["user"] for b in self.active] + [req], [b["answer"] for b in self.active])
        t0 = time.time()
        r = call(C.ADAPTER_MODEL, [{"role": "user", "content": qa}], system=PROMPTING_TACO_SYSTEM, max_tokens=2000)
        self._charge(r, t0)
        lab = _label(text_of(r))
        return lab == "UNRELATED", {"label": lab, "fork": lab == "UNRELATED"}


class Taco(Branching):
    def __init__(self, task, tau):
        super().__init__(task)
        self.tau = tau

    def decide(self, turn, req):
        from . import fqueue
        t0 = time.time()
        d = fqueue.call(C.ROUTER_QUEUE, {"questions": [b["user"] for b in self.active] + [req],
                                          "answers": [b["answer"] for b in self.active]})
        self.cost["sec"] += time.time() - t0; self.cost["calls"] += 1; self.cost["in"] += d["n_tokens"]
        fork = d["margin"] > self.tau
        return fork, {"margin": d["margin"], "tau": self.tau, "fork": fork}


RECALL_TITLE_CHARS = 160
RECALL_DESC = ("This conversation was just moved to a fresh thread because your new request looked unrelated to the "
               "previous thread, so you cannot see that thread now. Previous thread started with: \"{title}\". "
               "If answering the current request needs information from that previous thread (it refers back to it "
               "or continues its task), call this tool and the previous thread will be restored. Otherwise do not "
               "call it.")


def recall_title(branch):
    s = " ".join(branch[0]["user"].split())
    return s if len(s) <= RECALL_TITLE_CHARS else s[: RECALL_TITLE_CHARS - 1].rsplit(" ", 1)[0] + " …"


class TacoRejoin(Taco):
    """TACO + Rejoin. context() remembers the branch frozen by a FORK on this turn; rejoin() restores it."""

    def __init__(self, task, tau):
        super().__init__(task, tau)
        self.frozen = None

    def context(self, turn, req):
        info, self.frozen = {}, None
        if self.active:
            fork, info = self.decide(turn, req)
            if fork:
                self.frozen = (self.active, self.n_branch)
                self.active, self.n_branch = [], self.n_branch + 1
        info["branch"], info["fork"] = self.n_branch, bool(info.get("fork"))
        return flat(self.active), info

    def recall_tool(self):
        if not self.frozen:
            return None
        return {"name": "recall_previous_thread", "description": RECALL_DESC.format(title=recall_title(self.frozen[0])),
                "input_schema": {"type": "object", "properties": {}}}

    def rejoin(self):
        self.active, self.n_branch = self.frozen
        self.frozen = None
        return flat(self.active)


class Oracle(Branching):
    def decide(self, turn, req):
        fork = turn["topic"] != self.active[-1]["topic"]
        return fork, {"fork": fork}


BUDGET_POLICIES = {"fifo": Fifo, "retrieval": Retrieval, "acon": Acon, "longllmlingua": LongLLMLingua}


def make(policy, task):
    """`taco@<tau>` sets the router threshold; `<budget policy>@<tokens>` (e.g. `fifo@2048`) overrides BUDGET.
    The budget override mutates config.BUDGET, so it relies on every run being its own process (as in run.py)."""
    base, _, arg = policy.partition("@")
    if base == "taco" and arg:
        return Taco(task, float(arg))
    if base == "taco_rejoin" and arg:
        return TacoRejoin(task, float(arg))
    if base in BUDGET_POLICIES and arg:
        if not arg.isdigit():
            raise ValueError(f"budget must be an integer token count: {policy!r}")
        C.BUDGET = int(arg)
        return BUDGET_POLICIES[base](task)
    table = {"full": Full, **BUDGET_POLICIES, "prompting": Prompting, "prompting_taco": PromptingTaco, "oracle": Oracle}
    if policy not in table:
        raise ValueError(f"unknown policy {policy!r}; choose from {sorted(table)}, taco@<tau>, taco_rejoin@<tau> "
                         f"or <{'|'.join(BUDGET_POLICIES)}>@<budget>")
    return table[policy](task)


# ---------------------------------------------------------------- agent
def with_cache(msgs):
    m = copy.deepcopy(msgs)
    if isinstance(m[-1]["content"], str):
        m[-1]["content"] = [{"type": "text", "text": m[-1]["content"]}]
    m[-1]["content"][-1]["cache_control"] = {"type": "ephemeral"}
    return m


def agent_turn(system, context, user, index, rec, extra_tool=None):
    """ReAct loop for one user turn. Returns (new messages, answer, recalled); recalled=True means the agent called
    the Rejoin tool (`extra_tool`), in which case the partial work on this branch is discarded by the caller."""
    tools = TOOLS + ([extra_tool] if extra_tool else [])
    msgs = context + [{"role": "user", "content": user}]
    start, answer = len(context), ""
    for step in range(C.MAX_STEPS + 1):
        r = call(C.AGENT_MODEL, with_cache(msgs), system=system, max_tokens=C.AGENT_MAX_TOKENS,
                 tools=tools if step < C.MAX_STEPS else None)
        u = r.usage
        tot = u.input_tokens + (u.cache_read_input_tokens or 0) + (u.cache_creation_input_tokens or 0)
        rec["in_tok"] += tot; rec["peak_in"] = max(rec["peak_in"], tot)
        rec["out_tok"] += u.output_tokens; rec["stop_reasons"].append(r.stop_reason)
        msgs.append({"role": "assistant", "content": [b.model_dump(exclude_none=True) for b in r.content]})
        uses = [b for b in r.content if b.type == "tool_use"]
        if not uses:
            answer = "".join(b.text for b in r.content if b.type == "text")
            break
        if extra_tool and any(b.name == extra_tool["name"] for b in uses):
            rec["recall_step"] = step
            return None, None, True
        res = []
        for b in uses:
            hits = index.search(b.input.get("query", ""), k=C.TOP_K)
            rec["steps"].append({"query": b.input.get("query", ""), "doc_ids": [h["doc_id"] for h in hits]})
            res.append({"type": "tool_result", "tool_use_id": b.id,
                        "content": "\n\n".join(f"[{h['doc_id']}] {h['title']}\n{h['text']}" for h in hits) or "No results."})
        msgs.append({"role": "user", "content": res})
    return msgs[start:], answer, False


def run_trajectory(task, policy, rollout=1, log=print):
    """Run one task end-to-end under a policy. Returns the run record (agent tokens in total_in)."""
    index = BM25(task["docs"])
    system = [{"type": "text", "text": root_system(task), "cache_control": {"type": "ephemeral"}}]
    pol = make(policy, task)
    turns, t_start = [], time.time()
    for ti, turn in enumerate(task["turns"], 1):
        t0, before = time.time(), dict(pol.cost)
        context, info = pol.context(turn, turn["user"])
        rec = {"turn": ti, "topic": turn["topic"], "user": turn["user"], "adapter": info,
               "history_tokens": ntok(context) if context else 0, "steps": [], "in_tok": 0, "out_tok": 0,
               "peak_in": 0, "stop_reasons": []}
        tool = pol.recall_tool() if isinstance(pol, TacoRejoin) else None
        if tool:
            info["recall_offered"], info["recall_title"] = True, recall_title(pol.frozen[0])
        new_msgs, answer, recalled = agent_turn(system, context, turn["user"], index, rec, tool)
        if recalled:  # Rejoin: restore the branch frozen on this turn and answer again there (no recall tool)
            context = pol.rejoin()
            info["rejoined"], info["branch"] = True, pol.n_branch
            rec["history_tokens"] = ntok(context) if context else 0
            rec["steps_discarded"], rec["steps"] = rec["steps"], []
            new_msgs, answer, _ = agent_turn(system, context, turn["user"], index, rec)
        rec["answer"] = answer
        rec["adapter_cost"] = {k: pol.cost[k] - before[k] for k in pol.cost}
        rec["latency_s"] = round(time.time() - t0, 1)
        pol.observe({"turn": ti, "topic": turn["topic"], "user": turn["user"], "answer": answer, "msgs": new_msgs})
        turns.append(rec)
        log(f"{task['id']}/{policy} t{ti}/{task['T']} hist={rec['history_tokens']} in={rec['in_tok']} {info}")
    return {"task_id": task["id"], "domain": task["domain"], "policy": policy, "rollout": rollout,
            "agent_model": C.AGENT_MODEL, "budget": C.BUDGET, "turns": turns,
            "total_in": sum(t["in_tok"] for t in turns), "peak_in": max(t["peak_in"] for t in turns),
            "total_out": sum(t["out_tok"] for t in turns), "steps": sum(len(t["steps"]) for t in turns),
            "adapter_cost": pol.cost, "wall_s": round(time.time() - t_start, 1),
            "n_forks": sum(bool(t["adapter"].get("fork")) for t in turns),
            "n_rejoins": sum(bool(t["adapter"].get("rejoined")) for t in turns)}
