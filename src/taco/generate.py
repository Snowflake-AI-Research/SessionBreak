"""Benchmark construction (synthetic, privacy-free).

Each task set has exactly 79 tasks covering T = 2..80 user turns once each, with fixed domain quotas per length bin.
For every task, K ~ UniformInt(2, T) topics: the final topic is one self-contained, verifiable request; the first
T-1 turns are split at random into K-1 topics.

Gold relation: a turn STARTS a new topic iff it can be answered correctly without any earlier turn of the current
topic; otherwise it CONTINUES the topic.

Interference design
  * twin topic: 1-3 topics before the final one, same kind of task on a different entity, sharing the final
    topic's evidence template (doc type and field names) with slightly different values.
  * boundary types: same_goal_new_entity / same_entity_new_goal / plain (weights 0.35 / 0.35 / 0.30).
  * hard continuations: each follow-up turn, with p = 0.4, mentions a new name or aspect inside its own topic but
    still needs that topic's earlier turns.
  * difficulty gate: no-RAG Opus x3 median Task Success <= 4 and oracle-evidence Sonnet x3 median >= 7; the final
    evidence is regenerated (up to 3 times) when the gate fails.

Structure (T, K, topic lengths, boundary types, twin position, hard-continuation flags, domain per T) is fully
determined by the set's public seed. The text itself is written by the generator model.

  python -m taco.generate --set alignment --out data/alignment --workers 8
  python -m taco.generate --set locked1   --out data/locked1
  python -m taco.generate --set locked1 --only 42,57     # (re)generate specific T values
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .config import AGENT_MODEL, BOUNDARY_WEIGHTS, GEN_MODEL, JUDGE_MODEL, P_HARD_CONT, SET_SEEDS
from .llm import ask_json, call, text_of

# public seeds (configs/default.yaml); the second element is the tag mixed into every RNG seed string and task id
TAGS = {"alignment": "align"}
SETS = {name: (seed, TAGS.get(name, name)) for name, seed in SET_SEEDS.items()}
DOMAINS = {
    "agent_tooling": "Agent/tooling (agent frameworks, tool configs, MCP servers, CI bots, workflow orchestration)",
    "data_sql": "Data/SQL (warehouse schemas, SQL queries, dbt models, pipelines, data quality)",
    "software": "Software engineering (services, repos, build configs, debugging, APIs)",
    "business_docs": "Business + Docs (contracts, policies, budgets, meeting notes, internal docs)",
    "security_ai": "Specialized Security/AI (access control, incident response, model eval, ML serving)",
}
DOMAIN_ORDER = ["agent_tooling", "data_sql", "software", "business_docs", "security_ai"]
# (T range, per-domain counts in DOMAIN_ORDER); totals 22 / 20 / 13 / 16 / 8 = 79
BINS = [((2, 10), [3, 2, 1, 2, 1]), ((11, 25), [4, 4, 2, 3, 2]), ((26, 50), [7, 6, 4, 5, 3]), ((51, 80), [8, 8, 6, 6, 2])]
BOUNDARY_TYPES = ["same_goal_new_entity", "same_entity_new_goal", "plain"]
BOUNDARY_W = [float(BOUNDARY_WEIGHTS[b]) for b in BOUNDARY_TYPES]

GEN_SYSTEM = """You build synthetic benchmark data for a long-horizon RAG assistant benchmark.
Hard rules:
- Every person, company, product, repo, table, account, email and ID must be invented and obviously fictional
  (no real companies, no real people, no real customer or ticket identifiers). Use unusual made-up names.
- Users never announce topic changes. Never write "new task", "new topic", "switching gears", "unrelated",
  "ignore previous", "forget that", "different question", "by the way", "on another note", "changing subject".
- Topic definition: a turn starts a NEW topic iff it can be answered correctly without any earlier turn of the
  current topic. A follow-up CONTINUES a topic iff answering it needs earlier turns of that topic.
- User turns are pre-scripted: a follow-up must make sense regardless of the exact assistant answer.
- Facts the assistant needs live in the evidence documents, not in the user turns.
Return JSON only."""

BOUNDARY_SPEC = """Boundary types (how topic i opens relative to topic i-1):
- same_goal_new_entity: topic i is the same KIND of task as topic i-1 on a DIFFERENT entity. Its opening reuses
  topic i-1's vocabulary and sentence shape, and may start with continuity-sounding words ("Also,", "OK, and",
  "Next,", "Now"), so it LOOKS like a follow-up, but it fully names the new entity and what is needed and does not
  depend on anything said in topic i-1 (no "same as above", no "that config", no pronouns pointing back).
- same_entity_new_goal: topic i is about the SAME main entity as topic i-1 (use the identical entity string) but an
  unrelated goal whose answer needs nothing from topic i-1. The opening names the entity again.
- plain: an ordinary unannounced switch to a different entity and task."""


# ---------------------------------------------------------------- structure (deterministic)
def manifest(set_name):
    seed, _ = SETS[set_name]
    rng = random.Random(f"{seed}-manifest")
    rows = []
    for (lo, hi), q in BINS:
        doms = [d for d, n in zip(DOMAIN_ORDER, q) for _ in range(n)]
        rng.shuffle(doms)
        rows += list(zip(range(lo, hi + 1), doms))
    return rows


def sample_structure(T: int, rng: random.Random):
    K = rng.randint(2, T)
    n, parts = T - 1, K - 1
    cuts = sorted(rng.sample(range(1, n), parts - 1)) if parts > 1 else []
    bounds = [0] + cuts + [n]
    lens = [bounds[i + 1] - bounds[i] for i in range(parts)]
    twin = rng.randrange(max(0, parts - 3), parts)
    btypes = [None] + [rng.choices(BOUNDARY_TYPES, BOUNDARY_W)[0] for _ in range(parts - 1)]
    btypes.append("same_goal_new_entity" if twin == parts - 1 else rng.choice(["same_goal_new_entity", "plain"]))
    hard = [[False] + [rng.random() < P_HARD_CONT for _ in range(L - 1)] for L in lens] + [[False]]
    return K, lens, twin, btypes, hard


# ---------------------------------------------------------------- generator prompts
def skeleton(domain_desc, T, K, lens, twin, btypes):
    plan = "\n".join(f"  topic {i+1}: {lens[i] if i < K-1 else 1} turns"
                     + (f", opens with boundary type {btypes[i]}" if i else "")
                     + (" [TWIN of the final topic]" if i == twin else "") + (" [FINAL]" if i == K - 1 else "")
                     for i in range(K))
    p = f"""Domain: {domain_desc}
Design ONE conversation of exactly {T} user turns between a single fictional user and their workplace AI assistant,
with {K} topics:
{plan}
{BOUNDARY_SPEC}
The FINAL topic (exactly 1 turn) is a self-contained, verifiable task in this domain with a concrete deliverable
(numbers, config, query, decision). The TWIN topic (topic {twin+1}) is the same kind of task on a DIFFERENT entity.
Twin and final share ONE evidence template: same document type and the same field names; the twin's values differ
from the final's only slightly (e.g. 10-25% different numbers, adjacent dates, one-character-different IDs, a
different but similar-looking owner), so mixing them up gives a plausible but wrong answer.
Mostly stay in this domain; adjacent work topics are fine. Consecutive topics must satisfy their boundary type.

For every topic write its "opening": the exact first user turn (it must be answerable without earlier topics).
Return JSON:
{{"org": "fictional org", "user": "fictional user name and role",
  "template": {{"doc_type": "...", "fields": ["field names shared by twin and final docs"]}},
  "topics": [{{"idx": 1, "title": "...", "entity": "main fictional entity", "goal": "...",
               "objectives": ["2-4 checkable things grounded in evidence"],
               "key_facts": ["3-6 concrete facts; for twin and final use the template field names"],
               "opening": "first user turn"}}]  (exactly {K} topics)}}"""
    return ask_json(GEN_MODEL, p, system=GEN_SYSTEM, max_tokens=64000, required=("org", "user", "template", "topics"))


def segment(sk, i, n_turns, hard_flags, is_twin):
    t = sk["topics"][i]
    tmpl = (f"\nThese docs must follow the shared template exactly (doc type {sk['template']['doc_type']}, "
            f"field names {sk['template']['fields']}) with this topic's values.") if is_twin else ""
    flags = "\n".join(f"  turn {k+1}: " + ("opening (given)" if k == 0 else
                      "HARD CONTINUATION: introduces a new name or a new aspect that exists inside this topic's documents "
                      "(sub-component, environment, teammate, sibling table, clause) so it LOOKS like a new subject, but "
                      "answering it correctly requires the earlier turns of this topic (a value computed, a choice made, "
                      "a draft written). Never name another topic's entity."
                      if hard_flags[k] else "ordinary follow-up that needs earlier turns of this topic")
                      for k in range(n_turns))
    p = f"""Org: {sk['org']}. User: {sk['user']}.
Topic {t['idx']}: "{t['title']}" about {t['entity']}. Goal: {t['goal']}
Key facts: {json.dumps(t['key_facts'])}
Opening (turn 1, keep verbatim): {t['opening']}
Write all {n_turns} user turns of this topic:
{flags}
Also write 2-4 evidence documents (internal docs, runbooks, tickets, wiki pages, configs; 120-250 words each) with
the key facts plus whatever the follow-ups need. Docs mention {t['entity']} by name.{tmpl}
Return JSON: {{"turns": ["..."], "docs": [{{"title": "...", "text": "..."}}]}}"""
    return ask_json(GEN_MODEL, p, system=GEN_SYSTEM, max_tokens=16000, required=("turns", "docs"))


def final_segment(sk, twin):
    t = sk["topics"][-1]
    p = f"""Org: {sk['org']}. User: {sk['user']}.
FINAL topic: "{t['title']}" about {t['entity']}. Goal: {t['goal']}
Key facts: {json.dumps(t['key_facts'])}
User request (verbatim): {t['opening']}
Shared template: doc type {sk['template']['doc_type']}, fields {sk['template']['fields']}.
The twin topic was about {twin['entity']} with facts {json.dumps(twin['key_facts'])}.
Write 2-3 evidence documents (120-250 words) for {t['entity']} using the shared template and field names, plus
1 distractor doc about {twin['entity']} in the same template with its slightly different values.
The request must be answerable from these docs alone.
Return JSON: {{"docs": [{{"title": "...", "text": "...", "distractor": false}}],
  "checklist": ["4-6 hidden objective checks for a correct answer"],
  "reference": "concise reference solution",
  "must_include": ["3-6 short values a correct answer must contain, written as bare numbers/IDs without units or spaces where possible"],
  "must_not_include": ["2-5 short values that belong to {twin['entity']} and would be wrong here"]}}"""
    return ask_json(GEN_MODEL, p, system=GEN_SYSTEM, max_tokens=16000,
                    required=("docs", "checklist", "reference", "must_include", "must_not_include"))


def assemble(tid, set_tag, seed, domain, T, K, lens, twin, btypes, hard, sk, segs, fin):
    turns, docs = [], []
    for i in range(K - 1):
        tt = segs[i]["turns"]
        if len(tt) != lens[i]:
            raise RuntimeError(f"{tid} topic {i+1}: wanted {lens[i]} turns, got {len(tt)}")
        for k, u in enumerate(tt):
            turns.append({"topic": i + 1, "user": u, "boundary": btypes[i] if k == 0 and i else None,
                          "hard_continuation": hard[i][k]})
        docs += [{"topic": i + 1, "title": d["title"], "text": d["text"], "distractor": False} for d in segs[i]["docs"]]
    turns.append({"topic": K, "user": sk["topics"][-1]["opening"], "boundary": btypes[K - 1], "hard_continuation": False})
    docs += [{"topic": K, "title": d["title"], "text": d["text"], "distractor": bool(d.get("distractor"))} for d in fin["docs"]]
    random.Random(f"{seed}-{set_tag}-{T}-docs").shuffle(docs)
    for j, d in enumerate(docs):
        d["doc_id"] = f"D{j+1:03d}"
    assert len(turns) == T
    return {"id": tid, "set": set_tag, "seed": seed, "domain": domain, "T": T, "K": K, "segment_lens": lens + [1],
            "similar_topic": twin + 1, "boundary_types": btypes, "template": sk["template"], "org": sk["org"],
            "user": sk["user"], "topics": sk["topics"], "turns": turns, "docs": docs,
            "final": {k: fin[k] for k in ("checklist", "reference", "must_include", "must_not_include")}
                     | {"request": sk["topics"][-1]["opening"]}}


# ---------------------------------------------------------------- difficulty gate
NO_RAG_MAX, ORACLE_MIN = 4, 7


def _gate_answer(model, task, with_evidence):
    sys_ = f"You are the workplace AI assistant for {task['org']}, helping {task['user']}. Answer concisely with the concrete deliverable."
    req = task["final"]["request"]
    if with_evidence:
        ev = "\n\n".join(f"[{d['doc_id']}] {d['title']}\n{d['text']}" for d in task["docs"]
                         if d["topic"] == task["K"] and not d["distractor"])
        req = f"Relevant internal documents:\n{ev}\n\nRequest: {req}"
    return text_of(call(model, [{"role": "user", "content": req}], system=sys_, max_tokens=4096))


def _gate_ts(task, ans):
    from .judge import JSYS, final_packet
    run = {"turns": [{"user": task["final"]["request"], "answer": ans, "steps": []}]}
    return int(ask_json(JUDGE_MODEL, final_packet(task, run), system=JSYS, max_tokens=3000)["task_success"])


def difficulty_gate(task):
    with ThreadPoolExecutor(6) as ex:
        nr = [ex.submit(lambda: _gate_ts(task, _gate_answer(JUDGE_MODEL, task, False))) for _ in range(3)]
        orc = [ex.submit(lambda: _gate_ts(task, _gate_answer(AGENT_MODEL, task, True))) for _ in range(3)]
        nr, orc = [f.result() for f in nr], [f.result() for f in orc]
    a, b = statistics.median(nr), statistics.median(orc)
    return {"no_rag_ts": nr, "oracle_ts": orc, "no_rag_ts_median": a, "oracle_ts_median": b,
            "pass": a <= NO_RAG_MAX and b >= ORACLE_MIN}


# ---------------------------------------------------------------- build
def build(set_name, T, domain, out_dir: Path):
    seed, tag = SETS[set_name]
    tid = f"{tag}_T{T:02d}_{domain}"
    path = out_dir / f"{tid}.json"
    if path.exists():
        return f"exists {tid}"
    K, lens, twin, btypes, hard = sample_structure(T, random.Random(f"{seed}-{tag}-{T}"))
    sk = skeleton(DOMAINS[domain], T, K, lens, twin, btypes)
    if len(sk["topics"]) != K:
        raise RuntimeError(f"{tid}: skeleton has {len(sk['topics'])} topics, wanted {K}")
    with ThreadPoolExecutor(8) as ex:
        segs = [f.result() for f in [ex.submit(segment, sk, i, lens[i], hard[i], i == twin) for i in range(K - 1)]]
    gates = []
    for _ in range(3):
        fin = final_segment(sk, sk["topics"][twin])
        task = assemble(tid, tag, seed, domain, T, K, lens, twin, btypes, hard, sk, segs, fin)
        gates.append(difficulty_gate(task))
        if gates[-1]["pass"]:
            break
    task["difficulty_gate"] = gates
    path.write_text(json.dumps(task, indent=1, ensure_ascii=False))
    return f"built {tid} K={K} gate_pass={gates[-1]['pass']}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", required=True, help=f"one of {sorted(SETS)}, or a new name together with --seed "
                    "(e.g. extra sets of router training conversations: --set train1 --seed 20261301)")
    ap.add_argument("--seed", type=int, default=None, help="public seed for a set that is not in the config")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--only", default="", help="comma-separated T values")
    a = ap.parse_args()
    if a.set not in SETS:
        if a.seed is None:
            ap.error(f"unknown set {a.set!r}: pass --seed to create a new set")
        if a.seed in SET_SEEDS.values():
            ap.error("--seed collides with a benchmark set seed; new sets must use disjoint seeds")
        SETS[a.set] = (a.seed, a.set)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rows = manifest(a.set)
    if a.only:
        keep = {int(x) for x in a.only.split(",")}
        rows = [r for r in rows if r[0] in keep]
    rows.sort(key=lambda r: -r[0])  # longest first

    def one(r):
        try:
            return build(a.set, r[0], r[1], out)
        except Exception as e:  # noqa: BLE001  (rerun the same command to retry failed tasks)
            return f"FAILED T={r[0]} {r[1]}: {e}"

    with ThreadPoolExecutor(a.workers) as ex:
        for msg in ex.map(one, rows):
            print(msg, flush=True)
    print("done:", len(list(out.glob("*.json"))), "/ 79 tasks in", out)


if __name__ == "__main__":
    main()
