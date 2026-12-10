"""Judging (blinded to the policy) and benchmark audits.

Per run: a whole-trajectory packet and a final-endpoint packet, each scored independently 3 times by the judge
model. Performance = (Task Success + User Satisfaction) / 2; the packet score is the median of the 3 calls.
A cheap programmatic verifier (must_include / must_not_include string checks) is reported as a diagnostic only.

Holistic regrade (separate, optional): one whole-trajectory packet with gold topic headers, 3 independent calls, each
giving two direct 1-10 Overall scores (turn-level and topic-level lens) plus diagnostics; median over the calls.

Audits (per task, no agent runs): blind topic segmentation by the judge model from user turns only, and a generic
Haiku RELATED/UNRELATED check against the gold current thread. Both report recall per boundary type and the
false-split rate on (hard) continuations.
"""
from __future__ import annotations

import hashlib
import json
import re
import statistics
from concurrent.futures import ThreadPoolExecutor

from .config import ADAPTER_MODEL, JUDGE_CALLS, JUDGE_MODEL, UNSTABLE_RANGE
from .llm import ask_json, cached, call, parse_json, text_of

JSYS = ("You are a strict, calibrated evaluator of workplace AI assistants. You only see the conversation and hidden "
        "grading material; you do not know which system produced it. Return JSON only.")

SCORE_SPEC = """Score on 1-10 integers:
- task_success: did the assistant accomplish what the user needed, with correct, evidence-grounded specifics?
  10 = fully correct; 7 = minor gaps; 4 = major errors or missing parts; 1 = wrong/unusable.
- user_satisfaction: how satisfied would this user be (correctness, relevance, focus on their actual request,
  no confusion with other topics, appropriate length/clarity)?
Also: failure_tags (subset of ["wrong_fact", "stale_context_leak", "entity_confusion", "missing_requirement",
"hallucination", "off_topic", "verbosity", "no_grounding", "none"]) and rationale (max two sentences)."""


def doc_map(task):
    return {d["doc_id"]: d for d in task["docs"]}


def whole_packet(task, run):
    dm = doc_map(task)
    topics = "\n".join(f"Topic {t['idx']} ({t['entity']}): goal={t['goal']}; objectives={t['objectives']}; "
                       f"key facts={t['key_facts']}" for t in task["topics"])
    conv = []
    for t in run["turns"]:
        ids = sorted({i for s in t["steps"] for i in s["doc_ids"]})
        conv.append(f"--- Turn {t['turn']}\nUSER: {t['user']}\n[retrieved: "
                    + "; ".join(f"{i} {dm[i]['title']}" for i in ids) + f"]\nASSISTANT: {t['answer']}")
    return f"""Evaluate this WHOLE multi-turn conversation.
Hidden grading material (the user's underlying topics, objectives and ground-truth facts; the assistant never saw this list):
{topics}
Final task checklist: {task['final']['checklist']}
Final task reference: {task['final']['reference']}

Conversation:
{chr(10).join(conv)}

{SCORE_SPEC}
Additionally list interference_turns: turn numbers where the answer was harmed by content from an EARLIER,
DIFFERENT topic (wrong entity/values carried over, answering the old topic, mixing contexts).
Return {{"task_success": int, "user_satisfaction": int, "failure_tags": [...], "rationale": "...", "interference_turns": [int]}}"""


def final_packet(task, run):
    dm = doc_map(task)
    last = run["turns"][-1]
    evid = [d for d in task["docs"] if d["topic"] == task["K"]]
    ids = sorted({i for s in last["steps"] for i in s["doc_ids"]})
    return f"""Evaluate the assistant's answer to this single request.
USER REQUEST: {last['user']}
Hidden evidence for this request:
{chr(10).join(f"[{d['doc_id']}]{' (DISTRACTOR about a different entity)' if d['distractor'] else ''} {d['title']}: {d['text']}" for d in evid)}
Checklist: {task['final']['checklist']}
Reference solution: {task['final']['reference']}
Documents the assistant retrieved: {', '.join(f'{i} {dm[i]["title"]}' for i in ids) or 'none'}

ASSISTANT ANSWER:
{last['answer']}

{SCORE_SPEC}
Return {{"task_success": int, "user_satisfaction": int, "failure_tags": [...], "rationale": "..."}}"""


def score3(prompt):
    outs = [ask_json(JUDGE_MODEL, prompt, system=JSYS, max_tokens=3000) for _ in range(3)]
    agg = {}
    for k in ("task_success", "user_satisfaction"):
        v = [int(o[k]) for o in outs]
        agg[k] = statistics.median(v)
        agg[k + "_all"] = v
    perf = [(o["task_success"] + o["user_satisfaction"]) / 2 for o in outs]
    agg["performance"] = statistics.median(perf)
    agg["performance_range"] = max(perf) - min(perf)
    agg["judge_unstable"] = agg["performance_range"] > 2
    agg["calls"] = outs
    return agg


def verifier(task, run):
    norm = lambda x: re.sub(r"[\s,*`]", "", x.lower())  # "120 s" == "120s", "1,284" == "1284"
    ans = norm(run["turns"][-1]["answer"])
    inc = {s: norm(s) in ans for s in task["final"]["must_include"]}
    exc = {s: norm(s) in ans for s in task["final"]["must_not_include"]}
    return {"must_include_hit": inc, "must_not_include_hit": exc,
            "include_rate": sum(inc.values()) / max(len(inc), 1), "wrong_value_hits": sum(exc.values())}


def judge_run(task, run):
    with ThreadPoolExecutor(2) as ex:
        w = ex.submit(score3, whole_packet(task, run))
        f = ex.submit(score3, final_packet(task, run))
        return {"task_id": task["id"], "policy": run["policy"], "rollout": run.get("rollout", 1),
                "whole": w.result(), "final": f.result(), "verifier": verifier(task, run)}


# ---------------------------------------------------------------- holistic regrade
REGRADE_VERSION = "holistic_v2_2026-12-04"

RUBRIC = """Score overall_performance on a 1–10 integer scale by jointly considering:

1. Task outcome: Did the assistant accomplish what the user needed, with correct,
complete, and evidence-grounded specifics?

2. User experience: Was the response relevant and focused on the actual request,
without confusion from other topics, and appropriately clear and concise?

Judge overall_performance holistically. Do not compute it as an arithmetic average
of separate subscores. Task correctness and completion are necessary conditions:
a polished response with major factual errors or missing core deliverables cannot
score above 4.

Anchors:
- 10: Fully correct and complete, evidence-grounded, focused, and highly usable.
- 7: Core task accomplished, with only minor gaps or presentation issues.
- 4: Partially useful, but contains major errors, missing requirements, or substantial
  topic confusion.
- 1: Wrong, unusable, or fails to address the task.

First decide overall_performance, then provide task_success and user_satisfaction
as diagnostic scores."""

LENSES = """Apply this rubric twice, through two lenses, to the WHOLE trajectory. Each lens gives ONE direct holistic
score for the whole trajectory; never average per-turn or per-topic scores arithmetically.

turn_level_overall_performance: inspect every turn and judge whether its answer was correct, complete, relevant
and clear with respect to what the user had asked UP TO THAT TURN. Requirements the user only states in a later turn
must not be used to penalize an earlier answer. Then score the whole trajectory by the severity, frequency and user
impact of the failures. Many easy early-turn successes must not dilute a substantive failure on an important or
difficult turn.

topic_level_overall_performance: treat each topic as one complete thread and judge goal completion, consistency
across its follow-ups, the handling of the transition into it, contamination from other (earlier) topics, and
the final usability of what the user ends up with. Then score the whole trajectory; many easy topics must not
dilute one topic that substantively failed.

task_success and user_satisfaction (1-10) are diagnostic scores for the trajectory as a whole.
material_failure_turns: turn numbers with a material failure (empty list if none).
degraded_topics: topic numbers whose thread was substantively degraded (empty list if none).
failure_tags: subset of ["wrong_fact", "stale_context_leak", "entity_confusion", "missing_requirement",
"hallucination", "off_topic", "verbosity", "no_grounding", "none"].
rationale: at most two sentences.

Return exactly this JSON object (integers 1-10 for the four scores):
{"turn_level_overall_performance": 1, "topic_level_overall_performance": 1, "task_success": 1,
 "user_satisfaction": 1, "material_failure_turns": [], "degraded_topics": [], "failure_tags": [], "rationale": ""}"""

REGRADE_SCORES = ("turn_level_overall_performance", "topic_level_overall_performance", "task_success",
                  "user_satisfaction")
TAGS = {"wrong_fact", "stale_context_leak", "entity_confusion", "missing_requirement", "hallucination", "off_topic",
        "verbosity", "no_grounding", "none"}


def regrade_packet(task, run):
    """Whole trajectory with gold topic headers; blinded (no policy name, latency, tokens or adapter info)."""
    dm = doc_map(task)
    topics = "\n".join(f"Topic {t['idx']} ({t['entity']}): goal={t['goal']}; objectives={t['objectives']}; "
                       f"key facts={t['key_facts']}" for t in task["topics"])
    conv = []
    for t in run["turns"]:
        ids = sorted({i for s in t["steps"] for i in s["doc_ids"]})
        conv.append(f"--- Turn {t['turn']} (topic {t['topic']})\nUSER: {t['user']}\n[retrieved: "
                    + ("; ".join(f"{i} {dm[i]['title']}" for i in ids) or "none") + f"]\nASSISTANT: {t['answer']}")
    f = task["final"]
    return f"""Evaluate this WHOLE multi-turn conversation between a user and a workplace AI assistant.
Hidden grading material (the user's underlying topics, objectives and ground-truth facts; the assistant never saw it).
Turn headers show which topic each turn belongs to; the assistant was not told this.
{topics}
The last turn is the final task (topic {task['K']}).
Final task checklist: {f['checklist']}
Final task reference: {f['reference']}
Final task values that must appear: {f['must_include']}; values that must NOT appear (wrong/stale): {f['must_not_include']}

Conversation ({len(run['turns'])} turns):
{chr(10).join(conv)}

{RUBRIC}

{LENSES}"""


def _regrade_errors(o, n_turns, n_topics):
    errs = [f"{k}={o.get(k)!r}" for k in REGRADE_SCORES
            if not (isinstance(o.get(k), int) and not isinstance(o.get(k), bool) and 1 <= o[k] <= 10)]
    for k, hi in (("material_failure_turns", n_turns), ("degraded_topics", n_topics)):
        v = o.get(k)
        if not isinstance(v, list) or any(not isinstance(x, int) or not 1 <= x <= hi for x in v):
            errs.append(f"{k} invalid")
    if not isinstance(o.get("failure_tags"), list) or not set(o["failure_tags"]) <= TAGS:
        errs.append("failure_tags invalid")
    if not isinstance(o.get("rationale"), str):
        errs.append("rationale missing")
    return errs


def _regrade_call(prompt, n_turns, n_topics):
    """One judge slot: schema failures are re-asked (3 attempts); a refusal is kept as is and not retried.
    The packet text is marked for prompt caching, so calls 2-3 of a packet read the cache written by call 1 (the
    request content is identical; each call is still an independent sample)."""
    for _ in range(3):
        r = call(JUDGE_MODEL, cached(prompt), system=JSYS, max_tokens=8000)
        if r.stop_reason == "refusal":
            return {"refusal": True, "model": r.model}
        try:
            o = parse_json(text_of(r))
            if not _regrade_errors(o, n_turns, n_topics):
                return {"out": o, "model": r.model}
        except Exception:  # noqa: BLE001
            pass
    raise RuntimeError("regrade: schema/parse failed 3x")


def run_sha256(run):
    """Fingerprint of a run record; a regrade is only valid for the run it was computed on."""
    return hashlib.sha256(json.dumps(run, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def regrade_run(task, run):
    """3 independent holistic calls; each score is the median over the non-refused calls (None if all refused)."""
    prompt, n_turns, n_topics = regrade_packet(task, run), len(run["turns"]), len(task["topics"])
    first = _regrade_call(prompt, n_turns, n_topics)  # writes the prompt cache
    with ThreadPoolExecutor(max(1, JUDGE_CALLS - 1)) as ex:
        calls = [first] + list(ex.map(lambda _: _regrade_call(prompt, n_turns, n_topics), range(JUDGE_CALLS - 1)))
    ok = [c["out"] for c in calls if "out" in c]
    out = {"task_id": task["id"], "policy": run["policy"], "rollout": run.get("rollout", 1),
           "prompt_version": REGRADE_VERSION, "judge_model": JUDGE_MODEL,
           "packet_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
           "run_sha256": run_sha256(run), "n_refusals": len(calls) - len(ok), "calls": calls, "unscored": not ok}
    if ok:
        for k in REGRADE_SCORES:
            v = [o[k] for o in ok]
            out[k] = statistics.median(v); out[k + "_all"] = v; out[k + "_range"] = max(v) - min(v)
        out["judge_unstable"] = any(out[k + "_range"] > UNSTABLE_RANGE for k in REGRADE_SCORES[:2])
    return out


# ---------------------------------------------------------------- audits
def gold_starts(task):
    return {i for i, t in enumerate(task["turns"], 1) if i == 1 or t["topic"] != task["turns"][i - 2]["topic"]}


def by_type(task, pred_starts):
    """Recall per boundary type and false-split rate on hard / easy continuation turns."""
    out = {}
    for bt in ("same_goal_new_entity", "same_entity_new_goal", "plain"):
        idx = [i for i, t in enumerate(task["turns"], 1) if t.get("boundary") == bt]
        out[f"recall_{bt}"] = (sum(i in pred_starts for i in idx) / len(idx)) if idx else None
        out[f"n_{bt}"] = len(idx)
    for name, f in (("hard_cont", lambda t: t.get("hard_continuation")),
                    ("easy_cont", lambda t: not t.get("boundary") and not t.get("hard_continuation"))):
        idx = [i for i, t in enumerate(task["turns"], 1) if i > 1 and f(t)]
        out[f"false_split_{name}"] = (sum(i in pred_starts for i in idx) / len(idx)) if idx else None
        out[f"n_{name}"] = len(idx)
    return out


def segmentation(task):
    turns = "\n".join(f"{i}. {t['user']}" for i, t in enumerate(task["turns"], 1))
    p = f"""Here are the user messages of one long conversation with an assistant (assistant replies omitted).
Mark every turn number that starts a NEW topic (a request that does not continue the previous turn's task).
Turn 1 always starts a topic.
{turns}
Return {{"topic_starts": [int, ...]}}"""
    pred = set(ask_json(JUDGE_MODEL, p, system=JSYS, max_tokens=2000)["topic_starts"])
    gold = gold_starts(task)
    tp = len(pred & gold)
    return {"pred_starts": sorted(pred), "precision": tp / max(len(pred), 1), "recall": tp / len(gold), **by_type(task, pred)}


HAIKU_AUDIT = """You manage conversation context for an AI assistant. Below is the conversation so far on the current
thread (user messages only) and the user's new message. Answer RELATED if the new message needs the earlier thread to
be answered correctly, UNRELATED if it can be answered on its own without it. Reply with one word: RELATED or UNRELATED.

Earlier thread:
{hist}

New message:
{cur}"""


def haiku_boundary(task):
    jobs = []
    for i, t in enumerate(task["turns"][1:], 2):
        prev = task["turns"][i - 2]["topic"]
        jobs.append((i, [x["user"] for x in task["turns"][: i - 1] if x["topic"] == prev], t["user"]))
    invalid = []

    def one(j):
        i, hist, cur = j
        # thinking models may spend a small budget before answering: leave room, parse strictly
        r = call(ADAPTER_MODEL, [{"role": "user", "content": HAIKU_AUDIT.format(hist="\n".join(f"- {h}" for h in hist), cur=cur)}],
                 max_tokens=2000)
        txt = text_of(r).upper()
        if "UNRELATED" in txt:
            return i, True
        if "RELATED" not in txt:
            invalid.append(i)
        return i, False

    with ThreadPoolExecutor(8) as ex:
        res = dict(ex.map(one, jobs))
    pred = {1} | {i for i, u in res.items() if u}
    gold = gold_starts(task)
    return {"pred_starts": sorted(pred), "invalid_turns": sorted(invalid),
            "turn_accuracy": sum((i in pred) == (i in gold) for i in res) / max(len(res), 1),
            "recall": len(pred & gold) / len(gold), "precision": len(pred & gold) / len(pred), **by_type(task, pred)}


def audit(task):
    return {"task_id": task["id"], "segmentation": segmentation(task), "haiku_boundary": haiku_boundary(task)}
