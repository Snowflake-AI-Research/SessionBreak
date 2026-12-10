"""Thin wrapper around the Anthropic Messages API with patient retries and JSON helpers.

Credentials come from the environment only: ANTHROPIC_API_KEY (or ANTHROPIC_AUTH_TOKEN) and, optionally,
ANTHROPIC_BASE_URL for an Anthropic-compatible endpoint. Nothing is ever written to logs or result files.
"""
from __future__ import annotations

import json
import os
import random
import re
import time

import threading

import anthropic

from . import config as C

_client = None


class TokenBudget:
    """Client-side input-token budget (tokens per sliding 60 s) for one model. Each call reserves its estimated
    input tokens before it is sent; the reservation is replaced by the measured cost when it returns
    (input + cache writes + cache_weight * cache reads). A 429 lowers the budget to 85% for the rest of the process,
    so a rate that once hit the provider limit is never probed again."""

    def __init__(self, tpm, cache_weight):
        self.tpm, self.cache_weight = tpm, cache_weight
        self.win, self.cv = [], threading.Condition()

    def _used(self, now):
        self.win = [w for w in self.win if now - w[0] < 60]
        return sum(w[1] for w in self.win)

    def acquire(self, est):
        with self.cv:
            while True:
                now = time.time()
                if self._used(now) + est <= self.tpm or not self.win:
                    ent = [now, est]; self.win.append(ent); return ent
                self.cv.wait(1.0)

    def release(self, ent, usage=None, throttled=False):
        with self.cv:
            if usage is not None:
                ent[1] = usage.input_tokens + (usage.cache_creation_input_tokens or 0) + \
                    self.cache_weight * (usage.cache_read_input_tokens or 0)
            if throttled:
                self.tpm = max(50_000, int(self.tpm * 0.85))
            self.cv.notify_all()


JUDGE_BUDGET = TokenBudget(C.JUDGE_TPM, C.JUDGE_TPM_CACHE_WEIGHT) if C.JUDGE_TPM > 0 else None


def client() -> anthropic.Anthropic:
    global _client
    if _client is None:
        # with a judge token budget every 429 must reach our loop, so the SDK's own retries are off
        kw = {"max_retries": 0 if JUDGE_BUDGET else 8, "timeout": 900}
        if os.environ.get("ANTHROPIC_BASE_URL"):
            kw["base_url"] = os.environ["ANTHROPIC_BASE_URL"]
        if os.environ.get("ANTHROPIC_AUTH_TOKEN") and not os.environ.get("ANTHROPIC_API_KEY"):
            kw["auth_token"] = os.environ["ANTHROPIC_AUTH_TOKEN"]
        _client = anthropic.Anthropic(**kw)
    return _client


def _estimate(messages, system):
    n = len(json.dumps(messages, ensure_ascii=False)) + len(json.dumps(system, ensure_ascii=False) if system else "")
    return int(n / 2.4) + 500  # ~2.4 characters per token on this benchmark's English text


def cached(prompt: str):
    """A single user message whose text is marked for prompt caching (repeated judge calls on one packet)."""
    return [{"role": "user", "content": [{"type": "text", "text": prompt, "cache_control": {"type": "ephemeral"}}]}]


def call(model: str, messages, system=None, max_tokens=4000, tools=None, temperature=None):
    """messages.create with retries. Rate limits (429) and overload (529) are retried for up to ~2.5 h so a
    throttled request never kills a long trajectory; other transient errors get 12 tries. Judge-model calls go
    through JUDGE_BUDGET when judge.tpm is set in the config."""
    kw = dict(model=model, max_tokens=max_tokens, messages=messages)
    if system is not None:
        kw["system"] = system
    if tools:
        kw["tools"] = tools
    if temperature is not None:
        kw["temperature"] = temperature
    budget = JUDGE_BUDGET if model == C.JUDGE_MODEL else None
    other = 0
    for attempt in range(60):
        ent = budget.acquire(_estimate(messages, system)) if budget else None
        usage, throttled = None, False
        try:
            r = client().messages.create(**kw)
            usage = r.usage
            return r
        except (anthropic.APIStatusError, anthropic.APIConnectionError) as e:
            code = getattr(e, "status_code", 0)
            if code in (400, 401, 403, 404):
                raise
            throttled = code in (429, 529) or isinstance(e, anthropic.RateLimitError)
            other += not throttled
            if attempt == 59 or other >= 12:
                raise
        finally:
            if budget:
                budget.release(ent, usage, throttled)
        time.sleep(min(180 if throttled else 90, 5 * 2 ** min(attempt, 6)) * (0.5 + random.random()))


def text_of(resp) -> str:
    return "".join(b.text for b in resp.content if b.type == "text")


def parse_json(s: str):
    s = s.strip()
    m = re.search(r"```(?:json)?\s*(.*?)```", s, re.S)
    if m:
        s = m.group(1)
    starts = [i for i in (s.find("{"), s.find("[")) if i >= 0]
    if not starts:
        raise ValueError("no JSON object in response")
    return json.loads(s[min(starts):])


def ask_json(model, prompt, system=None, max_tokens=8000, tries=3, required=()):
    last = None
    for _ in range(tries):
        r = call(model, [{"role": "user", "content": prompt}], system=system, max_tokens=max_tokens)
        try:
            out = parse_json(text_of(r))
            missing = [k for k in required if k not in out]
            if missing:
                raise KeyError(f"missing keys {missing} (stop_reason={r.stop_reason})")
            return out
        except Exception as e:  # noqa: BLE001
            last = e
    raise RuntimeError(f"JSON generation failed after {tries} tries: {last}")
