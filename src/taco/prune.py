"""LongLLMLingua server for the `longllmlingua` policy (question-aware coarse-to-fine prompt compression).

Config: llmlingua==0.2.2, PromptCompressor(model_name="NousResearch/Llama-2-7b-hf"),
compress_prompt(contexts, question=..., target_token=..., rank_method="longllmlingua",
condition_in_question="after_condition", reorder_context="sort", dynamic_context_compression_ratio=0.3,
condition_compare=True, context_budget="+100").

Budget: target_token is counted with the benchmark's budget tokenizer, while llmlingua counts with its own. When the
output is over budget, the server retries with a proportionally smaller target (up to 4 tries) and finally
hard-truncates; retries and truncation are reported in every response.

  python -m taco.prune serve --queue queues/prune
"""
from __future__ import annotations

import argparse
import os
import re
import time
import unicodedata

from .config import BUDGET_TOKENIZER

MODEL = os.environ.get("TACO_PRUNE_MODEL", "NousResearch/Llama-2-7b-hf")
CFG = dict(rank_method="longllmlingua", condition_in_question="after_condition", reorder_context="sort",
           dynamic_context_compression_ratio=0.3, condition_compare=True, context_budget="+100")
_SPACES = re.compile(r"[ \t ]+")


def sanitize(s):
    """llmlingua 0.2.2 asserts that the Llama tokenizer round-trips the text; normalize text that may not."""
    s = unicodedata.normalize("NFKC", s or "").replace("\r\n", "\n").replace("\r", "\n")
    s = "".join(ch for ch in s if ch in "\n\t" or unicodedata.category(ch) not in ("Cc", "Cf", "Cs", "Co"))
    return "\n".join(_SPACES.sub(" ", line).strip() for line in s.split("\n"))


class Pruner:
    def __init__(self):
        from llmlingua import PromptCompressor
        from tokenizers import Tokenizer
        self.pc = PromptCompressor(model_name=MODEL, device_map="cuda")
        self.btok = Tokenizer.from_pretrained(BUDGET_TOKENIZER)

    def n(self, s):
        return len(self.btok.encode(s).ids)

    def handle(self, d):
        contexts = [c for c in (sanitize(c) for c in d["contexts"]) if c.strip()]
        question = sanitize(d.get("question") or "")
        if not contexts:  # nothing older than the preserved last turn
            return {"compressed_prompt": "", "origin_tokens": 0, "empty_contexts": True}
        target = int(d["target_token"])
        t0 = time.time()
        ascii_fallback = False
        tgt, out = target, None
        for retries in range(4):
            try:
                out = self.pc.compress_prompt(contexts, question=question, target_token=tgt, **CFG)
            except AssertionError:  # tokenizer round-trip assertion inside llmlingua: retry with ASCII question
                ascii_fallback = True
                out = self.pc.compress_prompt(contexts, question=question.encode("ascii", "ignore").decode(),
                                              target_token=tgt, **CFG)
            n = self.n(out["compressed_prompt"])
            if n <= target:
                break
            tgt = max(64, int(tgt * target / n * 0.95))
        text = out["compressed_prompt"]
        truncated = self.n(text) > target
        if truncated:
            text = self.btok.decode(self.btok.encode(text).ids[:target])
        return {"compressed_prompt": text, "origin_tokens": out.get("origin_tokens"), "ratio": out.get("ratio"),
                "budget_tokens": self.n(text), "retries": retries, "truncated": truncated,
                "ascii_fallback": ascii_fallback, "latency_s": time.time() - t0}


def main():
    from . import fqueue
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["serve"])
    ap.add_argument("--queue", required=True)
    a = ap.parse_args()
    p = Pruner()
    fqueue.serve(a.queue, p.handle, {"model": MODEL, "cfg": CFG})


if __name__ == "__main__":
    main()
