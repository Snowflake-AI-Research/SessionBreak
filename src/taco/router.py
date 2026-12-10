"""TACO router: a one-token RELATED/UNRELATED classifier served from any Hugging Face causal LM checkpoint.

The router reads the active branch as numbered Questions/Answers plus the new question (format below), and returns
margin = logit(NO) - logit(YES) for the next token. The agent FORKs (starts a new branch from the root) iff
margin > tau. Thresholds tau are calibrated per checkpoint on the alignment set (see taco.calibrate).

The checkpoint is NOT part of this repository. Any checkpoint fine-tuned to answer YES (related) / NO (unrelated)
to this prompt works:

  python -m taco.router serve --ckpt /path/to/router_ckpt --queue queues/router
"""
from __future__ import annotations

import argparse

ROUTER_SYSTEM_PROMPT = """You are given a multi-turn conversation between a user and a coding/analysis assistant, written as numbered Questions (from the user) and Answers (from the assistant). The LAST line is a new Question with no answer yet.

Decide whether the LAST question is RELATED to any of the previous turns in the same conversation.
- YES: it is a follow-up that depends on, refers to, or continues the earlier context (e.g. references like "it"/"that"/"the error above", asks to modify/continue/explain prior work, or is clearly the same task or topic as an earlier turn).
- NO: it starts a completely new, self-contained topic that does not depend on anything earlier.

Answer with a single word: YES or NO."""

from .config import ROUTER_MAX_LEN as MAX_LEN  # left-truncated (keeps the newest turns and the new question)


def build_qa_text(questions, answers) -> str:
    """Router input: numbered Question/Answer lines; questions[-1] is the new question (no answer yet)."""
    lines = []
    for i in range(len(questions)):
        lines.append(f"Question {i + 1}: {questions[i]}")
        if i < len(answers):
            lines.append(f"Answer {i + 1}: {answers[i]}")
    lines.append("")
    lines.append("Does the last question have relation to any of the previous turns?")
    return "\n".join(lines)


class Router:
    def __init__(self, ckpt, device=None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(ckpt)
        self.tok.truncation_side = "left"
        kw = {"attn_implementation": "flash_attention_2"} if self.device == "cuda" else {}
        try:
            model = AutoModelForCausalLM.from_pretrained(ckpt, dtype=torch.bfloat16, **kw)
        except Exception:  # flash-attn not installed
            model = AutoModelForCausalLM.from_pretrained(ckpt, dtype=torch.bfloat16)
        self.model = model.to(device=self.device, dtype=torch.bfloat16).eval()  # some versions ignore dtype=
        self.yes = self.tok.encode("YES", add_special_tokens=False)[0]
        self.no = self.tok.encode("NO", add_special_tokens=False)[0]

    def margin(self, questions, answers):
        msgs = [{"role": "system", "content": ROUTER_SYSTEM_PROMPT},
                {"role": "user", "content": build_qa_text(questions, answers)}]
        prompt = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        enc = self.tok(prompt, return_tensors="pt", truncation=True, max_length=MAX_LEN).to(self.device)
        with self.torch.no_grad():
            logits = self.model(**enc, logits_to_keep=1).logits[0, -1]
        return float(logits[self.no] - logits[self.yes]), int(enc["input_ids"].shape[1])


def main():
    from . import fqueue
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["serve"])
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--queue", required=True)
    a = ap.parse_args()
    r = Router(a.ckpt)

    def handle(d):
        m, n = r.margin(d["questions"], d["answers"])
        return {"margin": m, "n_tokens": n}

    fqueue.serve(a.queue, handle, {"ckpt": a.ckpt, "device": r.device})


if __name__ == "__main__":
    main()
