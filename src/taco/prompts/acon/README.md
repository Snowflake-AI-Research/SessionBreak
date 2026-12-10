# ACON history-compression prompt (vendored, unchanged)

- Upstream: https://github.com/microsoft/acon (MIT License, Copyright (c) Microsoft Corporation; see `LICENSE`)
- Commit: `d63f9ae18959dc7215ff62899c94c5e8c56847ae` (2025-10-14)
- Files: `experiments/smolagents/prompts/context_opt/system_prompt.jinja` and `prompt_history_v2.jinja`, the prompt used by
  ACON's `gpt-4.1_history.yaml` config (history_summary_rule=reset, preserve_last_k_turns=1).
- Adaptations live in `taco/policies.py` (`Acon`): threshold = the shared 4,096-token history budget, compressor =
  the adapter model, summary capped at the budget, `task` = the current user request.
