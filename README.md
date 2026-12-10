# TACO

<div align="center">
  <h2>Please Start a New Session: Topic-Aware Context Management for Long-Running LLM Agents</h2>

  <p>
    Xinyu Jessica Wang · Harsh Nilesh Pathak · Zhewei Yao · Xiaoqiang Lin ·
    Yuxiong He · Robert Nowak · Bilge Mutlu
  </p>

  <a href="https://www.snowflake.com/en/blog/authors/snowflake-ai-research/"><img alt="Snowflake AI Research" src="https://img.shields.io/badge/Snowflake-AI%20Research-29B5E8?style=flat&labelColor=333333&logo=snowflake&logoColor=29B5E8"></a>&nbsp;<a href="https://www.python.org/downloads/"><img alt="Python 3.10+" src="https://img.shields.io/badge/python-3.10%2B-blue.svg?style=flat&labelColor=333333"></a>&nbsp;<a href="LICENSE"><img alt="Apache 2.0 License" src="https://img.shields.io/badge/license-Apache%202.0-green.svg?style=flat&labelColor=333333"></a>
</div>

<p align="center">
  <img src="assets/teaser.png" alt="TACO overview and context-efficiency results" width="1200"/>
</p>

Long-running LLM agents accumulate conversation history across many requests, and users often switch topics without
saying so. Keeping everything wastes context and lets stale topics interfere with the current one; dropping history
blindly loses information the agent still needs. **TACO** is designed for this setting: a lightweight router decides,
for each new request, whether to continue the current topic or start a fresh context. **TACO-Bench** measures how
well a context-management method handles long, multi-topic sessions with unannounced topic switches.

In this repository, we release **TACO**, the topic-aware context-management policy from the paper; the
**TACO-Bench construction** code; and the **evaluation pipeline** used to evaluate any context-management method under
the same protocol.

## Table of Contents

- [🚀 Quickstart](#-quickstart)
- [🛠️ Installation](#️-installation)
- [📚 Repository Structure](#-repository-structure)
- [📊 TACO-Bench](#-taco-bench)
- [🧪 Evaluation Pipeline](#-evaluation-pipeline)
- [Citation](#citation)
- [License](#license)

## 🚀 Quickstart

```bash
git clone https://github.com/Snowflake-AI-Research/SessionBreak.git && cd SessionBreak
python -m venv .venv && source .venv/bin/activate
pip install -e .
export ANTHROPIC_API_KEY=...                      # or: cp .env.example .env, fill it in, set -a; source .env; set +a

python -m taco.generate --set locked1 --out data/locked1          # build one task set
python -m taco.run eval --tasks data/locked1 --policies full --out results   # run and grade one method
```

Graded runs are written to `results/judge/`.

## 🛠️ Installation

### Prerequisites

- Python 3.10+
- An Anthropic API key or an Anthropic-compatible endpoint

### Basic Installation

```bash
git clone https://github.com/Snowflake-AI-Research/SessionBreak.git
cd SessionBreak
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

Alternatively, install with Conda:

```bash
conda env create -f environment.yml
conda activate taco
```

### Configuration

Copy the example environment file and add your API credentials:

```bash
cp .env.example .env
```

```dotenv
ANTHROPIC_API_KEY=your_api_key_here
# ANTHROPIC_BASE_URL=https://your-compatible-endpoint
```

All experiment settings are defined in `configs/default.yaml` and can be overridden with `TACO_*` environment
variables.

## 📚 Repository Structure

```
configs/        experiment settings used in the paper (models, budgets, judge, benchmark seeds)
src/taco/       TACO-Bench construction, context-management policies including TACO, and the evaluation pipeline
                (agent runs, judging, result summaries)
experiments/    shell scripts that reproduce each experiment in the paper (benchmark generation, main results,
                budget sensitivity, regrading and latency, Rejoin ablation, router calibration)
```

## 📊 TACO-Bench

TACO-Bench simulates long-running agent sessions. Each task is a synthetic workplace conversation in which the user
moves through several topics over many turns without announcing when the topic changes. An agent with a document
search tool answers every turn, and the benchmark measures how well a context-management method keeps the useful
history while dropping what is no longer relevant. All people, organizations and documents are invented; no real
user data is used.

- **Long, multi-topic sessions.** Conversations range from a few turns to dozens of turns, with a varying number of
  topics. The session ends with a verifiable request that depends on the current topic.
- **Realistic interference.** Some topics are deliberately similar to the final one, topic changes are never
  signposted, and some follow-ups look like new topics while still depending on the earlier conversation.
- **Alignment and locked sets.** An alignment set is used for development and calibration; separate locked sets are
  used only for reporting results.

Each trajectory belongs to one of five workplace domains. Every task set has the following composition:

| Total | Agent/tooling | Data/SQL | Software engineering | Business+Docs | Security/AI |
|---:|---:|---:|---:|---:|---:|
| 79 | 22 | 20 | 13 | 16 | 8 |

### Building the benchmark

The task sets are generated from public seeds with a Claude-family generator model:

```bash
bash experiments/prepare_data.sh                                     # all task sets used in the paper
python -m taco.generate --set my_set --seed 12345 --out data/my_set  # a new set from your own seed
```

Generation is resumable: rerun the same command to retry failed tasks. The structure of every task is fully
determined by its seed, while the wording comes from the generator model and can differ between runs. Compare methods
on the same generated sets.

## 🧪 Evaluation Pipeline

Every method is evaluated with the same agent, tools and prompts; methods differ only in the conversation history the
agent sees before each turn. A Claude-family judge that does not know which method produced a run scores
turn-level performance (response quality at each turn) and topic-level performance (coherent completion of each
topic). The pipeline also records agent input tokens and context-preparation latency, and results are averaged over
multiple rollouts.

```bash
python -m taco.run eval    --tasks data/locked1 --policies <policy> ... --out results   # run the agent
python -m taco.run regrade --tasks data/locked1 --out results                          # turn- and topic-level scores
python -m taco.summarize   --results results --set L1=data/locked1 --set L2=data/locked2 --set L3=data/locked3 \
    --table-a L1 --table-b L1 L2 L3                                                     # result tables
```

The runner is resumable: finished runs and judgements are skipped. To reproduce a full experiment from the paper,
run the corresponding script in `experiments/`.

### Evaluating your own method

A context-management method is a policy in `src/taco/policies.py`. Subclass `Policy`, implement `context()` to return
the history the agent should see before the new request, and register its name in `make()`. Everything else in the
pipeline stays the same, so scores are directly comparable across methods.

### Evaluating TACO with your own router

TACO uses a lightweight router that decides, for each new request, whether to continue the current topic or start a
fresh context. Any causal language model fine-tuned to answer this question can serve as the router. Serve your
checkpoint, calibrate its thresholds on the alignment set, and run the evaluation:

```bash
pip install -e ".[router]"                                            # GPU host
python -m taco.router serve --ckpt /path/to/router --queue queues/router_r1 &
SEEDS=r1 bash experiments/calibrate.sh
SEEDS=r1 bash experiments/main.sh
```

## Citation

If you find our work useful, please cite our work:

```bibtex
@article{wang2026taco,
  title   = {Please Start a New Session: Topic-Aware Context Management for Long-Running LLM Agents},
  author  = {Wang, Xinyu Jessica and Pathak, Harsh Nilesh and Yao, Zhewei and Lin, Xiaoqiang and
             He, Yuxiong and Nowak, Robert and Mutlu, Bilge},
  journal = {arXiv preprint},
  year    = {2026}
}
```

## License

This repository is licensed under the [Apache License 2.0](LICENSE).
