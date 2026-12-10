"""Run policies on a task set and judge every run. Resumable: finished runs and judgements are skipped.

  python -m taco.run eval  --tasks data/locked1 --policies full fifo retrieval acon longllmlingua \\
                                 prompting prompting_taco taco@<tau> --rollouts 1 2 3 --out results --workers 10
  python -m taco.run audit --tasks data/locked1 --out results     # boundary audits (no agent runs)
  python -m taco.run eval  --tasks data/locked1 --policies fifo@2048 fifo@8192 acon@2048 acon@8192 \\
                                 --rollouts 1 2 3 --out results       # budget sensitivity (<policy>@<budget>)
  python -m taco.run regrade --tasks data/locked1 --out results  # holistic regrade of existing runs
  python -m taco.run eval  --tasks data/locked1 --policies taco_rejoin@<tau> taco@<tau> \
                                 --tag r1 --rollouts 1 2 3 --out results    # TACO + Rejoin and its ablation

Add --tag NAME to keep runs of the same policy apart (e.g. one tag per router checkpoint). regrade --policies filters
by run name (policy plus +tag). Each judged run costs 6 judge calls (2 packets x 3) and each regrade 3, at most 2 and
3 of them in flight per worker: size --workers to the judge model's rate limit, not to the agent's.
Outputs: <out>/runs/<task>__<policy>__r<k>.json, <out>/judge/<same>.json, <out>/logs/<same>.log,
         <out>/regrade/<same>.json, <out>/audit/<task>.json
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def tasks_of(d):
    return sorted(Path(d).glob("*.json"), key=lambda p: -json.loads(p.read_text())["T"])  # longest first


def run_one(task_path, policy, rollout, out_path, log_path):
    """Subprocess entry point: one trajectory -> one JSON file."""
    from .policies import run_trajectory
    task = json.loads(Path(task_path).read_text())
    with open(log_path, "a") as log:
        res = run_trajectory(task, policy, rollout, log=lambda s: print(s, file=log, flush=True))
    tmp = Path(str(out_path) + ".tmp")
    tmp.write_text(json.dumps(res, indent=1, ensure_ascii=False))
    tmp.rename(out_path)


def job(tp: Path, policy, name, rollout, out: Path):
    from .judge import judge_run
    stem = f"{tp.stem}__{name}__r{rollout}"
    rp, jp, lp = out / "runs" / f"{stem}.json", out / "judge" / f"{stem}.json", out / "logs" / f"{stem}.log"
    for attempt in range(3):
        if rp.exists():
            break
        code = subprocess.call([sys.executable, "-m", "taco.run", "_one", str(tp), policy, str(rollout), str(rp), str(lp)])
        if code != 0:
            print(f"RUN_FAIL {stem} attempt {attempt + 1} (see {lp})", flush=True)
    if not rp.exists():
        return f"FAILED {stem}"
    if not jp.exists():
        try:
            j = judge_run(json.loads(tp.read_text()), json.loads(rp.read_text()))
            tmp = Path(str(jp) + ".tmp"); tmp.write_text(json.dumps(j, indent=1, ensure_ascii=False)); tmp.rename(jp)
        except Exception as e:  # noqa: BLE001
            return f"JUDGE_FAIL {stem}: {e}"
    j = json.loads(jp.read_text())
    return f"OK {stem} whole={j['whole']['performance']} final={j['final']['performance']}"


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "_one":
        run_one(*sys.argv[2:4], int(sys.argv[4]), *sys.argv[5:7]); return
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["eval", "audit", "regrade"])
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--policies", nargs="*", default=[])
    ap.add_argument("--rollouts", nargs="*", type=int, default=[1])
    ap.add_argument("--tag", default="")
    ap.add_argument("--workers", type=int, default=10)
    a = ap.parse_args()
    out = Path(a.out)
    for d in ("runs", "judge", "logs", "audit", "regrade"):
        (out / d).mkdir(parents=True, exist_ok=True)
    tasks = tasks_of(a.tasks)
    if a.cmd == "regrade":
        from .judge import regrade_run
        by_id = {tp.stem: tp for tp in tasks}
        runs = [rp for rp in sorted((out / "runs").glob("*.json"))
                if rp.stem.split("__")[0] in by_id and (not a.policies or rp.stem.split("__")[1] in a.policies)]

        from .judge import run_sha256

        def one(rp):
            gp, run = out / "regrade" / rp.name, json.loads(rp.read_text())
            if gp.exists():
                old = json.loads(gp.read_text()).get("run_sha256")
                if old is None or old == run_sha256(run):
                    return None
                # the run file changed after it was graded: keep the old grade aside and grade the current run
                (out / "regrade_stale").mkdir(exist_ok=True); gp.rename(out / "regrade_stale" / gp.name)
            try:
                g = regrade_run(json.loads(by_id[rp.stem.split("__")[0]].read_text()), run)
            except Exception as e:  # noqa: BLE001
                return f"REGRADE_FAIL {rp.stem}: {e}"
            tmp = Path(str(gp) + ".tmp"); tmp.write_text(json.dumps(g, indent=1, ensure_ascii=False)); tmp.rename(gp)
            return f"OK {rp.stem} turn={g.get('turn_level_overall_performance')} topic={g.get('topic_level_overall_performance')}"

        with ThreadPoolExecutor(a.workers) as ex:
            for m in ex.map(one, runs):
                if m:
                    print(m, flush=True)
        return
    if a.cmd == "audit":
        from .judge import audit

        def one(tp):
            p = out / "audit" / f"{tp.stem}.json"
            if not p.exists():
                try:
                    p.write_text(json.dumps(audit(json.loads(tp.read_text())), indent=1))
                except Exception as e:  # noqa: BLE001  (e.g. a judge refusal; reported, not retried)
                    return f"AUDIT_FAIL {tp.stem}: {e}"
            return f"AUDIT {tp.stem}"

        with ThreadPoolExecutor(a.workers) as ex:
            for m in ex.map(one, tasks):
                print(m, flush=True)
        return
    jobs = [(tp, p, p + (f"+{a.tag}" if a.tag else ""), r) for r in a.rollouts for p in a.policies for tp in tasks]
    with ThreadPoolExecutor(a.workers) as ex:
        for m in ex.map(lambda j: job(*j, out), jobs):
            print(m, flush=True)
    print("DONE", a.policies, flush=True)


if __name__ == "__main__":
    main()
