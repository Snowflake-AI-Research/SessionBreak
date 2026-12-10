"""Minimal file-based request queue used by the GPU servers (router, LongLLMLingua).

Clients write <qdir>/req/<id>.json and wait for <qdir>/resp/<id>.json. A server writes <qdir>/READY when it is up
and exits when <qdir>/STOP exists. Any filesystem shared by the client and the server works (local disk, NFS), so
the GPU host needs no network path to the machine running the agents.
"""
from __future__ import annotations

import json
import time
import uuid
from pathlib import Path


def call(qdir, payload, timeout=900):
    q = Path(qdir)
    (q / "req").mkdir(parents=True, exist_ok=True)
    rid = uuid.uuid4().hex
    tmp = q / "req" / f".{rid}.tmp"
    tmp.write_text(json.dumps(payload))
    tmp.rename(q / "req" / f"{rid}.json")
    out = q / "resp" / f"{rid}.json"
    t0 = time.time()
    while not out.exists():
        if time.time() - t0 > timeout:
            raise TimeoutError(f"no response from queue {qdir} within {timeout}s (is the server running?)")
        time.sleep(0.2)
    d = json.loads(out.read_text())
    out.unlink(missing_ok=True)
    if "error" in d:
        raise RuntimeError(f"server error: {d['error']}")
    return d


def serve(qdir, handle, ready_meta=None):
    """Process requests with handle(payload) -> dict until <qdir>/STOP appears."""
    q = Path(qdir)
    (q / "req").mkdir(parents=True, exist_ok=True)
    (q / "resp").mkdir(parents=True, exist_ok=True)
    (q / "READY").write_text(json.dumps({**(ready_meta or {}), "t": time.time()}))
    print("ready", ready_meta, flush=True)
    while not (q / "STOP").exists():
        reqs = sorted((q / "req").glob("*.json"), key=lambda x: x.stat().st_mtime)
        if not reqs:
            time.sleep(0.2)
            continue
        for p in reqs:
            try:
                d = json.loads(p.read_text())
            except Exception:  # partially written; retry next poll
                continue
            try:
                r = handle(d)
            except Exception as e:  # noqa: BLE001  (return an error so the client fails fast)
                r = {"error": f"{type(e).__name__}: {e}"}
            tmp = q / "resp" / f".{p.stem}.tmp"
            tmp.write_text(json.dumps(r))
            tmp.rename(q / "resp" / f"{p.stem}.json")
            p.unlink(missing_ok=True)
    (q / "READY").unlink(missing_ok=True)
    print("STOP found, exiting", flush=True)
