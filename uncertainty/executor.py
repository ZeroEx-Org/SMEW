# SPDX-License-Identifier: AGPL-3.0-only
"""Stage 5: run tasks through an RTMModel in parallel, with the plan's runtime safeguards.

    ex = LocalExecutor(build_smew_model, factory_kwargs, n_workers=12,
                       results="Projects/Earthstone/runs/FG_2024/<date>/results.jsonl")
    table = ex.run(tasks)        # task = dict(run_id, unit, theta, variant=..., climate=...)

Vault §4.1 runtime safeguards:
  * per-run wall-clock timeout `timeout_s`: set it to ~3x the median runtime measured by
    LaunchGate layer 3 (default 600 s until then; `suggested_timeout_s` after a run);
  * automatic retry with tighter time-step control (biogeochem max_substeps x4);
  * failures recorded, never dropped (status failed / timeout, with the error);
  * a checkpointed results table (JSON lines, one run per line, appended as runs finish):
    re-running skips run_ids already recorded, so an interruption costs only the runs in flight.
Each worker builds the model once (the caches, bootstrap and forcing set-up are expensive);
the factory must be importable (a module-level function) so it can be called in the workers.
The results directory is meant to sit under Projects/<name>/runs/ (gitignored: field data).
"""
from __future__ import annotations

import json
import os
import pathlib
import signal
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

_MODEL = None


def _init(factory, kwargs):
    global _MODEL
    import warnings
    warnings.filterwarnings("ignore")
    _MODEL = factory(**kwargs)


class _Timeout(Exception):
    pass


def _alarm(signum, frame):
    raise _Timeout()


def _run_one(task, timeout_s, retry_substeps):
    """Run one task in a worker: timeout via SIGALRM, one retry with tighter substepping."""
    signal.signal(signal.SIGALRM, _alarm)
    attempts = [None, retry_substeps] if retry_substeps else [None]
    last = None
    for k, ms in enumerate(attempts):
        signal.alarm(int(timeout_s) if timeout_s else 0)
        try:
            res = _MODEL(task["theta"], task["unit"], task.get("variant", "V0_baseline"),
                         climate=task.get("climate"), run_id=task["run_id"], max_substeps=ms)
            signal.alarm(0)
        except _Timeout:
            from uncertainty.rtm_model import RunResult
            res = RunResult(run_id=task["run_id"], unit=task["unit"],
                            variant=task.get("variant", "V0_baseline"), status="timeout",
                            theta=task["theta"], climate=task.get("climate"),
                            runtime_s=float(timeout_s), error=f"wall-clock timeout {timeout_s:.0f} s")
        finally:
            signal.alarm(0)
        res.diagnostics["attempt"] = k + 1
        res.diagnostics["max_substeps"] = ms or "default"
        last = res
        if res.status == "ok" or res.status == "timeout":
            break
    row = last.row()
    if last.status == "ok":
        row.pop("diag_traceback", None)
    return row


class LocalExecutor:
    def __init__(self, factory, factory_kwargs, n_workers=None, results=None, timeout_s=None,
                 timeout_factor=3.0, min_timeout_s=120.0, retry_substeps=128):
        self.factory, self.kwargs = factory, dict(factory_kwargs)
        self.n_workers = n_workers or max(1, (os.cpu_count() or 2) - 2)
        self.results = pathlib.Path(results) if results else None
        self.timeout_s, self.timeout_factor = timeout_s, timeout_factor
        self.min_timeout_s, self.retry_substeps = min_timeout_s, retry_substeps

    def done_ids(self):
        if self.results is None or not self.results.exists():
            return set()
        return set(self.table()["run_id"])

    def table(self):
        if self.results is None or not self.results.exists():
            return pd.DataFrame()
        with open(self.results) as fh:
            return pd.DataFrame([json.loads(l) for l in fh if l.strip()])

    def run(self, tasks, verbose=True):
        """Run every task not yet in the results table; return the full table."""
        done = self.done_ids()
        todo = [t for t in tasks if t["run_id"] not in done]
        if verbose:
            print(f"{len(tasks)} tasks, {len(tasks) - len(todo)} already recorded, {len(todo)} to run "
                  f"on {self.n_workers} workers")
        if not todo:
            return self.table()
        if self.results:
            self.results.parent.mkdir(parents=True, exist_ok=True)
        rows, times = [], []
        t0 = time.time()
        timeout = self.timeout_s or max(self.min_timeout_s, 600.0)   # until a median exists
        with ProcessPoolExecutor(max_workers=self.n_workers, initializer=_init,
                                 initargs=(self.factory, self.kwargs)) as ex:
            futs = {}
            for t in todo:
                futs[ex.submit(_run_one, t, timeout, self.retry_substeps)] = t
            for k, f in enumerate(as_completed(futs)):
                try:
                    row = f.result()
                except Exception as e:  # noqa: BLE001 -- worker crash: still a row
                    t = futs[f]
                    row = dict(run_id=t["run_id"], unit=t["unit"], variant=t.get("variant", "V0_baseline"),
                               status="failed", error=f"worker: {type(e).__name__}: {e}"[:400],
                               theta=json.dumps(t["theta"]))
                rows.append(row)
                if row.get("status") == "ok":
                    times.append(row["runtime_s"])
                if self.results:
                    with open(self.results, "a") as fh:
                        fh.write(json.dumps(row, default=float) + "\n")
                if verbose and (k + 1) % max(1, len(todo) // 10) == 0:
                    ok = sum(r.get("status") == "ok" for r in rows)
                    print(f"  {k + 1}/{len(todo)} done ({ok} ok), {time.time() - t0:.0f} s, "
                          f"median run {np.median(times) if times else float('nan'):.0f} s")
        if self.timeout_s is None and times:
            self.suggested_timeout_s = max(self.min_timeout_s, self.timeout_factor * float(np.median(times)))
        return self.table() if self.results else pd.DataFrame(rows)
