# SPDX-License-Identifier: AGPL-3.0-only
"""Gate: Stage 5 runner logic (executor + launch gate) with a fake, fast model.

  (a) every task becomes a row; a raised error is recorded as status "failed", not dropped
  (b) a run over the wall-clock limit is recorded as "timeout"
  (c) a solver failure is retried once with tighter substepping and can then succeed
  (d) checkpoint: re-running skips run_ids already in the results table
  (e) smoke cases: the mean case of a log-uniform factor sits above u = 0.5; corners at the ends
  (f) layer 3 picks the samples furthest from the centre
"""
import os
import sys
import tempfile
import time

import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from uncertainty.rtm_model import RTMModel, RunResult  # noqa: E402
from uncertainty.executor import LocalExecutor  # noqa: E402
from uncertainty.gate import smoke_thetas, LaunchGate  # noqa: E402
from uncertainty.parameter_space import ParameterSpace  # noqa: E402

ok = True


def check(name, cond):
    global ok
    ok &= bool(cond)
    print(("PASS " if cond else "FAIL ") + name)


class FakeModel(RTMModel):
    def __call__(self, theta, unit, variant="V0_baseline", climate=None, run_id=None,
                 max_substeps=None, **kw):
        x = theta["x"]
        r = RunResult(run_id=run_id, unit=unit, variant=variant, status="failed", theta=theta)
        if x > 0.95:
            time.sleep(5)                       # exceeds the 1 s timeout
        if 0.8 < x <= 0.9:
            r.error = "ValueError: boom"; return r
        if 0.7 < x <= 0.8 and max_substeps is None:
            r.error = "ValueError: Solver did not converge"; return r
        r.status = "ok"
        r.net = pd.DataFrame([dict(window="run", net_cdr_t_ha=x, Export=x, Weathering=1, BiomassLoss=0,
                                   NetNewCarbonate=0, NetNewSilicate=0, NetSorption=0,
                                   net_cdr_Ca_t_ha=0, net_cdr_Mg_t_ha=0, net_cdr_K_t_ha=0,
                                   net_cdr_Na_t_ha=0)])
        return r


def fake_factory():
    return FakeModel()


if __name__ == "__main__":
    xs = [0.1, 0.3, 0.75, 0.85, 0.97]
    tasks = [dict(run_id=f"r{i}", unit="U", theta=dict(x=x)) for i, x in enumerate(xs)]
    with tempfile.TemporaryDirectory() as d:
        res = os.path.join(d, "results.jsonl")
        ex = LocalExecutor(fake_factory, {}, n_workers=3, results=res, timeout_s=1, retry_substeps=128)
        t = ex.run(tasks, verbose=False).set_index("run_id")
        check("(a) every task recorded", len(t) == len(tasks))
        check("(a) raised/failed run recorded with its error",
              t.loc["r3", "status"] == "failed" and "boom" in t.loc["r3", "error"])
        check("(b) timeout recorded", t.loc["r4", "status"] == "timeout")
        check("(c) retried with tighter substepping and succeeded",
              t.loc["r2", "status"] == "ok" and t.loc["r2", "diag_attempt"] == 2
              and t.loc["r2", "diag_max_substeps"] == 128)
        check("(c) first-attempt success keeps the default", t.loc["r0", "diag_attempt"] == 1)
        n_lines = sum(1 for _ in open(res))
        t2 = ex.run(tasks + [dict(run_id="r9", unit="U", theta=dict(x=0.2))], verbose=False)
        check("(d) resume runs only the new task", sum(1 for _ in open(res)) == n_lines + 1
              and len(t2) == len(tasks) + 1)

    sp = ParameterSpace.load(os.path.join(REPO, "uncertainty", "spaces", "smew_fg_2024.yaml"))
    c = smoke_thetas(sp)
    check("(e) six named cases", set(c) == {"median", "mean", "max_cdr", "min_cdr", "hardest_flow",
                                              "hardest_chemistry"})
    check("(e) log-uniform mean lies above the geometric midpoint (u > 0.5)",
          c["mean"]["diss_f_glass"] > 0.5 and c["mean"]["t_app"] == 0.5)
    mval = sp.value("diss_f_glass", c["mean"]["diss_f_glass"])
    lo, hi = sp.bounds("diss_f_glass")
    check("(e) mean case value = arithmetic mean of the log-uniform",
          np.isclose(mval, (hi - lo) / np.log(hi / lo)))
    check("(e) max/min corners mirror each other",
          c["max_cdr"]["diss_f_glass"] > 0.99 and c["min_cdr"]["diss_f_glass"] < 0.01
          and c["max_cdr"]["et0_mult"] < 0.01)

    # (f) layer 3 selection (no runs: _execute stubbed)
    rng = np.random.default_rng(0)
    M = pd.DataFrame(rng.uniform(0.3, 0.7, (200, len(sp.names))), columns=sp.names)
    M.iloc[17] = 0.999; M.iloc[42] = 0.001
    g = LaunchGate.__new__(LaunchGate)
    g.model = type("M", (), {"b": type("B", (), {"space": sp})()})()
    g._execute = lambda tasks, tag, dt=None: pd.DataFrame(dict(run_id=[t["run_id"] for t in tasks]))
    r = g.sample_extremes(M, "U", k=5, n_random=3)
    far = [int(x.split("|")[2]) for x in r["run_id"] if "|far|" in x]
    check("(f) the planted extremes are selected first", {17, 42} <= set(far[:2]))
    check("(f) k + n_random tasks", len(r) == 8)

    print("ALL PASS" if ok else "SOME FAILED")
    sys.exit(0 if ok else 1)
