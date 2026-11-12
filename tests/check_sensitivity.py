# SPDX-License-Identifier: AGPL-3.0-only
"""Gate: Stage 6 Morris screening (uncertainty.sensitivity) on a known synthetic response.

  (a) design: r x (groups + 1) points; every Unit and every variant is reached on the grid
  (b) ranking and signs recovered: Y = 4 g - 2 k + 0.5 v + interaction, zero for the rest
  (c) group sigma computed (SALib leaves it NaN); an interacting factor has sigma > 0
  (d) a failed point drops its trajectory, is reported, and > 2 % flags the numerics
  (e) retention: mu* >= 10 % of the top; conservative end = low for positive effects
  (g) union retention over several outputs (decision 41)
"""
import os
import sys

import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from uncertainty.parameter_space import ParameterSpace  # noqa: E402
from uncertainty.sensitivity import SensitivityAnalysis  # noqa: E402

ok = True


def check(name, cond):
    global ok
    ok &= bool(cond)
    print(("PASS " if cond else "FAIL ") + name)


sp = ParameterSpace.load(os.path.join(REPO, "uncertainty", "spaces", "smew_fg_2024.yaml"))
sa = SensitivityAnalysis(sp, r=30, seed=3)
tasks = sa.tasks()
check("(a) r x (groups + 1) points", len(tasks) == 30 * (sa.n_groups + 1))
check("(a) all Units reached", {t["unit"] for t in tasks} == set(sp.spec["units"]))
check("(a) all variants reached", {t["variant"] for t in tasks} == set(sp.variants))

vidx = {v: i for i, v in enumerate(sp.variants)}


def response(t):
    th = t["theta"]
    return (4 * th["diss_f_glass"] - 2 * th["ph_offset"] + 0.5 * vidx[t["variant"]] / 3
            + 3 * th["Ks_mult"] * th["cec_fraction"])


table = pd.DataFrame([dict(run_id=t["run_id"], status="ok", y=response(t)) for t in tasks])
res = sa.analyze(table, output="y").set_index("factor")
order = list(res.index[:3])
check("(b) the largest effect ranks first", order[0] == "diss_f_glass")
check("(b) signs recovered", res.loc["diss_f_glass", "sign"] == 1 and res.loc["ph_offset", "sign"] == -1)
check("(b) inert factors ~0", res.loc["T_v_mult", "mu_star"] < 1e-9 and res.loc["soil_state", "mu_star"] < 1e-9)
check("(b) variant (categorical) detected", res.loc["variant", "mu_star"] > 1e-3)
check("(c) group sigma computed", np.isfinite(res.loc["climate_water", "sigma"]))
check("(c) interacting factor has sigma > 0", res.loc["Ks_mult", "sigma"] > 0.1
      and res.loc["diss_f_glass", "sigma"] < 1e-9)

bad = table.copy()
bad.loc[bad["run_id"] == "morris|5", "status"] = "failed"
r2 = sa.analyze(bad, output="y")
info = r2.attrs["info"]
check("(d) failed trajectory dropped and reported", info["trajectories_dropped"] == 1
      and info["failed_points"] == 1)
check("(d) > 2 % failures flag the numerics", info["numerics_ok"] is (1 / len(tasks) <= 0.02))

ret = sa.retained(res.reset_index()).set_index("factor")
check("(e) strong factors retained, inert dropped", ret.loc["diss_f_glass", "retained"]
      and not ret.loc["T_v_mult", "retained"])
check("(e) conservative end", ret.loc["diss_f_glass", "conservative_end"] == "low"
      and ret.loc["ph_offset", "conservative_end"] == "high")

u = sa.retained_union({"y": res.reset_index(), "y_neg": res.reset_index().assign(
    mu_star_rel=lambda d: d["factor"].eq("T_v_mult").astype(float))}).set_index("factor")
check("(g) union: a factor passing on either output is retained", u.loc["T_v_mult", "retained"]
      and u.loc["diss_f_glass", "retained"] and not u.loc["dT", "retained"])

print("ALL PASS" if ok else "SOME FAILED")
sys.exit(0 if ok else 1)
