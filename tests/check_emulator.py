# SPDX-License-Identifier: AGPL-3.0-only
"""Gate: Stage 7 emulator + Sobol (uncertainty.emulator) on a known synthetic response.

  (a) design: every sampled factor spans [0, 1], fixed factors stay fixed, Units balanced
  (b) a factor neither sampled nor fixed (or both) is refused
  (c) GP on log10: Q2 > 0.9 on held-out points of a smooth multiplicative response
  (d) Sobol on the emulator recovers the ranking; inert factors ST ~ 0; group handled
"""
import os
import sys

import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from uncertainty.emulator import SobolStudy  # noqa: E402
from uncertainty.parameter_space import ParameterSpace  # noqa: E402

ok = True


def check(name, cond):
    global ok
    ok &= bool(cond)
    print(("PASS " if cond else "FAIL ") + name)


sp = ParameterSpace.load(os.path.join(REPO, "uncertainty", "spaces", "smew_fg_2024.yaml"))
sampled = ["diss_f_forsterite", "ph_offset", "cec_fraction", "rain_mult", "et0_mult", "T_v_mult"]
fixed = {n: 0.0 for n in sp.names if n not in sampled}
st = SobolStudy(sp, sampled, fixed)
tr, te = st.design(300, "train"), st.design(80, "test", seed=11)
check("(a) sampled factors span [0, 1]", all(
    min(t["theta"][n] for t in tr) < 0.01 and max(t["theta"][n] for t in tr) > 0.99 for n in sampled))
check("(a) fixed factors fixed", all(t["theta"]["dT"] == 0.0 for t in tr))
counts = pd.Series([t["unit"] for t in tr]).value_counts()
check("(a) Units balanced", counts.max() - counts.min() <= 1 and len(counts) == len(sp.spec["units"]))
for bad in ({}, dict(fixed, diss_f_forsterite=0.0)):
    try:
        SobolStudy(sp, sampled, bad)
        check("(b) inconsistent factor split refused", False)
    except ValueError:
        check("(b) inconsistent factor split refused", True)

uw = {u: 1 + 0.2 * i for i, u in enumerate(sp.spec["units"])}


def y(t):   # multiplicative: log10 y = 3 u_f - 1.0 u_ph + 0.4 (rain + et0) + unit
    th = t["theta"]
    return 1e-4 * 10 ** (3 * th["diss_f_forsterite"] - 1.0 * th["ph_offset"]
                         + 0.4 * (th["rain_mult"] + th["et0_mult"])) * uw[t["unit"]]


table = pd.DataFrame([dict(run_id=t["run_id"], unit=t["unit"], status="ok", theta=t["theta"], out=y(t))
                      for t in tr + te])
emu = st.fit(table, "out", n_restarts=1)
v = st.validate(emu, table)
check(f"(c) Q2 log10 > 0.9 ({v['Q2_log10']:.3f})", v["Q2_log10"] > 0.9)
check(f"(c) Q2 linear > 0.9 ({v['Q2_linear']:.3f})", v["Q2_linear"] > 0.9)
si = st.sobol(emu, n=2 ** 10, n_boot=100)
r = st.retained(si, scale="log10").set_index("factor")
check("(d) top factor first", r.index[0] == "diss_f_forsterite")
check("(d) inert factors ST ~ 0", r.loc["T_v_mult", "ST"] < 0.02 and r.loc["cec_fraction", "ST"] < 0.02)
check("(d) climate_water is one group", "climate_water" in r.index and "rain_mult" not in r.index)
check("(d) ST(log) of the strong factor ~ analytic", abs(r.loc["diss_f_forsterite", "ST"] - 0.75 / 0.87) < 0.1)

print("ALL PASS" if ok else "SOME FAILED")
sys.exit(0 if ok else 1)
