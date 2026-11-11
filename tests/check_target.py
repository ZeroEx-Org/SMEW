# SPDX-License-Identifier: AGPL-3.0-only
"""Gate: Stage 1 target quantity (uncertainty.target), on the synthetic benchmark case.

  (a) Module Eq. 2 closes per run and window: Export = Weathering + Background + Clipping
      - BiomassLoss - NetNewCarbonate - NetNewSilicate - NetSorption - NetAqueousStorage
  (b) the per-cation split sums to the export (Ca + Mg + K + Na - anions)
  (c) windows partition the run: sum of the sub-windows = the whole run
  (d) net CDR = treated - control, term by term; the control has no Weathering
  (e) units: t CO2e/ha = mol/m2 x 0.440095; eta scales linearly
  (f) a carbonate-forming run puts the loss in NetNewCarbonate, and its C is not exported
"""
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "tests"))
import smew  # noqa: E402
from freeze_cases import synthetic_inputs  # noqa: E402
from uncertainty.target import eq2, net_cdr, model_targets, T_CO2_HA_PER_MOL_M2  # noqa: E402

ok = True


def check(name, cond):
    global ok
    ok &= bool(cond)
    print(("PASS " if cond else "FAIL ") + name)


kw, t, _ = synthetic_inputs()          # 90 days, rock (1000 g/m2) at day 30
tr = smew.biogeochem_balance(**kw)
ct = smew.biogeochem_balance(**dict(kw, M_rock_in=0.0))
for d in (tr, ct):
    d["t"] = t
win = [("w1", "2025-01-01", "2025-02-15"), ("w2", "2025-02-15", "2025-04-01"),
       ("all", "2025-01-01", "2025-04-01")]
a = eq2(tr, "2025-01-01", win).set_index("window")
b = eq2(ct, "2025-01-01", win).set_index("window")
scale = a[["Weathering", "Export", "Background"]].abs().to_numpy().max()
check("(a) Eq. 2 closes, treated", np.all(np.abs(a["closure"]) <= 1e-9 * scale))
check("(a) Eq. 2 closes, control", np.all(np.abs(b["closure"]) <= 1e-9 * scale))
split = a[["Export_Ca", "Export_Mg", "Export_K", "Export_Na", "Export_An"]].sum(axis=1)
check("(b) cation split sums to export", np.allclose(split, a["Export"], rtol=1e-12, atol=1e-15))
cols = ["Weathering", "Export", "NetSorption", "BiomassLoss", "NetAqueousStorage"]
check("(c) windows partition the run",
      np.allclose(a.loc["w1", cols] + a.loc["w2", cols], a.loc["all", cols], rtol=1e-12, atol=1e-15))
n = net_cdr(tr, ct, "2025-01-01", win).set_index("window")
check("(d) net = treated - control", np.allclose(n["Export"], a["Export"] - b["Export"])
      and np.allclose(n["NetSorption"], a["NetSorption"] - b["NetSorption"]))
check("(d) no weathering without rock", np.allclose(b["Weathering"], 0.0)
      and a.loc["all", "Weathering"] > 0)
check("(e) t/ha conversion", np.allclose(n["net_cdr_t_ha"], n["Export"] * 0.440095))
n2 = net_cdr(tr, ct, "2025-01-01", win, eta_river_ocean=0.8).set_index("window")
check("(e) eta scales linearly", np.allclose(n2["net_cdr_t_ha"], 0.8 * n["net_cdr_t_ha"]))
check("(e) per-cation CDR sums with the anion term",
      np.allclose(n[[f"net_cdr_{x}_t_ha" for x in ("Ca", "Mg", "K", "Na")]].sum(axis=1)
                  + n["Export_An"] * T_CO2_HA_PER_MOL_M2, n["net_cdr_t_ha"]))
# default windows: 365-day RPs + run (90 days -> only "run")
dflt = eq2(tr, "2025-01-01")
check("(c) default windows", list(dflt["window"]) == ["run"])

# (f) carbonate formation (S4 calcite on the secondary machinery, high-pH Ca source)
kwc = dict(kw, mineral=["wollastonite"], rock_f_in=np.array([1.0]), carb_scheme="sec",
           sec_phases=("calcite",), M_rock_in=5000.0)
try:
    dc = smew.biogeochem_balance(**kwc); dc["t"] = t
    e = eq2(dc, "2025-01-01").set_index("window").loc["run"]
    check("(f) carbonate run closes", abs(e["closure"]) <= 1e-9 * max(abs(e["Weathering"]), 1e-12))
    print(f"    calcite C formed {e['carbonate_C_formed']:.3e} mol/m2, NetNewCarbonate {e['NetNewCarbonate']:.3e} eq/m2")
    check("(f) calcite formed", e["carbonate_C_formed"] > 0)
    check("(f) NetNewCarbonate = 2 eq per mol C formed (a loss of export)",
          np.isclose(e["NetNewCarbonate"], 2 * e["carbonate_C_formed"], rtol=1e-9))
except Exception as ex:  # noqa: BLE001
    print("   ", repr(ex)[:200]); check("(f) carbonate run", False)

# targets
mt = model_targets(tr, "2025-01-01", ["2025-02-01", "2025-03-30"], 1.2, 10.0)
check("(g) targets at the requested dates", len(mt) == 2 and mt["Ca_exch_cmolc_dm3"].gt(0).all()
      and np.isclose(mt.loc[0, "Ca_exch_cmolc_dm3"],
                     tr["f_Ca"][int(np.searchsorted(t, 31))] * 10 * 1.2))

print("ALL PASS" if ok else "SOME FAILED")
sys.exit(0 if ok else 1)
