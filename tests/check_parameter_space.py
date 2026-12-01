# SPDX-License-Identifier: AGPL-3.0-only
"""Gate: Stage 3 parameter space and the SMEW hooks it needs.

  (a) every factor documented (category, scope, dist, source); ranges valid
  (b) u -> value: uniform end points, log-uniform geometric midpoint, draw factors untouched
  (c) Morris problem: groups as declared; pH offset ranges contain SMEW's defaults
  (d) per-mineral diss_f: scalar == array of equal values (bit-identical); [x, 0] stops
      the second mineral only
  (e) Ks_mult = 1 is bit-identical; Ks_mult > 1 drains more
  (f) Table 4 secondary hooks: x1 / SI 0 bit-identical; rate and threshold act as expected
  (g) `extends`: the RothC space = the base space + co2_Cm and the `som` block; the base
      space gives no SOM kwargs (legacy), the RothC one som_model="rothc" with SWLR and Cm
"""
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "tests"))
import smew  # noqa: E402
from smew.biogeochem import _PH_TO_SOLUTION  # noqa: E402
from uncertainty.parameter_space import ParameterSpace, som_kwargs  # noqa: E402

ok = True


def check(name, cond):
    global ok
    ok &= bool(cond)
    print(("PASS " if cond else "FAIL ") + name)


sp = ParameterSpace.load(os.path.join(REPO, "uncertainty", "spaces", "smew_fg_2024.yaml"))
# (a)
doc = all({"category", "scope", "dist", "source"} <= set(f) for f in sp.factors.values())
check("(a) every factor documented", doc)
check("(a) categories and scopes valid", all(f["category"] in "MCS" and f["scope"] in "GL"
                                             for f in sp.factors.values()))
num = all(isinstance(x, (int, float)) for n in sp.names if sp.factors[n]["dist"] != "draw"
          for x in sp.bounds(n))
check("(a) every bound is a number (PyYAML reads 1.0e2 as a string: write 100.0)", num)
rng_ok = all(sp.bounds(n)[0] < sp.bounds(n)[1] for n in sp.names if sp.factors[n]["dist"] != "draw")
pos = all(sp.bounds(n)[0] > 0 for n in sp.names if sp.factors[n]["dist"] == "loguniform")
check("(a) lo < hi, log-uniform bounds > 0", rng_ok and pos)
# (b)
check("(b) uniform end points", sp.value("t_app", 0.0) == 0.0 and sp.value("t_app", 1.0) == 60.0)
check("(b) log-uniform midpoint is geometric", np.isclose(sp.value("Ks_mult", 0.5), 1.0))
check("(b) draw factors stay as u", sp.value("soil_draw", 0.37) == 0.37)
try:
    sp.value("t_app", 1.2)
    check("(b) u outside [0, 1] refused", False)
except ValueError:
    check("(b) u outside [0, 1] refused", True)
# (c)
pr = sp.morris_problem()
g = dict(zip(pr["names"], pr["groups"]))
check("(c) climate water group", g["rain_mult"] == g["et0_mult"] == "climate_water")
check("(c) ungrouped factors are their own group", g["Ks_mult"] == "Ks_mult")
for m in ("CaCl2", "H2O"):
    sp.ph_method = m
    lo, hi = sp.bounds("ph_offset")
    check(f"(c) {m}: SMEW default offset inside the range", lo <= _PH_TO_SOLUTION[m] <= hi)
sp.ph_method = "CaCl2"

# (d) per-mineral diss_f on the synthetic benchmark case (forsterite + anorthite)
from freeze_cases import synthetic_inputs  # noqa: E402
kw, _, _ = synthetic_inputs()
a = smew.biogeochem_balance(**dict(kw, diss_f=0.5))
b = smew.biogeochem_balance(**dict(kw, diss_f=np.array([0.5, 0.5])))
check("(d) scalar == equal array (bit-identical)",
      all(np.array_equal(a[k], b[k]) for k in ("pH", "Alk", "M_rock", "Ca_tot", "Mg_tot")))
c = smew.biogeochem_balance(**dict(kw, diss_f=np.array([0.5, 0.0])))
Ca_a, Ca_c = np.asarray(a["Ca_tot"]), np.asarray(c["Ca_tot"])
check("(d) diss_f [x, 0] changes the run (anorthite off)", not np.allclose(Ca_a, Ca_c))

# (e) Ks_mult
rng = np.random.default_rng(1)
nt = 365 * 24
rain = np.where(rng.random(nt) < 0.01, 0.01, 0.0)
ET0 = np.full(nt, 4e-3); temp = np.full(nt, 25.0); v = np.full(nt, 600.0)
m0 = smew.moisture_balance(rain, 0.3, "loam", ET0, v, 1000.0, 1, 0.5, 365, 1 / 24, temp, False)
m1 = smew.moisture_balance(rain, 0.3, "loam", ET0, v, 1000.0, 1, 0.5, 365, 1 / 24, temp, False, -1.0, 1.0)
m5 = smew.moisture_balance(rain, 0.3, "loam", ET0, v, 1000.0, 1, 0.5, 365, 1 / 24, temp, False, -1.0, 5.0)
check("(e) Ks_mult = 1 bit-identical", all(np.array_equal(x, y) for x, y in zip(m0, m1)))
check("(e) Ks_mult = 5 drains more", m5[4].sum() > m0[4].sum())

# (f) Model module Table 4 secondary hooks, on a calcite-forming synthetic run
kwc = dict(kw, mineral=["wollastonite"], rock_f_in=np.array([1.0]), carb_scheme="sec",
           sec_phases=("calcite",), M_rock_in=5000.0)
def calcite(**x):
    d = smew.biogeochem_balance(**dict(kwc, **x))
    return float(np.asarray(d["M_sec"])[0, -1])
c0 = calcite()
c1 = calcite(sec_rate_mult={"calcite": 1.0}, sec_si_threshold={"calcite": 0.0})
check("(f) defaults x1 / SI 0 are bit-identical", c0 == c1 and c0 > 0)
c_slow, c_fast = calcite(sec_rate_mult={"calcite": 0.01}), calcite(sec_rate_mult={"calcite": 100.0})
check("(f) rate multiplier: slower forms less, faster at least as much", c_slow < c0 <= c_fast * (1 + 1e-9))
c_thr = calcite(sec_si_threshold={"calcite": 1.0})
check("(f) SI threshold 1: less calcite than at saturation", c_thr < c0)
try:
    smew.biogeochem_balance(**dict(kwc, sec_si_threshold={"kaolinite": 0.5}))
    check("(f) threshold on a phase not in the set refused", False)
except ValueError:
    check("(f) threshold on a phase not in the set refused", True)

# (g) RothC space via `extends`
spr = ParameterSpace.load(os.path.join(REPO, "uncertainty", "spaces", "smew_fg_2024_rothc.yaml"))
spb = ParameterSpace.load(os.path.join(REPO, "uncertainty", "spaces", "smew_fg_2024.yaml"))
check("(g) extends: base factors kept, co2_Cm added last",
      spr.names[:-1] == spb.names and spr.names[-1] == "co2_Cm" and spr.fixed == spb.fixed
      and spr.spec["units"] == spb.spec["units"] and spr.name == "smew_fg_2024_rothc")
check("(g) base space: no SOM kwargs (legacy)", som_kwargs(spb, spb.values(spb.midpoint())) == {})
kr = som_kwargs(spr, spr.values(dict(spr.midpoint(), co2_Cm=0.0)))
check("(g) RothC space: som_model, SWLR, Cm = lower bound, profile",
      kr["som_model"] == "rothc" and kr["rothc"]["diffusivity"] == "SWLR"
      and np.isclose(kr["rothc"]["Cm"], 0.3) and kr["rothc"]["co2_profile"]["root_beta"] == 0.961)

print("ALL PASS" if ok else "SOME FAILED")
sys.exit(0 if ok else 1)
