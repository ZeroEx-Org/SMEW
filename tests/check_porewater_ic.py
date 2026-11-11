# SPDX-License-Identifier: AGPL-3.0-only
"""Gate: control-porewater initial state (uncertainty.porewater, initial_state, pH method).

  (a) co2_from_alkalinity inverts SMEW's own alkalinity: Alk(CO2_w, pH) -> CO2_w round trip
  (b) only control events are used; treatment events are counted and ignored
  (c) values flagged below the LOD are dropped; an extreme Ca event is excluded and reported
  (d) draws are reproducible and in model units
  (e) smew_initial_state: fractions sum to 1, f_Na > 0, the calibrated exchanger
      reproduces the porewater cations at the drawn pH, CO2 matches the alkalinity
  (f) pH method: "H2O" makes pH(H2O) the drawn pH; the solution pH uses SMEW's offset
"""
import os
import sys

import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "tests"))
import smew  # noqa: E402
from smew.biogeochem import _PH_TO_SOLUTION  # noqa: E402
from uncertainty import InputUncertainty, HierarchicalBootstrap  # noqa: E402
from uncertainty.porewater import ControlPorewater, co2_from_alkalinity  # noqa: E402
from uncertainty.initial_state import smew_initial_state  # noqa: E402

ok = True


def check(name, cond):
    global ok
    ok &= bool(cond)
    print(("PASS " if cond else "FAIL ") + name)


# (a)
T_K, conv = 298.15, 1e6
k1, k2, k_w, k_H = smew.K_C(T_K, conv)
for pH in (5.5, 6.5, 7.5):
    H = 10 ** -pH * conv
    co2_w = 300.0                                   # umol/l
    alk = k1 * co2_w / H + 2 * k2 * k1 * co2_w / H ** 2 - H + k_w / H
    air, ppm = co2_from_alkalinity(alk, pH, T_K, conv)
    check(f"(a) round trip at pH {pH}", np.isclose(air * k_H, co2_w, rtol=1e-10))
check("(a) ppm scale: atmospheric CO2 -> 412 ppm",
      np.isclose(co2_from_alkalinity(*(lambda H, cw: (k1 * cw / H + 2 * k2 * k1 * cw / H ** 2 - H + k_w / H, 6.0))(
          1e-6 * conv, smew.CO2_atm(conv) * k_H), T_K, conv)[1], 412.0))

# (b)-(d): a synthetic porewater table
rows = []
def ev(loc, typ, date, **v):
    for name, par in (("Ca", "calcium_dissolved"), ("Mg", "magnesium_dissolved"),
                      ("K", "potassium_dissolved"), ("Na", "sodium_dissolved"),
                      ("Al", "aluminum_dissolved"), ("Alk", "alkalinity_total")):
        if name in v:
            val, lod = v[name] if isinstance(v[name], tuple) else (v[name], False)
            rows.append(dict(farm_id="F1", field_id="X", type=typ, deployment_year=2024,
                             deployment_date=None, location_id=loc, sample_id=loc,
                             date_collected=pd.Timestamp(date), depth_cm=None, parameter=par,
                             value=val, unit="mg/L", lod=lod, lab="L"))
base = dict(Ca=20.0, Mg=10.0, K=4.0, Na=0.5, Al=0.002, Alk=25.0)
for k, loc in enumerate(["C1", "C2", "C3"]):
    for m in range(4):
        ev(loc, "C", f"2025-0{m + 1}-15", **{x: y * (1 + 0.05 * k + 0.02 * m) for x, y in base.items()})
ev("C1", "C", "2025-06-15", **dict(base, Ca=600.0))                      # outlier
ev("C2", "C", "2025-07-15", Ca=(0.1, True), Mg=(0.1, True), Alk=30.0)    # below LOD
ev("T1", "T", "2025-01-15", **dict(base, Ca=999.0))                      # treatment: ignored
pw = ControlPorewater(pd.DataFrame(rows), "F1", 2024, deployment_date="2024-09-01")
check("(b) treatment events ignored", pw.n_treatment_events == 1
      and (pw.events["location_id"] != "T1").all())
check("(c) LOD values dropped", pw.events.loc[pw.events["date_collected"] == "2025-07-15", "Ca"].isna().all())
check("(c) outlier excluded and reported", len(pw.qc) >= 1 and pw.qc["value"].max() == 600.0
      and pw.events["excluded"].sum() == 1)
d1 = pw.draw(np.random.default_rng(3), 200)
d2 = pw.draw(np.random.default_rng(3), 200)
check("(d) reproducible", d1.equals(d2))
check("(d) model units", np.isclose(d1["Ca"].median(), 20 * 1.06 / 40.078 * 1e3, rtol=0.1)
      and np.isclose(d1["Alk"].median(), 25 * 1.06 / 50.04 * 1e3, rtol=0.1))
check("(d) outlier never drawn", d1["Ca"].max() < 600 / 40.078 * 1e3 / 3)

# (e)
soil = dict(pH=6.57, pH_solution=6.57, Ca=2.255, Mg=1.203, K=0.185, H_Al=1.182, Al=0.0)
p = d1.iloc[0]
for frac in (1.0, 0.0):
    st = smew_initial_state(soil, p, "CaCl2", T_K, 1.35, cec_fraction=frac)
    i = st["input_data"]
    f = np.array([i[k] for k in ("f_Ca_in", "f_Mg_in", "f_K_in", "f_Na_in", "f_Al_in", "f_H_in")])
    c, _ = smew.f_CEC_to_conc(f, soil["pH_solution"], "x", 1e6, 1e3, T_K=T_K, K_CEC=st["K_CEC"])
    check(f"(e) basis {frac}: sums to 1, f_Na > 0", abs(f.sum() - 1) < 1e-12 and f[3] > 0)
    check(f"(e) basis {frac}: exchanger reproduces porewater Ca, Mg, K, Na",
          np.allclose(c[:4], [p.Ca, p.Mg, p.K, p.Na], rtol=1e-9))
    check(f"(e) basis {frac}: CO2 from the same alkalinity and pH",
          np.isclose(st["co2_air"], co2_from_alkalinity(p.Alk, 6.57, T_K)[0]))

# (g) one farm CO2 from the control Unit, shared by all Units
from uncertainty.initial_state import farm_co2  # noqa: E402
dr = pd.DataFrame(dict(iteration=[0, 0, 1, 1], unit=["F-C-1", "F-T-1", "F-C-1", "F-T-1"],
                       pH_solution=[6.5, 7.0, 6.6, 7.1]))
pwd2 = pd.DataFrame(dict(Alk=[500.0, 600.0]))
fc = farm_co2(dr, pwd2, T_K)
check("(g) farm CO2 from the control Unit's pH",
      np.allclose(fc.co2_air, co2_from_alkalinity([500.0, 600.0], [6.5, 6.6], T_K)[0])
      and fc.attrs["control_unit"] == "F-C-1")
st = smew_initial_state(soil, p, "CaCl2", T_K, 1.35, co2_air=fc.co2_air[0])
check("(g) the given CO2 is used as is", st["co2_air"] == fc.co2_air[0])
soil_hi = dict(soil, pH_solution=8.5, pH=8.5)
check("(g) charge diagnostic trips at high pH", not smew_initial_state(soil_hi, p, "CaCl2", T_K, 1.35,
      co2_air=fc.co2_air[0])["charge_ok"] and st["charge_ok"])
try:
    farm_co2(dr.assign(unit=["A-C-1", "B-C-1", "A-C-1", "B-C-1"]), pwd2, T_K)
    check("(g) two control Units need an explicit choice", False)
except ValueError:
    check("(g) two control Units need an explicit choice", True)

# (f) pH method through InputUncertainty and the bootstrap
from check_uncertainty import synthetic  # noqa: E402
df = synthetic(np.random.default_rng(0))
iuC = InputUncertainty(df, ph_method="CaCl2")
iuW = InputUncertainty(df, ph_method="H2O")
check("(f) CaCl2: pH is the CaCl2 reading", np.isclose(iuC.rows["pH"].mean() - iuC.rows["pH_H2O"].mean(), -0.5, atol=0.02))
check("(f) H2O: pH is the H2O reading", np.isclose(iuW.rows["pH"].mean() - iuW.rows["pH_CaCl2"].mean(), 0.5, atol=0.02))
check("(f) offset table identical either way",
      np.allclose(iuC.ph_offset()["mean"], iuW.ph_offset()["mean"]))
bW = HierarchicalBootstrap(iuW, n_iter=50).draw()
check("(f) H2O draws: solution pH = pH - SMEW offset",
      np.allclose(bW["pH_solution"], bW["pH"] - _PH_TO_SOLUTION["H2O"]))
try:
    InputUncertainty(df, ph_method="KCl")
    check("(f) unknown method refused", False)
except ValueError:
    check("(f) unknown method refused", True)

print("ALL PASS" if ok else "SOME FAILED")
sys.exit(0 if ok else 1)
