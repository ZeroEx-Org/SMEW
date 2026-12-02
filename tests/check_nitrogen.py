# SPDX-License-Identifier: AGPL-3.0-only
"""Gate for item 8, the light mineral-N budget (biogeochem_balance(nitrogen={...});
vault "Soil organic matter and respiration" §10).

  (a) nitrogen with every flux zero (CN = inf, k_nit 0, no deposition, no uptake, no
      initial N) is bit-identical to nitrogen=None
  (b) initial NO3/NH4 are split out of the strong anions: same initial pH and Alk_tot
  (c) default nitrogen: the ledger closes -- N pool, alkalinity identity (with NH4 and
      NO3), charge budget (with the N rows) -- and N is conserved
  (d) nitrification without uptake acidifies: pH below the N-off run, and the charge
      rows account the change (-2 per N nitrified, +1 per N mineralised, +1 per NO3 leached)
  (e) uptake (flux level): growth x coefficient, split by pool size, capped at 90 %,
      none at harvest
  (f) smew.crop_series: per-step crop values, the default in the fallow
  (g) unknown keys and bad values are refused
"""
import os
import sys
import warnings

import numpy as np

warnings.filterwarnings("ignore")
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
import smew  # noqa: E402
from smew import harness, ledger  # noqa: E402

ok = True


def check(name, cond):
    global ok
    ok &= bool(cond)
    print(("PASS " if cond else "FAIL ") + name)


T_END = 180


def run(nitrogen):
    data, t, extra = harness.example_run(t_end=T_END, with_water=True,
                                         bio_kw=None if nitrogen is None else {"nitrogen": nitrogen})
    return data, extra


zero = dict(CN=float("inf"), k_nit=0.0, dep_NH4_kgha_yr=0.0, dep_NO3_kgha_yr=0.0)
d0, _ = run(None)
dz, _ = run(zero)
# (a)
check("(a) all-zero nitrogen is bit-identical (pH, Alk, Ca, IC)",
      all(np.array_equal(d0[k], dz[k]) for k in ("pH", "Alk", "Alk_tot", "Ca_tot", "IC_tot")))
check("(a) N pools stay 0", np.all(dz["NH4_tot"] == 0) and np.all(dz["NO3_tot"] == 0))

# (b)
db, _ = run(dict(zero, NO3_0_kgha=10.0, NH4_0_kgha=2.0))
check("(b) initial NO3/NH4: same initial pH and Alk_tot", db["pH"][0] == d0["pH"][0]
      and np.isclose(db["Alk_tot"][0], d0["Alk_tot"][0], rtol=1e-12, atol=0))
mol = 0.1 / 14.007 * 1e6
check("(b) An gives up NO3_0 - NH4_0", np.isclose(d0["An_tot"][0] - db["An_tot"][0], 8.0 * mol))

# (c)
dn, ex = run(dict(NO3_0_kgha=10.0, NH4_0_kgha=2.0, N_up_frac=0.015))
led = ledger.build(dn, water={"E": ex["E"]}, oc={"SOC": ex["SOC"]})
cl = ledger.closure(led)
check("(c) ledger passes with nitrogen on", ledger.passed(led, cl))
check("(c) N pool is in the ledger", "N" in led["elements"])
check("(c) alkalinity identity includes NH4 - NO3",
      led["identities"]["alkalinity_definition"]["rel"] < 1e-12)
ch = led["charge"]
check("(c) charge budget closes with the N rows",
      ch["residual"] < 1e-9 * max(abs(ch["delta_alkalinity"]), 1.0)
      and "N_nitrification" in ch["rows"])
N_tot = dn["NH4_tot"] + dn["NO3_tot"]
print(f"    after {T_END} d: NH4 {dn['NH4_tot'][-1]/mol:.1f}, NO3 {dn['NO3_tot'][-1]/mol:.1f} kg N/ha; "
      f"mineralised {np.sum(dn['N_min'])*dn['dt']/mol:.1f}, nitrified {np.sum(dn['N_nit'])*dn['dt']/mol:.1f}, "
      f"taken up {np.sum(dn['N_up_NH4'] + dn['N_up_NO3'])*dn['dt']/mol:.1f}, "
      f"leached {np.sum(dn['N_leach'])*dn['dt']/mol:.1f} kg N/ha; pH end {dn['pH'][-1]:.3f} "
      f"(N off {d0['pH'][-1]:.3f})")

# (d)
dd, ex_d = run(dict(N_up_frac=0.0))
check("(d) nitrification without uptake: pH ends below the N-off run",
      dd["pH"][-1] < d0["pH"][-1])
chd = ledger.build(dd, water={"E": ex_d["E"]})["charge"]["rows"]
check("(d) nitrification row = -2 x N nitrified",
      np.isclose(chd["N_nitrification"], -2 * np.sum(dd["N_nit"]) * dd["dt"]))
# (e) uptake, at the flux level (the example case's canopy is constant, so no growth)
from types import SimpleNamespace as NS  # noqa: E402
from dataclasses import replace  # noqa: E402
from smew.biogeochem import _nitrogen_fluxes  # noqa: E402
from smew.state import SoilParams  # noqa: E402
pz = NS(n_Q10=2.0, n_k_nit=0.0, n_CN=30.0)
st = NS(pH=6.0, NH4_tot=1.0, NO3_tot=3.0, NO3=0.0)
prev = NS(temp_soil=25.0, s=0.5, r_het=0.0, v=100.0, L=0.0)
now = NS(v=110.0, N_up_frac=0.01)
_, _, uNH4, uNO3, _ = _nitrogen_fluxes(pz, st, now, prev, 1.0)
check("(e) uptake = growth x coefficient, split by pool size",
      np.isclose(uNH4 + uNO3, 0.1) and np.isclose(uNO3 / uNH4, 3.0))
now_big = NS(v=1e6, N_up_frac=1.0)
_, _, uNH4, uNO3, _ = _nitrogen_fluxes(pz, st, now_big, prev, 1.0)
check("(e) uptake capped at 90 % of the pools per step", np.isclose(uNH4 + uNO3, 3.6))
now_cut = NS(v=0.0, N_up_frac=1.0)
check("(e) no uptake when the canopy shrinks (harvest)",
      _nitrogen_fluxes(pz, st, now_cut, prev, 1.0)[2:4] == (0.0, 0.0))

# (f)
crops = [dict(sow=288, harvest=41, N_frac=0.035), dict(sow=50, harvest=171)]
cs = smew.crop_series(crops, "N_frac", 244, 2 * 365, 1.0, default=0.0)
doy = (244 - 1 + np.arange(2 * 365)) % 365 + 1
check("(f) crop_series: soy value in season, default for the crop without it and the fallow",
      np.all(cs[(doy >= 288) | (doy < 41)] == 0.035) and np.all(cs[(doy >= 50) & (doy < 171)] == 0)
      and np.all(cs[(doy >= 171) & (doy < 288)] == 0))

# (g)
for bad, name in ((dict(kn=1), "unknown key"), (dict(CN=0), "CN 0"),
                  (dict(N_up_frac=-1), "negative N_up_frac")):
    try:
        run(bad)
        check(f"(g) {name} refused", False)
    except ValueError:
        check(f"(g) {name} refused", True)

print("ALL PASS" if ok else "SOME FAILED")
sys.exit(0 if ok else 1)
