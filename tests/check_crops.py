# SPDX-License-Identifier: AGPL-3.0-only
"""Gate for the crop calendar (smew.veg_calendar), per-step k_v and the porosity override.

  (a) calendar: bare soil outside the seasons, growth inside, harvest cuts to 0,
      a season may cross the new year, k_v follows the crop in the field
  (b) inside a season the growth equals smew.veg (same logistic law)
  (c) overlapping seasons are refused
  (d) a constant per-step k_v array is bit-identical to the scalar, in
      moisture_balance and respiration
  (e) porosity override: moisture_balance returns n_in and its storage changes
"""
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import smew  # noqa: E402

ok = True


def check(name, cond):
    global ok
    ok &= bool(cond)
    print(("PASS " if cond else "FAIL ") + name)


dt, day1, t_end = 1 / 24, 244, 2 * 365
soy = dict(sow=288, harvest=41, k_v=800.0, T_v=70.0)
maize = dict(sow=50, harvest=180, k_v=1450.0, T_v=80.0)
v, k_v = smew.veg_calendar([soy, maize], day1, t_end, dt)
t = np.arange(0, t_end, dt)
doy = (day1 - 1 + t) % 365 + 1

# (a)
fallow = ((doy >= 41) & (doy < 50)) | ((doy >= 180) & (doy < 288))
check("(a) bare soil outside the seasons", np.all(v[fallow] == 0))
in_soy = (doy >= 288) | (doy < 41)
in_maize = (doy >= 50) & (doy < 180)
check("(a) biomass > 0 inside the seasons", np.all(v[in_soy] > 0) and np.all(v[in_maize] > 0))
check("(a) k_v follows the crop", np.all(k_v[in_soy] == 800) and np.all(k_v[in_maize] == 1450))
check("(a) fallow k_v = next crop", np.all(k_v[(doy >= 180) & (doy < 288)] == 800)
      and np.all(k_v[(doy >= 41) & (doy < 50)] == 1450))
i_h = np.flatnonzero(np.diff(v) < -100)
check("(a) two harvests per year", len(i_h) == 4)
check("(a) soy close to k_v at harvest (season crosses new year)",
      0.95 * 800 < v[i_h[0]] <= 800)
# (b)
i0 = np.flatnonzero(in_soy)[0]
L = np.flatnonzero(~in_soy[i0:])[0]
ref = smew.veg(0.01 * 800, 70.0, 800.0, 0, np.zeros(L), dt)
check("(b) season growth equals smew.veg", np.allclose(v[i0:i0 + L], ref, rtol=1e-12))
# (c)
try:
    smew.veg_calendar([soy, dict(sow=30, harvest=100, k_v=1, T_v=1)], day1, t_end, dt)
    check("(c) overlap refused", False)
except ValueError:
    check("(c) overlap refused", True)

# (d) and (e): moisture_balance and respiration on a synthetic forcing
rng = np.random.default_rng(1)
dt2, t2 = 1 / 24, 365
nt = len(np.arange(0, t2, dt2))
rain = np.where(rng.random(nt) < 0.01, 0.01, 0.0)
ET0 = np.full(nt, 4e-3)
temp = 25 + 5 * np.sin(np.arange(nt) * dt2 * 2 * np.pi / 365)
vv = np.full(nt, 600.0)
soil = "sandy clay loam"
a = smew.moisture_balance(rain, 0.3, soil, ET0, vv, 1000.0, 1, 0.5, t2, dt2, temp, False)
b = smew.moisture_balance(rain, 0.3, soil, ET0, vv, np.full(nt, 1000.0), 1, 0.5, t2, dt2, temp, False)
check("(d) moisture: k_v array == scalar", all(np.array_equal(x, y) for x, y in zip(a, b)))
s = a[0]
r1 = smew.respiration(1.0, 1.35e6 * 0.008, 10 * smew.CO2_atm(1e6), 1, soil, s, vv, 1000.0, 0.3, temp, dt2, 1e6)
r2 = smew.respiration(1.0, 1.35e6 * 0.008, 10 * smew.CO2_atm(1e6), 1, soil, s, vv, np.full(nt, 1000.0), 0.3, temp, dt2, 1e6)
check("(d) respiration: k_v array == scalar", all(np.array_equal(x, y) for x, y in zip(r1, r2)))
n_cls = smew.soil_const(soil)[5]
c = smew.moisture_balance(rain, 0.3, soil, ET0, vv, 1000.0, 1, 0.5, t2, dt2, temp, False, 0.49)
check("(e) porosity override returned", c[-1] == 0.49 and a[-1] == n_cls)
check("(e) larger porosity -> smaller swings in s", np.std(c[0]) < np.std(a[0]))
r3 = smew.respiration(1.0, 1.35e6 * 0.008, 10 * smew.CO2_atm(1e6), 1, soil, s, vv, 1000.0, 0.3, temp, dt2, 1e6, n_in=0.49)
check("(e) respiration D uses the override", np.all(r3[3] > r1[3]))

# (f) and (g): the full chemistry on the synthetic benchmark case (tests/freeze_cases.py)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from freeze_cases import synthetic_inputs  # noqa: E402
from smew import ledger  # noqa: E402

kw, t3, _ = synthetic_inputs()
d_sc = smew.biogeochem_balance(**kw)
kw_arr = dict(kw, k_v=np.full(len(kw["s"]), float(kw["k_v"])))
d_ar = smew.biogeochem_balance(**kw_arr)
same = all(np.array_equal(np.asarray(d_sc[k]), np.asarray(d_ar[k]))
           for k in ("pH", "Alk", "Ca_tot", "Mg_tot", "M_rock", "f_Ca"))
check("(f) biogeochem: k_v array == scalar", same)

# (g) a two-crop calendar inside the 90-day run, measured porosity, then the ledger
dt3, t_end3 = kw["dt"], 90
cal = [dict(sow=5, harvest=40, k_v=800.0, T_v=15.0), dict(sow=45, harvest=80, k_v=1450.0, T_v=15.0)]
v3, k3 = smew.veg_calendar(cal, 1, t_end3, dt3)
nt3 = len(v3)
temp3 = kw["temp_soil"]
lat = 40 * np.pi / 180
ta, ts, tmin, tmax = smew.temp(lat, 13, 11, 5, 0.3, t_end3, dt3, 1)
ET03 = smew.ET0(lat, 33, ta, ts, tmin, tmax, np.ones(nt3), 0.25, 0.3, False, t_end3, dt3, 1)
rain3 = smew.rain_stoc(0.25, (1.2 / 0.25) / 365, t_end3, dt3, seed=42)
s3, _, _, I3, L3, T3, _, _, _, n3 = smew.moisture_balance(
    rain3, 0.3, "loam", ET03, v3, k3, 1, 0.5, t_end3, dt3, ts, False, 1 - 1.2 / 2.65)
_, rh3, ra3, D3 = smew.respiration(1, 1.2e6 * 0.05 / 100, 10 * smew.CO2_atm(1e6), 1, "loam",
                                   s3, v3, k3, 0.3, ts, dt3, 1e6, n_in=1 - 1.2 / 2.65)
kw_cal = dict(kw, n=n3, s=s3, L=L3, T=T3, I=I3, v=v3, k_v=k3, r_het=rh3, r_aut=ra3, D=D3,
              temp_soil=ts)
try:
    d_cal = smew.biogeochem_balance(**kw_cal)
    led = ledger.build(d_cal)
    rows = ledger.closure(led)
    check("(g) calendar run: two harvests, ledger closes",
          np.sum(np.diff(v3) < -100) == 2 and ledger.passed(led, rows))
    check("(g) transpiration stops in the fallow", np.all(T3[(v3 == 0)] == 0))
except Exception as e:  # noqa: BLE001
    print("   ", repr(e)[:200])
    check("(g) calendar run: two harvests, ledger closes", False)

print("ALL PASS" if ok else "SOME FAILED")
sys.exit(0 if ok else 1)
