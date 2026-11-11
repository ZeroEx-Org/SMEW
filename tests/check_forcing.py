# SPDX-License-Identifier: AGPL-3.0-only
"""Gate for the observed-forcing path (smew.forcing_obs, uncertainty.ClimateForcing, run_SMEW(forcing=)).

  (a) soil_temp_obs on a sinusoid reproduces the analytic temp_soil of smew.temp
  (b) ET0_obs reproduces FAO-56 Example 18 (Brussels, 6 July: 3.9 mm/d)
  (c) forcing_obs: daily rain -> one pulse per day, mass conserved, NaN refused
  (d) ClimateForcing on synthetic stations: copied records dropped, counter reset and
      stuck gauge make days unknown, a counter-bracketed gap keeps its exact total,
      smew_forcing conserves rain and applies the MC multipliers
  (e) run_SMEW(forcing=...) with the sheet's own series is bit-identical to run_SMEW()
  (f) [local only] FG station: the 2026-01-15..03-10 counter gap holds 471.4 mm
  (g) CHIRPS reader (offline): an LZW GeoTIFF written by PIL is read back exactly at given
      points; an external rain series becomes the first rain donor; the monthly constraint
      rescales only the filled days
"""
import os
import sys
import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
import smew  # noqa: E402
from uncertainty.climate import ClimateForcing  # noqa: E402

ok = True


def check(name, cond):
    global ok
    ok &= bool(cond)
    print(("PASS " if cond else "FAIL ") + name)


# (a)
lat, Zr, dt = np.radians(-17.96), 0.3, 1 / 144
ta, ts, _, _ = smew.temp(lat, 25.65, 11.41, 5.9, Zr, 3 * 365, dt, 244)
num = smew.soil_temp_obs(ta[::144], Zr)
check("(a) numerical soil T matches the analytic one (< 0.1 degC after year 1)",
      np.abs(num[365:] - ts[::144][365:]).max() < 0.1)

# (b) FAO-56 Example 18: 50 deg 48' N, 100 m, 6 July, Tmax 21.5, Tmin 12.3, RHmax 84, RHmin 63,
#     u2 2.078 m/s, Rs 22.07 MJ/m2/d -> ET0 = 3.9 mm/d
e = smew.ET0_obs(np.radians(50.8), 100, [187], [12.3], [21.5], [63.0], [84.0], [22.07], 2.078)[0] * 1000
check(f"(b) FAO-56 Example 18 ET0 = {e:.2f} mm/d (3.9 expected)", abs(e - 3.9) < 0.1)

# (c)
n = 10
r_d = np.arange(n) * 1e-3
f = smew.forcing_obs(lat, 650, Zr, dt, np.arange(1, n + 1), np.full(n, 18.0), np.full(n, 30.0), r_d)
check("(c) shapes = n_days/dt", all(len(x) == n * 144 for x in f))
check("(c) daily rain: one pulse per day, mass conserved",
      np.isclose(f[5].sum(), r_d.sum()) and np.count_nonzero(f[5]) == n - 1)
try:
    smew.forcing_obs(lat, 650, Zr, dt, np.arange(1, n + 1), np.r_[np.nan, np.full(n - 1, 18.0)],
                     np.full(n, 30.0), r_d)
    check("(c) NaN temperature refused", False)
except ValueError:
    check("(c) NaN temperature refused", True)

# (d) synthetic stations: A (target), B (donor, 5 km), C (far, receives copies of B)
rng = np.random.default_rng(0)
t = pd.date_range("2025-01-01 03:00", "2025-04-01 03:00", freq="5min", inclusive="left")   # UTC
hours = (t - pd.Timedelta(hours=3)).hour.to_numpy()
temp = 22 + 6 * np.sin((hours - 9) / 24 * 2 * np.pi)


def station(code, scale, seed):
    r = np.random.default_rng(seed)
    inc = np.where(r.random(len(t)) < 0.01, r.exponential(2.0, len(t)), 0.0) * scale
    return pd.DataFrame({"mac_address": code, "observation_time": t, "temp_c": temp + scale,
                         "humidity": 70.0 + scale, "solarradiation": 200.0, "windspeed_ms": 1.0,
                         "totalrain_mm": np.cumsum(inc), "dailyrain_mm": np.nan, "farm_code": code})


A, B, C = station("A", 1.0, 1), station("B", 1.1, 2), station("C", 0.9, 3)
# A: 10-day data gap; the counter keeps counting through it
gap = (A.observation_time >= "2025-02-01 03:00") & (A.observation_time < "2025-02-11 03:00")
gap_total = A.totalrain_mm[gap.to_numpy().nonzero()[0][-1] + 1] - A.totalrain_mm[gap.to_numpy().nonzero()[0][0] - 1]
A = A[~gap]
# C: one week copied from B (a backfill), then a stuck gauge for the last 40 days
cp = (C.observation_time >= "2025-01-10 03:00") & (C.observation_time < "2025-01-17 03:00")
C.loc[cp, ["temp_c", "humidity", "totalrain_mm"]] = B.loc[cp, ["temp_c", "humidity", "totalrain_mm"]].to_numpy()
stuck = C.observation_time >= "2025-02-20 03:00"
C.loc[stuck, "totalrain_mm"] = C.loc[stuck, "totalrain_mm"].iloc[0]
obs = pd.concat([A, B, C], ignore_index=True)
dev = pd.DataFrame({"farm_code": ["A", "B", "C"], "latitude": [-17.96, -17.92, -17.0],
                    "longitude": [-50.93, -50.93, -51.0], "elevation_m": [650.0, 650.0, 650.0]})
cf = ClimateForcing(obs, dev, "A")
check("(d) copied records dropped from both stations",
      cf.qc_summary.loc["B", "dropped"] >= cp.sum() and cf.qc_summary.loc["C", "dropped"] >= cp.sum())
check("(d) donors ordered by distance", cf.donors[0] == "B")
check("(d) the stuck gauge is flagged", cf.stuck_days["C"] > 0)
d = cf.fill("2025-01-01", "2025-03-31")
seg = d.rain_src.str.startswith("counter_total")
check("(d) no NaN after filling", d[["tmin", "tmax", "rh_min", "rh_max", "rain_mm"]].notna().all().all())
check(f"(d) gap days carry the counter total ({gap_total:.2f} mm)",
      np.isclose(d.rain_mm[seg].sum() - cf.station_daily["A"].rain_known.reindex(d.index[seg]).sum(),
                 gap_total, atol=1e-9))
check("(d) gap temperatures come from the donor B", (d.tmin_src[d.index.isin(pd.date_range("2025-02-02", "2025-02-10"))] == "donor:B").all())
check("(d) total rain = observed counter span",
      np.isclose(d.rain_mm.sum(), A.totalrain_mm.iloc[-1] - A.totalrain_mm.iloc[0], rtol=1e-6))
fz = cf.smew_forcing("2025-01-01", "2025-03-31", dt, Zr)
check("(d) smew_forcing conserves rain", np.isclose(fz["rain"].sum() * 1000, d.rain_mm.sum()))
p = dict(rain_mult=1.1, dT=0.5, et0_mult=0.8, tsoil_off=1.0, dT_fill=0.0, rain_fill_sd=0.0)
fp = cf.smew_forcing("2025-01-01", "2025-03-31", dt, Zr, params=p)
check("(d) MC multipliers applied (rain x1.1, ET0 x0.8 of the +0.5 degC run)",
      np.isclose(fp["rain"].sum(), 1.1 * fz["rain"].sum())
      and np.isclose(fp["temp_min"].mean() - fz["temp_min"].mean(), 0.5)
      and fp["ET0"].mean() < fz["ET0"].mean())

# (e) wrapper: forcing built from the sheet's own series == the sheet path, bit for bit
sys.path.insert(0, os.path.join(REPO, "wrappers_postprocessing"))
import contextlib, io  # noqa: E401,E402
import zeroex_input_data_wrapper as wp  # noqa: E402
inp = wp.read_input_data(project_name="Vulkaneifel", value_col="Field C")
inp["n_years"] = 1
with contextlib.redirect_stdout(io.StringIO()):
    ref = wp.run_SMEW("Vulkaneifel", dict(inp), seed=7)
di = type("NS", (), dict(inp))
t_end = 365
latr = di.latitude * np.pi / 180
ta, tso, tmn, tmx = smew.temp(latr, di.temp_av, di.temp_ampl_yr, di.temp_ampl_d, di.Zr, t_end, dt, di.day1)
et0 = smew.ET0(latr, di.altitude, ta, tso, tmn, tmx, np.ones(len(ta)), di.albedo, di.Zr, di.coastal, t_end, dt, di.day1)
rn = smew.rain_stoc_season(di.lambda_rain, di.alfa_rain * 1e-3, t_end, dt, di.day1, seed=7)
forcing = dict(temp_air=ta, temp_soil=tso, temp_min=tmn, temp_max=tmx, ET0=et0, rain=rn,
               n_days=t_end, day1=int(di.day1))
with contextlib.redirect_stdout(io.StringIO()):
    alt = wp.run_SMEW("Vulkaneifel", dict(inp), forcing=forcing)
same = all(np.array_equal(np.asarray(ref[k]), np.asarray(alt[k]), equal_nan=True)
           for k in ("pH", "Alk", "M_rock", "s", "L", "rain"))
check("(e) run_SMEW(forcing=sheet series) is bit-identical to run_SMEW()", same)

# (g) gridded reader on a local LZW GeoTIFF (no network: _get is redirected to the bytes)
from PIL import Image, TiffImagePlugin  # noqa: E402
import uncertainty.gridded as gr  # noqa: E402
import tempfile  # noqa: E402
arr = np.random.default_rng(5).gamma(0.5, 8.0, (240, 360)).astype(np.float32)
info = TiffImagePlugin.ImageFileDirectory_v2()
info[33550] = (0.5, 0.5, 0.0); info.tagtype[33550] = 12
info[33922] = (0.0, 0.0, 0.0, -180.0, 60.0, 0.0); info.tagtype[33922] = 12
tmp = os.path.join(tempfile.mkdtemp(), "t.tif")
Image.fromarray(arr, mode="F").save(tmp, compression="tiff_lzw", tiffinfo=info)
blob = open(tmp, "rb").read()
_orig = gr._get
gr._get = lambda url, start=None, end=None, **k: blob if start is None else blob[start:end + 1]
try:
    pts = {"a": (-17.96, -50.93), "b": (10.2, -33.3), "c": (59.9, -179.9)}
    got = gr._Cog("local").values(pts)
    exp = {n: float(arr[int((60 - la) / 0.5), int((lo + 180) / 0.5)]) for n, (la, lo) in pts.items()}
    check("(g) LZW GeoTIFF read back exactly at three points", all(got[n] == exp[n] for n in pts))
finally:
    gr._get = _orig
ext = pd.Series(1.0, index=pd.date_range("2025-01-01", "2025-03-31"))
cfe = ClimateForcing(obs, dev, "A", external_rain=ext)
check("(g) external rain is the first rain donor", cfe.rain_donors[0] == "CHIRPS")
de = cfe.fill("2025-01-01", "2025-03-31")
check("(g) unbracketed missing rain is filled from the external series first",
      (de.rain_src[de.rain_src.str.startswith(("donor_scaled", "fill_"))].str.contains("CHIRPS")).all())

# (g) monthly constraint: filled days of a mostly-filled month are rescaled so the month
#     matches ratio x external total, observed days untouched
cfm = ClimateForcing(obs, dev, "A", external_monthly=pd.Series([100.0], index=[pd.Timestamp("2025-03-01")]))
cfm._calibrate_monthly = lambda min_valid=27: {"ratio": 0.9}
dd = pd.date_range("2025-03-01", "2025-03-31")
r0 = pd.Series(np.r_[np.full(20, 1.0), np.full(11, 2.0)], index=dd)
s0 = pd.Series(["donor_scaled:B"] * 20 + ["obs"] * 11, index=dd, dtype=object)
r1, s1 = cfm._constrain_months(r0.copy(), s0.copy())
check("(g) monthly constraint: month total = 0.9 x 100, observed days unchanged",
      np.isclose(r1.sum(), 90.0) and (r1[s0 == "obs"] == 2.0).all()
      and s1[s0 != "obs"].str.endswith("+chirps_month").all())

# (f) local only: field data are never committed
cache = os.path.join(REPO, "Projects", "Earthstone", "Field_data", "awn_observations.pkl")
if os.path.exists(cache):
    o, dv = pd.read_pickle(cache)
    fg = ClimateForcing(o, dv, "FG")
    big = [s for s in fg.segments if s[2] > 100]
    check("(f) FG Jan-Mar 2026 counter gap = 471.4 mm",
          len(big) == 1 and abs(big[0][2] - 471.39) < 0.05)
    dfg = fg.fill("2024-09-01", "2026-08-31")
    check("(f) FG 2024-09..2026-08 filled without NaN",
          dfg[["tmin", "tmax", "rh_min", "rh_max", "rain_mm"]].notna().all().all())
else:
    print("SKIP (f) no local awn cache")

print("ALL PASS" if ok else "SOME CHECKS FAILED")
sys.exit(0 if ok else 1)
