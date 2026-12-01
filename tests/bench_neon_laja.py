# SPDX-License-Identifier: AGPL-3.0-only
"""Soil-CO2 closure vs NEON LAJA (Lajas, Puerto Rico; cultivated Vertisol, 2022-2023).

Not a gate: a benchmark of the diffusivity choice (vault note "Soil organic matter and
respiration" §8.2) against measured soil-air CO2 at 2, 12 and 27 cm (NEON DP1.00095.001),
with RothC driven by the measured daily soil T (DP1.00041.001) and water content
(DP1.00094.001), and SOC/clay/bulk density from the LAJA megapit (DP1.00096.001).
The data are local only (docs/OM_module/NEON_LAJA/, daily_*.csv built from the 30-min
QC-passed values); the script skips if they are missing.

Closure (same as smew): steady state, uniform D over 0..L, zero-flux base plus a flux
below_frac*F entering from below. Excess CO2 at depth z:
    C(z) - C_atm = F/D * [ int_0^z (1 - P(z')) dz' + below_frac * z ]
P = share of in-layer production above z' (heterotrophic: SOC profile; roots: Jackson beta).
The layer mean of this is smew's F*Z_eff/D.

Assumptions (stated, not fitted): permanent cover (v = k_v, root respiration = R_h,
ratio_aut_het 1; R_a = 0 shown as the lower bracket); RothC inverse mode (input holds the
measured SOC at equilibrium); porosity from bulk density (rho_s 2.65) for the air-filled
porosity, the clay class's own porosity (0.50) for the moisture factor (its Laio points are
relative to it). Wet days (smew's f_s > 0) test the diffusivity; dry days (f_s = 0, RothC
switched off unless b_min > 0) test the moisture floor.
"""
import os
import sys

import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
import smew  # noqa: E402

DATA = os.path.join(REPO, "docs", "OM_module", "NEON_LAJA")
if not os.path.exists(os.path.join(DATA, "daily_co2.csv")):
    print("SKIP: NEON LAJA data not found in", DATA)
    sys.exit(0)

conv_mol = 1e6
# --- site soil (megapit 2014, Ap 0-27 cm; Abss 27-55 cm) -----------------------------
L = 0.27
BD, OC, CLAY = 1.0721, 2.90, 55.3                 # g/cm3, % (estimatedOC 29 g/kg), %
n_por = 1 - BD / 2.65
SOC_in = BD * 1e6 * OC / 100                      # gOC/m3
het_efold = smew.efold_from_layers(BD * 29.0, 1.3926 * 19.0, L)   # SOC per volume, 2 layers
DEPTHS = {501: 0.02, 502: 0.12, 503: 0.27}        # CO2 sensors (zOffset, plots 1-5)

# --- daily site means ---------------------------------------------------------------
def site_mean(tag, verts):
    d = pd.read_csv(os.path.join(DATA, f"daily_{tag}.csv"), parse_dates=["date"])
    d = d[d.verticalPosition.isin(verts)]
    return d.groupby("date")["mean"].mean()

theta = site_mean("swc", [502, 503, 504])         # 6, 16, 26 cm
tsoil = site_mean("tsoil", [502, 503, 504])
co2 = pd.read_csv(os.path.join(DATA, "daily_co2.csv"), parse_dates=["date"])
co2 = (co2.groupby(["date", "verticalPosition"])["mean"].agg(["mean", "count"])
          .query("count >= 3")["mean"].unstack())

days = pd.date_range("2022-01-01", "2023-12-31", freq="D")
T = tsoil.reindex(days).interpolate(limit_direction="both").to_numpy()
th = theta.reindex(days).interpolate(limit_direction="both").to_numpy()
s = np.clip(th / n_por, 0.02, 0.98)                 # air-filled porosity: measured n
s_f = np.clip(th / smew.soil_const("clay")[5], 0.0, 1.0)   # moisture factor: the class's own n
obs_ok = theta.reindex(days).notna().to_numpy()

# --- RothC production (daily step) --------------------------------------------------
from smew.rothc import moisture_factor  # noqa: E402
dt = 1.0
v = np.ones_like(T)
MM_C = smew.MM(conv_mol)[5]
wet = moisture_factor(s_f, "clay") > 0          # smew's f_s > 0 (no floor)
print(f"LAJA: n {n_por:.3f} (class 0.50), SOC {SOC_in/1e3:.1f} kg/m3, het e-fold {het_efold:.2f} m, "
      f"theta 6-26 cm median {np.nanmedian(theta):.2f}, T {np.median(T):.1f} degC; "
      f"f_s = 0 on {100*np.mean(~wet):.0f} % of days")
PROD = {}
for b_min in (0.0, 0.2):
    _, rh_, ra_, _, inf_ = smew.rothc(SOC_in, CLAY, T, s_f, v, 1.0, L, "clay", dt, conv_mol,
                                      n_in=n_por, b_min=b_min)
    PROD[b_min] = (rh_, ra_)
    print(f"  b_min {b_min}: RothC inverse input {inf_['C_input_g_m2_yr']:.0f} g C/m2/yr; "
          f"R_h {rh_.sum()*MM_C/2:.0f}, R_a {ra_.sum()*MM_C/2:.0f} g C/m2/yr")

# --- excess-CO2 profile shape: G(z) = int_0^z (1-P) dz + below_frac * z --------------
zg = np.linspace(0, L, 2701)

def one_minus_P(efold):
    e = np.exp(-zg / efold)
    return (e - e[-1]) / (1 - e[-1])

def G(z, efold, below):
    return float(np.trapezoid(one_minus_P(efold)[zg <= z], zg[zg <= z]) + below * z)

ppm = lambda c: c / conv_mol * 22.41e6
atm = 412.0

def predict(model, Cm, below, ra=True, b_min=0.0):
    r_het, r_aut = PROD[b_min]
    D = smew.gas_diffusivity(s, n_por, model, Cm)            # [m2/d]
    out = {}
    for vp, z in DEPTHS.items():
        g_h = G(z, het_efold, below)
        g_a = G(z, smew.efold_roots(0.961), below)
        exc = (r_het * g_h + (r_aut * g_a if ra else 0)) / (1000 * D)
        out[vp] = pd.Series(ppm(exc) + atm, index=days)
    return pd.DataFrame(out)

def score(pred, sel):
    rows = {}
    for vp in DEPTHS:
        o = co2[vp].reindex(days)
        m = o.notna() & obs_ok & sel
        r = np.log10(pred[vp][m] / o[m])
        rows[vp] = dict(n=int(m.sum()), med_ratio=10 ** float(np.median(r)),
                        iqr=f"{10**np.percentile(r,25):.2f}-{10**np.percentile(r,75):.2f}",
                        r_log=float(np.corrcoef(np.log(pred[vp][m]), np.log(o[m]))[0, 1]))
    return rows

print("\nMeasured daily site-mean CO2 [ppm], days with theta (median, IQR):")
for vp, z in DEPTHS.items():
    o = co2[vp].reindex(days)[obs_ok].dropna()
    print(f"  {z*100:4.0f} cm: {o.median():6.0f}  ({o.quantile(.25):.0f}-{o.quantile(.75):.0f}), n {len(o)}")

print("\nPredicted / measured: median ratio (IQR) by depth; r = correlation of the log daily series.\n"
      "below_frac 0.2; roots = R_h unless noted. WET = days with smew's f_s > 0; DRY = f_s = 0.")
cases = [("MQ1961", 2.1), ("WLR_Marshall", 2.1), ("Penman1940", 2.1)] + \
        [("SWLR", c) for c in (0.3, 0.6, 1.0, 1.5, 2.1)]
for label, sel, b_min, ra in [("WET, b_min 0", wet, 0.0, True), ("WET, b_min 0, roots off", wet, 0.0, False),
                              ("DRY, b_min 0.2", ~wet, 0.2, True), ("ALL, b_min 0.2", wet | ~wet, 0.2, True)]:
    print(f"\n {label}")
    print("   model                 2 cm                12 cm               27 cm        r(2/12/27)")
    for mdl, cm in cases:
        sc = score(predict(mdl, cm, 0.2, ra, b_min), pd.Series(sel, index=days))
        lab = f"SWLR Cm {cm}" if mdl == "SWLR" else mdl
        cells = "  ".join(f"{sc[v]['med_ratio']:5.2f} ({sc[v]['iqr']:>11s})" for v in DEPTHS)
        rr = "/".join(f"{sc[v]['r_log']:.2f}" for v in DEPTHS)
        print(f"   {lab:14s} {cells}   {rr}   n {sc[503]['n']}")
