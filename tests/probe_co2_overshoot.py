# SPDX-License-Identifier: AGPL-3.0-only
"""Probe: which factor makes soil CO2 overshoot when respiration is realistic (smew.rothc)?

SMEW turns respiration into soil-air CO2 through one closure (biogeochem.py:989, :2094):

    efflux Fs = D/Z_CO2 * (CO2_air - CO2_atm) * 1000,   at steady state Fs = r_het + r_aut
    =>  CO2_air - CO2_atm = (r_het + r_aut) * Z_CO2 / (1000 D)

so the excess over the atmosphere is a PRODUCT of per-step factors, and its log is a sum.
That makes the attribution exact: each factor's share is a ratio of geometric means.

  (0) identity    the coupled run's CO2_air really is this closure (else the dynamic carbon
                  storage is a factor too)
  (1) production  r_het from RothC vs from the legacy k_dec fit
  (2) roots       r_aut = ratio_aut_het * r_het * v/k_v  (the (1 + ratio*v/k_v) multiplier)
  (3) depth       Z_CO2 = Zr/2 (all CO2 made at mid-depth) vs Zr/3 (the depth-mean excess
                  for production spread evenly through the layer, zero-flux base)
  (4) diffusivity Millington & Quirk (1961) (1-s)^(10/3) n^(4/3)  vs  Penman (1940) 0.66*eps
                  vs Moldrup et al. (2000, repacked) eps^2.5/n, with eps = n(1-s)
  (5) wetness     the share of the excess made in wet steps (D collapses as s -> 1)

The run: harness.example_run (temperate loam, 13 degC, full canopy) for 2 years, SOC 1.5 %,
clay 20 %, RothC inverse mode; statistics on year 2. A second, forcing-only block repeats
(1)-(5) on a Cerrado-like series (24 +- 3 degC, FG soil: 0.84 % SOC, 32 % clay, 0-30 cm).

Prints tables; exits 1 only if the identity (0) fails, since that would invalidate the rest.
Usage:  PYTHONPATH=. .venv/bin/python tests/probe_co2_overshoot.py [--quick]
"""
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import smew  # noqa: E402
from smew import harness  # noqa: E402

QUICK = "--quick" in sys.argv
conv_mol = 1e6
CO2_atm = smew.CO2_atm(conv_mol)
PPM = 22.41 / conv_mol * 1e6          # [mol-conv/l] -> ppm, as biogeochem.py:1405
BAND = (2000, 5000)                   # typical temperate cropland topsoil, annual mean (vault)


def gm(x):
    x = np.asarray(x, dtype=float)
    return float(np.exp(np.mean(np.log(x[x > 0]))))


def diffusivity(s, n, model):
    return smew.gas_diffusivity(s, n, model)


def attribution(label, s, v, k_v, r_het, Zr, n, r_het_legacy=None, ratio=1.0):
    """Per-step closure under each factor switch; ppm above atmosphere."""
    s = np.asarray(s, float)
    roots = 1 + ratio * np.asarray(v, float) / k_v
    Z = Zr / 2 if Zr <= 0.3 else 0.15
    base = {"P": np.asarray(r_het, float), "roots": roots, "Z": Z, "D": "MQ1961"}

    def ppm(P, rts, Zc, Dm):
        return P * rts * Zc / (1000 * diffusivity(s, n, Dm)) * PPM

    ref = ppm(base["P"], roots, Z, "MQ1961")
    print(f"\n=== {label} ===")
    print(f"reference (smew now): median {np.median(ref):,.0f} ppm above atm, "
          f"geometric mean {gm(ref):,.0f}, 5-95 % {np.percentile(ref, 5):,.0f}-"
          f"{np.percentile(ref, 95):,.0f};  target band {BAND[0]:,}-{BAND[1]:,} ppm")

    rows = [("roots off (r_aut = 0)", ppm(base["P"], 1.0, Z, "MQ1961")),
            ("depth Zr/3 instead of Zr/2", ppm(base["P"], roots, Zr / 3, "MQ1961")),
            ("D: Penman 1940", ppm(base["P"], roots, Z, "Penman1940")),
            ("D: Moldrup 2000 WLR(Marshall)", ppm(base["P"], roots, Z, "WLR_Marshall"))]
    if r_het_legacy is not None:
        rows.insert(0, ("production: legacy k_dec fit", ppm(np.asarray(r_het_legacy, float), roots, Z,
                                                          "MQ1961")))
    print(f"\n{'one factor switched':34s} {'median':>9s} {'x ref (GM)':>10s} {'log share':>9s}")
    tot = np.log(gm(ref) / ((BAND[0] * BAND[1]) ** 0.5))
    for name, x in rows:
        r = gm(x) / gm(ref)
        print(f"{name:34s} {np.median(x):9,.0f} {r:10.3f} {(-np.log(r) / tot if tot > 0 else np.nan):9.0%}")
    print(f"  ('log share' = fraction of the overshoot vs the band's centre "
          f"({(BAND[0]*BAND[1])**0.5:,.0f} ppm) that the switch alone removes)")

    # wetness: how much of the excess comes from wet steps
    bins = [(0, 0.3), (0.3, 0.5), (0.5, 0.7), (0.7, 1.01)]
    print(f"\n{'s bin':10s} {'time %':>7s} {'median ppm':>11s} {'D/D(s=0.3)':>11s}")
    D03 = diffusivity(np.array([0.3]), n, "MQ1961")[0]
    for lo, hi in bins:
        m = (s >= lo) & (s < hi)
        if m.any():
            print(f"{lo:.1f}-{hi:.1f}    {100 * m.mean():7.1f} {np.median(ref[m]):11,.0f} "
                  f"{np.median(diffusivity(s[m], n, 'MQ1961')) / D03:11.2f}")

    # full factorial of the three model choices (production fixed at RothC)
    print(f"\n{'roots':6s} {'Z':6s} {'D model':12s} {'median ppm':>11s} {'in band':>8s}")
    for rts_on in (True, False):
        for zl, Zc in (("Zr/2", Z), ("Zr/3", Zr / 3)):
            for Dm in ("MQ1961", "Penman1940", "WLR_Marshall"):
                x = ppm(base["P"], roots if rts_on else 1.0, Zc, Dm)
                med = np.median(x)
                print(f"{'on' if rts_on else 'off':6s} {zl:6s} {Dm:12s} {med:11,.0f} "
                      f"{'yes' if BAND[0] <= med <= BAND[1] else '':>8s}")
    return ref


ok = True

# --- block A: coupled run on harness.example_run ---------------------------------------
store = {}
orig = smew.respiration
SOC_PERC, RHO, CLAY = 1.5, 1.2e6, 20.0


def rothc_resp(ADD, SOC_in, CO2_air_in, ratio, soil, s, v, k_v, Zr, temp_soil, dt, conv, **_):
    SOC_in = RHO * SOC_PERC / 100
    SOC, rh, ra, D, info = smew.rothc(SOC_in, CLAY, temp_soil, s, v, k_v, Zr, soil, dt, conv,
                                      ratio_aut_het=ratio, diffusivity="MQ1961")
    store.update(s=s, v=v, k_v=k_v, Zr=Zr, soil=soil, D=D, info=info)
    store["legacy"] = orig(ADD, SOC_in, CO2_air_in, ratio, soil, s, v, k_v, Zr, temp_soil, dt, conv)
    return SOC, rh, ra, D


t_end = 365 if QUICK else 730
smew.respiration = rothc_resp
try:
    d, t, _ = harness.example_run(t_end=t_end)
finally:
    smew.respiration = orig
sel = t >= (t_end - 365)
n = smew.soil_const(store["soil"])[5]

# (0) identity: the coupled CO2_air against the steady closure
closure = ((np.asarray(d["r_het"]) + np.asarray(d["r_aut"])) * (store["Zr"] / 2)
           / (1000 * np.asarray(store["D"])) + CO2_atm)
ratio = np.asarray(d["CO2_air"])[sel] / closure[sel]
idok = abs(np.median(ratio) - 1) < 0.05
ok &= idok
print(f"(0) identity: coupled CO2_air / steady closure: median {np.median(ratio):.4f}, "
      f"5-95 % {np.percentile(ratio, 5):.3f}-{np.percentile(ratio, 95):.3f} -> "
      f"{'the closure IS the model; attribution below is exact' if idok else 'FAIL: storage dynamics matter'}")

attribution("A. harness example (temperate loam, full canopy, SOC 1.5 %, clay 20 %), year 2",
            store["s"][sel], store["v"][sel], store["k_v"], np.asarray(d["r_het"])[sel], store["Zr"], n,
            r_het_legacy=store["legacy"][1][sel])

# --- block B: Cerrado-like forcing (no chemistry needed: the closure is the model) ------
dt = 0.25
nB = int(365 / dt)
tB = np.arange(nB) * dt
T_s = 24 + 3 * np.sin(2 * np.pi * tB / 365)
s_B = np.clip(0.45 + 0.25 * np.sin(2 * np.pi * (tB - 30) / 365), 0.05, 0.95)
v_B = np.where((tB % 365) < 240, 500.0, 0.0)                 # soybean + safrinha, 8 months
soilB, ZrB = "sandy clay loam", 0.3
SOC_B = 1.35e6 * 0.8389 / 100
# inverse mode: under this synthetic forcing a 630 gC/m2/yr input would hold more than the
# measured SOC (IOM fit impossible), so let RothC say what input the SOC implies
_, rhB, _, DB, infB = smew.rothc(SOC_B, 32.07, T_s, s_B, v_B, 800.0, ZrB, soilB, dt, conv_mol,
                                diffusivity="MQ1961")
attribution(f"B. Cerrado-like (FG soil, RothC inverse: input {infB['C_input_g_m2_yr']:.0f} gC/m2/yr, "
            f"m_mean {infB['m_mean']:.2f}; synthetic s)", s_B, v_B, 800.0, rhB, ZrB,
            smew.soil_const(soilB)[5])

print("\nIDENTITY OK" if ok else "\nIDENTITY FAILED")
sys.exit(0 if ok else 1)
