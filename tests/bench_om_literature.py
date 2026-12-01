# SPDX-License-Identifier: AGPL-3.0-only
"""Benchmark of the soil-CO2 closure and RothC respiration against published field data.

Not a gate (no pass/fail on physics): prints the comparisons the vault note cites
("Soil organic matter and respiration" §8.9). Papers in docs/OM_module/.

  A  Pingintha et al. (2010), Tellus 62B:47-58. Bare sandy clay loam, Georgia (humid
     subtropical). Gradient flux (CO2 at 0.02 and 0.12 m) with six diffusivity models vs
     a LI-8100 chamber. Since F_gradient = D_model * dC/dz with the SAME measured dC/dz,
     F_gradient / F_chamber = D_model / D_true: each model's error in D is read directly.
  A2 Tang et al. (2003), AFM 118:207-220. Oak-grass savanna, open area, dead grass,
     silt loam (10 % clay), very dry (theta 6.3 %, phi 0.38). Gradient (MQ) vs chamber:
     slope 0.907; Marshall eps^1.5 ~18 % above chamber.
  B  Pumpanen et al. (2008), SSSAJ 72:1187-1196. Boreal podzol, SMEAR II, Finland.
     Measured efflux + CO2 in four horizons. Forward test: given the measured flux and
     their production split by horizon, predict the profile with each D model and compare
     with the measured concentrations. Numbers read off their Fig. 2 (approximate).
  C  Magnitudes: Lee et al. (2010), JGR 115:G01009 (Alaskan tundra) and Carvalho et al.
     (2016), PAB 51:1213-1222 (Cerrado Oxisol, maize after cover crops).
  D  RothC (inverse mode) for the Carvalho soil vs their measured annual soil CO2-C.

Usage:  PYTHONPATH=. .venv/bin/python tests/bench_om_literature.py
"""
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import smew  # noqa: E402


def xi(model, eps, phi, h=1.4):
    """Relative gas diffusivity D/D0 (Pingintha 2010 eqs. 5-10; Pumpanen 2008 eq. 2)."""
    if model == "M97":                       # Moldrup et al. 1997, m = 3
        return phi ** 2 * (eps / phi) ** 3
    if model == "Troeh":                     # Troeh et al. 1982, u = 0 (Pumpanen Table 1)
        return eps ** h
    if model == "Marshall":
        return eps ** 1.5
    s = 1 - eps / phi
    return smew.gas_diffusivity(s, phi, model) / smew.D_0()


MODELS = ("Penman1940", "WLR_Marshall", "MQ1961", "SWLR", "M97")

# --- A. Pingintha et al. 2010 ---------------------------------------------------------
print("A. Pingintha et al. (2010): bare sandy clay loam (30 % clay), phi = 1 - 1.22/2.65")
phi = 1 - 1.22 / 2.65
chamber = 0.91                                   # mean chamber efflux [umol/m2/s]
table1 = {"Penman1940": (2.54, 2.73), "Marshall": (2.44, 2.59), "MQ1961": (1.56, 1.58),
          "M97": (1.03, 1.03), "M99": (1.81, 1.88), "WLR_Marshall": (1.53, 1.61)}  # avg, slope
print(f"{'model':14s} {'gradient avg':>12s} {'D_model/D_true':>15s} {'ours: xi/xi_M97 (eps .37-.43)':>31s} "
      f"{'paper':>6s}")
for m, (avg, slope) in table1.items():
    if m == "M99":
        continue
    r = [xi(m, e, phi) / xi("M97", e, phi) for e in (0.37, 0.43)]
    print(f"{m:14s} {avg:12.2f} {avg / chamber:15.2f} {r[0]:14.2f} - {r[1]:.2f}{'':10s} "
          f"{avg / table1['M97'][0]:6.2f}")
print("  implied D_model/D_true for our models (xi/xi_M97 x M97's 1.13):")
for m in ("Penman1940", "WLR_Marshall", "MQ1961", "SWLR"):
    r = [xi(m, e, phi) / xi("M97", e, phi) * table1["M97"][0] / chamber for e in (0.37, 0.43)]
    print(f"    {m:14s} {r[0]:.2f} - {r[1]:.2f}")
print("  -> at s ~ 0.27 (theta 0.125-0.161) the D that matches the chamber is M97, i.e. ~1.5x\n"
      "     BELOW Millington-Quirk and WLR(Marshall), ~2.7x below Penman.\n")

# --- A2. Tang et al. 2003 ----------------------------------------------------------------
print("A2. Tang et al. (2003): dry silt loam, phi = 1 - 1.64/2.65, theta = 0.063 (s = 0.17)")
phi_t = 1 - 1.64 / 2.65
eps_t = phi_t - 0.063
D_true = xi("MQ1961", eps_t, phi_t) / 0.907       # gradient(MQ)/chamber = 0.907 (slope)
print(f"  check: Marshall/true = {xi('Marshall', eps_t, phi_t) / D_true:.2f} (paper: ~1.18)")
for m in MODELS:
    print(f"    {m:14s} D_model/D_true = {xi(m, eps_t, phi_t) / D_true:.2f}")
print()

# --- B. Pumpanen et al. 2008 ----------------------------------------------------------
print("B. Pumpanen et al. (2008): boreal podzol; measured flux -> predicted profile")
layers = ["humus", "A", "B", "C"]
l = np.array([0.050, 0.054, 0.11, 0.10])         # thickness [m] (Table 1)
phiL = np.array([0.70, 0.61, 0.58, 0.50])        # total porosity (Table 1)
hL = np.array([1.1, 1.4, 1.4, 1.4])              # Troeh exponent (Table 1)
prod = np.array([0.35, 0.349, 0.198, 0.104])     # humus+A 69.9 % (split evenly), B, C
D0 = 10 ** (1.9975 * np.log10(283.15) - 9.7273)  # Armstrong (1979), their eq. 3, at 10 degC
ppm = 1e-6 * 101325 / (8.314 * 283.15)           # [mol/m3 per ppm]
# Read off Fig. 2 (approximate): flux [g CO2/m2/h], VWC per horizon, CO2 per horizon [ppm]
cases = {"mid-May": (0.30, [0.35, 0.35, 0.45, 0.46], [700, 900, 1300, 1800]),
         "late June": (0.55, [0.27, 0.22, 0.33, 0.37], [1000, 1500, 2500, 3500])}
C_atm = 380.0
for label, (F_g, vwc, meas) in cases.items():
    F = F_g / 44.01 / 3600                       # [mol/m2/s]
    eps = phiL - np.array(vwc)
    print(f"  {label}: flux {F_g} g CO2/m2/h ({F*1e6:.1f} umol/m2/s), eps "
          + " ".join(f"{e:.2f}" for e in eps))
    print(f"    {'model':14s} " + " ".join(f"{n:>7s}" for n in layers) + "   pred/meas (geo-mean)")
    print(f"    {'measured':14s} " + " ".join(f"{c:7.0f}" for c in meas))
    for m in ("Troeh",) + MODELS:
        D = np.array([xi(m, e, p, h) for e, p, h in zip(eps, phiL, hL)]) * D0
        J = F - np.concatenate([[0], np.cumsum(prod[:-1])]) * F   # flux leaving each layer upward
        C = np.empty(4)
        C[0] = C_atm * ppm + J[0] * (l[0] / 2) / D[0]
        for i in range(1, 4):
            C[i] = C[i - 1] + J[i] * ((l[i - 1] + l[i]) / 2) / ((D[i - 1] + D[i]) / 2)
        Cp = C / ppm
        gm = np.exp(np.mean(np.log((Cp - C_atm) / (np.array(meas) - C_atm))))
        print(f"    {m + (' (theirs)' if m == 'Troeh' else ''):14s} "
              + " ".join(f"{c:7.0f}" for c in Cp) + f"   {gm:5.2f}")
print("  -> in this structured forest soil the measured profile needs a Penman-like D;\n"
      "     Millington-Quirk would put several times more CO2 in the profile than measured.\n")

# --- C. magnitudes ---------------------------------------------------------------------
print("C. Magnitudes reported")
print("  Lee et al. 2010 (tundra, organic, wet): soil CO2 medians 640-5,400 ppm (5-40 cm), means up to\n"
      "    13,000 ppm; 0-10 cm flux 0.72-2.64 g C/m2/d; D/Da at 10 cm 0.1-0.5 (MQ assumed, not tested)")
print("  Carvalho et al. 2016 (Cerrado Typic Acrustox, 51 % clay, OM 23.6 g/kg, maize): annual soil\n"
      "    CO2-C 14.7-24.2 Mg C/ha/yr (1,470-2,420 g C/m2/yr); campaign peak 5.7-7.1 umol/m2/s;\n"
      "    annual = mean of 12 campaigns weighted to rain/fertiliser events -> an upper estimate\n")

# --- D. RothC for the Carvalho soil -----------------------------------------------------
print("D. RothC inverse mode, Carvalho soil (SOC = OM/1.724 = 1.37 %, clay 51 %), 0-0.3 m, synthetic\n"
      "   Cerrado forcing (23 +- 4 degC, wet Nov-Apr), maize 5 months + cover crop 4 months")
dt = 0.25
t = np.arange(int(365 / dt)) * dt
T = 23 + 4 * np.sin(2 * np.pi * (t - 15) / 365)
s = np.clip(0.42 + 0.27 * np.cos(2 * np.pi * (t - 45) / 365), 0.08, 0.9)
v = np.where(((t % 365) < 150) | ((t % 365) > 260), 500.0, 0.0)
for bd in (1.0, 1.2):
    for b_min in (0.0, 0.2):
        _, rh, ra, _, inf = smew.rothc(bd * 1e6 * 1.37 / 100, 51.0, T, s, v, 500.0, 0.3, "clay",
                                       dt, 1e6, b_min=b_min)
        MM_C = smew.MM(1e6)[5]
        Rh, Ra = (x.sum() * dt * MM_C for x in (rh, ra))
        print(f"   BD {bd}, b_min {b_min}: input {inf['C_input_g_m2_yr']:5.0f}, R_h {Rh:5.0f}, "
              f"R_h + R_root {Rh + Ra:5.0f} g C/m2/yr  (measured 1,470-2,420, event-weighted)")

# --- E. Where the CO2 is produced: effective depth of the closure ------------------------
# Only D/Z_CO2 enters biogeochem (biogeochem.py:989, :2094). For production density p(z) in
# a layer 0..L with a zero-flux base and uniform D, the LAYER-MEAN excess is F*Z_eff/D with
#   Z_eff = int_0^L (1 - P(z)) (1 - z/L) dz,   P = cumulative share produced above z.
# smew now: Z_CO2 = L/2 (all production at mid-depth, value at/below the source).
print("\nE. Effective depth Z_eff of the closure, 0-30 cm layer (smew now: Zr/2 = 0.15 m)")
Lz = 0.3
zz = np.linspace(0, Lz, 30001)


def z_eff(dens):
    P = np.concatenate([[0], np.cumsum((dens[1:] + dens[:-1]) / 2 * np.diff(zz))])
    P /= P[-1]
    return np.trapezoid((1 - P) * (1 - zz / Lz), zz)


# FG SOC by depth (Fabric results.soil, carbon_organic x bulk density): 0-15 cm 9.0 g/kg x
# 1.309, 15-30 cm 5.5 g/kg x 1.396 -> an exponential with the same layer ratio
d_soc = 0.15 / np.log((8.995 * 1.309) / (5.5 * 1.3955))
d_root = -0.01 / np.log(0.961)                   # Jackson et al. (1996) Table 1, crops beta
for label, ze in (("point at Zr/2, layer mean", 3 * Lz / 8),
                  ("uniform production", z_eff(np.ones_like(zz))),
                  (f"FG SOC profile (e-fold {d_soc:.2f} m)", z_eff(np.exp(-zz / d_soc))),
                  (f"crop roots, beta 0.961 (e-fold {d_root:.2f} m)", z_eff(np.exp(-zz / d_root))),
                  ("70 % in top 10 cm (Pumpanen forest)", z_eff(np.where(zz < 0.1, 7.0, 1.5)))):
    print(f"   {label:42s} Z_eff {ze:.3f} m  = {ze / 0.15:.2f} x smew")
ze_soc = z_eff(np.exp(-zz / d_soc))
print("   production below 30 cm adds flux through the whole layer (weight L/2): with 10/20/30 %\n"
      "   of the 0-30 cm production below, the FG-SOC factor becomes "
      + "/".join(f"{(ze_soc + fb * Lz / 2) / 0.15:.2f}" for fb in (0.1, 0.2, 0.3)))

# --- F. The target itself: Brook et al. (1983) world model of soil CO2 --------------------
# log10 pCO2[atm] = -3.47 + 2.09 (1 - exp(-0.00172 AET[mm])), mean growing-season soil pCO2,
# 19 regions (ESPL 8:79-88). Abstract confirmed; constant 0.00172 inferred from the stated
# ceiling (log pCO2 -1.45 at high AET); full text not read.
print("\nF. Brook et al. (1983): growing-season soil pCO2 vs actual evapotranspiration")
for aet in (300, 400, 462, 600, 800, 1000, 1200):
    p = 10 ** (-3.47 + 2.09 * (1 - np.exp(-0.00172 * aet))) * 1e6
    tag = {462: "  <- harness example (smew AET, year 2)"}.get(aet, "")
    print(f"   AET {aet:5d} mm/yr: {p:7,.0f} ppm{tag}")
print("   smew (MQ, Zr/2): example 23,000-24,000 ppm above atm; Cerrado-like 12,930 ppm")
