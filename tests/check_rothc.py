# SPDX-License-Identifier: AGPL-3.0-only
"""Gate for smew.rothc (RothC-26.3 turnover as the respiration source, item 7 stage O2).

  (a) constants: a(T) = 1 at T_A_ONE, RothC's published a(T) points, x(23.4 % clay) = 3.51,
      the Q10 option equals 1 at T_A_ONE and doubles per 10 degC
  (b) inverse mode: total SOC at step 0 equals the measured SOC; under constant
      modifiers the pools stay at equilibrium (SOC flat) for 50 years
  (c) equilibrium pool shares at m = 1, 23.4 % clay, crops (DPM:RPM 1.44)
  (d) no input, constant m: the stepped pools follow the exact linear solution expm(A*m*t)
  (e) carbon ledger: stock change + respired = per-step input, to roundoff, also with
      an uneven input profile (smew.ledger, organic-carbon row)
  (f) seasonal forcing over 5 years: SOC drift < 1 %/yr (mean-modifier equilibrium);
      IOM="fit" holds a literature input at the measured SOC
  (g) input_profile="crop_calendar" is a placeholder (raises); an impossible IOM fit raises
  (h) gas diffusivity: "MQ1961" (the default) is smew.respiration's D to the bit;
      WLR(Marshall) = eps^2.5/n; SWLR reduces to WLR(Marshall) at Cm = 1, n = 0.5 and to
      eps^3/n (WLR-Buckingham) at Cm = 2, n = 0.5 (Moldrup et al. 2013); MQ < WLR < Penman
      in moist soil; all zero at saturation; an unknown model raises
  (i) closure depth: z_eff(uniform) = Zr/3, a deep e-fold tends to Zr/3, a shallow one to
      0, below_frac adds below_frac*Zr/2; efold_roots(0.961) = 0.25 m; rothc's Z_CO2 is the
      R_h/R_aut-weighted z_eff; Brook (1983) points
  (j) coupled: biogeochem_balance honours D_co2 and Z_CO2: CO2_air follows the closure
      (r_het + r_aut) Z_CO2 / (1000 D) with the PASSED D and Z (median within 2 %); None is
      identical to not passing them
  (k) K_CEC_charge_balance: the solution f_CEC_to_conc builds with it carries exactly the
      requested cation charge; the other selectivities are the table's
"""
import os
import sys
import numpy as np
from scipy.linalg import expm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import smew  # noqa: E402
R = sys.modules["smew.rothc"]   # the module (smew.rothc is the function)
from smew import ledger  # noqa: E402

ok = True


def check(name, cond, detail=""):  # noqa
    global ok
    ok &= bool(cond)
    print(("PASS " if cond else "FAIL ") + name + (f"  [{detail}]" if len(str(detail)) else ""))


conv_mol, soil, Zr, rho_bulk = 1e6, "loam", 0.3, 1.3e6     # rho_bulk [g/m3]
SOC_in = rho_bulk * 1.5 / 100                               # 1.5 % SOC [g/m3]

# (a) ------------------------------------------------------------------------
check("(a) a(T_A_ONE) = 1", abs(R.a_rothc([R.T_A_ONE])[0] - 1) < 1e-4)
a = R.a_rothc(np.array([0.0, 10.0, 20.0, -20.0]))
check("(a) a(T) points", np.allclose(a[:3], [0.1435, 1.0990, 2.8211], atol=5e-4) and a[3] == 0,
      np.round(a, 4))
check("(a) x(23.4 % clay) = 3.51", abs(R.x_clay(23.4) - 3.51) < 0.005, f"{R.x_clay(23.4):.4f}")
q = R.a_q10(np.array([R.T_A_ONE, R.T_A_ONE + 10, -1.0]))
check("(a) Q10 option", np.allclose(q, [1, 2, 0]))

# a constant-forcing case: s on the plateau of f_s (b = 1), T where a = 1, bare
n_steps, dt = 50 * 365, 1.0
s_w, s_i = smew.soil_const(soil)[1:3]
s_flat = np.full(n_steps, 0.5 * (s_w + s_i))
T_flat = np.full(n_steps, R.T_A_ONE)
v0 = np.zeros(n_steps)

# (b) ------------------------------------------------------------------------
SOC, r_het, r_aut, D, info = smew.rothc(SOC_in, 23.4, T_flat, s_flat, v0, 1.0, Zr, soil,
                                        dt, conv_mol)
check("(b) SOC[0] = measured", abs(SOC[0] / SOC_in - 1) < 1e-12, f"{SOC[0]/SOC_in-1:.1e}")
drift = np.max(np.abs(SOC / SOC[0] - 1))
# The equilibrium is the continuous system's; the stepped scheme (exact decay, then
# transfers) has its own fixed point, off by O(k*dt): 1.6e-4 at dt = 1 d.
check("(b) equilibrium holds 50 yr", drift < 1e-3, f"max drift {drift:.1e}")
check("(b) m_mean = 1", abs(info["m_mean"] - 1) < 1e-4, f"{info['m_mean']:.6f}")

# (c) ------------------------------------------------------------------------
eq = R.equilibrium(1.0, 1.0, 23.4)
share = eq / eq.sum()
check("(c) equilibrium shares", np.allclose(share, [0.006, 0.147, 0.021, 0.826], atol=1.5e-3),
      np.round(share, 3))
check("(c) active turnover 9.3 yr", abs(eq.sum() - 9.3) < 0.05, f"{eq.sum():.2f} yr")

# (d) ------------------------------------------------------------------------
Y0 = np.array([50.0, 400.0, 60.0, 2000.0])
nd, dtd = 365 * 24, 1 / 24
_, _, _, _, inf_d = smew.rothc(SOC_in, 23.4, np.full(nd, R.T_A_ONE), np.full(nd, s_flat[0]),
                               np.zeros(nd), 1.0, Zr, soil, dtd, conv_mol,
                               C_input=0.0, pools_in=Y0)
Ym = np.array([inf_d[p][-1] for p in ("DPM", "RPM", "BIO", "HUM")])
Yx = expm(R.transfer_matrix(23.4) * (nd - 1) * dtd / 365) @ Y0
rel = np.max(np.abs(Ym / Yx - 1))
check("(d) stepped pools vs expm (dt = 1 h, 1 yr)", rel < 2e-3, f"max rel {rel:.1e}")

# (e) ------------------------------------------------------------------------
for label, prof in (("uniform", None),
                    ("crop-shaped", np.where((np.arange(n_steps) % 365) < 120, 3.0, 0.2))):
    SOC_e, rh_e, ra_e, _, inf_e = smew.rothc(SOC_in, 23.4, T_flat, s_flat, v0, 1.0, Zr, soil,
                                             dt, conv_mol, input_profile=prof)
    d = {"r_het": rh_e, "r_aut": ra_e, "Zr": Zr, "dt": dt, "conv_mol": conv_mol}
    o = ledger._organic_carbon(d, {"SOC": SOC_e, "input": inf_e["input_g_m2_d"]})
    check(f"(e) carbon ledger closes ({label})", o["add_implied_rel"] < 1e-10,
          f"{o['add_implied_rel']:.1e}")

# (f) ------------------------------------------------------------------------
nf, dtf = 5 * 365 * 4, 0.25
t = np.arange(nf) * dtf
T_s = 24 + 3 * np.sin(2 * np.pi * t / 365)                       # Cerrado-like soil T
s_s = np.clip(0.45 + 0.25 * np.sin(2 * np.pi * (t - 30) / 365), 0.05, 0.95)
v_s = np.where((t % 365) < 150, 500.0, 0.0)                      # a crop half the year
SOC_f, rh_f, ra_f, D_f, inf_f = smew.rothc(rho_bulk * 2.0 / 100, 50.0, T_s, s_s, v_s, 800.0,
                                           Zr, soil, dtf, conv_mol)
yr = SOC_f.reshape(5, -1).mean(axis=1)
dr = np.max(np.abs(np.diff(yr) / yr[:-1]))
check("(f) seasonal drift < 1 %/yr", dr < 0.01, f"{dr*100:.2f} %/yr")

# IOM = "fit": a literature input and the measured SOC fix the inert pool
SOC_g, _, _, _, inf_g = smew.rothc(rho_bulk * 2.0 / 100, 50.0, T_s, s_s, v_s, 800.0, Zr, soil,
                                   dtf, conv_mol, C_input=600.0, IOM="fit")
yr_g = SOC_g.reshape(5, -1).mean(axis=1)
check("(f) IOM fit: SOC[0] = measured, drift < 1 %/yr",
      abs(SOC_g[0] / (rho_bulk * 0.02) - 1) < 1e-12 and np.max(np.abs(np.diff(yr_g) / yr_g[:-1])) < 0.01,
      f"IOM {inf_g['IOM']:.0f} of {rho_bulk*0.02*Zr:.0f} gC/m2")

# (g) the input placeholders and the fit's failure mode
try:
    smew.rothc(SOC_in, 23.4, T_flat[:10], s_flat[:10], v0[:10], 1.0, Zr, soil, dt, conv_mol,
               input_profile="crop_calendar")
    check("(g) crop_calendar is a placeholder", False)
except NotImplementedError:
    check("(g) crop_calendar is a placeholder", True)
try:
    smew.rothc(SOC_in, 23.4, T_flat, s_flat, v0, 1.0, Zr, soil, dt, conv_mol,
               C_input=1e5, IOM="fit")
    check("(g) IOM fit refuses an input that holds more than the SOC", False)
except ValueError as e:
    check("(g) IOM fit refuses an input that holds more than the SOC", "IOM would be negative" in str(e))

# (h) gas diffusivity -------------------------------------------------------------
n_l = smew.soil_const(soil)[5]
_, _, _, D_leg = smew.respiration(0.0, SOC_in, smew.CO2_atm(conv_mol), 1.0, soil, s_flat[:50],
                                  v0[:50], 1.0, Zr, T_flat[:50], dt, conv_mol)
_, _, _, D_mq, inf_mq = smew.rothc(SOC_in, 23.4, T_flat[:50], s_flat[:50], v0[:50], 1.0, Zr,
                                   soil, dt, conv_mol, diffusivity="MQ1961")
check("(h) MQ1961 = smew.respiration's D", np.array_equal(D_mq, D_leg))
s_g = np.linspace(0, 1, 11)
eps_g = n_l * (1 - s_g)
Dm = {k: smew.gas_diffusivity(s_g, n_l, k) for k in smew.D_MODELS}
check("(h) WLR(Marshall) = eps^2.5/n", np.allclose(Dm["WLR_Marshall"], smew.D_0() * eps_g ** 2.5 / n_l))
mid = (s_g >= 0.3) & (s_g <= 0.9)
check("(h) MQ < WLR < Penman for s in 0.3-0.9",
      np.all(Dm["MQ1961"][mid] < Dm["WLR_Marshall"][mid]) and
      np.all(Dm["WLR_Marshall"][mid] < Dm["Penman1940"][mid]),
      " ".join(f"{k} {Dm[k][5]/smew.D_0():.4f}" for k in smew.D_MODELS) + " at s=0.5")
check("(h) D = 0 at saturation", all(Dm[k][-1] == 0 for k in smew.D_MODELS))
check("(h) default is MQ1961", info["diffusivity"] == "MQ1961" and np.array_equal(D[:50], D_leg))
e5 = 0.5 * (1 - s_g[:-1])
check("(h) SWLR reductions (Moldrup 2013)",
      np.allclose(smew.gas_diffusivity(s_g[:-1], 0.5, "SWLR", Cm=1.0), smew.D_0() * e5 ** 2.5 / 0.5) and
      np.allclose(smew.gas_diffusivity(s_g[:-1], 0.5, "SWLR", Cm=2.0), smew.D_0() * e5 ** 3 / 0.5))
try:
    smew.gas_diffusivity(0.5, n_l, "Buckingham")
    check("(h) unknown model raises", False)
except ValueError:
    check("(h) unknown model raises", True)

# (i) closure depth -------------------------------------------------------------------
check("(i) z_eff uniform = Zr/3", abs(smew.z_eff(0.3) - 0.1) < 1e-6)
check("(i) z_eff limits", abs(smew.z_eff(0.3, 100.0) - 0.1) < 1e-3 and smew.z_eff(0.3, 1e-3) < 2e-3)
check("(i) below_frac adds Zr/2 per unit", abs(smew.z_eff(0.3, None, 0.2) - (0.1 + 0.03)) < 1e-6)
check("(i) Jackson crops e-fold 0.25 m", abs(smew.efold_roots(0.961) - 0.2514) < 1e-3)
_, rh_i, ra_i, _, inf_i = smew.rothc(SOC_in, 23.4, T_flat[:400], s_flat[:400], np.full(400, 0.5),
                                     1.0, Zr, soil, dt, conv_mol,
                                     co2_profile={"het_efold": 0.35, "root_beta": 0.961})
w_h = rh_i.sum() / (rh_i.sum() + ra_i.sum())
zc = w_h * smew.z_eff(Zr, 0.35) + (1 - w_h) * smew.z_eff(Zr, smew.efold_roots(0.961))
check("(i) rothc Z_CO2 = weighted z_eff", abs(inf_i["Z_CO2"] - zc) < 1e-12 and inf_i["Z_CO2"] < Zr / 2,
      f"{inf_i['Z_CO2']:.4f} m")
check("(i) Brook (1983) points", np.allclose(smew.brook_pco2([400, 1000]), [3712, 17610], rtol=2e-3))

# (j) coupled closure through biogeochem_balance -------------------------------------
from smew import harness  # noqa: E402
_orig_bg = smew.biogeochem_balance


def _run(**kw):
    def bg(*a, **k):
        k.update(kw)
        out = _orig_bg(*a, **k)
        out["_s"], out["_n"], out["_Zr"] = a[1], a[0], a[9]
        return out
    smew.biogeochem_balance = bg
    try:
        return harness.example_run(t_end=20)[0]
    finally:
        smew.biogeochem_balance = _orig_bg


d0 = _run()
dN = _run(D_co2=None, Z_CO2=None)
check("(j) None == not passed", np.array_equal(np.asarray(d0["CO2_air"]), np.asarray(dN["CO2_air"])))
s_j, n_j, Zr_j = np.asarray(d0["_s"]), d0["_n"], d0["_Zr"]
atm = smew.CO2_atm(conv_mol)
D_pen = smew.gas_diffusivity(s_j, n_j, "Penman1940")
for lab, kw, D_j, Z_j in (("Penman D, Z 0.09", dict(D_co2=D_pen, Z_CO2=0.09), D_pen, 0.09),
                          ("MQ D, Z 0.09", dict(Z_CO2=0.09), smew.gas_diffusivity(s_j, n_j, "MQ1961"), 0.09)):
    dj = _run(**kw)
    cl = (np.asarray(dj["r_het"]) + np.asarray(dj["r_aut"])) * Z_j / (1000 * D_j)
    r = ((np.asarray(dj["CO2_air"]) - atm) / cl)[len(cl) // 4:]
    check(f"(j) closure honoured ({lab})", abs(np.median(r) - 1) < 0.02, f"median {np.median(r):.4f}")
try:
    _run(Z_CO2=1.0)
    check("(j) Z_CO2 > Zr refused", False)
except ValueError:
    check("(j) Z_CO2 > Zr refused", True)

# (k) charge-balance exchange constants (no porewater) ----------------------------------
fk = np.array([0.55, 0.15, 0.05, 0.005, 0.0, 0.245])
for target in (54.0, 1316.9):
    Kk = smew.K_CEC_charge_balance(fk, 6.89, target, "sandy loam", conv_mol)
    ck, _ = smew.f_CEC_to_conc(fk, 6.89, "sandy loam", conv_mol, 1e3, T_K=297.0, K_CEC=Kk)
    got_eq = 2 * ck[0] + 2 * ck[1] + ck[2] + ck[3]
    check(f"(k) charge balance carries {target} ueq/l", abs(got_eq / target - 1) < 1e-10
          and np.allclose(Kk[:4], smew.K_GT_CEC("sandy loam", conv_mol)[:4]), f"{got_eq:.4f}")

# sanity printout: magnitudes for a Cerrado-like topsoil (not a gate)
MM_C = smew.MM(conv_mol)[5]
Rh_yr = rh_f[:365 * 4].sum() * dtf * MM_C
dC = (rh_f + ra_f) * min(Zr / 2, 0.15) / (D_f * 1000)            # [mol-conv/l] above atm
ppm = dC / conv_mol * 22.41 * 1e6
print(f"     info: 2 % SOC, 50 % clay, 24+-3 degC: input {inf_f['C_input_g_m2_yr']:.0f} gC/m2/yr, "
      f"R_h {Rh_yr:.0f} gC/m2/yr, soil CO2 above atm median {np.median(ppm):.0f} ppm "
      f"(5-95 %: {np.percentile(ppm, 5):.0f}-{np.percentile(ppm, 95):.0f})")

print("\nALL PASS" if ok else "\nSOME FAILED")
sys.exit(0 if ok else 1)
