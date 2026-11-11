# SPDX-License-Identifier: AGPL-3.0-only
"""Gate for smew.calibrate_K_CEC (site exchange constants from a measured soil solution).

  (a) round trip: f_CEC_to_conc with the calibrated K returns the measured Ca, Mg, K, Na
  (b) cations missing on one side keep the table constant (Al here)
  (c) Na measured in solution but f_Na = 0 -> f_Na > 0, fractions still sum to 1
  (d) the table path of f_CEC_to_conc is unchanged when K_CEC is not given
  (e) degenerate input refused (f_H = 0)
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


conv_mol, conv_Al, T_K, pH = 1e6, 1e3, 298.15, 6.57
# FG 2024 T14U, pH-7 basis (ESALQ: no Na, Al reported 0) and control porewater medians [umol/l]
f_in = np.array([2.255, 1.203, 0.185, 0.0, 0.0, 1.182]); f_in /= f_in.sum()
conc = np.array([568.9, 518.4, 94.1, 27.0, 0.07e3])
f, K, cal = smew.calibrate_K_CEC(f_in, conc, pH, "sandy loam", conv_mol, conv_Al, T_K)
c2, K2 = smew.f_CEC_to_conc(f, pH, "ignored", conv_mol, conv_Al, T_K=T_K, K_CEC=K)
check("(a) round trip reproduces Ca, Mg, K, Na", np.allclose(c2[:4], conc[:4], rtol=1e-10))
check("(a) K returned unchanged", np.allclose(K2, K))
tab = smew.K_GT_CEC("sandy loam", conv_mol)
check("(b) Al keeps the table constant", K[3] == tab[3] and not cal["Ca_Al"])
check("(b) Ca-H, Ca-Mg, Ca-K calibrated", cal["Ca_H"] and cal["Ca_Mg"] and cal["Ca_K"])
check("(c) f_Na filled from the solution", f[3] > 0 and abs(f.sum() - 1) < 1e-12)
cA, KA = smew.f_CEC_to_conc(f, pH, "sandy loam", conv_mol, conv_Al, T_K=T_K)
cB, KB = smew.f_CEC_to_conc(f, pH, "sandy loam", conv_mol, conv_Al, T_K=T_K, K_CEC=None)
check("(d) table path unchanged", np.array_equal(cA, cB) and list(KA) == list(tab))
try:
    smew.calibrate_K_CEC(np.r_[f_in[:5], 0.0], conc, pH, "sandy loam", conv_mol, conv_Al, T_K)
    check("(e) f_H = 0 refused", False)
except ValueError:
    check("(e) f_H = 0 refused", True)

print("ALL PASS" if ok else "SOME FAILED")
sys.exit(0 if ok else 1)
