# SPDX-License-Identifier: AGPL-3.0-only
"""Gate for plan item 1, W4: porosity of the soil-rock mixture (smew.porosity).

    .venv/bin/python tests/check_porosity.py

What it asks:
  bounds      fill: layer n = n0 - V/Zr; dilute: n0 - n0 V/Zr; dilute >= fill;
              mixed-zone formulas; impossible loads raise
  benchmarks  pore fill fraction V_rock / (n0 z_mix) of the four benchmark
              notebooks against Anand et al. (2026) SI Table S1: ~1-5 % for
              Dietzen and Kelland, 12-13 % for te Pas
  curve       pore_model_filled: monotone, removes exactly the rock volume, from
              the grains' pores upward; a trace load leaves the curve unchanged
  path        porosity_path on a full run: n rises by the dissolved rock volume / Zr;
              a precipitated calcite pool takes its molar volume back
"""
import os
import sys
import traceback
import warnings

import numpy as np

warnings.filterwarnings("ignore")
REPO = os.environ.get("SMEW_REPO", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)

import smew  # noqa: E402
from smew import harness, porosity as P, retention  # noqa: E402

FAIL = []


def check(ok, msg):
    print(f"  {'ok  ' if ok else 'FAIL'}  {msg}")
    if not ok:
        FAIL.append(msg)


def gate_bounds():
    print("bounds")
    n0, Zr, zm, V = 0.45, 0.3, 0.1, 0.004
    nf_mix, nf = P.mixed_porosity(n0, V, zm, Zr, "fill")
    nd_mix, nd = P.mixed_porosity(n0, V, zm, Zr, "dilute")
    check(np.isclose(nf, n0 - V / Zr) and np.isclose(nd, n0 - n0 * V / Zr),
          f"layer n: fill {nf:.4f}, dilute {nd:.4f}")
    check(np.isclose(nf_mix, n0 - V / zm) and np.isclose(nd_mix, n0 * zm / (zm + V)),
          f"mixed zone n: fill {nf_mix:.4f}, dilute {nd_mix:.4f}")
    check(nd >= nf and nd_mix >= nf_mix, "dilute is the upper bound")
    # volume bookkeeping: fill keeps the layer, dilute keeps the solids of soil
    check(np.isclose((n0 - nf) * Zr, V) and np.isclose((n0 - nd) * Zr, n0 * V),
          "pore volume lost: V (fill), n0 V (dilute)")
    for bad in [lambda: P.mixed_porosity(n0, 0.05, zm, Zr, "fill"),
                lambda: P.mixed_porosity(n0, V, 0.5, Zr, "fill"),
                lambda: P.mixed_porosity(n0, V, zm, Zr, "pack")]:
        try:
            bad()
            check(False, "impossible input raises")
        except ValueError:
            pass
    check(True, "rock > pore space (fill), z_mix > Zr, unknown mode: all raise")


def gate_benchmarks():
    print("benchmarks: pore fill fraction, notebook inputs, z_mix = Zr, class porosity")
    cases = [  # name, M_rock [g/m2], Zr [m], soil
        ("Dietzen 1 kg/m2", 1000, 0.2, "sandy loam"),
        ("Dietzen 5 kg/m2", 5000, 0.2, "sandy loam"),
        ("Kelland", 10000, 0.5, "clay loam"),
        ("Amann", 22000, 0.26, "loamy sand"),
    ]
    out = {}
    for name, M, Zr, soil in cases:
        n0 = smew.soil_const(soil)[5]
        out[name] = P.pore_fill_fraction(float(P.rock_volume(M)), n0, Zr)
    # te Pas: 18.75 g rock in 150 g soil at rho_b 1.0 g/cm3 (Bottles_tePas.ipynb); per area
    # the A_container cancels: V_rock / (n0 V_soil)
    n0 = smew.soil_const("sand")[5]
    out["te Pas"] = (18.75 / P.RHO_ROCK) / (n0 * 150 / 1.0e6)
    for k, v in out.items():
        print(f"     {k:18s} {100 * v:5.1f} %")
    check(all(0.01 <= out[k] <= 0.05 for k in ("Dietzen 5 kg/m2", "Kelland")),
          "Dietzen (5 kg) and Kelland in Anand's 1-5 %")
    check(0.10 <= out["te Pas"] <= 0.14, f"te Pas {100 * out['te Pas']:.1f} % (Anand: 12-13 %)")
    check(out["Amann"] > P.PORE_FILL_UPDATE,
          f"Amann {100 * out['Amann']:.1f} % is above the 5 % curve-update threshold "
          "(not in Anand's table)")


def gate_curve():
    print("curve")
    model = retention.pore_model_class("loam")
    n0, zm = 0.43, 0.2
    d = np.logspace(np.log10(5e-6), np.log10(500e-6), 30)
    w = np.exp(-0.5 * (np.log(d / 80e-6) / 0.9) ** 2)
    w /= w.sum()
    for V in (1e-7, 0.01):
        z, F = P.pore_model_filled(model, n0, zm, d, V * w)
        pv0 = np.diff(model[1]) * n0 * zm
        pv1 = np.diff(F) * (n0 * zm - V)
        tail0, tail1 = (1 - model[1][-1]) * n0 * zm, (1 - F[-1]) * (n0 * zm - V)
        removed = np.sum(pv0) - np.sum(pv1)
        ok = (np.all(np.diff(F) >= -1e-14) and np.isclose(removed, V, rtol=1e-6)
              and np.isclose(tail0, tail1, rtol=1e-9))     # pores beyond the grid untouched
        below = z[1:] <= d.min() * 0.999
        untouched = np.allclose(pv0[below], pv1[below], rtol=1e-9, atol=1e-18)
        check(ok and untouched, f"V = {V:g} m3/m2: monotone, removes exactly V, pores below the "
                                f"finest grain untouched")
        if V < 1e-6:
            check(np.max(np.abs(F - model[1])) < 1e-4, "trace load: curve unchanged")
    # rock beyond the pore volume above the grains: the excess pushes the soil aside
    z, F, filled, disp = P.pore_model_filled(model, n0, zm, d, 0.5 * w, full=True)
    above = (1 - np.interp(d.min(), model[0], model[1])) * n0 * zm
    check(np.isclose(filled + disp, 0.5) and filled <= above * (1 + 1e-9) and disp > 0,
          f"overload: {filled:.3f} m3/m2 fills (<= {above:.3f} available above the grains), "
          f"{disp:.3f} displaced")
    # grains coarser than every pore: all displaced, curve unchanged
    z, F, filled, disp = P.pore_model_filled(model, n0, zm, np.array([20e-3]), np.array([1e-3]),
                                             full=True)
    check(filled == 0 and np.isclose(disp, 1e-3) and np.allclose(F, model[1]),
          "grains coarser than the grid's pores: all displaced, curve unchanged")


def gate_path():
    print("path (full run, loam, 1 yr, calcite as a secondary phase)")
    data, t, extra = harness.example_run(t_end=365, dt=1 / 48, with_water=True,
                                         bio_kw=dict(sec_phases=("calcite",), carb_scheme="sec"))
    Zr, n_app = 0.3, 0.4
    n, missing = P.porosity_path(n_app, Zr, data["M_rock"])
    i0 = int(np.argmax(data["M_rock"] > 0))
    dV = (data["M_rock"][i0] - data["M_rock"][-1]) / P.RHO_ROCK
    check(np.isclose(n[-1] - n_app, dV / Zr) and np.all(np.diff(n[i0:]) >= -1e-15),
          f"dissolution returns {1e3 * dV:.3f} L/m2: n {n_app} -> {n[-1]:.5f}, monotone")
    n2, missing2 = P.porosity_path(n_app, Zr, data["M_rock"], data["M_sec"], ("calcite",),
                                   conv_mol=1e6)
    Vc = data["M_sec"][0][-1] / 1e6 * P.VM_SEC["calcite"] * 1e-6
    check(np.isclose(n[-1] - n2[-1], Vc / Zr) and not missing2,
          f"calcite {data['M_sec'][0][-1] / 1e6:.3g} mol/m2 takes {1e3 * Vc:.4f} L/m2 back")
    _, miss = P.porosity_path(n_app, Zr, data["M_rock"], np.zeros((1, len(n))), ("SiO2(a)",))
    check(miss == ["SiO2(a)"], "phases without a sourced molar volume are reported, not guessed")


if __name__ == "__main__":
    for g in (gate_bounds, gate_benchmarks, gate_curve, gate_path):
        try:
            g()
        except Exception as e:
            FAIL.append(f"{g.__name__}: {type(e).__name__}: {e}")
            traceback.print_exc()
    print()
    print("PASS" if not FAIL else f"FAIL ({len(FAIL)}): " + "; ".join(FAIL))
    sys.exit(1 if FAIL else 0)
