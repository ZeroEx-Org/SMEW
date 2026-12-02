# SPDX-License-Identifier: AGPL-3.0-only
"""Gate for plan item 1 (wet surface xi, retention curve, roughness switch).

    .venv/bin/python tests/check_wet_surface.py

What it asks:
  retention   Carsel & Parrish classes build; F is monotone; zeta_w(s) inverts F;
              the capillary rule puts field capacity near 9 um
  identity    xi_mode="linear", roughness="b20" passed explicitly == not passed (rtol 0)
  closure     every new mode closes the element ledger and keeps the two rock
              accounts together (check_psd drift < 1e-4), including a second
              application with its own mixing degree and a late first application
  order       mean EW: one >= pore(a=1) >= pore(0.75) >= pore(0.5); xi in [0, 1]
  geometry    wet classes are the smallest of each block; only they shrink
  roughness   "const" gives one lambda = BET / sphere area; without BET it needs lambda0
  mix_form    geometric == anand at alpha = 1; with a coarse tail (decision 8) the
              geometric form keeps alpha graded where anand switches the rock off

Synthetic case: harness.example_run with a 40-class log-normal PSD (median 100 um,
2-600 um), BET 2 m2/g, 180 d at dt = 1/48 d.
"""
import os
import sys
import time
import traceback
import warnings

import numpy as np

warnings.filterwarnings("ignore")
REPO = os.environ.get("SMEW_REPO", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "tests"))

import smew  # noqa: E402
from smew import harness, ledger, retention, wet_surface  # noqa: E402
import check_psd  # noqa: E402

T_END, DT = 180, 1 / 48
d_in = np.logspace(np.log10(2e-6), np.log10(600e-6), 40)
w = np.exp(-0.5 * (np.log(d_in / 100e-6) / 0.8) ** 2)
ROCK = {"d_in": d_in, "psd_perc_in": w / w.sum(), "SSA_in": 2.0}
LOAM = retention.pore_model_class("loam")
FAIL = []


def check(ok, msg):
    print(f"  {'ok  ' if ok else 'FAIL'}  {msg}")
    if not ok:
        FAIL.append(msg)


def run(rock=ROCK, **kw):
    data, t, extra = harness.example_run(t_end=T_END, dt=DT, with_water=True,
                                         rock=rock, bio_kw=kw)
    return data, extra


def gate_retention():
    print("retention")
    for soil in retention.VG_CARSEL_PARRISH:
        z, F = retention.pore_model_class(soil)
        assert np.all(np.diff(F) >= -1e-15)
    check(True, "12 Carsel & Parrish classes build, F monotone")
    z, F = LOAM
    errs = [abs(retention.s_of_h(retention.suction_head(retention.zeta_w(s, LOAM)), LOAM) - s)
            for s in np.linspace(F[0] + 1e-3, F[-1] - 1e-3, 50)]
    check(max(errs) < 1e-6, f"s -> zeta_w -> s round trip, worst {max(errs):.1e}")
    fc = retention.capillary_diameter(3.37)
    check(8e-6 < fc < 1e-5, f"capillary diameter at field capacity {fc * 1e6:.1f} um")
    check(retention.zeta_w(1.0, LOAM) == np.inf and retention.zeta_w(0.0, LOAM) == 0.0,
          "zeta_w is inf when saturated and 0 below the residual water")
    for bad in [(lambda: retention.pore_model_vg(0.1, 0.05, 1, 1.5)),
                (lambda: retention.pore_model_class("loamy clay sand"))]:
        try:
            bad()
            check(False, "bad retention input raises")
        except ValueError:
            pass
    check(True, "bad VG parameters and unknown soil raise")


def gate_identity():
    print("identity (default path untouched)")
    a, _ = run()
    b, _ = run(xi_mode="linear", roughness="b20", mix_alpha=1.0)
    diff = [k for k in harness.SCHEMA_SERIES
            if k in a and not np.array_equal(np.asarray(a[k]), np.asarray(b[k]), equal_nan=True)]
    check(not diff, f"explicit defaults bit-identical {'(differ: ' + str(diff) + ')' if diff else ''}")
    check(np.allclose(a["xi_wet"], a["s"]), "linear mode reports xi_wet = s")


def closes(name, data, extra):
    led = ledger.build(data, water={"E": extra["E"]}, oc={"SOC": extra["SOC"]})
    rows = ledger.closure(led)
    ok = ledger.passed(led, rows)
    check(ok, f"{name}: ledger closes")
    if not ok:
        for why in ledger.failures(led, rows):
            print("        ", why)


def gate_modes():
    print("modes: closure, rock accounts, ordering")
    check_psd._install()
    cases = [("one", dict(xi_mode="one")),
             ("pore a=1", dict(xi_mode="pore", pore_model=LOAM, mix_alpha=1.0)),
             ("pore a=0.75", dict(xi_mode="pore", pore_model=LOAM, mix_alpha=0.75)),
             ("pore a=0.5", dict(xi_mode="pore", pore_model=LOAM, mix_alpha=0.5)),
             ("pore a=0.75 anand", dict(xi_mode="pore", pore_model=LOAM, mix_alpha=0.75,
                                        mix_form="anand")),
             ("pore const", dict(xi_mode="pore", pore_model=LOAM, roughness="const")),
             ("pore reapply", dict(xi_mode="pore", pore_model=LOAM, mix_alpha=(0.6, 1.0),
                                   reapply=(60, 500.0))),
             ("one const l0=5 noBET", dict(xi_mode="one", roughness="const", lambda0=5.0))]
    mean_EW = {}
    for name, kw in cases:
        t0 = time.perf_counter()
        rock = dict(ROCK)
        if "noBET" in name:
            rock["SSA_in"] = np.nan
        data, extra = run(rock=rock, **kw)
        traces = check_psd._take()
        m = check_psd.measure(traces[-1])
        print(f"   {name:22s} ({time.perf_counter() - t0:4.1f}s)  mean xi {np.mean(data['xi_wet']):.3f}"
              f"  rock dissolved {100 * m['dissolved']:.1f}%")
        closes(name, data, extra)
        check(m["drift"] < check_psd.DRIFT_TOL, f"{name}: rock accounts drift {m['drift']:.1e}")
        xi = data["xi_wet"]
        check(np.all((xi >= 0) & (xi <= 1 + 1e-12)), f"{name}: xi_wet in [0, 1]")
        mean_EW[name] = float(np.mean(data["EW"].sum(axis=0)))
        if name == "pore a=0.75":
            # wet classes are a prefix of each block, and dry classes never shrink
            wet, d = data["wet"], data["d"]
            # (among live classes: a fully dissolved class, d = 0, counts as dry)
            prefix = all(np.all(np.diff(wet[d[:, i] > 0, i]) <= 0)
                         for i in range(0, wet.shape[1], 97))
            dead = int(np.sum(d[:, -1] == 0))
            check(prefix, f"{name}: the wet live classes are always the smallest "
                          f"({dead} classes fully dissolved)")
            never = np.all(wet == 0, axis=1)
            check(np.allclose(d[never, -1], d[never, 0]) if never.any() else True,
                  f"{name}: classes never wet keep their diameter ({never.sum()} of them)")
        if name == "pore reapply":
            check(data["wet"].shape[0] == 2 * len(d_in), f"{name}: two blocks of classes")
        if name == "one const l0=5 noBET":
            lam = data["lamb"][:, 0]
            check(np.allclose(lam, 5.0), f"{name}: lambda = lambda0 on every class")
    check(mean_EW["pore a=0.75"] >= mean_EW["pore a=0.75 anand"] * (1 - 1e-9),
          "a=0.75: geometric weathers at least as much as anand")
    order = [mean_EW["one"], mean_EW["pore a=1"], mean_EW["pore a=0.75"], mean_EW["pore a=0.5"]]
    check(all(x >= y * (1 - 1e-9) for x, y in zip(order, order[1:])),
          "mean EW ordered: one >= a=1 >= a=0.75 >= a=0.5 "
          f"({', '.join(f'{v / order[0]:.3f}' for v in order)})")


def gate_roughness():
    print("roughness")
    data, _ = run(roughness="const")
    lam = data["lamb"][:, 0]
    geo = np.sum(6 / (d_in * 3e6) * ROCK["psd_perc_in"])       # sphere SSA [m2/g]
    check(np.allclose(lam, lam[0]), f"const: one lambda across classes ({lam[0]:.1f})")
    check(abs(lam[0] - ROCK["SSA_in"] / geo) < 1e-9 * lam[0],
          f"const: lambda = BET / sphere area = {ROCK['SSA_in'] / geo:.1f}")
    b20, _ = run()
    e0, e1 = b20["EW"][:, 0].sum(), data["EW"][:, 0].sum()
    check(abs(e0 - e1) < 1e-9 * e0, "same total area as b20 when BET is measured (EW at t = 0)")
    try:
        run(rock={**ROCK, "SSA_in": np.nan}, roughness="const")
        check(False, "const without BET or lambda0 raises")
    except ValueError:
        check(True, "const without BET or lambda0 raises")
    for kw in [dict(xi_mode="pore"), dict(xi_mode="pore", pore_model=LOAM, mix_alpha=0),
               dict(lambda0=5.0), dict(pore_model=LOAM), dict(xi_mode="wet"),
               dict(xi_mode="pore", pore_model=LOAM, mix_form="harmonic")]:
        try:
            run(**kw)
            check(False, f"{kw} raises")
        except ValueError:
            pass
    check(True, "inconsistent switches raise")


def gate_mix_form():
    print("mix_form (decision 8)")
    d = np.logspace(np.log10(2e-6), np.log10(600e-6), 40)
    for a in (1.0, 0.75, 0.5):
        zg = wet_surface.pore_of_grain(d, a, "geometric")
        za = wet_surface.pore_of_grain(d, a, "anand")
        check(np.all(zg <= za * (1 + 1e-12)) and np.all(zg >= d * (1 - 1e-12)),
              f"a={a}: d <= geometric pore <= anand pore (AM-GM)")
    check(np.array_equal(wet_surface.pore_of_grain(d, 1.0, "geometric"), d)
          and np.array_equal(wet_surface.pore_of_grain(d, 1.0, "anand"), d),
          "alpha = 1: both forms put a grain in its own-size pore")
    # Vulkaneifel-like tail: 97 % of mass below 1 mm, a few classes up to 3.3 mm
    dt = np.logspace(np.log10(1e-6), np.log10(3.3e-3), 60)
    psd = np.exp(-0.5 * (np.log(dt / 60e-6) / 1.3) ** 2); psd /= psd.sum()
    SSA = 6 / (dt * 3e6); dd = np.gradient(dt)
    s = np.linspace(0.3, 0.95, 14)
    xg = wet_surface.xi_curve(s, LOAM, dt, SSA, psd, dd, [0.75], form="geometric")
    xa = wet_surface.xi_curve(s, LOAM, dt, SSA, psd, dd, [0.75], form="anand")
    check(np.all(xa == 0) and xg[-1] > 0.3 and np.all(np.diff(xg) >= 0),
          f"coarse tail, a=0.75, s 0.3-0.95: anand xi max {xa.max():.2f}, "
          f"geometric xi {xg[0]:.2f}-{xg[-1]:.2f}")


if __name__ == "__main__":
    for g in (gate_retention, gate_identity, gate_roughness, gate_mix_form, gate_modes):
        try:
            g()
        except Exception as e:
            FAIL.append(f"{g.__name__}: {type(e).__name__}: {e}")
            traceback.print_exc()
    print()
    print("PASS" if not FAIL else f"FAIL ({len(FAIL)}): " + "; ".join(FAIL))
    sys.exit(1 if FAIL else 0)
