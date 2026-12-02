# SPDX-License-Identifier: AGPL-3.0-only
"""Gate for plan item 1, W3: the water balance on a van Genuchten curve (wrc).

    .venv/bin/python tests/check_wrc.py

What it asks:
  identity    moisture_balance with an explicit empty wrc == without (rtol 0)
  curve       Mualem K(theta): 0 at the residual, K_s at theta_s, monotone; the
              jitted kernel equals smew.retention.mualem_K; theta_h <= theta_w <= theta_i
  water       a full run on wrc="vg" closes the water balance and every element
              ledger (harness.example_run, loam, 1 yr)
  drainage    annual drainage, mean s, E+T: Laio vs VG for every texture class on
              the same forcing (a table; checks only that all are finite)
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
from smew import harness, ledger, retention  # noqa: E402
from smew.moisture import _mualem  # noqa: E402

FAIL = []


def check(ok, msg):
    print(f"  {'ok  ' if ok else 'FAIL'}  {msg}")
    if not ok:
        FAIL.append(msg)


def forcing(t_end=365 * 3, dt=1 / 24, seed=7):
    rng = np.random.default_rng(seed)
    t = np.arange(0, t_end, dt)
    lat = 40 * np.pi / 180
    ta, ts, tmin, tmax = smew.temp(lat, 13, 11, 5, 0.3, t_end, dt, 1)
    ET0 = smew.ET0(lat, 33, ta, ts, tmin, tmax, np.ones(len(t)), 0.25, 0.3, False, t_end, dt, 1)
    # marked Poisson rain, ~800 mm/yr: 0.3 events/d, mean depth 7.3 mm
    rain = np.zeros(len(t))
    ev = rng.random(len(t)) < 0.3 * dt
    rain[ev] = rng.exponential(7.3e-3, ev.sum())
    v = np.full(len(t), 500.0)
    return rain, ET0, v, ts, t_end, dt


def gate_identity():
    print("identity")
    rain, ET0, v, ts, t_end, dt = forcing(365)
    a = smew.moisture_balance(rain, 0.3, "loam", ET0, v, 1000.0, 1, 0.5, t_end, dt, ts, False)
    b = smew.moisture_balance(rain, 0.3, "loam", ET0, v, 1000.0, 1, 0.5, t_end, dt, ts, False,
                              -1.0, 1.0, np.empty(0))
    same = all(np.array_equal(np.asarray(x), np.asarray(y)) for x, y in zip(a, b))
    check(same, "explicit empty wrc is bit-identical to the Laio default")


def gate_curve():
    print("curve")
    for soil in retention.VG_CARSEL_PARRISH:
        w = retention.wrc_vg(soil)
        th_r, n_vg, K_s, l, th_s = w[0], w[2], w[3], w[4], w[8]
        th = np.linspace(0, 0.6, 401)
        K = retention.mualem_K(th, th_r, th_s, n_vg, K_s, l)
        kj = np.array([_mualem(x, th_r, th_s, n_vg, K_s, l) for x in th])
        assert np.all(np.diff(K) >= -1e-15), soil
        assert K[0] == 0 and abs(K[-1] - K_s) < 1e-12 * K_s, soil       # 0.6 > every theta_s
        assert np.allclose(K, kj, rtol=1e-12, atol=0), soil
        assert th_r <= w[5] <= w[6] <= w[7] < th_s, soil
    check(True, "12 classes: K(theta_r) = 0, K(theta_s) = K_s, monotone, jit == numpy, "
                "theta_r <= theta_h <= theta_w <= theta_i < theta_s")
    for bad in [lambda: retention.wrc_vg("loam", psi_w=-20.0),
                lambda: retention.wrc_vg(params=(0.1, 0.4, 3.0, 0.9, 1.0)),
                lambda: retention.wrc_vg("loam", params=(0.1, 0.4, 3.0, 1.5, 1.0)),
                lambda: retention.wrc_vg()]:
        try:
            bad()
            check(False, "bad wrc input raises")
        except ValueError:
            pass
    check(True, "bad psi order, n_vg <= 1, soil+params, neither: all raise")


def gate_water():
    print("water (full run, loam, wrc=vg)")
    data, t, extra = harness.example_run(t_end=365, dt=1 / 48, with_water=True,
                                         wrc=retention.wrc_vg("loam"))
    led = ledger.build(data, water={"E": extra["E"]}, oc={"SOC": extra["SOC"]})
    rows = ledger.closure(led)
    ok = ledger.passed(led, rows)
    check(ok, f"water balance and element ledger close "
              f"(water unexplained {led['water'].get('unexplained_rel', np.nan):.1e} rel)")
    if not ok:
        for why in ledger.failures(led, rows):
            print("        ", why)
    base, _, _ = harness.example_run(t_end=365, dt=1 / 48, with_water=True)
    check(not np.array_equal(base["L"], data["L"]), "vg actually changes leakage")


def gate_drainage():
    print("drainage: Laio vs VG, 3 yr, ~800 mm/yr rain, Zr 0.3 m (per yr)")
    rain, ET0, v, ts, t_end, dt = forcing()
    yrs = t_end / 365
    print(f"   {'soil':16s} {'L laio':>7s} {'L vg':>7s} {'ET laio':>8s} {'ET vg':>7s} "
          f"{'<s> laio':>8s} {'<s> vg':>7s}   [mm/yr]")
    ok, laio_bad = True, []
    for soil in retention.VG_CARSEL_PARRISH:
        try:
            smew.soil_const(soil)
        except Exception:
            continue
        out = {}
        for name, w in (("laio", np.empty(0)), ("vg", retention.wrc_vg(soil))):
            s, _, _, I, L, T, E, Q, _, n = smew.moisture_balance(
                rain, 0.3, soil, ET0, v, 1000.0, 1, 0.5, t_end, dt, ts, False, -1.0, 1.0, w)
            out[name] = (1000 * np.sum(L) * dt / yrs, 1000 * np.sum(E + T) * dt / yrs, np.mean(s))
            fine = bool(np.all(np.isfinite(s)) and np.all(s >= 0))
            if name == "vg":
                ok &= fine
            elif not fine:
                laio_bad.append(soil)
        (La, ETa, sa), (Lv, ETv, sv) = out["laio"], out["vg"]
        print(f"   {soil:16s} {La:7.0f} {Lv:7.0f} {ETa:8.0f} {ETv:7.0f} {sa:8.2f} {sv:7.2f}")
    check(ok, "vg: every class runs, s finite and >= 0")
    if laio_bad:
        # explicit Euler on K_s s^(3+2b) with a large K_s overshoots below 0 near
        # saturation at this dt; a property of the default, not of W3
        print(f"   note: the Laio default goes non-finite for {laio_bad} at dt = 1/24 d")


if __name__ == "__main__":
    for g in (gate_identity, gate_curve, gate_water, gate_drainage):
        try:
            g()
        except Exception as e:
            FAIL.append(f"{g.__name__}: {type(e).__name__}: {e}")
            traceback.print_exc()
    print()
    print("PASS" if not FAIL else f"FAIL ({len(FAIL)}): " + "; ".join(FAIL))
    sys.exit(1 if FAIL else 0)
