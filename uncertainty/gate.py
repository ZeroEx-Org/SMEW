# SPDX-License-Identifier: AGPL-3.0-only
"""Stage 5: LaunchGate layers 1-3 (vault §4.1, decision 3: nothing crashes after launch).

    gate = LaunchGate(model, factory, factory_kwargs, n_workers=12, out_dir=...)
    s = gate.static_checks(tasks)          # layer 1: every sample, no model run
    k = gate.smoke_cases(units)            # layer 2: 6 named cases, balances, dt halving
    x = gate.sample_extremes(matrix, unit) # layer 3: furthest + random samples, runtime spread

Layer 2 checks per case (SMEW): the run finishes; the element ledger closes (mass and charge,
smew.ledger); Model module Eq. 2 closes; halving dt changes net CDR by < 5 % (module R-Q3YT-0
style convergence; absolute floor for near-zero CDR). Exchanger option (a) vs (c) of §3.1 does
not apply to SMEW: its t0 exchanger and solution are in equilibrium by construction
(calibrate_K_CEC, decision 32). The max/min-CDR corners use PROVISIONAL signs until Morris
gives them (Stage 6).
"""
from __future__ import annotations

import json
import pathlib

import numpy as np
import pandas as pd

from uncertainty.executor import LocalExecutor

# provisional directions of net CDR (+1 raises it), from process reasoning and the Stage 3
# range-end check on weathering; replaced by the Morris signs in Stage 6
PROVISIONAL_SIGNS = dict(diss_f_glass=+1, diss_f_forsterite=+1, rain_mult=+1, et0_mult=-1,
                         Ks_mult=+1, dT=+1, tsoil_off=+1, t_app=-1)
LO, HI = 0.001, 0.999


def _mean_u(space, name):
    """u of the factor's MEAN value (differs from 0.5 for log-uniform factors)."""
    f = space.factors[name]
    if f["dist"] != "loguniform":
        return 0.5
    lo, hi = space.bounds(name)
    mean = (hi - lo) / np.log(hi / lo)
    return float((np.log(mean) - np.log(lo)) / (np.log(hi) - np.log(lo)))


def smoke_thetas(space, signs=None):
    signs = dict(PROVISIONAL_SIGNS, **(signs or {}))
    mid = {n: 0.5 for n in space.names}
    cases = {
        "median": dict(mid),
        "mean": {n: _mean_u(space, n) for n in space.names},
        "max_cdr": dict(mid, **{n: (HI if s > 0 else LO) for n, s in signs.items() if n in mid}),
        "min_cdr": dict(mid, **{n: (LO if s > 0 else HI) for n, s in signs.items() if n in mid}),
        # wettest, fastest-draining soil
        "hardest_flow": dict(mid, Ks_mult=HI, rain_mult=HI, et0_mult=LO),
        # fastest rock, earliest application, most acid soil, lowest ECEC, lowest solution pH
        "hardest_chemistry": dict(mid, diss_f_glass=HI, diss_f_forsterite=HI, t_app=LO,
                                  soil_draw=LO, cec_fraction=LO, ph_offset=HI),
    }
    return cases


class LaunchGate:
    def __init__(self, model, factory, factory_kwargs, n_workers=None, out_dir=None,
                 runtime_cap_s=900.0):
        self.model = model                    # a built SmewModel, for layer 1 (no runs)
        self.factory, self.kwargs = factory, dict(factory_kwargs)
        self.n_workers = n_workers
        self.out_dir = pathlib.Path(out_dir) if out_dir else None
        self.runtime_cap_s = runtime_cap_s

    # ------------------------------------------------------------------ layer 1
    def static_checks(self, tasks, expected_runtime_s=None):
        """Build both arms' inputs for every task without running the model. Returns one row per
        task: passed, reasons. Rejected tasks must not enter the queue."""
        b = self.model.b
        rows = []
        for t in tasks:
            why = []
            try:
                u = t["theta"]
                bad = [n for n in b.space.names if not (0.0 <= float(u.get(n, np.nan)) <= 1.0)]
                if bad:
                    raise ValueError(f"theta outside [0, 1] or missing: {bad}")
                v = b.space.values(u)
                forcing = self.model._forcing(v, t.get("climate"))
                for k in ("temp_soil", "ET0", "rain"):
                    a = np.asarray(forcing[k], float)
                    if not np.all(np.isfinite(a)):
                        why.append(f"forcing {k} has NaN/inf")
                if forcing["n_days"] < b.space.spec.get("project", {}).get("reporting_period_days", 365):
                    why.append(f"forcing covers {forcing['n_days']} d < one RP")
                for ctl in (False, True):
                    inp, kw, meta = b.run_inputs(v, t["unit"], t.get("variant", "V0_baseline"),
                                                 control=ctl, forcing=forcing)
                    f = np.array([inp[k] for k in ("f_Ca_in", "f_Mg_in", "f_K_in", "f_Na_in",
                                                   "f_Al_in", "f_H_in")])
                    if abs(f.sum() - 1) > 1e-9 or np.any(f < 0):
                        why.append("exchanger fractions do not close")
                    if not inp["CEC_tot"] > 0:
                        why.append("CEC <= 0")
                    if not 3.0 <= inp["pH_in"] <= 9.5:
                        why.append(f"pH_in {inp['pH_in']:.2f} out of bounds")
                    if not np.all(np.isfinite(kw["K_CEC"])) or np.any(np.asarray(kw["K_CEC"]) <= 0):
                        why.append("exchange constants not finite/positive")
                    if not (np.isfinite(kw["co2_air"]) and kw["co2_air"] > 0):
                        why.append("soil CO2 not finite/positive")
                    if not 0 < inp["rho_bulk"] < 2.65:
                        why.append("rho_bulk out of bounds")
                diag = dict(charge_ok=meta["charge_ok"], pCO2_ppm=meta["pCO2_ppm"])
            except Exception as e:  # noqa: BLE001
                why.append(f"{type(e).__name__}: {e}"[:200]); diag = {}
            if expected_runtime_s and expected_runtime_s > self.runtime_cap_s:
                why.append(f"expected runtime {expected_runtime_s:.0f} s > cap {self.runtime_cap_s:.0f} s")
            rows.append(dict(run_id=t["run_id"], unit=t["unit"], passed=not why,
                             reasons="; ".join(sorted(set(why))), **diag))
        return pd.DataFrame(rows)

    # ------------------------------------------------------------------ layer 2
    def _execute(self, tasks, tag, dt=None):
        kw = dict(self.kwargs, **({} if dt is None else dict(dt=dt)))
        res = None if self.out_dir is None else self.out_dir / f"{tag}.jsonl"
        ex = LocalExecutor(self.factory, kw, n_workers=self.n_workers, results=res)
        return ex.run(tasks, verbose=False)

    def smoke_cases(self, units, signs=None, dt_check=True, cdr_window="run",
                    rel_tol=0.05, abs_tol_t_ha=1e-3):
        """Layer 2: every named case on every listed Unit (use the extreme Units for path B)."""
        cases = smoke_thetas(self.model.b.space, signs)
        tasks = [dict(run_id=f"smoke|{c}|{u}", unit=u, theta=th) for u in units for c, th in cases.items()]
        base = self._execute(tasks, "gate_smoke").set_index("run_id")
        col = f"{cdr_window}__net_cdr_t_ha"
        out = []
        if dt_check:
            half = self._execute(tasks, "gate_smoke_dt_half", dt=self.kwargs.get("dt", 1 / 144) / 2
                                 ).set_index("run_id")
        for t in tasks:
            r = base.loc[t["run_id"]]
            ok = r["status"] == "ok"
            row = dict(case=t["run_id"].split("|")[1], unit=t["unit"], status=r["status"],
                       runtime_s=r.get("runtime_s"), error=r.get("error", ""))
            if ok:
                row.update(net_cdr_t_ha=r[col], weathered_pct=r.get("diag_weathered_pct"),
                           ledger_ok=bool(r.get("diag_ledger_ok")),
                           eq2_closure=r.get("diag_eq2_closure_mol_m2"),
                           charge_ok=r.get("diag_charge_ok"))
            if dt_check:
                h = half.loc[t["run_id"]]
                if ok and h["status"] == "ok":
                    a, bb = float(r[col]), float(h[col])
                    row["net_cdr_dt_half"] = bb
                    row["dt_rel_change"] = abs(bb - a) / max(abs(a), 1e-12)
                    row["dt_ok"] = abs(bb - a) <= max(rel_tol * abs(a), abs_tol_t_ha)
                else:
                    row["dt_ok"] = False
            row["passed"] = bool(ok and row.get("ledger_ok") and (row.get("eq2_closure", 1) < 1e-8)
                                 and (row.get("dt_ok", True)))
            out.append(row)
        return pd.DataFrame(out)

    # ------------------------------------------------------------------ layer 3
    def sample_extremes(self, matrix, unit, k=20, n_random=10, seed=0):
        """Layer 3: the k samples furthest from the centre (Mahalanobis in u-space) plus n_random
        random ones of the ACTUAL sample matrix (DataFrame, one column per factor, u in [0, 1))."""
        X = matrix[self.model.b.space.names].to_numpy(float)
        Z = X - X.mean(axis=0)
        S = np.cov(Z, rowvar=False)
        d2 = np.einsum("ij,jk,ik->i", Z, np.linalg.pinv(S), Z)
        far = list(np.argsort(d2)[::-1][:k])
        rest = [i for i in range(len(X)) if i not in set(far)]
        rnd = list(np.random.default_rng(seed).choice(rest, min(n_random, len(rest)), replace=False))
        tasks = [dict(run_id=f"extreme|{'far' if i in far else 'rnd'}|{i}|{unit}", unit=unit,
                      theta={n: float(matrix.iloc[i][n]) for n in self.model.b.space.names})
                 for i in far + rnd]
        r = self._execute(tasks, f"gate_extremes_{unit}")
        r["mahalanobis2"] = [float(d2[int(x.split("|")[2])]) for x in r["run_id"]]
        return r
