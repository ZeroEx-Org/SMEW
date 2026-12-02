# SPDX-License-Identifier: AGPL-3.0-only
"""Stage 5: the model interface the SA and MC call -- one objective function for both.

    model = build_smew_model("uncertainty/spaces/smew_fg_2024.yaml", sheet, "T14U", chirps_cache=...)
    res = model(theta_u, unit="FG-TMR-T")                 # SA: systematic climate in theta
    res = model(theta_u, unit, climate=cf.sample(rng))    # credited MC: full climate draw
    res.row()                                             # one row of the results table

One call = one Unit x one theta: the treated run and its no-rock counterfactual on the SAME
forcing (vault §3.3.2 rule 1), then net CDR per window (uncertainty.target), the Eq. 2 terms,
the calibration targets at the field dates and the diagnostics the launch gate checks.
A failure is returned as a RunResult with status and error, never raised: the executor
records it (vault §4.1: failures recorded, never dropped).
"""
from __future__ import annotations

import abc
import contextlib
import dataclasses
import io
import json
import time
import traceback
from typing import Optional

import numpy as np
import pandas as pd

from uncertainty.target import eq2, net_cdr, model_targets


@dataclasses.dataclass
class RunResult:
    run_id: str
    unit: str
    variant: str
    status: str                      # ok | failed | timeout | rejected
    theta: dict                      # u in [0, 1) per factor
    climate: Optional[dict] = None   # the iteration's climate draw (None = SA systematic terms)
    net: Optional[pd.DataFrame] = None
    targets: Optional[pd.DataFrame] = None
    diagnostics: dict = dataclasses.field(default_factory=dict)
    runtime_s: float = 0.0
    error: str = ""

    def row(self):
        """Flat dict for the results table: theta, net CDR and Eq. 2 terms per window."""
        r = dict(run_id=self.run_id, unit=self.unit, variant=self.variant, status=self.status,
                 runtime_s=round(self.runtime_s, 2), error=self.error,
                 theta=json.dumps(self.theta),
                 climate=json.dumps(self.climate, default=float) if self.climate else "")
        r.update({f"diag_{k}": v for k, v in self.diagnostics.items()})
        if self.net is not None:
            for _, w in self.net.iterrows():
                for k in ("net_cdr_t_ha", "Export", "Weathering", "BiomassLoss", "NetNewCarbonate",
                          "NetNewSilicate", "NetSorption", "net_cdr_Ca_t_ha", "net_cdr_Mg_t_ha",
                          "net_cdr_K_t_ha", "net_cdr_Na_t_ha", "NonCarbonicNeut"):
                    if k in w:                   # NonCarbonicNeut: absent in older tables
                        r[f"{w['window']}__{k}"] = float(w[k])
        if self.targets is not None:
            for _, t in self.targets.iterrows():
                tag = f"tgt_{t['kind']}_{pd.Timestamp(t['date']).date()}"
                for k in ("pH", "Ca_exch_cmolc_dm3", "Mg_exch_cmolc_dm3", "K_exch_cmolc_dm3",
                          "Ca_sol_mg_L", "Mg_sol_mg_L", "Alk_mg_L_CaCO3"):
                    r[f"{tag}__{k}"] = float(t[k])
        return r


class RTMModel(abc.ABC):
    """Model-agnostic interface (decision 11): SmewModel first, Min3pModel later."""

    @abc.abstractmethod
    def __call__(self, theta, unit, variant="V0_baseline", climate=None, run_id=None,
                 **options) -> RunResult:
        ...


class SmewModel(RTMModel):
    """SMEW behind the RTMModel interface.

    builder      : uncertainty.parameter_space.SmewInputBuilder (space, draws, climate, base input).
    run_smew     : wrappers_postprocessing run_SMEW.
    target_dates : {unit: dict(soil=[...], porewater_T=[...], porewater_C=[...])}
                   (uncertainty.target.target_dates); None = no calibration targets.
    eta          : River and Ocean retention; the project block's eta_river_ocean (1.0 = not applied).
    """

    def __init__(self, builder, run_smew, target_dates=None, eta=None, windows=None):
        self.b = builder
        self.run_smew = run_smew
        self.target_dates = target_dates or {}
        proj = builder.space.spec.get("project", {})
        self.eta = float(proj.get("eta_river_ocean", 1.0) if eta is None else eta)
        self.windows = windows

    def _forcing(self, v, climate):
        if climate is None:
            return self.b.forcing(v)
        start, end = self.b.space.spec["n_years_forcing"]
        return self.b.climate.smew_forcing(start, end, dt=self.b.dt,
                                           Zr=self.b.space.fixed["Zr"]["value"], params=climate)

    def __call__(self, theta, unit, variant="V0_baseline", climate=None, run_id=None,
                 max_substeps=None, quiet=True):
        run_id = run_id or f"{unit}|{variant}|{abs(hash(json.dumps(theta, sort_keys=True))) % 10**10}"
        t0 = time.time()
        res = RunResult(run_id=run_id, unit=unit, variant=variant, status="failed",
                        theta=dict(theta), climate=climate)
        try:
            v = self.b.space.values(theta)
            forcing = self._forcing(v, climate)
            out, meta = {}, None
            for ctl in (False, True):
                inp, kw, m = self.b.run_inputs(v, unit, variant, control=ctl, forcing=forcing)
                if max_substeps is not None:
                    kw["max_substeps"] = max_substeps
                meta = meta or m
                buf = io.StringIO()
                with (contextlib.redirect_stdout(buf) if quiet else contextlib.nullcontext()):
                    out[ctl] = self.run_smew(unit, inp, **kw)
            start = forcing["start_date"]
            res.net = net_cdr(out[False], out[True], start, self.windows, eta_river_ocean=self.eta)
            # diagnostics for the gate: Eq. 2 closure, the smew ledger, weathered fraction
            from smew import ledger
            closure = float(np.max(np.abs(res.net[["closure_treated", "closure_control"]].to_numpy())))
            led_ok = all(ledger.passed(L, ledger.closure(L)) for L in
                         (ledger.build(out[False]), ledger.build(out[True])))
            M = np.asarray(out[False]["M_rock"]); i0 = np.flatnonzero(M > 0)
            res.diagnostics = dict(
                eq2_closure_mol_m2=closure, ledger_ok=bool(led_ok),
                weathered_pct=float(100 * (1 - M[-1] / M[i0[0]])) if len(i0) else 0.0,
                pH0=float(out[False]["pH"][0]), pH_end=float(out[False]["pH"][-1]),
                pCO2_ppm=meta["pCO2_ppm"], charge_ok=bool(meta["charge_ok"]))
            b = out[False].get("pco2_brook")   # som_model="rothc": predicted soil CO2
            if b is not None:
                res.diagnostics.update(soil_co2_gs_ppm=b["smew_gs_mean_ppm"],
                                       brook_ppm=b["brook_ppm"], aet_mm_yr=b["AET_mm_yr"])
            r = out[False].get("resp_annual")  # g C/m2/yr, for the SRDB check
            if r is not None:
                res.diagnostics.update({f"{k}_gC_m2_yr": v for k, v in r.items()})
            # calibration targets at the field dates
            td = self.target_dates.get(unit)
            if td:
                rho, cec = inp["rho_bulk"], inp["CEC_tot"]
                parts = []
                for kind, run, dates in (("soil", out[False], td.get("soil", [])),
                                         ("pwT", out[False], td.get("porewater_T", [])),
                                         ("pwC", out[True], td.get("porewater_C", []))):
                    if len(dates):
                        x = model_targets(run, start, dates, rho, cec)
                        x.insert(0, "kind", kind)
                        parts.append(x)
                res.targets = pd.concat(parts, ignore_index=True) if parts else None
            res.status = "ok"
        except Exception as e:  # noqa: BLE001 -- recorded, never dropped
            res.error = f"{type(e).__name__}: {e}"[:400]
            res.diagnostics["traceback"] = traceback.format_exc()[-1200:]
        res.runtime_s = time.time() - t0
        return res


def build_smew_model(space_path, sheet, sheet_col, n_iter=1000, seed=42, chirps_cache=None,
                     with_targets=True, dt=1 / 144):
    """Everything a SmewModel needs, from the project files and the local caches.

    space_path : the parameter-space YAML (with its `project` block).
    sheet      : the farm's data sheet (climate rows, PSD, ...); sheet_col its column.
    chirps_cache : monthly CHIRPS csv (uncertainty.gridded.chirps_monthly); None = no
                   monthly rain constraint (vault §3.3.1: use it for crediting).
    The soil bootstrap and the porewater draws are seeded, so every worker process that
    calls this builds the same tables.
    """
    import contextlib as _cl
    import io as _io
    import sys as _sys
    import pathlib as _pl
    repo = _pl.Path(__file__).resolve().parents[1]
    _sys.path.insert(0, str(repo / "wrappers_postprocessing"))
    import zeroex_input_data_wrapper as w
    from uncertainty import (load_results_soil, InputUncertainty, HierarchicalBootstrap, load_awn,
                             ClimateForcing, load_results_porewater, ControlPorewater)
    from uncertainty.parameter_space import ParameterSpace, SmewInputBuilder
    from uncertainty.target import target_dates
    sp = ParameterSpace.load(space_path)
    farm, dep = sp.spec["farm"], sp.spec["deployment"]
    iu = InputUncertainty(load_results_soil(), farms=farm, deployment=dep, ph_method=sp.ph_method,
                          seed=seed)
    draws = HierarchicalBootstrap(iu, n_iter=n_iter, seed=seed).draw()
    # porewater: initial state (default) and calibration targets; a solid-phase space
    # (initial_state: solid) needs it only for the targets
    solid = sp.spec.get("initial_state", "porewater") == "solid"
    pwt = load_results_porewater() if (with_targets or not solid) else None
    pw = None if solid else ControlPorewater(pwt, farm, dep).draw(np.random.default_rng([seed, 99]), n_iter)
    obs, dev = load_awn()
    ext = None
    if chirps_cache is not None and _pl.Path(chirps_cache).exists():
        ext = pd.read_csv(chirps_cache, index_col=0, parse_dates=True)[farm]
    alt = sp.fixed.get("altitude", {}).get("value", None)
    cf = ClimateForcing(obs, dev, farm, altitude=alt or 650, external_monthly=ext)
    with _cl.redirect_stdout(_io.StringIO()):
        base = w.read_input_data(farm, sheet_col, input_file_name=str(sheet))
    start, end = sp.spec["n_years_forcing"]
    base.update(n_years=max(1, round((pd.Timestamp(end) - pd.Timestamp(start)).days / 365)))
    tex = iu.texture().set_index("unit")
    clay = tex["clay"].dropna().astype(float).to_dict() if "clay" in tex else {}
    b = SmewInputBuilder(sp, draws, pw, cf, base, dt=dt, clay=clay)
    td = target_dates(iu, pwt, farm, dep) if with_targets else None
    return SmewModel(b, w.run_SMEW, target_dates=td)
