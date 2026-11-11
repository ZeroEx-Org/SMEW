# SPDX-License-Identifier: AGPL-3.0-only
"""Control-plot porewater for the SMEW initial state (vault note decision 33).

Two things in the t0 chemistry are not on the soil lab report and come from the porewater:

  * the dissolved cations, which calibrate the exchange constants (smew.calibrate_K_CEC)
    and set f_Na (ESALQ does not measure exchangeable Na), and
  * the soil CO2, from the measured alkalinity and the soil-solution pH. Alkalinity is
    conserved when the sample degasses, so the lab value is the in-situ one; the lab pH
    is not (it rises as CO2 escapes) and is not used. The pH comes from the soil draw of
    the same iteration, so pH and CO2 are consistent by construction.

ONLY CONTROL PLOTS ARE USED. Porewater collection started after the feedstock was spread
(FG 2024: first sample 2025-01-22, deployment Sept-Oct 2024), so treatment lysimeters carry
the rock signal; untreated controls are the best available stand-in for t0.

    from uncertainty.porewater import load_results_porewater, ControlPorewater
    pw = ControlPorewater(load_results_porewater(), "FG", 2024, deployment_date="2024-09-01")
    pw.summary(); pw.qc
    draw = pw.draw(np.random.default_rng(1), n_iter=1000)    # one farm-mean state per iteration
"""
from __future__ import annotations

import pathlib
import warnings

import numpy as np
import pandas as pd

from uncertainty.io_fabric import REPO, _parse, _sqlcmd

PW_CACHE = REPO / "Projects" / "Earthstone" / "Field_data" / "results_porewater_ic.pkl"
PW_COLUMNS = ["farm_id", "field_id", "type", "deployment_year", "deployment_date", "location_id",
              "sample_id", "date_collected", "depth_cm", "parameter", "value", "unit", "lod", "lab"]
# results.porewater parameter -> (name, molar mass or eq. mass [g/mol], charge used for meq)
ANALYTES = {
    "calcium_dissolved": ("Ca", 40.078),
    "magnesium_dissolved": ("Mg", 24.305),
    "potassium_dissolved": ("K", 39.098),
    "sodium_dissolved": ("Na", 22.990),
    "aluminum_dissolved": ("Al", 26.982),
    "alkalinity_total": ("Alk", 50.04),      # mg/L as CaCO3 (SMWW 2320B) -> meq/L: / 50.04
    "pH": ("pH_lab", None),
}


def load_results_porewater(cache=PW_CACHE, refresh=False):
    """results.porewater rows needed for the initial state (all farms), cached locally."""
    cache = pathlib.Path(cache)
    if cache.exists() and not refresh:
        return pd.read_pickle(cache)
    params = ", ".join(f"'{p}'" for p in ANALYTES)
    sel = ", ".join(f"ISNULL(CAST([{c}] AS varchar(200)), 'NULL')" for c in PW_COLUMNS)
    where = f"parameter IN ({params})"
    rows = _parse(_sqlcmd(f"SELECT {sel} FROM results.porewater WHERE {where}"), len(PW_COLUMNS))
    expected = int(_sqlcmd(f"SELECT COUNT(*) FROM results.porewater WHERE {where}")[0].strip())
    if len(rows) != expected:
        raise RuntimeError(f"parsed {len(rows)} rows but COUNT(*) is {expected}")
    df = pd.DataFrame(rows, columns=PW_COLUMNS).replace("NULL", pd.NA)
    df["value"] = pd.to_numeric(df["value"])
    df["deployment_year"] = pd.to_numeric(df["deployment_year"])
    df["date_collected"] = pd.to_datetime(df["date_collected"])
    df["lod"] = df["lod"].map({"1": True, "0": False, "True": True, "False": False})
    cache.parent.mkdir(parents=True, exist_ok=True)
    df.to_pickle(cache)
    return df


class ControlPorewater:
    """Control-plot porewater of one farm x deployment, QC'd, as model-unit draws.

    data            : long table shaped like load_results_porewater().
    farm, deployment: farm_id and deployment_year.
    deployment_date : spreading date (results.porewater has none). Used to report how many
                      samples are post-deployment; controls are used either way.
    outlier_z       : robust z (log10, median/MAD over events) above which an event is
                      excluded from the draws when Ca or Mg is an outlier (reported in .qc, not deleted).
    """

    def __init__(self, data, farm, deployment, deployment_date=None, outlier_z=3.5):
        d = data[(data["farm_id"] == farm) & (data["deployment_year"] == int(deployment))]
        if d.empty:
            raise ValueError(f"no porewater for {farm} {deployment}")
        self.farm, self.deployment = farm, int(deployment)
        self.n_treatment_events = d[d["type"] == "T"].groupby(["sample_id", "date_collected"]).ngroups
        c = d[d["type"] == "C"].copy()
        if c.empty:
            raise ValueError(f"{farm} {deployment}: no control porewater")
        # below the limit of detection -> missing for that analyte (the reported value is the LOD)
        c.loc[c["lod"].fillna(False).astype(bool), "value"] = np.nan
        c["name"] = c["parameter"].map({k: v[0] for k, v in ANALYTES.items()})
        w = (c.pivot_table(index=["location_id", "field_id", "sample_id", "date_collected"],
                           columns="name", values="value", aggfunc="mean")
              .reset_index())
        for col in ("Ca", "Mg", "K", "Na", "Al", "Alk", "pH_lab"):
            if col not in w:
                w[col] = np.nan
        # QC flags
        qc = []
        for var in ("Ca", "Mg"):
            x = np.log10(w[var])
            med = np.nanmedian(x)
            mad = 1.4826 * np.nanmedian(np.abs(x - med))
            z = (x - med) / mad if mad > 0 else x * 0
            for i in np.flatnonzero(np.abs(z) > outlier_z):
                qc.append(dict(location_id=w.at[i, "location_id"], date=w.at[i, "date_collected"],
                               var=var, value=w.at[i, var], robust_z=round(float(z.iloc[i]), 2),
                               action="event excluded from the draws"))
        self.qc = pd.DataFrame(qc)
        bad = set(zip(self.qc["location_id"], self.qc["date"])) if len(self.qc) else set()
        w["excluded"] = [(a, b) in bad for a, b in zip(w["location_id"], w["date_collected"])]
        self.events = w
        self.deployment_date = pd.Timestamp(deployment_date) if deployment_date else None

    # ------------------------------------------------------------------ description
    def summary(self):
        """Per analyte: events with a value, median, P2.5-P97.5 (mg/L; Alk mg/L CaCO3)."""
        e = self.events[~self.events["excluded"]]
        out = []
        for v in ("Ca", "Mg", "K", "Na", "Al", "Alk", "pH_lab"):
            x = e[v].dropna()
            out.append(dict(var=v, n_events=len(x), n_lysimeters=e.loc[x.index, "location_id"].nunique(),
                            median=x.median(), p2_5=x.quantile(.025), p97_5=x.quantile(.975)))
        s = pd.DataFrame(out)
        s.attrs["dates"] = (self.events["date_collected"].min(), self.events["date_collected"].max())
        if self.deployment_date is not None:
            s.attrs["post_deployment"] = int((self.events["date_collected"] > self.deployment_date).sum())
        s.attrs["n_events"] = len(self.events)
        s.attrs["n_excluded"] = int(self.events["excluded"].sum())
        s.attrs["treatment_events_ignored"] = self.n_treatment_events
        return s

    # ------------------------------------------------------------------ draws
    def draw(self, rng, n_iter, two_stage=True):
        """n_iter farm-mean porewater states, model units.

        Two-stage bootstrap: lysimeters with replacement, then each one's events with
        replacement (repeat visits to one lysimeter are not independent samples). The mean
        of each analyte is taken over the drawn events that have it, so an analyte measured
        on fewer events (K: 2026 only) is still drawn from its own data. two_stage=False
        resamples events directly.
        Returns a DataFrame: Ca, Mg, K, Na [umol/l], Al_w [nmol/l], Alk [ueq/l].
        """
        e = self.events[~self.events["excluded"]].reset_index(drop=True)
        locs = e["location_id"].unique()
        idx_by_loc = {l: np.flatnonzero(e["location_id"].to_numpy() == l) for l in locs}
        cols = ["Ca", "Mg", "K", "Na", "Al", "Alk"]
        X = e[cols].to_numpy(float)
        out = np.empty((n_iter, len(cols)))
        for i in range(n_iter):
            if two_stage:
                pick = rng.choice(locs, len(locs), replace=True)
                idx = np.concatenate([rng.choice(idx_by_loc[l], len(idx_by_loc[l]), replace=True)
                                      for l in pick])
            else:
                idx = rng.integers(0, len(e), len(e))
            with np.errstate(all="ignore"), warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)   # all-NaN column -> refilled below
                m = np.nanmean(X[idx], axis=0)
            for j in np.flatnonzero(np.isnan(m)):          # analyte absent from this draw
                m[j] = np.nanmean(X[rng.integers(0, len(e), len(e)), j]) if np.isfinite(X[:, j]).any() else np.nan
            out[i] = m
        d = pd.DataFrame(out, columns=cols)
        mm = {v[0]: v[1] for v in ANALYTES.values()}
        for v in ("Ca", "Mg", "K", "Na"):
            d[v] = d[v] / mm[v] * 1e3                      # mg/L -> umol/l
        d["Al_w"] = d.pop("Al") / mm["Al"] * 1e6           # mg/L -> nmol/l (conv_Al = 1e3)
        d["Alk"] = d["Alk"] / mm["Alk"] * 1e3              # mg/L CaCO3 -> ueq/l
        return d


def co2_from_alkalinity(alk_ueq, pH_solution, T_K, conv_mol=1e6):
    """Soil-air CO2 in equilibrium with a solution of this alkalinity and pH.

    SMEW's own carbonate constants (smew.K_C) and alkalinity definition
    (Alk = HCO3 + 2 CO3 + OH - H), so the result is consistent with the model at t0:
        CO2_w = (Alk + H - k_w/H) / (k1/H + 2 k1 k2/H^2),   CO2_air = CO2_w / k_H
    alk_ueq [ueq/l], pH_solution (soil-solution pH, after the lab-method offset), T_K.
    Returns (CO2_air [mol-conv/l of air, as run_SMEW's CO2_air_in], pCO2 [ppm]).
    """
    import smew
    k1, k2, k_w, k_H = smew.K_C(np.asarray(T_K, float), conv_mol)
    H = 10.0 ** (-np.asarray(pH_solution, float)) * conv_mol
    alk = np.asarray(alk_ueq, float) * conv_mol / 1e6
    num = alk + H - k_w / H
    co2_w = np.where(num > 0, num / (k1 / H + 2 * k1 * k2 / H ** 2), np.nan)
    co2_air = co2_w / k_H
    ppm = co2_air / smew.CO2_atm(conv_mol) * 412.0
    return co2_air, ppm
