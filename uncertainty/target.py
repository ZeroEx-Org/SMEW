# SPDX-License-Identifier: AGPL-3.0-only
"""Stage 1: the target quantity -- net CDR at the base of the NFZ, and the calibration targets.

Isometric Model module v1.0, Eqs. 1-2 (R-FT7G-0):

    CO2e_stored = CO2e_export x eta_RiverOcean
    CO2e_export = Weathering - BiomassLoss - NetNewCarbonate - NetNewSilicate
                  - NetSorption - NonCarbonicNeut

with removal counted when base cations leave the NFZ (EW v1.3 G-3HE8-0). The NFZ base is
SMEW's box bottom, Zr (decision 7: 0.30 m, a config value -- change Zr to move the plane).
Net CDR is treatment minus counterfactual (EW v1.3 Eq. 1): the same Unit run without rock.

Mapping onto smew.cdr's alkalinity budget (one internally consistent model, as R-FT7G-0
asks; every term is in eq per m2 = mol CO2 per m2 at 1 CO2 per equivalent):

    Weathering        silicates            cation charge released by feedstock dissolution
    BiomassLoss       uptake + transpiration   (harvest exports the biomass: decision 31)
    NetNewCarbonate   carbonates_ppt - carbonates_dis
    NetNewSilicate    secondary_other      cations into non-carbonate secondary phases
    NetSorption       delta exchanger      (negative = net release from the exchanger)
    NonCarbonicNeut   -nitrogen            item 8 (nitrogen=): the N cycle's net acid (nitrification
                                           -2, ammonification +1, uptake NH4 -1 / NO3 +1,
                                           deposition); 0 without the N budget. NO3-paired
                                           cations draining are not Export (decision 2026-12-02:
                                           the NO3 stays in the subsoil)
    closure terms     background, clipping, delta aqueous (alkalinity still in the soil water)
    Export            drainage             alkalinity crossing the NFZ base

The identity Export = Weathering + carbonates_dis + background + clipping - (losses) - delta
storage holds per step (smew.cdr gates it at 1e-12); `eq2` reports it per window and checks it.

The carbonate term is Eq. 2's: silicate alkalinity consumed by carbonate formation is a loss of
EXPORT (temporary, EW §8.3); the carbonate's own C stays in the NFZ and is not exported, so it is
not in CO2e_stored under the Model module. (smew.cdr's co2_removed, which credits that C, is the
EW measurement-approach view and is reported only as a diagnostic.)

Units: t CO2e/ha = mol/m2 x 44.0095 g/mol x 1e4 m2/ha / 1e6 g/t = mol/m2 x 0.440095.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from smew import cdr, ledger

T_CO2_HA_PER_MOL_M2 = 44.0095e-6 * 1e4
CATIONS = ("Ca", "Mg", "K", "Na")
CHARGE = {"Ca": 2, "Mg": 2, "K": 1, "Na": 1}


def _windows(start_date, n_days, windows):
    """[(label, t0_day, t1_day)] in run days. windows=None: each 365-day Reporting Period
    from the start, plus the whole run."""
    start = pd.Timestamp(start_date)
    if windows is None:
        out, k = [], 0
        while (k + 1) * 365 <= n_days + 1e-9:
            out.append((f"RP{k + 1}", k * 365.0, (k + 1) * 365.0))
            k += 1
        out.append(("run", 0.0, float(n_days)))
        return out
    res = []
    for lab, a, b in windows:
        res.append((lab, (pd.Timestamp(a) - start).days, (pd.Timestamp(b) - start).days))
    return res


def eq2(data, start_date, windows=None):
    """Module Eq. 2 terms of ONE run per window [mol CO2e/m2], plus export by cation.

    data: a run_SMEW / biogeochem_balance result. Returns a DataFrame, one row per window.
    """
    d = data
    c = cdr.build(d)
    if not c["ok"]:
        raise RuntimeError(f"CDR ledger does not close (step rel {c['closure_step_rel']:.1e})")
    cm = float(d["conv_mol"])
    steps, lasts = ledger.executed_steps(d["temp_soil"])
    t = np.asarray(d["t"]) if "t" in d else np.arange(len(d["pH"])) * d["dt"]
    ti = t[steps]                                        # time at the end of each step
    S = c["series"]
    nZrs = np.asarray(d["n"]) * np.asarray(d["Zr"]) * np.asarray(d["s"]) * 1000
    aq = np.asarray(d["Alk"]) * nZrs
    alk_tot = np.asarray(d["Alk_tot"])
    d_aq = (aq[steps] - aq[lasts]) / cm
    d_ex = ((alk_tot[steps] - aq[steps]) - (alk_tot[lasts] - aq[lasts])) / cm
    drain_l = np.asarray(d["L"])[lasts] * 1000 * d["dt"]
    by_cat = {x: drain_l * CHARGE[x] * np.asarray(d[x])[lasts] / cm for x in CATIONS}
    by_cat["An"] = -drain_l * np.asarray(d["An"])[lasts] / cm
    if d.get("n_on", False):
        by_cat["NO3"] = -drain_l * np.asarray(d["NO3"])[lasts] / cm
    n_days = float(t[-1] + d["dt"])
    rows = []
    for lab, a, b in _windows(start_date, n_days, windows):
        m = (ti > a + 1e-9) & (ti <= b + 1e-9)
        s = {k: float(np.sum(v[m])) for k, v in S.items()}
        r = dict(window=lab, day0=a, day1=b,
                 Weathering=s["silicates"],
                 BiomassLoss=s["uptake"] + s["transpiration"],
                 NetNewCarbonate=s["carbonates_ppt"] - s["carbonates_dis"],
                 NetNewSilicate=s["secondary_other"],
                 NetSorption=float(np.sum(d_ex[m])),
                 NonCarbonicNeut=-s.get("nitrogen", 0.0),
                 Background=s["background"], Clipping=s["clipping"],
                 NetAqueousStorage=float(np.sum(d_aq[m])),
                 Export=s["drainage"],
                 carbonate_C_formed=float(np.sum(c["carbonate_C"][m])))
        for x in by_cat:
            r[f"Export_{x}"] = float(np.sum(by_cat[x][m]))
        r["closure"] = (r["Weathering"] + r["Background"] + r["Clipping"] - r["BiomassLoss"]
                        - r["NetNewCarbonate"] - r["NetNewSilicate"] - r["NetSorption"]
                        - r["NonCarbonicNeut"] - r["NetAqueousStorage"] - r["Export"])
        rows.append(r)
    return pd.DataFrame(rows)


TERMS = ("Weathering", "BiomassLoss", "NetNewCarbonate", "NetNewSilicate", "NetSorption",
         "NonCarbonicNeut", "Background", "Clipping", "NetAqueousStorage", "Export",
         "carbonate_C_formed", "Export_Ca", "Export_Mg", "Export_K", "Export_Na", "Export_An")


def net_cdr(treated, control, start_date, windows=None, eta_river_ocean=1.0):
    """Net CDR per window: treated minus counterfactual (the same Unit without rock).

    Returns a DataFrame per window with every Eq. 2 term as the treatment effect [mol/m2],
    net_export, the per-cation split, and net_cdr_t_ha = net export x eta x 0.440095.

    eta_river_ocean: the River and Ocean Losses module's retention factor. 1.0 (default) means
    NOT APPLIED -- set it from that module before crediting.
    """
    a = eq2(treated, start_date, windows).set_index("window")
    b = eq2(control, start_date, windows).set_index("window")
    out = a[["day0", "day1"]].copy()
    for k in TERMS:
        out[k] = a[k] - b[k]
    if "Export_NO3" in a and "Export_NO3" in b:          # item 8, with the N budget on
        out["Export_NO3"] = a["Export_NO3"] - b["Export_NO3"]
    out["net_export_mol_m2"] = out["Export"]
    out["eta_river_ocean"] = eta_river_ocean
    out["net_cdr_t_ha"] = out["Export"] * eta_river_ocean * T_CO2_HA_PER_MOL_M2
    for x in CATIONS:
        out[f"net_cdr_{x}_t_ha"] = out[f"Export_{x}"] * eta_river_ocean * T_CO2_HA_PER_MOL_M2
    out["closure_treated"] = a["closure"]
    out["closure_control"] = b["closure"]
    return out.reset_index()


# ------------------------------------------------------------------ calibration targets
def model_targets(data, start_date, dates, rho_bulk, CEC_tot):
    """Model values comparable to field measurements at given dates (calibration targets,
    the < 1 % convergence rule, module §9.3).

    dates   : iterable of dates (soil or porewater sampling).
    rho_bulk: g/cm3; CEC_tot: the run's cmolc/kg (input_data["CEC_tot"]).
    Returns per date: pH (model solution), exchangeable Ca, Mg, K [cmolc/dm3, as ESALQ
    reports: SMEW's f are charge fractions, so f x CEC [cmolc/kg] x rho_bulk [kg/dm3]],
    solution Ca, Mg [mg/L] and alkalinity [mg/L as CaCO3].
    """
    t = np.asarray(data["t"])
    start = pd.Timestamp(start_date)
    cm = float(data["conv_mol"])
    out = []
    for dte in dates:
        k = int(np.clip(np.searchsorted(t, (pd.Timestamp(dte) - start).days), 0, len(t) - 1))
        r = dict(date=pd.Timestamp(dte), day=float(t[k]), pH=float(data["pH"][k]))
        for x in ("Ca", "Mg", "K"):
            r[f"{x}_exch_cmolc_dm3"] = float(data[f"f_{x}"][k]) * CEC_tot * rho_bulk
        r["Ca_sol_mg_L"] = float(data["Ca"][k]) / cm * 40.078 * 1e3
        r["Mg_sol_mg_L"] = float(data["Mg"][k]) / cm * 24.305 * 1e3
        r["Alk_mg_L_CaCO3"] = float(data["Alk"][k]) / cm * 50.04 * 1e3
        out.append(r)
    return pd.DataFrame(out)


def target_dates(iu, porewater, farm, deployment):
    """The field dates each Unit's calibration targets are taken at.

    iu        : InputUncertainty of the deployment (its benchmark = post-baseline soil campaigns).
    porewater : load_results_porewater() table.
    Returns {unit: dict(soil=[campaign mid-dates], porewater_T=[...], porewater_C=[...])}.
    Treatment Units compare the TREATED run with their field's treatment lysimeters; the
    control lysimeters of the same field go with that Unit's control (no-rock) run.
    Soil campaign dates are the median sampling date of each benchmark campaign.
    """
    pw = porewater[(porewater["farm_id"] == farm) & (porewater["deployment_year"] == int(deployment))]
    out = {}
    for unit in iu.units:
        b = iu.benchmark[iu.benchmark["unit"] == unit]
        soil = sorted(b.groupby("campaign")["date"].median().tolist())
        field = unit.split("-")[1] if unit.count("-") >= 2 and "-C-" not in unit else None
        pw_t = pw[(pw["type"] == "T") & (pw["field_id"] == field)] if field else pw.iloc[:0]
        pw_c = pw[(pw["type"] == "C") & ((pw["field_id"] == field) if field else True)]
        out[unit] = dict(soil=soil,
                         porewater_T=sorted(pw_t["date_collected"].dropna().unique()),
                         porewater_C=sorted(pw_c["date_collected"].dropna().unique()))
    return out
