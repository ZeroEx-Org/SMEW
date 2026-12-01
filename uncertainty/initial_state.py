# SPDX-License-Identifier: AGPL-3.0-only
"""One MC iteration's SMEW initial state from a soil draw and a control-porewater draw.

Per iteration and Unit (vault note decisions 32-33):
  1. exchanger fractions from the soil draw (Unit means of whole samples, re-closed), on the
     CEC basis set by cec_fraction (1 = pH 7: H = H+Al - Al; 0 = effective: H ~ 0);
  2. exchange constants calibrated on that exchanger + the porewater draw at the drawn
     soil-solution pH (smew.calibrate_K_CEC; Na and Al keep the table), f_Na from porewater Na;
  3. soil CO2: ONE value per iteration for the whole farm (default, decision 34), from the
     control porewater alkalinity at the CONTROL Unit's drawn pH (farm_co2) -- the
     lysimeters sit in control plots, and soil CO2 is set mostly by climate, crop and
     organic matter, which the fields share. Each Unit's alkalinity then follows from its
     own pH at that CO2. (Interim: an organic-matter module will set soil pCO2 later.)
     Passing co2_air=None instead derives a per-Unit CO2 from the Unit's own pH.
So pH, exchanger and solution are consistent in every iteration.

smew_initial_state_solid: the same from the solid phase alone (no porewater), for
som_model="rothc", where soil CO2 is predicted from SOC, clay, climate and crop: the
exchange constants come from SMEW's texture table and the t0 solution from the
exchanger, the pH and RothC's day-0 CO2 (vault note "Soil organic matter and
respiration" §6, 2026-12-01).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from uncertainty.porewater import co2_from_alkalinity

H_MIN_FRACTION = 1e-3     # effective basis: exchangeable H as a share of the bases (must be > 0)


def farm_co2(draws, pw_draws, T_K, control_unit=None, conv_mol=1e6):
    """Farm soil CO2 per iteration from the control Unit's pH and the control porewater.

    draws    : HierarchicalBootstrap.draw() (needs iteration, unit, pH_solution).
    pw_draws : ControlPorewater.draw(), row i = iteration i.
    control_unit : the control Unit; None = the only Unit whose name contains "-C-".
    Returns a DataFrame indexed by iteration: co2_air [mol-conv/l air], pCO2_ppm, pH_solution.
    """
    if control_unit is None:
        ctl = sorted(u for u in draws["unit"].unique() if "-C-" in str(u))
        if len(ctl) != 1:
            raise ValueError(f"need exactly one control Unit, found {ctl}: pass control_unit=")
        control_unit = ctl[0]
    c = draws[draws["unit"] == control_unit].set_index("iteration").sort_index()
    alk = pw_draws["Alk"].to_numpy()[c.index.to_numpy()]
    air, ppm = co2_from_alkalinity(alk, c["pH_solution"].to_numpy(), T_K, conv_mol)
    out = pd.DataFrame(dict(co2_air=air, pCO2_ppm=ppm, pH_solution=c["pH_solution"].to_numpy()),
                       index=c.index)
    out.attrs["control_unit"] = control_unit
    return out


def _solution_ph(soil, ph_method, ph_offset):
    """(solution pH, pH passed to SMEW, its pH_method). ph_offset None = SMEW's own offset."""
    if ph_offset is None:
        return soil["pH_solution"], soil["pH"], ph_method
    pH_sol = soil["pH"] - ph_offset
    return pH_sol, pH_sol, "solution"


def _exchanger(soil, cec_fraction):
    """Exchanger fractions [Ca, Mg, K, Na, Al, H] and the CEC [cmolc/dm3] on the basis set by
    cec_fraction (1 = pH 7: H = H+Al - Al; 0 = effective: H ~ 0). Na is 0 (not in the draws)."""
    sb = soil["Ca"] + soil["Mg"] + soil["K"]
    h = cec_fraction * max(soil["H_Al"] - soil["Al"], 0.0) + (1 - cec_fraction) * H_MIN_FRACTION * sb
    h = max(h, H_MIN_FRACTION * sb)
    cec = sb + soil["Al"] + h
    return np.array([soil["Ca"], soil["Mg"], soil["K"], 0.0, soil["Al"], h]) / cec, cec


F_NA_TRACE = 5e-3   # ASSUMPTION: exchangeable Na share when unmeasured (Cerrado Oxisols:
                    # Na typically < 0.05 cmolc/dm3 on CEC 5-8); f_Na = 0 is degenerate in
                    # biogeochem's log-variable solver (smew.calibrate_K_CEC docstring)


def smew_initial_state_solid(soil, ph_method, rho_bulk, cec_fraction=1.0, ph_offset=None,
                             table_soil="sandy loam", an_bg_ueq_l=0.0, f_na=F_NA_TRACE):
    """run_SMEW inputs for one iteration from the solid phase only (no porewater).

    The exchanger and pH as in smew_initial_state, plus a trace f_Na (taken from f_Ca).
    K_CEC is the charge-balance request run_SMEW resolves once RothC has run: the texture
    table's selectivities (de Vries & Posch 2003; sand / loam / clay groups only, so the
    space's K_table_group picks the group) and Ca-H from the t0 alkalinity at RothC's
    day-0 CO2 plus an_bg_ueq_l of background strong anions (default 0: unmeasured). No CO2
    target (run_SMEW must use som_model="rothc", whose day-0 closure
    sets the t0 CO2). Same return keys as smew_initial_state; the porewater diagnostics are
    NaN, and charge_ok is True (the t0 solution is built from the exchanger, not measured).
    """
    pH_sol, pH_in, method = _solution_ph(soil, ph_method, ph_offset)
    f, cec = _exchanger(soil, cec_fraction)
    f[3], f[0] = f_na, f[0] - f_na
    inp = dict(pH_in=float(pH_in), pH_method=method, CEC_tot=float(cec / rho_bulk),
               f_Ca_in=f[0], f_Mg_in=f[1], f_K_in=f[2], f_Na_in=f[3], f_Al_in=f[4], f_H_in=f[5])
    return dict(input_data=inp, K_CEC=dict(method="charge_balance", table_soil=table_soil,
                                           an_bg_ueq_l=float(an_bg_ueq_l)), co2_air=None, pCO2_ppm=float("nan"),
                calibrated=False, cation_over_alk=float("nan"), charge_ok=True)


def smew_initial_state(soil, pw, ph_method, T_K, rho_bulk, cec_fraction=1.0, co2_air=None,
                       ph_offset=None, table_soil="sandy loam", conv_mol=1e6, conv_Al=1e3):
    """run_SMEW inputs for one iteration.

    soil : mapping with pH (lab pH of ph_method), pH_solution, Ca, Mg, K, H_Al, Al
           [cmolc/dm3] -- one row of HierarchicalBootstrap.draw().
    pw   : mapping with Ca, Mg, K, Na [umol/l], Al_w [nmol/l], Alk [ueq/l] -- one row of
           ControlPorewater.draw().
    co2_air : the farm CO2 of this iteration (farm_co2(...).co2_air[i]); None = derive it
           from this Unit's pH and the porewater alkalinity.
    ph_offset : None = SMEW's own offset for ph_method (soil["pH_solution"]). A number sets
           pH_solution = soil["pH"] - ph_offset (an SA factor); the run then gets that
           solution pH with pH_method="solution", so calibration, CO2 and model agree.
    T_K  : temperature for the carbonate constants (the run-mean soil temperature: the
           CO2 is the run-mean target of SMEW's respiration closure).
    rho_bulk [g/cm3] converts the per-volume exchanger to SMEW's cmolc/kg.
    Returns dict(input_data updates, K_CEC, co2_air, pCO2_ppm, calibrated, cation_over_alk,
    charge_ok). charge_ok is False when the t0 solution cations cannot carry the alkalinity
    this Unit's pH implies at the RUN-MEAN CO2. It is a conservative diagnostic, not a
    failure: SMEW builds t0 at the day-0 CO2 of its respiration closure, which is lower
    when the run starts in the dry season (FG, 1 Sept: flagged TMR draws with ratio 0.72-0.85
    ran normally). The runner reports the flagged share per Unit; draws are never redrawn.
    """
    import smew
    pH_sol, pH_in, method = _solution_ph(soil, ph_method, ph_offset)
    f_in, cec = _exchanger(soil, cec_fraction)
    conc = np.array([pw["Ca"], pw["Mg"], pw["K"], pw["Na"], pw["Al_w"]], float)
    f, K_CEC, cal = smew.calibrate_K_CEC(f_in, conc, pH_sol, table_soil,
                                         conv_mol, conv_Al, T_K)
    if co2_air is None:
        co2_air, ppm = co2_from_alkalinity(pw["Alk"], pH_sol, T_K, conv_mol)
    else:
        ppm = co2_air / smew.CO2_atm(conv_mol) * 412.0
    k1, k2, k_w, k_H = smew.K_C(T_K, conv_mol)
    H = 10.0 ** (-pH_sol) * conv_mol
    co2_w = k_H * co2_air
    alk = k1 * co2_w / H + 2 * k2 * k1 * co2_w / H ** 2 - H + k_w / H     # at this Unit's pH
    cat = 2 * pw["Ca"] + 2 * pw["Mg"] + pw["K"] + pw["Na"]               # = the t0 solution
    ratio = float(cat / alk) if alk > 0 else np.inf
    inp = dict(pH_in=float(pH_in), pH_method=method, CEC_tot=float(cec / rho_bulk),
               f_Ca_in=f[0], f_Mg_in=f[1], f_K_in=f[2], f_Na_in=f[3], f_Al_in=f[4], f_H_in=f[5])
    return dict(input_data=inp, K_CEC=K_CEC, co2_air=float(co2_air), pCO2_ppm=float(ppm),
                calibrated=cal, cation_over_alk=ratio, charge_ok=ratio > 1.0)
