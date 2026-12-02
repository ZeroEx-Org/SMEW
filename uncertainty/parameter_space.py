# SPDX-License-Identifier: AGPL-3.0-only
"""Stage 3: the SMEW parameter space and the mapping from a point in it to a run.

    space = ParameterSpace.load("uncertainty/spaces/smew_fg_2024.yaml")
    space.table()                       # every factor: category, scope, range, source
    problem = space.morris_problem()    # names, [0, 1] bounds, groups (for Morris/Sobol)
    b = SmewInputBuilder(space, soil_draws, pw_draws, climate_forcing, base_input)
    inp, kw = b.run_inputs(space.values(u), unit, variant="V0_baseline")
    data = run_SMEW(unit, inp, **kw)

Every factor lives on u in [0, 1): uniform and log-uniform factors map to their range,
"draw" factors to a position in a table of data draws ordered along one axis (soil: first
principal component of the exchanger and pH; porewater: alkalinity), so neighbouring u give
neighbouring states and elementary effects mean something. Morris groups (soil_state,
porewater, climate_water) move together.
"""
from __future__ import annotations

import pathlib

import numpy as np
import pandas as pd
import yaml

from uncertainty.initial_state import smew_initial_state, smew_initial_state_solid
from uncertainty.porewater import co2_from_alkalinity

OM_TO_OC = 2.25            # FG OM/OC ratio of means (vault §2.7.9); SOC% = OM[g/kg] / 10 / 2.25


class ParameterSpace:
    def __init__(self, spec):
        self.spec = spec
        self.name = spec["name"]
        self.ph_method = spec.get("ph_method", "CaCl2")
        self.factors = spec["factors"]
        self.fixed = spec.get("fixed", {})
        self.variants = spec.get("variants", {"V0_baseline": {}})
        self.names = list(self.factors)

    @classmethod
    def load(cls, path):
        """A space file may `extends: <file>` (same directory): its factors, fixed values
        and project block are added to (or override entries of) the base's, and an entry
        set to null is dropped; every other top-level key replaces the base's."""
        path = pathlib.Path(path)
        with open(path) as fh:
            spec = yaml.safe_load(fh)
        base_name = spec.pop("extends", None)
        if base_name is not None:
            base = cls.load(path.parent / base_name).spec
            for key in ("factors", "fixed", "project"):
                if key in spec:
                    merged = dict(base.get(key) or {}, **spec[key])
                    spec[key] = {k: x for k, x in merged.items() if x is not None}  # null drops
            spec = dict(base, **spec)
        return cls(spec)

    def bounds(self, name):
        f = self.factors[name]
        if "ranges" in f:
            return tuple(f["ranges"][self.ph_method])
        return (f.get("lo"), f.get("hi"))

    def value(self, name, u):
        """Map u in [0, 1) to the factor's value (draw factors stay as u)."""
        f = self.factors[name]
        if not 0.0 <= u <= 1.0:
            raise ValueError(f"{name}: u = {u} outside [0, 1]")
        if f["dist"] == "draw":
            return float(u)
        lo, hi = self.bounds(name)
        if f["dist"] == "uniform":
            return lo + u * (hi - lo)
        if f["dist"] == "loguniform":
            return float(np.exp(np.log(lo) + u * (np.log(hi) - np.log(lo))))
        raise ValueError(f"{name}: unknown dist {f['dist']!r}")

    def values(self, u):
        """u: mapping name -> u, or a sequence in self.names order."""
        if not isinstance(u, dict):
            u = dict(zip(self.names, u))
        return {n: self.value(n, u[n]) for n in self.names}

    def midpoint(self):
        return {n: 0.5 for n in self.names}

    def morris_problem(self):
        groups = [self.factors[n].get("group", n) for n in self.names]
        return dict(num_vars=len(self.names), names=list(self.names),
                    bounds=[[0.0, 1.0]] * len(self.names), groups=groups)

    def table(self):
        rows = []
        for n in self.names:
            f = self.factors[n]
            lo, hi = self.bounds(n) if f["dist"] != "draw" else (None, None)
            rows.append(dict(factor=n, category=f["category"], scope=f["scope"], dist=f["dist"],
                             lo=lo, hi=hi, unit=f.get("unit", ""), group=f.get("group", n),
                             source=f.get("source", "")))
        return pd.DataFrame(rows)


def _pc1_order(d):
    """Iterations of one Unit's draws ordered along their first principal component
    (standardised pH and exchanger fractions), signed so that pH increases with u."""
    cec = d["Ca"] + d["Mg"] + d["K"] + d["H_Al"]
    X = np.column_stack([d["pH"], d["Ca"] / cec, d["Mg"] / cec, d["K"] / cec,
                         (d["H_Al"] - d["Al"]) / cec, d["CEC7"]])
    sd = X.std(axis=0)
    Z = (X - X.mean(axis=0)) / np.where(sd > 0, sd, 1.0)
    _, _, vt = np.linalg.svd(Z, full_matrices=False)
    score = Z @ vt[0]
    if np.corrcoef(score, d["pH"])[0, 1] < 0:
        score = -score
    return d["iteration"].to_numpy()[np.argsort(score, kind="stable")]


def som_kwargs(space, v):
    """run_SMEW kwargs for the space's SOM module (spec block `som`; vault note "Soil organic
    matter and respiration" §6). No block, or model "legacy": {} (the k_dec fit to the farm
    CO2, decision 34). model "rothc": som_model + the rothc settings of the block, with the
    factor co2_Cm (if in the space) as the SWLR media complexity factor and the factor
    som_C_input (if in the space) as the plant C input [gC/m2/yr] with IOM="fit" (run_SMEW
    falls back to inverse mode where the input would hold more than the measured SOC)."""
    som = space.spec.get("som") or {}
    model = som.get("model", "legacy")
    if model == "legacy":
        return {}
    if model != "rothc":
        raise ValueError(f"som.model must be 'legacy' or 'rothc', got {model!r}")
    rc = dict(som.get("rothc") or {})
    if "co2_Cm" in v:
        rc["Cm"] = float(v["co2_Cm"])
        rc.setdefault("diffusivity", "SWLR")
    if "som_C_input" in v:
        rc.update(C_input=float(v["som_C_input"]), IOM="fit")
    return dict(som_model="rothc", rothc=rc)


def crop_calendar(crops, fixed, unit, v):
    """The space's `crops` list (fixed block) -> smew.veg_calendar crops for one Unit.

    Each entry: sow, harvest [DOY]; yield_kg_ha = number, {Unit: number}, or the name of
    another fixed entry holding either; harvest_index = number or factor name; dry_matter
    (grain dry-matter fraction, default 0.87); T_v [d] (default 70); optional sow_factor
    (factor added to sow [d]), T_v_factor (factor multiplying T_v), units (only these Units
    grow the crop); N_frac, f_BNF (item 8: N per g above-ground biomass, share fixed)
    are passed through. Full-canopy biomass k_v = yield x dry_matter / HI [g/m2]."""
    if not isinstance(crops, list):
        raise ValueError("fixed.crops must be a list of crop entries (sow, harvest, yield_kg_ha, ...)")
    out = []
    for c in crops:
        if c.get("units") is not None and unit not in c["units"]:
            continue
        y = c["yield_kg_ha"]
        if isinstance(y, str):
            y = fixed[y]
        if isinstance(y, dict):
            y = y[unit]
        hi = c["harvest_index"]
        hi = v[hi] if isinstance(hi, str) else float(hi)
        sow = float(c["sow"]) + (v[c["sow_factor"]] if c.get("sow_factor") else 0.0)
        T_v = float(c.get("T_v", 70.0)) * (v[c["T_v_factor"]] if c.get("T_v_factor") else 1.0)
        cr = dict(sow=sow, harvest=float(c["harvest"]),
                  k_v=float(y) / 10.0 * float(c.get("dry_matter", 0.87)) / hi, T_v=T_v)
        for k in ("N_frac", "f_BNF"):             # item 8 (run_SMEW nitrogen=)
            if k in c:
                cr[k] = float(c[k])
        out.append(cr)
    if not out:
        raise ValueError(f"no crop in the calendar for Unit {unit}")
    return out


class SmewInputBuilder:
    """Turns factor values into (input_data, run_SMEW kwargs) for one Unit.

    soil_draws : HierarchicalBootstrap.draw() of the deployment (all Units incl. the control).
    pw_draws   : ControlPorewater.draw().
    climate    : uncertainty.ClimateForcing of the farm (forcing is rebuilt per climate draw,
                 with the gap-fill errors switched off: they are MC terms, not SA factors).
    base_input : read_input_data(...) dict for the farm (climate rows, PSD, etc.).
    """

    def __init__(self, space, soil_draws, pw_draws, climate, base_input, dt=1 / 144, clay=None):
        self.space, self.climate, self.dt = space, climate, dt
        # clay [%] per Unit from results.soil (InputUncertainty.texture()); used only by
        # som_model="rothc" (run_SMEW reads input_data["clay"]). None = sheet value.
        self.clay = dict(clay or {})
        self.base = dict(base_input)
        self.soil = {u: g.set_index("iteration") for u, g in soil_draws.groupby("unit")}
        self.order = {u: _pc1_order(g) for u, g in soil_draws.groupby("unit")}
        # initial_state "porewater" (default): exchange constants and farm CO2 from the
        # control porewater (decisions 32-34). "solid": solid phase only (RothC spaces).
        self.init_mode = space.spec.get("initial_state", "porewater")
        if self.init_mode not in ("porewater", "solid"):
            raise ValueError(f"initial_state must be 'porewater' or 'solid', got {self.init_mode!r}")
        if self.init_mode == "solid" and not som_kwargs(space, {}):
            raise ValueError("initial_state 'solid' needs a SOM module that predicts soil CO2 "
                             "(spec som.model: rothc)")
        if self.init_mode == "porewater":
            self.pw = pw_draws.reset_index(drop=True)
            self.pw_order = np.argsort(self.pw["Alk"].to_numpy(), kind="stable")
        self._forcing = {}

    @staticmethod
    def _pick(order, u):
        return order[min(int(u * len(order)), len(order) - 1)]

    def forcing(self, v):
        key = tuple(round(v[k], 12) for k in ("rain_mult", "dT", "et0_mult", "tsoil_off"))
        if key not in self._forcing:
            start, end = self.space.spec["n_years_forcing"]
            p = dict(rain_mult=v["rain_mult"], dT=v["dT"], et0_mult=v["et0_mult"],
                     tsoil_off=v["tsoil_off"], dT_fill=0.0, rain_fill_sd=0.0, rain_fill_z=[0.0] * 120)
            if len(self._forcing) > 64:
                self._forcing.clear()
            self._forcing[key] = self.climate.smew_forcing(start, end, dt=self.dt,
                                                           Zr=self.space.fixed["Zr"]["value"], params=p)
        return self._forcing[key]

    def run_inputs(self, v, unit, variant="V0_baseline", control=False, forcing=None):
        """control=True: the counterfactual run of the same Unit and draw, without rock
        (EW v1.3 Eq. 1; Module Eq. 2 treatment effect).
        forcing: a ready forcing (credited MC: cf.smew_forcing(..., params=cf.sample(rng)),
        gap-fill errors included); None builds it from the 4 systematic climate factors in v."""
        sp, fx = self.space, self.space.fixed
        var = sp.variants[variant] or {}
        forcing = self.forcing(v) if forcing is None else forcing
        T_K = float(np.mean(forcing["temp_soil"])) + 273.15
        soil = self.soil[unit].loc[self._pick(self.order[unit], v["soil_draw"])].to_dict()
        ctl_u = sp.spec["control_unit"]
        ctl = self.soil[ctl_u].loc[self._pick(self.order[ctl_u], v["soil_draw"])]
        if self.init_mode == "solid":
            st = smew_initial_state_solid(soil, sp.ph_method, v["rho_bulk"],
                                          cec_fraction=v["cec_fraction"], ph_offset=v["ph_offset"],
                                          table_soil=fx["K_table_group"]["value"])
            ppm = float("nan")
        else:
            pw = self.pw.iloc[self._pick(self.pw_order, v["porewater_draw"])]
            # one farm CO2 (decision 34): control porewater at the control Unit's solution pH
            co2_air, ppm = co2_from_alkalinity(pw["Alk"], ctl["pH"] - v["ph_offset"], T_K)
            st = smew_initial_state(soil, pw, sp.ph_method, T_K, v["rho_bulk"],
                                    cec_fraction=v["cec_fraction"], co2_air=float(co2_air),
                                    ph_offset=v["ph_offset"],
                                    table_soil=fx["K_table_group"]["value"])
        fixed = dict({k: f["value"] for k, f in fx.items() if "value" in f}, **(var.get("fixed") or {}))
        mineral = list(fixed["mineral"])
        diss = [v["diss_f_glass"] if m != "forsterite" else v["diss_f_forsterite"] for m in mineral]
        crops = crop_calendar(fixed["crops"], fixed, unit, v)
        inp = dict(self.base, **st["input_data"])
        inp.update(soil=fixed["soil"], Zr=fixed["Zr"], rho_bulk=v["rho_bulk"],
                   SOC_perc=soil["OM"] / 10.0 / OM_TO_OC, ADD=fixed["ADD"],
                   M_rock_in=0.0 if control else fixed["M_rock_in"], t_app=v["t_app"], mineral=mineral,
                   rock_f_in=np.array(fixed["rock_f_in"]), SSA_in=fixed["SSA_in"],
                   diss_f=np.array(diss), RAI=fixed["RAI"], root_d=fixed["root_d"],
                   Si_in=0.0, CaCO3_in=0.0, MgCO3_in=0.0)
        if unit in self.clay and np.isfinite(self.clay[unit]):
            inp["clay"] = float(self.clay[unit])
        kw = dict(crops=crops, porosity="measured", forcing=forcing, K_CEC=st["K_CEC"],
                  co2_air=st["co2_air"], Ks_mult=v["Ks_mult"], interpolate_frozen=False,
                  dt=self.dt)
        # every run: the baseline secondary set (decision 40), then the variant's own switches
        run = dict(sp.spec.get("baseline_run") or {})
        run.update(var.get("run") or {})
        if "sec_phases" in run:
            run["sec_phases"] = tuple(run["sec_phases"])
        # Table 4 secondary factors -> per-phase multipliers / thresholds, for phases in the set
        phases = set(run.get("sec_phases", ()))
        mult, thr = {}, {}
        for fac, target in (("sec_rate_carbonate", mult), ("sec_rate_clay", mult),
                            ("sec_si_threshold_carbonate", thr)):
            if fac in v:
                for ph in sp.factors[fac].get("applies_to", []):
                    if ph in phases:
                        target[ph] = v[fac]
        if mult:
            run["sec_rate_mult"] = mult
        if thr:
            run["sec_si_threshold"] = thr
        kw.update(run)
        kw.update(som_kwargs(sp, v))
        if sp.spec.get("nitrogen"):              # item 8: light mineral-N budget
            kw["nitrogen"] = dict(sp.spec["nitrogen"])
        meta = dict(unit=unit, variant=variant, control=control, pCO2_ppm=float(ppm), charge_ok=st["charge_ok"],
                    cation_over_alk=st["cation_over_alk"], pH_solution=inp["pH_in"])
        return inp, kw, meta
