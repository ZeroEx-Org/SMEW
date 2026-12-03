# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

SMEW (Soil Model for Enhanced Weathering) is a scientific Python package implementing a dynamic, depth-averaged
ecohydrological and biogeochemical model of enhanced rock weathering (ERW) in the upper soil layer, published in
Bertagni et al., 2025, JAMES (https://doi.org/10.1029/2024MS004224). This is a research codebase, not a service —
there is no server or CLI entrypoint. Work happens through Jupyter notebooks (and the field-data wrapper) that import
the `smew` package and run simulations. Branch `zeroex_dev` extends the published model with opt-in modules
(secondary minerals, RothC soil carbon + soil-CO2 closure, N budget, wet surface / retention / porosity) and an
`uncertainty/` Monte Carlo package. The human documentation is the vault note `SMEW — Complete Guide`.

## Setup and commands

```bash
.venv/bin/python -m pip install -e .               # editable install (uses pyproject.toml)
.venv/bin/python -m pip install -r requirements.txt  # numpy pandas scipy dill matplotlib numba openpyxl pyyaml SALib
jupyter notebook                                   # run notebooks in Examples/
```

There is no build or lint tooling, and no pytest. The regression suite is plain scripts in `tests/`, run with the
repo venv from the repo root, e.g. `cd tests && ../.venv/bin/python freeze_cases.py check` (golden masters of the
benchmark cases, rtol 1e-12) and `.venv/bin/python tests/check_ledger.py` (every element pool closes). Further gates:
`check_cdr`, `check_step`, `check_jacobian`, `check_solver8`, `check_ladder`, `check_psd`, `check_activity`,
`check_rothc`, `check_nitrogen`, `check_wet_surface`, `check_wrc`, `check_porosity`, `check_crops`, `check_forcing`,
and the `uncertainty/` checks. Some (`check_secondary`, `check_ic_al_cap`, `calib*.py`, `probe_*.py`) are local only
(see `tests/.gitignore`). Comparison against experiments is still a visual overlay against `Exp_Data/`;
`Examples/Example.ipynb` remains the canonical notebook smoke test. New features ship behind a flag that defaults
off, so the golden masters stay bit-identical; re-freeze only on a clean tree, in its own commit.

## Package layout

- `smew/` — the numerical model. `smew/__init__.py` re-exports the public API used by notebooks (functions are
  called as `smew.xxx(...)`, not via submodule paths).
- `pyeto/` — vendored evapotranspiration library (Mark Richards, pyeto.readthedocs.io), used internally by
  `smew/hydroclimatic.py` for `ET0`.
- `Examples/` — Jupyter notebooks: `Example.ipynb` (generic simulation walkthrough) plus model-vs-experiment
  comparison notebooks (`Vials_Dietzen`, `Bottles_tePas`, `Mesocosm_Amann`, `Mesocosm_Kelland`) that validate the
  model against the datasets in `Exp_Data/`.
- `Exp_Data/` — digitized experimental data (via WebPlotDigitizer) from the published studies used for
  model-experiment comparison.
- `Projects/` — applied case studies / field-site spreadsheets (e.g. `Vulkaneifel`) that feed the model via the
  wrapper below.
- `wrappers_postprocessing/zeroex_input_data_wrapper.py` — converts real-world field/soil data sheets (sand/silt/clay
  %, etc.) into `smew` model inputs (e.g. `soil_texture_classifier` maps texture % to the `soil` string type used
  throughout `smew`, such as `"loam"`, `"sandy clay loam"`).
- `docs/` — reference PDFs (published papers this model is based on / compared against).
- `uncertainty/` — Monte Carlo wrapper for the Isometric module: input bootstrap from Fabric, observed climate
  forcing, YAML parameter spaces (`uncertainty/spaces/`), runner, launch gate, Morris screening, GP emulator + Sobol.
- `tests/` — regression gates and golden masters (`tests/golden/`); benchmarks `bench_*.py`.

## Model architecture

The model has no single "run" function — a notebook wires together a pipeline of independent stages, each producing
time-series arrays over a shared time vector `t = np.arange(0, t_end, dt)`. Reading `Examples/Example.ipynb` top to
bottom is the fastest way to understand the data flow. In order:

1. **Hydroclimatic forcing** (`hydroclimatic.py`): `smew.temp(...)` generates soil/air temperature, `smew.ET0(...)`
   (wraps `pyeto`) generates reference evapotranspiration, `smew.rain_stoc(...)` / `rain_stoc_season(...)` generate
   stochastic rainfall.
2. **Vegetation** (`vegetation.py`): `smew.veg(...)` produces above-ground biomass `v` over time; `up_act` is used
   later for active nutrient uptake.
3. **Moisture balance** (`moisture.py`): `smew.moisture_balance(rain, Zr, soil, ET0, v, k_v, keyword_wb, s_in, t_end,
   dt, ...)` — a Laio-type (2001) bucket model — returns relative soil moisture `s` plus water fluxes `I, L, T, E, Q,
   Irr` and porosity `n`, all needed downstream. `keyword_wb` toggles constant (0) vs. dynamic (1) soil moisture.
   Opt-in: `wrc=` a van Genuchten/Mualem curve from `retention.py`; `porosity.py` gives soil–rock mixture porosity.
4. **Organic carbon / respiration**: legacy `smew.respiration(...)` (`organic_carbon.py`, `k_dec` fitted to a target
   soil CO2) or opt-in `smew.rothc(...)` (`rothc.py`, RothC-26.3 pools with a selectable soil-gas diffusivity, so soil
   CO2 is predicted). Both return `SOC, r_het, r_aut, D` (rothc also an `info` dict whose `D`/`Z_CO2` go to
   `biogeochem_balance(D_co2=..., Z_CO2=...)`).
5. **Biogeochemistry** (`biogeochem.py`, with `state.py`): `smew.biogeochem_balance(...)` is a loop over a pure
   `step(state, params, now, prev, dt)` on `SoilState`/`SoilParams`/`StepForcing`. Each step does explicit
   bookkeeping of the totals (Ca, Mg, K, Na, Al, Si, Fe, anions, inorganic carbon; NH4/NO3 with `nitrogen=`), then
   an implicit solve of 8 log-unknowns with an analytic Jacobian and a fallback ladder (new guess → carbonate cubic →
   bounded least squares → sub-stepping up to 32×) for carbonate/Al speciation and Gaines–Thomas exchange. It
   returns a `dict` of time series (e.g. `data['pH']`, `data['Alk']`). Keyword switches (all default off and
   bit-identical): `gamma_on`, `sec_phases`/`carb_scheme`/`fe_mode`, `ic_al_cap`, `reapply`, `D_co2`/`Z_CO2`,
   `xi_mode`/`roughness`, `nitrogen`.
   - `keyword_add` toggles background solute-loss replacement (1 = on, 0 = off).
   - Freezing is handled explicitly inside `biogeochem_balance`: a step runs only when `temp_soil > 0`; during frost
     the chemistry is held and output keeps its preallocated zeros (`run_SMEW(interpolate_frozen=True)` fills them
     for plots; use raw output for `cdr`/`ledger`).
6. **Weathering kinetics**: silicate dissolution rates/saturation state and carbonate weathering come from
   `weathering.py` (`sil_Wr`, `sil_Omega`, `carb_W`, `psd_evol`) and `weathering_kinec.py` (`mineral_weathering`,
   `Omega_sil`, `carb_W`) — the latter implements the KINEC v3 kinetics database (current default) and is imported
   directly by `biogeochem.py`. `wet_surface.py` gives the optional pore-based wet share ξ (`xi_mode="pore"`). Mineral properties are looked up by name (e.g.
   `mineral = ["forsterite"]`) alongside per-mineral fraction, particle-diameter classes, and PSD weights.
7. **Initial conditions** (`ic.py`): converts between total concentrations, aqueous concentrations, and CEC-adsorbed
   fractions (`conc_to_f_CEC`, `f_CEC_to_conc`, `total_to_f_CEC_and_conc`, `f_CEC_and_conc_to_K`), site calibration
   (`calibrate_K_CEC`, `K_CEC_charge_balance`), plus dataset-specific IC helpers (`Amann`, `Kelland`). All take `T_K`.
8. **Constants** (`constants.py`): all physical/soil/mineral constants, including `soil_const(soil)` — a lookup by
   soil-texture string (`"sand"`, `"loamy sand"`, `"sandy loam"`, `"loam"`, `"clay loam"`, `"clay"`, ...) for Laio
   et al. (2001) retention-curve parameters, used consistently across `moisture.py`, `biogeochem.py`, and the input
   wrapper's `soil_texture_classifier`.
9. **Accounting** (`ledger.py`, `cdr.py`): `smew.ledger.build/closure` rebuilds every element budget independently
   of the model; `smew.cdr.build/compare` gives the alkalinity budget and CO2 removed (always treated − control).
   `harness.py` holds the output contract checked by the golden masters.
10. **Plotting helpers** (`complementary.py`): `fig_CEC`, `fig_IC`, `mov_avg` for the standard result plots used
   across the example/comparison notebooks.

Hot inner loops (the moisture bucket model, the biogeochemical ODE/implicit-system integration) are JIT-compiled
with `@njit` from `numba` — keep numba-compatible code (no arbitrary Python objects, limited use of dicts/strings)
inside those functions and their `_numba`-suffixed helpers.

## Working conventions

- Units matter and are inconsistent by design across the model (moles vs. micromoles/nanomoles via `conv_mol` /
  `conv_Al`, meters vs. micrometers for particle diameters, mmol_c/100g vs. mol_c for CEC, etc.) — every function
  signature and inline comment documents its expected units; preserve/propagate the same conventions rather than
  normalizing them when editing.
- Multi-mineral / multi-application inputs are passed as parallel arrays/lists (`mineral`, `rock_f_in`, `d_in`,
  `psd_perc_in`, `SSA_in`, `M_rock_in`, `t_app`) — when adding a mineral or amendment, extend all of these in lockstep.
- Soil type is threaded through the codebase as a plain string keyed into `soil_const` — don't introduce a separate
  enum/constant without updating every lookup site.
- License is AGPL-3.0-only; keep the `SPDX-License-Identifier: AGPL-3.0-only` header on new/edited `smew`/`pyeto`
  source files consistent with existing files.
- Every new flux needs a row in `smew/ledger.py` in the same commit; new carried quantities go in `SoilState` and
  the `STATE_*` name lists in `state.py`.
