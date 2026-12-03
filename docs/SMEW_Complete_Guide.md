# SMEW — Complete Guide

### What the model does, why the chemistry is written the way it is, and how to go from a lab report to a CO₂ removal number

**Model:** SMEW (Soil Model for Enhanced Weathering) · Bertagni et al. (2025), *JAMES* · [doi:10.1029/2024MS004224](https://doi.org/10.1029/2024MS004224)
**This edition:** release `Zeroex_v1_release` (ZeroEx v1), which was tested on 2026-12-03. 

> [!NOTE]
> ✅ = reproduced by running the code for this guide. Everything else was read from the source, not executed. Items in §13 marked *by reading* are suspected problems that still need a test.

---

## Contents

| # | Section | What you get |
|---|---|---|
| 0 | [Primer and jargon](#0-primer-and-jargon) | Start here if ERW or soil chemistry is new |
| 1 | [What SMEW is and is not](#1-what-smew-is-and-is-not) | Scope and assumptions |
| 2 | [Install, run, test](#2-install-run-test) | The venv and the smoke test |
| 3 | [The mental model](#3-the-mental-model) | Pipeline of stages; state, parameters and `step()` |
| 4 | [Code reference](#4-code-reference) | Every module, function and class |
| 5 | [The chemistry](#5-the-chemistry) | Carbonate system, exchange, Al, Fe, alkalinity, activities, solver |
| 6 | [The kinetics](#6-the-kinetics) | Rate law, saturation, minerals that run, surface area, secondary minerals |
| 7 | [Reading the output](#7-reading-the-output) | Keys, units, sanity checks |
| 8 | [CO₂ removal accounting](#8-co₂-removal-accounting) | `smew.cdr` |
| 9 | [Worked example: lab report → CDR](#9-worked-example-lab-report--cdr) ✅ | Parsing inputs, running, computing CDR |
| 12 | [Troubleshooting](#12-troubleshooting) | Errors and what they mean |
| 13 | [Caveats and limitations](#13-caveats-and-limitations) | Simplifications, probable bugs, dead code |
| 14 | [Running SMEW without the wrapper](#14-running-smew-without-the-wrapper-) | The pipeline as one runnable script |

---

## 0. Primer and jargon

**Enhanced rock weathering (ERW)** spreads crushed silicate rock on farmland. The rock dissolves in soil water, and that reaction turns CO₂ into dissolved bicarbonate. For forsterite (magnesium olivine):

```
Mg₂SiO₄ + 4 CO₂ + 4 H₂O  →  2 Mg²⁺ + 4 HCO₃⁻ + H₄SiO₄
```

The carbon is removed only once that bicarbonate **leaves the soil in drainage** and reaches rivers and the ocean. Most of what SMEW does is follow the cations and the bicarbonate between the rock and the bottom of the soil layer, and count what is lost on the way.

ERW is a three-way balance:

1. **Biology** (roots and microbes) breathes CO₂ into soil air. CO₂ makes carbonic acid, which attacks the rock.
2. **The rock** dissolves, consumes acid and raises pH, which slows its own dissolution.
3. **Water** flushes the products away, which lets dissolution continue and exports the alkalinity.

| Term | Plain meaning | Why it matters here |
|---|---|---|
| **Alkalinity (Alk)** | The water's capacity to neutralise acid. In soil water it is mostly HCO₃⁻. A bookkeeping quantity (a charge balance), not a substance. | The CDR signal: one equivalent of exported alkalinity ≈ one mole of CO₂ held as bicarbonate. |
| **Equivalent (eq, mol_c)** | A mole of charge. 1 mol Ca²⁺ = 2 eq. | Alkalinity and exchange capacity are counted in charge. |
| **DIC** | Dissolved inorganic carbon: CO₂(aq) + HCO₃⁻ + CO₃²⁻. | The carbon pool in the water. |
| **pCO₂** | CO₂ content of the soil air. Typically 10–100× the atmosphere. | The acid supply. |
| **Saturation state Ω, saturation index SI** | Ω compares the water with equilibrium for a mineral. Ω < 1: dissolves. Ω > 1: can precipitate. SI = log₁₀ Ω. | The brake on dissolution and the trigger for new minerals. |
| **Primary / secondary mineral** | Primary: in the rock as applied; it dissolves. Secondary: forms in the soil from what was released (clays, oxides, carbonates). | Secondary minerals take up cations or carbon that would otherwise be exported. |
| **CEC, exchanger** | Clay and organic matter carry negative charge and hold cations (Ca, Mg, K, Na, Al, H) that swap with the water. CEC = how many charges the soil can hold. | A buffer: released cations first displace H and Al on the exchanger, so export is delayed. |
| **Base saturation** | Share of the CEC holding Ca, Mg, K, Na. | Rises under ERW (the "liming effect"). |
| **Gaines–Thomas** | One convention for writing the exchanger–water equilibrium, in charge fractions. | The one SMEW uses. |
| **Activity, γ, ionic strength** | In salty water ions behave as if less concentrated. Activity = γ × concentration; γ depends on ionic strength (total dissolved charge). | Thermodynamic constants are defined on activities. Optional in SMEW (`gamma_on`). |
| **TST rate law** | Transition-state theory: rate = constant × pH term × (1 − Ω term). | The form of every dissolution rate. |
| **Arrhenius** | Rates rise with temperature as exp(−E/RT). | Why warm sites weather faster. |
| **SSA, BET** | Specific surface area [m²/g]. BET is the gas-adsorption measurement of it. | Dissolution is a surface reaction: flux = rate × area. |
| **PSD** | Particle size distribution. | Fine grains dissolve first; the powder coarsens with time. |
| **ET₀** | Reference evapotranspiration: water demand of a standard grass surface. | Drives evaporation and transpiration. |
| **Leaching / drainage (L)** | Water leaving the bottom of the soil layer. | The export term. |
| **Counterfactual / control** | The same soil without rock. | CDR is always treated minus control. |
| **Forcing** | The time series that drive the model from outside (rain, temperature, ET₀). | Computed before the chemistry and never changed by it. |
| **RothC** | A standard soil-carbon model: organic matter split into boxes (fresh litter, resistant litter, microbes, humus, inert) that decay at different speeds. | Turns measured SOC, clay and plant input into microbial (R_h) and root (R_a) respiration. |
| **Soil-gas diffusivity D, CO₂ closure** | How easily CO₂ moves through the air-filled pores to the surface. Soil CO₂ ≈ air CO₂ + production × depth ÷ D. | Wet or poorly structured soil traps CO₂, raising pCO₂ and acid supply. |
| **Retention curve, van Genuchten** | How tightly soil holds water at each wetness (suction ψ). van Genuchten is the standard formula. | Says which pores are water-filled, hence which grains are wet. |
| **Wet surface ξ, mixing α** | Share of the rock surface touching water; α says how well the powder is mixed into the soil pores (1 = perfectly). | Only wet surface dissolves. |
| **Nitrification** | Microbes turn ammonium (NH₄⁺) into nitrate (NO₃⁻), releasing two H⁺ per N. | A strong acid that consumes alkalinity the rock produced. |

---

## 1. What SMEW is and is not

SMEW is a **depth-averaged, dynamic** model of the topsoil:

- **One box** of depth `Zr` (usually 0.3 m). One pH, one soil moisture, no profile.
- **Time-stepping** at 10 minutes by default, so it resolves single rain events.
- **Hydrology and plants** are simulated (bucket water balance, logistic biomass).
- **Chemistry** is solved at every step: carbonate system, aluminium hydrolysis, cation exchange, mineral dissolution and (optionally) secondary minerals.

| SMEW is not | Use instead |
|---|---|
| A reactive-transport model (no vertical or lateral transport) | MIN3P |
| A general speciation code (fixed species list; no S or P chemistry, N only as an optional NH₄/NO₃ budget; no ion pairs) | PHREEQC |
| A catchment model (1 m² of topsoil; nothing below `Zr`) | River/ocean loss modules |

What has changed since the initial version:

- The core was rebuilt (**Foundations**): explicit state objects, a pure `step()`, an 8-unknown solver with analytic Jacobian and fallback ladder, activity coefficients, a mass-balance ledger and a regression suite, against which this release was tested.
- **Secondary minerals** exist (Al, Si, Fe phases and carbonates), all opt-in.
- **Iron** is tracked (three modes).
- **CDR is computed by the package** (`smew.cdr`), no longer by hand.
- **Field workflow**: observed weather, crop calendars, measured porosity, exchange constants calibrated on site porewater, a second rock application.
- **Soil CO₂ can be computed**: RothC pools + a soil-CO₂ closure, started from soil data only (no porewater).
- **N budget**: NH₄/NO₃ with nitrification acidity in the alkalinity and CDR terms.
- **Wet surface, retention curve, porosity**: pore-based ξ with mixing α, a van Genuchten water balance, soil–rock porosity. Built and tested, kept off (they did not reduce the need for `diss_f`). Implemented based on the idea of Anand, S. K., Bertagni, M., Aburto, F., & Calabrese, S. (2026). Soil structure and mixing controls on water-rock contact: Implications for Enhanced weathering. Water Resources Research, 62, e2025WR041479. https://doi.org/10.1029/2025WR041479
- `biogeochem2psd.py` was deleted; the frozen-Al Ω bug and the wrapper's forced `v_in = 0` are fixed.

**Every new feature defaults to off**, and with defaults the published benchmark results are reproduced bit for bit.

---

## 2. Install, run, test

```bash
git clone -b Zeroex_v1_release https://github.com/ZeroEx-Org/SMEW.git SMEW && cd SMEW
python -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip install -e .
```

- **Smoke test:** `Examples_v_release/Example.ipynb`, or `smew.harness.example_run()` for the same pipeline without a notebook.
- **Runtime** ✅: about 6 s per simulated year at 10-minute steps with defaults (two 5-year runs took 57 s). With nine secondary phases on, a treated + control pair of 2 years takes 70–130 s.

## 3. The mental model

### 3.1 A pipeline of stages on one time vector

There is no single `run()` in the package. A notebook (or `run_SMEW`) chains stages; each returns arrays on `t = np.arange(0, t_end, dt)`.

```
1 FORCING        temp · ET0 · rain_stoc      or  forcing_obs (observed weather)
2 VEGETATION     veg                          or  veg_calendar (crops)
3 WATER          moisture_balance (wrc=Laio | van Genuchten) → s, I, L, T, E, Q, n
4 RESPIRATION    respiration (legacy)  or  rothc   → SOC, r_het, r_aut, D
5 INITIAL STATE  f_CEC_to_conc / conc_to_f_CEC / calibrate_K_CEC / K_CEC_charge_balance
6 CHEMISTRY      biogeochem_balance           → data{}
7 ACCOUNTING     ledger.build · cdr.build · cdr.compare
```

The flow is **one-way**. Stages 1–4 are finished before the chemistry starts, so chemistry cannot change water, plants or respiration. The benefit: compute stages 1–4 once and reuse them for a treated run and its control.

### 3.2 Inside the chemistry: state, parameters, forcing, step

| Object (`smew/state.py`) | Holds | Changes? |
|---|---|---|
| `SoilParams` | Every constant of the run: geometry, CEC, exchange constants, mineral stoichiometry, switches | Resolved once (two documented exceptions, §13) |
| `StepForcing` | One step's drivers: `s`, `v`, `I`, `L`, `T`, respiration, temperature and the temperature-dependent constants | New each step |
| `SoilState` | Everything carried forward: totals, concentrations, exchanger fractions, rock mass and grain sizes, secondary solids | Advanced by `step()` |

`step(state, params, now, prev, dt)` returns a **new** state and leaves its input untouched ("pure"). `biogeochem_balance` is a loop over `step()` that also handles freezing and stores the output.

Each step does two things:

1. **Explicit bookkeeping** (forward Euler): new total = old total + (inputs + weathering − drainage − plant uptake) × dt, for Ca, Mg, K, Na, Al, Si, Fe, anions and inorganic carbon.
2. **Implicit equilibrium**: given those totals, solve how each element splits between water and exchanger, how carbon splits between CO₂, HCO₃⁻ and CO₃²⁻, and what pH results.

Then it evaluates the rates (silicates, carbonates, secondary minerals) that the *next* step will use.

> **Rule for new processes:** new carried quantities go in `SoilState` (and the `STATE_*` name lists), constants in `SoilParams`, physics in `step()`, behind a flag that defaults off, with a ledger row in the same commit.

---

## 4. Code reference

Functions are called as `smew.xxx(...)` unless a submodule is named. Units are deliberately mixed; each function's own convention is given.

**Two scaling factors appear everywhere:** `conv_mol` (1e6: the model works in µmol) and `conv_Al` (1e3 on top: Al is in nmol). "mol-conv" below means mol × `conv_mol`. They must be identical in every call of one run; nothing checks this.

### 4.1 `hydroclimatic.py` — weather

| Function | Purpose and logic | Key units |
|---|---|---|
| `temp(latitude, temp_av, temp_ampl_yr, temp_ampl_d, Zr, t_end, dt, day1)` → `temp_air, temp_soil, temp_min, temp_max` | Air: annual sine wave. Soil: the same wave damped and delayed with depth (analytic heat-conduction solution, averaged over 0–`Zr`). Latitude only sets the hemisphere (peak on day 200 north, day 20 south). | °C. `temp_ampl_yr` is a half-amplitude; `temp_ampl_d` is the full daily range. |
| `ET0(latitude, altitude, temp_air, temp_soil, temp_min, temp_max, wind, albedo, Zr, coastal, t_end, dt, day1)` | FAO-56 Penman–Monteith (energy available for evaporation plus a wind term) via the vendored `pyeto`. Humidity is taken from Tmin and solar radiation from the daily temperature range. | Latitude in **radians**; wind array [m/s]; returns m/d. |
| `rain_stoc(lamda, alfa, t_end, dt, seed=None)` | Random storms (marked Poisson process): storm frequency `lamda` [1/d], mean depth `alfa` [m]. Mean annual rain = λ·α·365. | Returns **m per step** (a depth, not a rate). |
| `rain_stoc_season(lamda, alfa, t_end, dt, day1, seed=None)` | Same with 12 monthly (Jan–Dec) values, rotated to the start month. Whole years only. | As above. |
| `soil_temp_obs(temp_air_d, Zr, ...)` | Soil temperature from a measured daily air series (numerical 1-D heat conduction, same damping as `temp`). | °C, daily. |
| `ET0_obs(latitude, altitude, doy, temp_min_d, temp_max_d, rh_min_d, rh_max_d, sol_rad_d, wind_d=2.0, ...)` | Daily FAO-56 ET₀ from station data; uses measured humidity/radiation when given. | m/d. |
| `forcing_obs(latitude, altitude, Zr, dt, doy, temp_min_d, temp_max_d, rain, ..., temp_soil_offset=0.0)` | Builds the whole forcing set from observations, on the model grid. Replaces `temp` + `ET0` + `rain_stoc_season`. | Rain per step or daily totals. |

`stoch_lambda_alpha.stoch_lambda_alpha(csv_path, ...)` fits the monthly `lamda` (share of rain days) and `alfa` (mean depth on rain days) from a station CSV.

### 4.2 `vegetation.py` — plants

| Function | Purpose and logic |
|---|---|
| `veg(v_in, T_v, k_v, t0_v, temp_soil, dt, *, t_harvest=(), v_harvest=0.0)` → `v` [g/m²] | Logistic growth toward carrying capacity `k_v` with time scale `T_v`. Optional yearly harvest cuts biomass to `v_harvest`. **`v = 0` stays 0 forever** (it is a fixed point), so seed with `v_in > 0`. |
| `veg_calendar(crops, day1, t_end, dt)` → `(v, k_v)` arrays | Crop rotation: a list of `{sow, harvest (day of year), k_v, T_v, v0_frac}`. Bare soil between crops. Pass the returned `k_v` **array** to the water, respiration and chemistry stages. |
| `up_act(...)` | Called inside the chemistry. Plant demand = tissue content × growth. Supply first by **passive uptake** (ions carried in with transpired water); if short, **active uptake** by roots, limited by diffusion to the root surface. Only Ca, Mg, K, Si. |

`v/k_v` (0 = bare, 1 = full cover) drives transpiration, root respiration and uptake. Tissue contents default to Kelland et al. (2020) sorghum; `plant_f` overrides them with measured values.

### 4.3 `moisture.py` — water balance

`moisture_balance(rain, Zr, soil, ET0, v, k_v, keyword_wb, s_in, t_end, dt, temp_soil=..., freeze_on=False, n_in=-1.0, Ks_mult=1.0, wrc=...)` → `s, s_w, s_i, I, L, T, E, Q, Irr, n`

A **bucket model** after Laio et al. (2001): the soil is one store of capacity `n·Zr` (porosity × depth); `s` is its relative filling (0–1).

- **Evaporation E**: zero below the hygroscopic point `s_h`, rising to a maximum of 0.5·ET₀·(1 − cover).
- **Transpiration T**: zero below the wilting point `s_w`, rising to ET₀·cover at the stress point `s_i`.
- **Leakage L** = `K_s·s^(3+2b)`. Strongly non-linear: most drainage (hence most alkalinity export) happens on a few wet days.
- **Runoff Q**: whatever would push `s` above 0.98. Infiltration `I = rain − Q`.

Switches: `keyword_wb` (1 dynamic, 0 constant moisture for lab experiments); `freeze_on` (stop E, T, L while soil is below 0 °C); `n_in` (measured porosity); `Ks_mult` (uncertainty factor on conductivity); `wrc` (from `retention.wrc_vg`: van Genuchten curve with Mualem conductivity, thresholds `s_h, s_w, s_i` from Laio 2001 suctions −10/−3/−0.03 MPa). Texture parameters come from `soil_const(soil)`. `E, T, L` are m/d; `rain, I, Q` are m per step; `Irr` is always zero.

| Helper module (item 1, opt-in) | Purpose |
|---|---|
| `smew.retention` | Carsel & Parrish (1988) van Genuchten table per texture; pore-size distribution from the curve (`pore_model_class`, `pore_model_vg`, `zeta_w` = largest water-filled pore); `wrc_vg` for `moisture_balance` |
| `smew.porosity` | Porosity of the soil–rock mixture when the powder fills pores in a mixing depth `z_mix` (`porosity_path`, `pore_model_filled`). Static: applied at `t_app`, not updated as rock dissolves |

The van Genuchten option did not fit the Amann leachate better than Laio (RMSE 0.55 vs 0.47), so Laio stays the default.

### 4.4 `organic_carbon.py`, `rothc.py` — soil CO₂ source

**Legacy (default).** `respiration(ADD, SOC_in, CO2_air_in, ratio_aut_het, soil, s, v, k_v, Zr, temp_soil, dt, conv_mol, tau_OC=None, n_in=None)` → `SOC, r_het, r_aut, D`

- One organic-carbon pool decays first-order: `DEC = k_dec·f_T·f_s·SOC`. 70 % is respired as CO₂ (`r_het`, microbes); root respiration `r_aut = ratio·r_het·v/k_v`.
- `f_s` is a moisture factor (dry and waterlogged soil both slow microbes). `f_T = temp/mean(temp)` (see §13).
- **`k_dec` is not an input.** It is found by root-search so that the run-mean soil-air CO₂ equals `CO2_air_in` (default 10× atmosphere), unless `tau_OC` is given. So soil CO₂ is effectively *prescribed*, and SOC cancels out.
- `D`: CO₂ diffusivity in soil air (Millington–Quirk): gas moves only through air-filled pores, so wet soil traps CO₂.

**RothC (opt-in, item 7).** `rothc(SOC_in, clay, temp_soil, s, v, k_v, Zr, soil, dt, conv_mol, *, C_input=None, IOM=None, b_min=0.2, temp_fn="rothc", diffusivity="MQ1961", Cm=2.1, co2_profile=None, ...)` → `SOC, r_het, r_aut, D, info`

- Five pools (DPM, RPM, BIO, HUM, IOM) decay at RothC-26.3 rates scaled by temperature `a(T)`, moisture (floored at `b_min`) and crop cover. Clay sets how much decay is respired versus kept.
- **Start:** pools in equilibrium with measured SOC. `C_input` [gC/m²/yr] given → `IOM="fit"` makes input and SOC agree; `C_input=None` → inverse mode, the input that holds SOC steady. The bare `smew.rothc` defaults to inverse mode; only the wrapper's `run_SMEW` adds the soybean + maize placeholder input by default (§4.11).
- **Soil CO₂ is now predicted**, not fitted: production ÷ diffusivity. `diffusivity` ∈ `D_MODELS` = `MQ1961` (default), `SWLR` (Moldrup 2013, structure factor `Cm`), `WLR_Marshall`, `Penman1940`. `co2_profile` places production in depth (SOC e-folding, root β, share below `Zr`) and returns the closure depth `info["Z_CO2"]`.
- `info` carries pools, per-step input, R_h/R_a/R_s per year and the input used. `brook_pco2(aet_mm)` and `pco2_vs_brook` compare the result with Brook et al. (1983).

> [!NOTE]
> **What the field checks showed**
> With MQ1961 soil CO₂ comes out several-fold too high (FG ≈ 3× Brook; NEON LAJA wet days 4–16×); low diffusivity structure (SWLR, `Cm` 0.3–1.0) and `b_min` 0.2 bring FG near Brook and fit NEON LAJA measured soil CO₂.

### 4.5 `ic.py` — initial state

The model needs a starting state in which water and exchanger are in equilibrium. Give one side; the helper derives the other. All take `T_K` (pass `temp_soil[0] + 273.15`).

| Function | You have → you get |
|---|---|
| `f_CEC_to_conc(f_CEC_in, pH_in, soil, conv_mol, conv_Al, T_K, K_CEC=None)` | Exchanger fractions (soil test) → water concentrations |
| `conc_to_f_CEC(conc_in, pH_in, soil, ...)` | Water concentrations (porewater) → exchanger fractions |
| `total_to_f_CEC_and_conc(total_in, pH_in, f_acid, s, soil, n, Zr, CEC_tot, ...)` | Total pools → both |
| `f_CEC_and_conc_to_K(f_CEC_in, conc_in, pH_in, soil, ...)` | Both measured → the five exchange constants they imply |
| `calibrate_K_CEC(f_CEC_in, conc_in, pH_in, table_soil, ...)` | Both measured → site constants, with table fallback for missing cations; fills `f_Na` from porewater Na |
| `K_CEC_charge_balance(f_CEC_in, pH_in, cation_eq, table_soil, conv_mol)` | Soil test only (no porewater) → table selectivities plus a `K_Ca_H` set so the implied water carries the t0 alkalinity at the predicted soil CO₂ (RothC path) |
| `Amann(...)`, `Kelland(...)` | Recipes for those two benchmark datasets only |

`f_CEC_in` is always `[f_Ca, f_Mg, f_K, f_Na, f_Al, f_H]` and must sum to 1. The check is in the wrapper and notebooks, not in `smew`.

### 4.6 `constants.py` — lookups

| Function | Returns |
|---|---|
| `soil_const(soil)` | `s_h, s_w, s_i, b, K_s [m/d], n` for 12 texture names (Laio et al. 2001) |
| `K_GT_CEC(soil, conv_mol)` | Exchange constants `[K_Ca_Mg, K_Ca_K, K_Ca_Na, K_Ca_Al, K_Ca_H]` for three texture groups (de Vries & Posch 2003, Dutch soils). **Accepts only 9 names** (§12) |
| `min_const(mineral, conv_mol)` | Molar mass and stoichiometry `[Ca, Mg, K, Na, Al, Si, Fe]` per formula unit |
| `K_C(T_K, conv_mol)` | Carbonate constants `k1, k2, k_w` and Henry partition `k_H`, temperature-dependent |
| `K_Al(conv_mol, T_K=None)` | Al hydrolysis constants; temperature-dependent when `T_K` is given (phreeqc.dat) |
| `carb_weath_const(conv_mol, T_K=None, mg_phase="magnesite")` | Legacy carbonate solubility and rate constants |
| `sec_phase`, `sec_log_K`, `sec_k`, `sec_k_ppt`, `sec_k_age`, `Fe3_free_fraction`, `log_K_AlOH3` | Secondary-phase table and its accessors (§6.5) |
| `CO2_atm`, `D_0`, `Dw_0`, `MM`, `plant_nutr_f` | Atmospheric CO₂ (412 ppm), diffusivities, molar masses, default tissue contents |

### 4.7 `weathering_kinec.py`, `weathering.py` — rock

| Function | Purpose |
|---|---|
| `weathering_kinec.mineral_weathering(mineral, Tk, Omega, H, Al, conv_mol, conv_Al)` | Dissolution rate per unit surface [mol-conv/m²/d] (§6.1) |
| `weathering_kinec.Omega_sil(mineral, Ca, Mg, K, Na, Si, H, Al, Fe, K_sp, ...)` | Saturation state of a primary mineral, capped at 1 (§6.2) |
| `psd_evol(...)` | Roughness, SSA, mass distribution and total surface area from current grain diameters (§6.4) |
| `carb_W(...)` | Legacy calcite/magnesite dissolution and precipitation (§6.5) |
| `sil_Wr`, `sil_Omega` | Old rate law and Ω. Exported but not used by the model |
| `smew.wet_surface` (item 1) | `pore_of_grain`, `wet_classes`, `wet_share`, `xi_curve`: which size classes sit in water-filled pores for a mixing α, and the wet share ξ of the surface |

### 4.8 `activity.py` — activity coefficients

| Function | Purpose |
|---|---|
| `ionic_strength(...)` | μ = ½Σc·z² [mol/L] |
| `dh_coeffs(T_K)` | Debye–Hückel A and B at temperature |
| `gammas(mu, T_K)` | γ for 16 species (extended Debye–Hückel, phreeqc.dat ion sizes); neutral species get 1 |
| `gamma_ion(mu, T_K, z, a0, b0=0)` | Same law for ions outside the table (Fe) |
| `effective_constants(g, ...)` | Folds γ into the equilibrium constants, so the solver keeps working in concentrations |
| `exchange_to_thermodynamic(...)` | Converts the concentration-based exchange constants once, at a reference ionic strength (`MU_REF_CEC = 5e-3`) |

### 4.9 `biogeochem.py` — the core

`biogeochem_balance(n, s, L, T, I, v, k_v, RAI, root_d, Zr, r_het, r_aut, D, temp_soil, pH_in, conc_in, f_CEC_in, K_CEC, CEC_tot, Si_in, CaCO3_in, MgCO3_in, M_rock_in, t_app, mineral, rock_f_in, d_in, psd_perc_in, SSA_in, diss_f, dt, conv_Al, conv_mol, keyword_add, **switches)` → `data` (dict of time series)

Positional inputs worth care:

| Argument | Unit | Note |
|---|---|---|
| `CEC_tot` | mol_c-conv/m² | From the lab: `CEC[mmol_c/100 g]·1e-5·ρ_bulk[g/m³]·Zr·conv_mol` |
| `M_rock_in` | g/m² | 1 t/ha = 100 g/m² |
| `mineral, rock_f_in` | names, mass fractions | Parallel arrays. Fractions may sum to < 1; the rest is inert |
| `d_in, psd_perc_in` | m, fractions summing to 1 | Parallel arrays; diameters must be unique |
| `SSA_in` | m²/g | Measured BET, or `np.nan` to estimate from grain size |
| `diss_f` | – | Multiplier on the dissolution rate, scalar or one per mineral. A calibration factor, not physics |
| `keyword_add` | 0/1 | 1 = add a constant input that replaces the background loss of solutes (keeps the no-rock soil steady). 0 = let the soil deplete |

Keyword switches (all default to the legacy behaviour):

| Switch | Default | Meaning |
|---|---|---|
| `gamma_on`, `gamma_picard`, `mu_ref_CEC` | False, 0, 5e-3 | Activity coefficients; extra iterations so γ matches the step's own answer; ionic strength at which the exchange constants were measured |
| `pH_method` | `"solution"` | What the input pH was measured in: `"solution"`/`"CaCl2"` (no offset) or `"H2O"` (−0.5) |
| `ic_al_cap`, `ic_al_hold` | None, `"totals"` | Cap initial dissolved Al at the solubility of `"Al(OH)3(a)"` or `"gibbsite"`; what to keep fixed while doing so (`"totals"`, `"solution"`, `"K_Ca_Al"`) |
| `sec_phases`, `sec_A_seed`, `sec_M0` | (), None, None | Secondary minerals to allow, their seed surface [m²/m³ soil], initial amounts |
| `sec_rate_mult`, `sec_si_threshold` | None | Per-phase rate multiplier; SI a carbonate must exceed before it precipitates (Isometric Table 4 uncertainty factors) |
| `fe_mode` | `"tracer"` | Iron: counted only / `"oxic"` (Fe(III), precipitates) / `"reduced"` (Fe²⁺, counts as alkalinity) |
| `carb_scheme`, `mg_phase` | `"legacy"`, `"magnesite"` | Carbonates by the old empirical law, or `"sec"` = through the secondary-mineral machinery; which Mg carbonate the legacy law uses |
| `reapply` | None | `(day, g/m²)`: a second application of the same feedstock |
| `plant_f` | None | Measured tissue contents `[Ca, Mg, K, Si]` g/g dry biomass |
| `D_co2`, `Z_CO2` | None | Per-step soil-gas diffusivity [m²/d] and closure depth [m] from `rothc`. Without them the core recomputes D (MQ1961) and uses `Zr/2`, ignoring the `D` argument |
| `xi_mode`, `mix_alpha`, `mix_form`, `pore_model` | `"linear"`, 1.0, `"geometric"`, None | Wet share: `"linear"` ξ = s (legacy), `"one"` ξ = 1, `"pore"` from the pore model and mixing α |
| `roughness`, `lambda0` | `"b20"`, None | Surface roughness: Beerling 2020 `λ ∝ d^0.35`, or `"const"` λ = `lambda0` (CarbonPlan 2026) |
| `nitrogen` | None | Dict switching on the N budget: `CN`, `k_nit`, `Q10`, deposition `dep_NH4_kgha_yr`/`dep_NO3_kgha_yr` (default 2.5/1.6), `NH4_0_kgha`, `NO3_0_kgha`, `N_up_frac` |
| `max_substeps` | 32 | How far a difficult step may be subdivided (arithmetic errors in the solve now also go down this ladder) |

Internal functions, by role:

| Role | Functions |
|---|---|
| Set-up | `_resolve_params` (validates switches, builds `SoilParams`), `_forcing`, `_validate_psd`, `_initial_state`, `_cap_initial_al` |
| Solver | `_biogeochem_equations_numba` (16 reference equations), `_expand_8_numba`, `_biogeochem_equations_8log_numba`, `_jacobian_8log_numba`, `_residual_scale`, `_H_charge_balance` (pH from a cubic, for rain and as a starting guess) |
| One step | `_step_once` (explicit totals → solve → rates), `step` (adds sub-stepping, γ iterations, error raising), `_lerp_forcing` |
| Nitrogen | `_nitrogen_params`, `_nitrogen_fluxes` |
| Secondary minerals | `_secondary`, `_sec_extent` (limiter for two-element phases), `_sec_extent_carb`, `_carb_closed_H` (limiter for carbonates) |
| Rock | `_fresh_block`, `_block_widths`, `_reapply`, `_fe2_for_omega`, `_gammas_for` |

### 4.10 `cdr.py`, `ledger.py`, `harness.py`, `phreeqc_verifier.py`, `complementary.py`

| Module | Functions | Purpose |
|---|---|---|
| `smew.cdr` | `build(data, eta=1.0)`, `compare(treated, control)`, `report(c, label)` | The alkalinity budget and the CO₂ number (§8) |
| `smew.ledger` | `build(data, water=None, oc=None)`, `closure(led)`, `failures`, `passed`, `report`, `self_test`, `executed_steps(temp_soil)` | Rebuilds every source and sink per element **independently of the model** and checks in − out = Δstorage to 1e-12 per step |
| `smew.harness` | `example_run(...)`, `collect`, `save`, `load`, `compare`, `verify_contract`; lists `SCHEMA_*`, `CONTRACT` | The output contract (107 names) and the golden-master machinery |
| `smew.phreeqc_verifier` | `Verifier`, `composition_from_run`, `run_check`, `run_sweep`, `run_bench` | Optional cross-check of one time step against PHREEQC, in three layers (carbonate, + Al, + exchange). Informational |
| `smew.complementary` | `fig_CEC`, `fig_IC`, `mov_avg` | Standard plots and a moving average |

### 4.11 `wrappers_postprocessing/` — field data

| Function | Purpose |
|---|---|
| `read_input_data(project_name, value_col, input_file_name=None)` | Reads the data sheet `input_file_name` (default `Projects/<name>/Data_Sheet_<name>.xlsx`; in this release start from `Templates/SMEW_input_template.xlsx`); `value_col` picks the site column. Converts µm → m and mineral % → fraction. If `texture` is empty, classifies it from sand and clay |
| `soil_texture_classifier(sand, clay)` | USDA texture name from percentages |
| `yaml_input.read_input_yaml(path)` | The same input dict from a YAML site file (`Templates/SMEW_input_template.yaml`), plus its `options:` block for `run_SMEW` |
| `run_SMEW(project_name, input_data, ...)` | The whole pipeline (§9). Returns `data` plus `t, rain, ET0, v, s_filtered` |
| `create_plots(project_name, model_results, value_col=None, out_dir=None, title_suffix=None)` | Nine-panel figure `out.png` plus three panel exports. Default `out_dir` overwrites the tracked figures |
| v2: `run_batch(project_name, value_col, scenarios, mode='grid', seed=None, ...)`, `build_scenarios`, `load_run`, `load_batch`, `BatchResult` | Runs one sheet over a grid of inputs (dose, SSA, ...) with identical rainfall; one output per run and a summary table |

`run_SMEW` keywords:

| Keyword | Default | Meaning |
|---|---|---|
| `interpolate_frozen` | True | Fill 13 series across frozen steps for plotting. **Use False for `cdr`/`ledger`** |
| `seed` | None | Seed of the stochastic rain; set it for reproducible runs |
| `freeze_on` | False | Stop water fluxes while frozen |
| `rain` | None | Your own rain series [m/step] |
| `forcing` | None | Observed forcing dict (replaces the Climatic and Rain sheets); the builder for it is not part of this release |
| `crops` | None | Crop calendar for `veg_calendar` (replaces the Plant-sheet growth rows) |
| `porosity` | None | `"measured"` = 1 − ρ_bulk/ρ_s, or a number |
| `K_CEC` | None | Site exchange constants (from `calibrate_K_CEC`) |
| `co2_air` | None | Target soil-air CO₂ (default 10× atmosphere) |
| `keyword_add`, `Ks_mult`, `dt`, `max_substeps` | 1, 1.0, 10 min, 32 | As in the core |
| `sec_phases`, `fe_mode`, `carb_scheme`, `sec_A_seed`, `sec_rate_mult`, `sec_si_threshold` | off | Passed to the core |
| `som_model`, `rothc` | `"legacy"`, None | `"rothc"` runs `smew.rothc` (needs a `clay` row or `rothc={"clay": …}`); `rothc={...}` passes its keywords. Default `IOM="fit"` with a soybean + maize plant C input (630 gC/m²/yr, `smew.C_INPUT_SOY_MAIZE`), falling back to inverse mode. This input is a literature placeholder, not a site value: replace it with `rothc={"C_input": <site value>}`, or turn it off with `rothc={"IOM": None}` (inverse mode, the input that holds the measured SOC steady). Prints soil CO₂ vs Brook |
| `K_CEC={"method": "charge_balance", ...}` | – | RothC path without porewater: `K_CEC_charge_balance` |
| `wrc`, `vg_params`, `wrc_psi` | `"laio"` | Water balance on the van Genuchten curve |
| `xi_mode`, `mix_alpha`, `mix_form`, `pore_model`, `roughness`, `lambda0` | legacy | Wet surface; with `"pore"` and no `pore_model` the texture's van Genuchten curve is used |
| `porosity_mix`, `z_mix`, `pore_update` | None | Soil–rock mixture porosity |
| `nitrogen` | None | N budget, as in the core |

Fixed inside `run_SMEW`: `s_in = 0.5`, wind 1 m/s, `ratio_aut_het = 1`, `conv_mol = 1e6`, `conv_Al = 1e3`, dynamic moisture. It also applies the Al cap by default (`ic_al_cap = "Al(OH)3(a)"`, `ic_al_hold = "K_Ca_Al"`), unlike the bare library.

## 5. The chemistry

### 5.1 Carbonate system

```
CO₂(soil air) ⇌ CO₂(aq) ⇌ H⁺ + HCO₃⁻ ⇌ 2H⁺ + CO₃²⁻
          Henry (k_H)     k1 (pK ≈ 6.35)   k2 (pK ≈ 10.33)
```

Below pH 6.3 dissolved CO₂ dominates; between 6.3 and 10.3, bicarbonate. Cold water holds more CO₂. The inorganic-carbon pool includes **both** the water and the soil air: `IC_tot = [s·DIC + (1−s)·CO2_air]·n·Zr·1000`.

Carbon enters by respiration and rain, and leaves by diffusion to the atmosphere (`Fs`, driven by the difference between soil and atmospheric CO₂ over a depth `Z_CO2`, default `Zr/2`), by drainage, and by air pushed out when the soil wets (`ADV`). This closure sets soil pCO₂: on the RothC path `D_co2` and `Z_CO2` come from the diffusivity model and production profile.

### 5.2 Alkalinity: two definitions that must agree

- **In the water:** `Alk = HCO₃⁻ + 2CO₃²⁻ + OH⁻ − H⁺`.
- **As a conserved total:** `Alk_tot = 2Ca_tot + 2Mg_tot + K_tot + Na_tot − An_tot` (+ 2Fe_tot in `fe_mode="reduced"`; + NH4_tot − NO3_tot with `nitrogen`). It includes the base cations on the exchanger (`R_alk`, the "reserve").

The second is what makes the model work: rock adds cations, so `Alk_tot` rises; the solver then finds the pH and carbonate speciation consistent with it. `An` is one lumped anion (nitrate, sulfate, chloride together) that never reacts.

- Alkalinity can be **negative** in acid soil (H⁺ exceeds HCO₃⁻). Not a bug.
- **Nitrogen** (opt-in): mineralisation releases NH₄⁺ (+1 eq per N), nitrification turns it to NO₃⁻ and two H⁺ (−2), uptake of NH₄/NO₃ shifts −1/+1, and NO₃ leaves only with drainage. The net is the acid that does not come from carbonic acid; on a fertilised field it can consume a large share of the rock's alkalinity.
- **Aluminium is not in the alkalinity definition.** Al and Fe(III) solids therefore take no alkalinity directly; their effect comes through pH and the exchanger.

### 5.3 Cation exchange (Gaines–Thomas, Ca as reference)

Six charge fractions sum to 1: `f_Ca + f_Mg + f_K + f_Na + f_Al + f_H = 1`.

```
f_Mg = Mg·f_Ca/(K_Ca_Mg·Ca)                 same charge: linear
f_X  = X·√(f_Ca/(K_Ca_X·Ca))                X = K, Na, H: one Ca²⁺ for two X⁺
f_Al = Al·√(f_Ca³/(K_Ca_Al·Ca³))            three Ca²⁺ for two Al³⁺
```

Released Mg²⁺ and Ca²⁺ first push H⁺ and Al³⁺ off the exchanger. pH and base saturation rise quickly, but alkalinity in the water (and so export) lags. On the first field case, 67–94 % of released cations were still on the exchanger after two years.

Constants come from a texture-group table, or are **calibrated on the site** with `calibrate_K_CEC` when soil and porewater are both measured (the table's `K_Ca_H` was four orders of magnitude off for the Giraldi farm). `CEC_tot` is constant in time.

### 5.4 Aluminium

Al³⁺ hydrolyses step by step as pH rises: `Al³⁺ → AlOH²⁺ → Al(OH)₂⁺ → Al(OH)₃ → Al(OH)₄⁻`. Only free Al³⁺ exchanges and enters mineral saturation. The constants follow temperature.

Without a solid to limit it, dissolved Al builds up to unrealistic levels, and several rate laws slow down when Al is high. Hence two options: `ic_al_cap` (start at Al(OH)₃ solubility) and `sec_phases` including `"Al(OH)3(a)"` (keep it there).

### 5.5 Iron (`fe_mode`)

| Mode | What released Fe is | Effect |
|---|---|---|
| `"tracer"` (default) | Counted and drained | No chemistry |
| `"oxic"` | Fe(III) at once | Precipitates as ferrihydrite (needs `Fe(OH)3(a)` in `sec_phases`), which ages to goethite |
| `"reduced"` | Dissolved Fe²⁺ | Counts as alkalinity (2 eq per mol); not on the exchanger |

There is no redox reaction between the modes and no oxygen balance. A probe (item 4, R0) found no current case goes anoxic and Fe(II) oxidises within hours, so `oxic` is the right choice for aerated fields; `reduced` overstates alkalinity by up to 29 % (Kelland).

### 5.6 Activities (`gamma_on`)

Off: concentrations are used as activities. On: γ from the extended Debye–Hückel law is applied to the equilibrium constants, to Ω and to the rate laws; `pH` becomes the activity pH (what an electrode reads) and `pH_conc` keeps the old one. γ is taken from the previous step unless `gamma_picard > 0`. Ion pairs (e.g. CaHCO₃⁺) are not modelled. Judge any Ω above 1 with `gamma_on=True`.

### 5.7 The solver

- 16 equations describe one step (alkalinity, carbon, Al, four cation balances, five exchange relations, definitions, Σf = 1). Eight can be substituted away, leaving **8 unknowns** (CO₂, H, Al, Mg, Ca, Na, K, f_Ca), solved in logarithms so they stay positive.
- Each equation is divided by the size of its pool, so "converged" means a relative error ≤ 1e-9 on all 16 original equations.
- The **Jacobian** (matrix of derivatives the root-finder needs) is written by hand and tested against finite differences.
- **Fallback ladder** when a step fails: (1) normal solve → (2) new starting pH from the carbonate cubic → (3) bounded least squares → (4) split the step into 2, 4, … 32 sub-steps → (5) raise `Solver did not converge after rung …`.
- If the explicit update would make a pool negative, the step is sub-divided as well; any mass clipped is recorded in `clip_*`.

### 5.8 Freezing

A step runs only when `temp_soil > 0`. During frost the chemistry is held and output arrays keep their initial **zeros** (solver diagnostics NaN). After the thaw the model resumes from the state before the frost. With `freeze_on=True` the water also stops; otherwise it keeps draining through a frozen soil.

---

## 6. The kinetics

### 6.1 Rate law (KINEC v3 database)

```
r₊   = Σ  A_m · exp(−E_m/RT) · a_H^n_m        m = acid, neutral, base mechanisms
rate = r₊ · (1 − Ω^(1/σ))                     per m² of mineral surface
Wr   = ξ · diss_f · rate                      wet-surface and calibration factors
EW   = Wr · SA · rock_f                       flux for that mineral
```

- `A_m`, `E_m`, `n_m`: mineral-specific constants. Acid attack speeds up at low pH, base attack at high pH.
- `(1 − Ω^(1/σ))`: the brake. Full speed far from equilibrium, zero at Ω = 1.
- `ξ`: wet share. Default `xi_mode="linear"` is ξ = `s` ("wetted fraction = soil moisture"); `"pore"` takes it from the water-filled pores and the mixing α.
- `diss_f`: lab rates overpredict field rates; each benchmark was fitted with one factor. Refitting with pore ξ did **not** bring `diss_f` toward 1 (geometric mean 0.096 → 0.053, wider spread), so the gap is more likely passivation and reactive-versus-BET surface (plan item 9).

Special forms: `basalt_glass` and `ni_slag_glass` depend on `(a_H³/a_Al)^(1/3)` (Al inhibits glass dissolution). `ni_slag_glass` is the groundmass glass of the Barro Alto nickel slag: the Gislason & Oelkers (2003) form with a rate constant fitted to Dobson (2025) batch data on a BET basis; use it with the BET `SSA_in`. `enstatite` and `sio2(a,gl)` use Palandri & Kharaka (2004).

### 6.2 Saturation state of primary minerals

`Omega_sil` = ion-activity product ÷ equilibrium constant. Forsterite: `Ω = a_Mg²·a_Si/a_H⁴ / 10^27.86`.

- **Capped at 1**: primary minerals never precipitate.
- Constants are 25 °C literals inside the function. The `K_sp` argument is ignored.
- Solid solutions (olivine, augite, labradorite) multiply end-member terms.
- In open soil Ω is usually far below 1, so the brake rarely acts.

### 6.3 Minerals that run

| Status | Names |
|---|---|
| **Run** (19) | `albite`, `anorthite`, `augite`, `basalt_glass`, `chabazite_Ca`, `clinoptilolite_Ca`, `diopside`, `enstatite`, `forsterite`, `heulandite_Ca`, `hydroxyapatite`, `K_feldspar`, `labradorite`, `muscovite`, `nepheline`, `olivine`, `wollastonite`, `sio2(a,gl)`, `ni_slag_glass` |
| **Raise at the first rate evaluation** | `clinoptilolite_Na`, `heulandite_Na`, `leucite`, `alkali_feldspar` (stoichiometry and Ω exist, no rate law) |
| **Raise at set-up** | anything else, including `chabazite_Na` |

Check the Mineralogy sheet against this before running: a bad name is only caught once the run starts.

### 6.4 Surface area and shrinking grains

`SSA = 6/(d·ρ)·λ`, with roughness `λ = a·d^0.35` (Beerling et al. 2020). `6/(d·ρ)` is the area of smooth spheres; λ accounts for real grains being rough. With a measured `SSA_in`, `a` is rescaled so the initial area matches it. `roughness="const"` replaces the size dependence by one λ, as CarbonPlan (Kukla et al. 2026) recommends; the default form inflates area where BET is missing. As rock dissolves, every size class shrinks; fine classes vanish first, so the rate decays faster than with a fixed area.

### 6.5 Carbonates and secondary minerals

**Legacy carbonates** (`carb_scheme="legacy"`): calcite and magnesite pools. Dissolution `W = s·M·(1−Ω)/τ`; precipitation `W = r·Zr·(1−Ω)` (empirical, Kirk et al. 2015; linear and unbounded, reasonable only near Ω ≈ 1).

**Secondary phases** (`sec_phases=(...)`): each phase has a solubility constant with temperature dependence and one of three behaviours.

| Phase | Behaviour | Note |
|---|---|---|
| `Al(OH)3(a)` | Equilibrium (forms or dissolves at once to hold Ω = 1) | The Al ceiling |
| `gibbsite` | Kinetic, both directions | Crystalline Al hydroxide |
| `SiO2(a)` | Kinetic, both directions | Amorphous silica |
| `kaolinite` | Kinetic dissolution; separate slow growth law (Yang & Steefel 2008) | Clay; takes Al and Si together |
| `Fe(OH)3(a)` | Equilibrium; ages to goethite | Needs `fe_mode="oxic"` |
| `goethite` | Forms only by ageing, never dissolves | |
| `calcite` | Kinetic, both directions | Needs `carb_scheme="sec"` |
| `nesquehonite` | Equilibrium | Mg carbonate that can form at soil temperature |
| `magnesite`, `dolomite` | Dissolve only | They do not form at soil temperature |

- Kinetic rates: Palandri & Kharaka (2004), on a surface `max(A_seed·Zr, SSA·mass)`. The **seed surface** `A_seed` is an assumption (a new mineral needs something to grow on).
- A **limiter** never lets a phase precipitate or dissolve more in one step than would bring the water exactly to equilibrium. Phases are served in the order listed in `sec_phases`.
- With `carb_scheme="sec"`, the legacy law is switched off and `CaCO3_in`/`MgCO3_in` become initial calcite/magnesite.
- Evaluated and rejected for now: a Mg-silicate sink (sepiolite, talc, saponite).

---

## 7. Reading the output

`data` is a dict. Time series have one value per step; per-mineral and per-phase series are 2-D `[item, time]`.

| Group | Keys | Unit |
|---|---|---|
| Acid–base, carbon | `pH`, `pH_conc`, `H`, `Alk`, `HCO3`, `CO3`, `CO2_w`, `DIC`, `CO2_air`, `Fs` | mol-conv/L (µmol/L); `CO2_air` per L of air; `Fs` per day |
| Solutes | `Ca`, `Mg`, `K`, `Na`, `Si`, `Fe`, `An` | µmol/L |
| Aluminium | `Al` (free Al³⁺), `AlOH`…`AlOH4`, `Al_w` (total dissolved) | **nmol/L** (divide by `conv_Al` for µmol/L) |
| Exchanger | `f_Ca`, `f_Mg`, `f_K`, `f_Na`, `f_Al`, `f_H` | fractions |
| Totals | `Ca_tot`, …, `Alk_tot`, `IC_tot`, `An_tot` | mol-conv per m² |
| Rock | `M_rock`, `M_min` [g/m²]; `Wr` [mol-conv/m²/d]; `EW` [mol-conv/d]; `Omega` | per mineral |
| Carbonates | `CaCO3`, `MgCO3`, `W_CaCO3`, `W_MgCO3` | mol-conv/m², per day |
| Secondary | `M_sec`, `W_sec` (> 0 = dissolving), `Omega_sec`, `lim_sec` (0 rate law, 1 limiter, 2 exhausted) | per phase |
| Plants | `UP_Ca`, `UP_Mg`, `UP_K`, `UP_Si` | mol-conv/d (not integrable across frosts) |
| Activities | `mu`, `gamma_H` | mol/L, – |
| Wet surface | `xi_wet` (ξ; equals `s` in `"linear"`), `zeta_w` (largest water-filled pore, m) | –, m |
| Nitrogen (with `nitrogen`) | `NH4`, `NO3` [µmol/L]; `NH4_tot`, `NO3_tot`; fluxes `N_min`, `N_nit`, `N_up_NH4`, `N_up_NO3`, `N_leach`; `clip_NH4`, `clip_NO3` | mol-conv/m², per day |
| Diagnostics | `errors` (16 residuals), `res_max`, `solver_rung`, `n_substeps`, `clip_*`, `dt_max` | – |
| Echo | `s`, `L`, `T`, `I`, `v`, `temp_soil`, `mineral`, `conv_mol`, … | as input |

Stored internally but not returned: `R_alk`, `SA`, `SSA`, `d`, `psd`, `rock_f`, legacy carbonate Ω.

**Sanity checklist**

1. pH and `Alk` rise after application; the control stays flat.
2. `M_rock` falls smoothly to a plausible weathered share.
3. Base saturation rises while `f_H` and `f_Al` fall.
4. `smew.ledger.passed(smew.ledger.build(data))` is True and `cdr.build(data)["ok"]` is True.
5. `solver_rung` mostly 1; `clip_*` zero.
6. No zero dips: if the site freezes, exclude or interpolate frozen steps.

---

## 8. CO₂ removal accounting

### 8.1 `smew.cdr`

`cdr.build(data)` rewrites the run as an **alkalinity budget** [eq/m²]:

| Sources | Sinks | Storage |
|---|---|---|
| `silicates` (cation charge released by the rock) | `drainage` — **exported** | `aqueous` (in soil water) |
| `carbonates_dis` | `carbonates_ppt` | `exchanger` (base cations on the CEC) |
| `background` (the `keyword_add` input) | `transpiration`, `uptake` (into plants) | |
| `nitrogen` (signed: negative = net acid) | | |
| | `secondary_other` | |

and turns it into carbon [mol CO₂/m²]:

```
co2_removed   = exported alkalinity · eta + carbonate C formed − carbonate C dissolved
co2_potential = co2_removed + alkalinity still stored in the soil
```

- Exported bicarbonate holds 1 CO₂ per equivalent. A carbonate formed in the soil holds 1 C per 2 equivalents (half the benefit).
- `eta` is the downstream (river/ocean) retention; default 1 = not applied.
- `co2_removed` counts only what has left. `co2_potential` is the value if the soil's stored alkalinity is eventually exported. The claim lies between them.
- **A single run is not a CDR.** Use `cdr.compare(cdr.build(treated), cdr.build(control))`.
- mol CO₂/m² × 0.440095 = t CO₂/ha.

## 9. Worked example: lab report → CDR

### Step 1 — Turn lab results into the data sheet

Copy `Templates/SMEW_input_template.xlsx` (or the YAML twin, `Templates/SMEW_input_template.yaml`, one site per file). One column per site; a control can be a second column. The standardised lab-data xlsx (the `lab-data-processing` format) is a convenient source.

| Sheet · row | From the lab report | Conversion |
|---|---|---|
| Soil · `rho_bulk` [g/cm³] | Bulk density (core method) | – |
| Soil · `texture` or `sand, silt, clay` [%] | Particle-size analysis | g/kg ÷ 10. Leave `texture` empty to classify automatically |
| Soil · `Zr` [m] | Sampling/accounting depth | 0.30 typical |
| Soil · `pH_in`, `pH_method` | pH and what it was measured in | `H2O`, `CaCl2` or `solution` |
| Soil · `CEC_tot` [mmol_c/100 g = cmol_c/kg] | CEC | cmol_c/dm³ ÷ ρ_bulk[g/cm³] → cmol_c/kg |
| Soil · `f_Ca_in … f_H_in` | Exchangeable Ca, Mg, K, Na, Al and potential acidity (H+Al) | each ÷ CEC, same units; `f_H = (H+Al − Al)/CEC`; K in mg/dm³ ÷ 391 → cmol_c/dm³; must sum to 1 |
| Soil · `SOC_perc` [%] | Organic carbon, or organic matter | OM ÷ 1.724 by convention (use the site's own OM/OC ratio if both are measured) |
| Soil · `ADD` [gOC/m²/d] | Litter input | Rarely measured; 1 is the usual placeholder |
| Soil · `Si_in` [µmol/L], `CaCO3_in`, `MgCO3_in` | Porewater Si; soil carbonate | mg/L Si ÷ 28.09 × 1000 |
| Feedstock · `M_rock_in` [g/m²], `t_app` [d] | Application rate and date | t/ha × 100 |
| Feedstock · `SSA_in` [m²/g], `diss_f` | BET surface area | empty = estimate from PSD; `diss_f` = 1 unless calibrated |
| Mineralogy [% by mass] | XRD (or a norm from XRF) | Names from §6.3 only |
| GrainSizeDistribution | Laser diffraction or sieves | `Diameter (μm)`, `dist_percent` summing to 100 |
| Plant | `T_v, k_v, RAI, root_d, t0_v`; optional `v_in, t_harvest, v_harvest, v_f_Ca, v_f_Mg, v_f_K, v_f_Si` | `k_v` from yield ÷ harvest index; tissue contents in g/kg |
| Climatic, Rain | Site climate normals; monthly storm statistics | `stoch_lambda_alpha` fits the Rain sheet from a station file |

> [!TIP]
> **Which CEC?**
> Labs report CEC at pH 7 (includes all potential acidity) or the effective CEC at field pH. The choice is the largest structural lever on CDR, because it sets how much acidity the rock must neutralise first. Be consistent between `CEC_tot` and the fractions.

### Step 2 — Run treated and control ✅

Run from the repo root. This is the script behind the numbers below, made on the Vulkaneifel data sheet (column `Field C`), which is not shipped in this release. To run the same steps here, read `Templates/SMEW_input_template.xlsx` with `wp.read_input_data("Example", "Example", input_file_name="Templates/SMEW_input_template.xlsx")`.

```python
import sys, copy, warnings; warnings.filterwarnings("ignore")
sys.path.insert(0, "wrappers_postprocessing")
import zeroex_input_data_wrapper as wp
from smew import cdr, ledger

inp = wp.read_input_data("Vulkaneifel", "Field C")
ctl = copy.deepcopy(inp); ctl["M_rock_in"] = 0.0          # the counterfactual: same soil, no rock

kw = dict(seed=1,                    # same rainfall in both runs
          freeze_on=True,            # this site freezes
          interpolate_frozen=False)  # raw output: required by cdr and ledger
treated = wp.run_SMEW("Vulkaneifel", inp, **kw)
control = wp.run_SMEW("Vulkaneifel", ctl, **kw)
```

### Step 3 — Check the run

```python
assert ledger.passed(ledger.build(treated))               # every element balance closes
ct, cc = cdr.build(treated), cdr.build(control)
assert ct["ok"] and cc["ok"]                              # the alkalinity budget closes
print(cdr.report(ct, "treated"))
```

✅ Inputs: clay loam, pH 4.86, 40 t/ha (forsterite 5 %, augite 53 %, nepheline 20 %, hydroxyapatite 3 %), BET 6.66 m²/g, 5 years.

| | Treated | Control |
|---|---|---|
| pH, start → end | 4.86 → 6.94 | 4.86 → 4.88 |
| Alkalinity [µeq/L] | −13 → 732 | −13 → −5 |
| Base saturation | 0.53 → 1.00 | 0.53 → 0.53 |
| Rock weathered | 7.4 % | – |

### Step 4 — Compute CDR

```python
d = cdr.compare(ct, cc)                                   # treated − control
years = inp["n_years"]
for k, v in d["co2"].items():
    print(f"{k:24s} {v:7.3f} mol/m2 = {v*0.440095:6.3f} t CO2/ha ({v*0.440095/years:.3f} per yr)")
```

✅ Result over 5 years (treated − control):

| Quantity | eq or mol per m² | t CO₂/ha |
|---|---|---|
| Alkalinity released by silicates | 6.72 | (2.96 if all were exported) |
| Exported in drainage | 2.00 | 0.88 |
| Carbonate C formed − dissolved | +0.62 − 0.61 | ≈ 0.01 |
| **`co2_removed`** | **2.02** | **0.89** (0.18 per year) |
| Still in the soil (exchanger 4.61 + water 0.08) | 4.69 | 2.06 |
| **`co2_potential`** | **6.71** | **2.95** |

**How to read it.** The rock released 6.7 eq/m², but only 30 % was exported in five years. Nearly all the rest sits on the exchanger, which went from 53 % to 100 % base saturation: the rock first had to neutralise the soil's acidity. Calcite formed and re-dissolved in almost equal amounts. Plant terms are zero because this sheet has no `v_in` row (no vegetation). The number is a demonstration with `diss_f = 1` and legacy defaults, not a site prediction.

### Step 5 — Options that matter for a real site

```python
data = wp.run_SMEW(name, inp, seed=1, interpolate_frozen=False,
    crops=[dict(sow=288, harvest=41, k_v=810, T_v=70)],          # crop calendar
    porosity="measured", K_CEC=K_site, co2_air=co2_site,         # site soil physics and chemistry
    sec_phases=("kaolinite", "Al(OH)3(a)", "SiO2(a)", "Fe(OH)3(a)", "goethite",
                "calcite", "magnesite", "nesquehonite", "dolomite"),
    carb_scheme="sec", fe_mode="oxic")
```

`wp.create_plots(name, data, out_dir=...)` draws the standard figure (use an interpolated run for plots). Model-versus-field comparison is done by overlaying the model series on soil and porewater data at the sampling dates.

---

## 12. Troubleshooting

| Message or symptom | Cause | Fix |
|---|---|---|
| `ModuleNotFoundError: No module named 'smew'` | Stale editable install | §2 |
| `Unknown soil type` (at the initial state) | `K_GT_CEC` knows 9 names; `soil_const` 12. `silt loam`, `sandy clay loam`, `silty clay loam`, `sandy clay` fail | Pass site `K_CEC`, or map to a supported group |
| `Invalid soil type!` | Name not in `soil_const` (e.g. `silty loam`) | Use `silt loam` |
| `No data for this mineral` | Name without a rate law (§6.3) | Rename or drop |
| `Sum of fractions must be 1` | `f_*_in` rows do not sum to 1 ± 1e-3 | Recompute fractions against the same CEC |
| `Not enough cations for this alkalinity` | The pH implies more alkalinity than the cations can balance | Check pH method and CEC basis; calibrate `K_CEC` on porewater |
| `Solver did not converge after rung …` | Usually an input problem (units, Na exactly 0, extreme surface area) | Read the equation it names; check inputs before touching the solver |
| Zero dips in pH, Alk in winter | Frozen steps keep their initial zeros | `interpolate_frozen=True` for plots; mask for integrals |
| Plant sheet has no effect | No `v_in` row → biomass stays 0 | Add `v_in > 0` or pass `crops=` |
| `OverflowError` in `rain_stoc_season` | A month with `lamda = 0` | Use a small positive value or observed rain |
| `numba TypingError` after an edit | Unsupported Python inside an `@njit` function | Keep dicts, strings and objects outside |

---

## 13. Caveats and limitations

### 13.1 Structural simplifications (know these before quoting a number)

| Simplification | Consequence |
|---|---|
| One well-mixed box of depth `Zr` | No depth profile, no preferential flow; export is counted at the box bottom |
| Chemistry does not feed back on water, plants or respiration | pH cannot change growth or CO₂ production |
| Legacy path: soil CO₂ prescribed through `k_dec` calibration; `f_T = temp/mean(temp)` | SOC barely matters; `f_T` depends on run length and fails for mean ≤ 0 °C. Use `som_model="rothc"` to predict CO₂ |
| RothC path: soil CO₂ hinges on the diffusivity law and `Cm`; no DOC; production below `Zr` is an assumption (`below_frac`, 0.2 in the FG space) | Benchmarked on one site (NEON LAJA) and Brook (1983); no tropical cropland pCO₂ dataset |
| Wet reactive surface = `s` by default; pore ξ available but mixing α is not measurable | `diss_f` is site-specific and spans orders of magnitude |
| Mixture porosity is static; rock does not change pore structure as it dissolves | Waits for item 6 |
| `CEC_tot` constant | No pH-dependent charge, which ERW changes |
| One inert anion; N only as an optional budget (no fertiliser inputs yet); no S, P chemistry | Fertiliser acidity must be added by hand; NO₃ leached below `Zr` is treated as staying in the subsoil, not a CDR loss, until item 6; phosphate from apatite is dropped |
| Primary-mineral Ω capped at 1, fixed 25 °C constants | Silicates never re-precipitate as themselves; only listed secondary phases form |
| Iron: three fixed modes, no redox, never on the exchanger | Fe(II) oxidation acidity is all-or-nothing |
| No ion pairs in the activity model | Carbonate Ω is lower than PHREEQC's (about 0.28 vs 0.69 in the documented case) |
| Exchange constants from Dutch soils, three texture groups | Can be orders of magnitude off; calibrate on site porewater |
| Transpiration removes Ca, Mg, K, Na, Si, anions at full concentration, but not Al, Fe or DIC | An open convention; plants return nothing to the soil |
| Vegetation growth ignores water, temperature and nutrients; litter input constant | Crop stress is not represented |
| Evaporation fixed at 0.5·ET₀; leakage has no field-capacity threshold; no snow, no irrigation | Coarse water balance |
| One rock density (3.0 g/cm³) and one shrink rate for all grains | Minerals are not resolved per particle |
| Legacy carbonate precipitation is linear and unbounded | Use `carb_scheme="sec"` far from Ω ≈ 1 |
| Secondary seed surface and SSA are assumptions; ferrihydrite ageing has no temperature dependence | Report as sensitivities |
| Exported alkalinity counted at 1 CO₂/eq, `eta = 1` | River and ocean losses not applied |
| Validation is by overlay on four lab/mesocosm datasets; gates test the model against itself | Field validation is ongoing (MOMBAK, Earthstone) |

### 13.2 Probable bugs (found by reading; each needs a test before fixing)

| Where | Issue |
|---|---|
| `biogeochem.py` freeze logic (~2794) | A step runs only for `temp > 0`, but thaw detection tests `< 0`. A soil temperature of exactly 0.0 °C can make the next step start from a zero-filled state. Water (`< 0`), chemistry (`> 0`) and ledger (`<= 0`) also disagree on what "frozen" means |
| `biogeochem.py` rock application | Rock applied on a frozen step, or on the last step before a frost, appears to be lost at the thaw (the second application has a guard; the first does not) |
| Thaw restart | The model resumes from one step before the last unfrozen state; `ledger`/`cdr` totals count that discarded step once per freeze–thaw event |
| `ic.py:249` (`Kelland`) | `f_K` carries a factor 2 that belongs to divalent ions only |
| `hydroclimatic.py` ✅ (run by the code reader) | Latitude exactly 0 crashes `temp`; `rain_stoc_season` crashes on a dry month and returns only whole years; `temp` and `rain_stoc` can differ in length by one |
| `organic_carbon.py` | Two input combinations leave `k_dec` undefined (`NameError`) |
| `moisture.py:190` | In constant-moisture mode `I` is a rate while the chemistry reads it as a depth, so rain carbon is overstated by 1/dt |
| `weathering_kinec.py` | `basalt_glass` divides by Al with no floor (fails as Al → 0); `clinoptilolite_Ca` uses `(1 − Ω/15)`, so its rate never shuts off |
| `biogeochem.py` | `keyword_add` other than 0/1 gives an obscure error; iron and secondary-phase clipping never trigger sub-stepping |
| Secondary MC hooks (by reading) | `sec_si_threshold` only has an effect on calcite (the other carbonates are equilibrium or non-growing), and the limiter still stops at Ω = 1 rather than at the threshold; `sec_rate_mult` is ignored for equilibrium phases |
| `complementary.py` | `plt.show()` runs at import; single-panel calls fail |

### 13.3 Dead or duplicated code

`K_sp` (ignored by `Omega_sil`); `SoilParams.Fe` and `.k_v`; the `D` argument of `biogeochem_balance` (recomputed inside unless `D_co2` is given); `weathering.sil_Wr`/`sil_Omega` and the duplicate `weathering_kinec.carb_W`; `Irr`; two separate parameter sets for amorphous silica (`sio2(a,gl)` primary, `SiO2(a)` secondary) and for magnesite/nesquehonite solubility (legacy vs secondary table).

---

## 14. Running SMEW without the wrapper ✅

The wrapper (`run_SMEW`, §9) does all of this for you from a data sheet. This section is for running the model
directly from Python, e.g. for lab experiments or to change a stage. It is the same pipeline as
`Examples_v_release/Example.ipynb`, as one script that runs from the repository root (1 year, ≈ 15 s; ✅ pH 6.0 → 8.5).

**What happens, in order.** Each stage returns time series on the same time vector `t`, and later stages use the
earlier ones:

| Stage | Function | Gives |
|---|---|---|
| Weather | `smew.temp`, `smew.ET0`, `smew.rain_stoc` | Air and soil temperature, reference evapotranspiration, stochastic rain |
| Plants | `smew.veg` | Above-ground biomass `v` |
| Water | `smew.moisture_balance` | Soil moisture `s`, infiltration `I`, leaching `L`, transpiration `T`, porosity `n` |
| Soil CO₂ source | `smew.respiration` (or `smew.rothc`) | Heterotrophic and root respiration, gas diffusivity `D` |
| Initial chemistry | `smew.f_CEC_to_conc` | Starting solution and exchange constants from pH and CEC fractions |
| Chemistry and rock | `smew.biogeochem_balance` | The output dict: pH, alkalinity, ions, CEC fractions, rock mass, Ω … (§7) |
| CO₂ removal | `smew.cdr.build`, `cdr.compare` | Alkalinity budget and CO₂ removed (§8) |

```python
import numpy as np
import smew
from smew import cdr

# --- 1. Time and units -------------------------------------------------------
t_end, dt = 365, 1/144                 # [d] run length; time step (10 min)
t = np.arange(0, t_end, dt)
conv_mol, conv_Al = 1e6, 1e3           # mol -> umol (most species), mol -> nmol (Al)

# --- 2. Site inputs ----------------------------------------------------------
# climate
lat, alt, albedo, coastal, day1 = np.radians(40), 33, 0.25, False, 1   # latitude in RADIANS
T_av, T_yr, T_d = 13, 11, 5            # [degC] mean, yearly and daily amplitude
wind = np.ones(len(t))                 # [m/s]
lamda, alfa = 0.3, 0.008               # rain: storms per day [1/d], mean depth [m]
# soil
soil, Zr, rho_bulk, s_in = "loam", 0.3, 1.2e6, 0.5    # texture, depth [m], [g/m3], moisture [-]
SOC_in = rho_bulk * 1.0 / 100          # [gOC/m3] from SOC = 1 %
ADD, CO2_air_in = 1, 10 * smew.CO2_atm(conv_mol)      # litter [gOC/m2/d]; target soil CO2
pH_in = 6.0
CEC_tot = 10 * 1e-5 * rho_bulk * Zr * conv_mol        # 10 mmol_c/100 g -> [mol_c * conv_mol]
f_CEC_in = np.array([0.60, 0.15, 0.04, 0.01, 0.10, 0.10])  # Ca, Mg, K, Na, Al, H; sums to 1
Si_in, CaCO3_in, MgCO3_in = 0, 0, 0
# plants
v_in, T_v, k_v, t0_v, RAI, root_d = 10, 120, 1000, 0, 10, 4e-4   # v_in > 0, or no plants at all
# rock (parallel arrays: one entry per mineral / per grain-size class)
M_rock_in, t_app, diss_f = 4000, 0, 1  # [g/m2] (40 t/ha), day applied, rate factor
mineral, rock_f_in = ["forsterite"], np.array([0.9])  # names + mass fractions; rest is inert
d_in = np.array([10, 50, 100]) * 1e-6  # [m] grain diameters
psd_perc_in = np.array([0.2, 0.5, 0.3])  # fraction of mass per class, sums to 1
SSA_in = np.nan                        # [m2/g]; nan = estimate from grain size

# --- 3. Pipeline: each stage returns time series on t ------------------------
temp_air, temp_soil, tmin, tmax = smew.temp(lat, T_av, T_yr, T_d, Zr, t_end, dt, day1)
ET0  = smew.ET0(lat, alt, temp_air, temp_soil, tmin, tmax, wind, albedo, Zr, coastal, t_end, dt, day1)
rain = smew.rain_stoc(lamda, alfa, t_end, dt, seed=1)
v    = smew.veg(v_in, T_v, k_v, t0_v, temp_soil, dt)
s, s_w, s_i, I, L, T, E, Q, Irr, n = smew.moisture_balance(rain, Zr, soil, ET0, v, k_v, 1, s_in, t_end, dt)
SOC, r_het, r_aut, D = smew.respiration(ADD, SOC_in, CO2_air_in, 1, soil, s, v, k_v, Zr, temp_soil, dt, conv_mol)
conc_in, K_CEC = smew.f_CEC_to_conc(f_CEC_in, pH_in, soil, conv_mol, conv_Al, T_K=temp_soil[0] + 273.15)
data = smew.biogeochem_balance(n, s, L, T, I, v, k_v, RAI, root_d, Zr, r_het, r_aut, D, temp_soil,
                               pH_in, conc_in, f_CEC_in, K_CEC, CEC_tot, Si_in, CaCO3_in, MgCO3_in,
                               M_rock_in, t_app, mineral, rock_f_in, d_in, psd_perc_in, SSA_in,
                               diss_f, dt, conv_Al, conv_mol, keyword_add=1)

# --- 4. Results ---------------------------------------------------------------
print("pH:", data["pH"][0], "->", data["pH"][-1])
budget = cdr.build(data)               # for a CO2 number: cdr.compare(cdr.build(treated), cdr.build(control))
```

**Predicting soil CO₂ instead of prescribing it (RothC, optional).** Replace the `smew.respiration` line with
`SOC, r_het, r_aut, D, info = smew.rothc(SOC_in, clay, temp_soil, s, v, k_v, Zr, soil, dt, conv_mol, diffusivity="SWLR", Cm=0.6)`
(`clay` in %), and add `D_co2=D, Z_CO2=info["Z_CO2"]` to the `biogeochem_balance` call. See §4.4.

**Rules that avoid most errors.**

- **CEC fractions** `f_CEC_in`: order Ca, Mg, K, Na, Al, H; they must sum to 1.
- **Units:** latitude in radians; grain diameters in m (µm in the data sheet); rain in m; rock dose in g/m²
  (1 t/ha = 100 g/m²); `CEC_tot` converted from mmol_c/100 g as above; Al outputs in nmol/L, other ions in µmol/L.
- **Texture names** accepted by every lookup (8): `sand`, `loamy sand`, `sandy loam`, `loam`, `silt`, `clay loam`,
  `silty clay`, `clay`.
- **CO₂ removal** is always treated − control, `cdr.compare(cdr.build(treated), cdr.build(control))`, on raw
  (non-interpolated) output. mol/m² × 0.440095 = t CO₂/ha.

---

## Sources

- Bertagni, M. et al. (2025). Advancing Enhanced Weathering Modeling in Soils. *JAMES*. [doi:10.1029/2024MS004224](https://doi.org/10.1029/2024MS004224)
- Laio, F. et al. (2001). Plants in water-controlled ecosystems. *Adv. Water Resour.* 24, 707–723.
- Allen, R. G. et al. (1998). FAO Irrigation and Drainage Paper 56.
- Beerling, D. J. et al. (2020). *Nature* 583, 242–248 — surface-area model.
- Kirk, G. J. D. et al. (2015). *GCA* — legacy carbonate precipitation.
- Palandri, J. L. & Kharaka, Y. K. (2004). USGS Open File Report 2004-1068 — secondary-phase and two primary rate laws.
- Yang, L. & Steefel, C. I. (2008). *GCA* — kaolinite growth law.
- Plummer, L. N. & Busenberg, E. (1982). *GCA* — carbonate constants.
- de Vries, W. & Posch, M. (2003). Alterra-rapport 701 — exchange constants. [edepot.wur.nl/31605](https://edepot.wur.nl/31605)
- Gislason, S. R. & Oelkers, E. H. (2003). *GCA* — basaltic glass rate form (quoted in the code through Aradóttir et al. 2013).
- Coleman, K. & Jenkinson, D. S. RothC-26.3 model description (2014 guide) — SOM pools.
- Millington, R. J. & Quirk, J. P. (1961); Moldrup, P. et al. (2013) *Vadose Zone J.* 12(3) — soil-gas diffusivity (SWLR, `Cm`).
- Brook, G. A. et al. (1983) — soil pCO₂ vs actual evapotranspiration.
- van Genuchten, M. T. (1980) *SSSAJ* 44; Mualem, Y. (1976) *WRR* 12; Carsel, R. F. & Parrish, R. S. (1988) *WRR* 24 — retention curve and parameters.
- Anand, S. K., Bertagni, M., Aburto, F. & Calabrese, S. (2026) *WRR* 62, e2025WR041479 — wet surface and mixing. 
- Kukla, T. et al. (2026) CarbonPlan Modeling Bytes 02 — roughness.
- Isometric, *Model and Measurement Based Quantification of Enhanced Weathering*, Module v1.0, and *Enhanced Weathering in Agriculture* v1.3.

*Release edition of the SMEW Complete Guide, generated 2026-12-03 for `Zeroex_v1_release`; content was tested against the code of this release.*
