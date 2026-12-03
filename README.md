<p align="center">
  <img src="images/SMEW_logo.png" alt="SMEW logo" height="220">
  &nbsp;&nbsp;&nbsp;&nbsp;
  <img src="images/zeroex_logo.png" alt="ZeroEx logo" height="220">
</p>

# Soil Model for Enhanced Weathering (SMEW) — ZeroEx v1 edition

SMEW is a dynamic, depth-averaged ecohydrological and biogeochemical model of enhanced rock weathering (ERW)
in the upper soil layer. It was developed by Matteo Bertagni and co-authors. This branch (`Zeroex_v1_release`) is
ZeroEx's additions/edits to the model. It contains the original code extended with opt-in modules, the original and
re-run model–experiment notebooks, input templates for field sites, and the full model guide.

This edition builds on the published SMEW model (v1.2.0); it was tested on 2026-12-03 against the published benchmark experiments (see `Examples_v_release/`).

Original repository: [https://github.com/MatteoBertagni/SMEW](https://github.com/MatteoBertagni/SMEW)

## Install

```bash
git clone -b Zeroex_v1_release https://github.com/ZeroEx-Org/SMEW.git SMEW
cd SMEW
python -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip install -e .
```

Python ≥ 3.10. The notebooks add the repository root to `sys.path`, so they also run without the editable install.

## Folders

- `smew/`: the Python package of the SMEW numerical model (see `docs/` for every module).
- `pyeto/`: Python code to estimate potential evapotranspiration (Mark Richards, https://pyeto.readthedocs.io/en/latest/index.html).
- `Examples_original_data/`: experimental data from the published studies, digitized with WebPlotDigitizer (https://automeris.io/).
- `Examples_original/`: the five notebooks of the published model, with the outputs of the original SMEW code (as on `main`).
- `Examples_v_release/`: the same five notebooks run with the SMEW code of this release:
  - `Example`: an example simulation of an EW application
  - `Vials_Dietzen`: model–experiment comparison with Dietzen et al. (2018)
  - `Bottles_tePas`: model–experiment comparison with te Pas et al. (2023)
  - `Mesocosm_Amann`: model–experiment comparison with Amann et al. (2020)
  - `Mesocosm_Kelland`: model–experiment comparison with Kelland et al. (2020)
- `Templates/`: input templates for a field site, to be filled and run with SMEW:
  - `SMEW_input_template.yaml`: one site per file, plus optional run switches
  - `SMEW_input_template.xlsx`: one column per site (the ZeroEx data-sheet layout)
  - `Run_SMEW_template.ipynb`: reads either template, runs SMEW and plots the results; use it to document a run

  Both templates are filled with the same illustrative example (a temperate loam with 40 t/ha of basalt). Replace
  those values with your site's.
- `wrappers_postprocessing/`: turns a site data sheet into SMEW inputs and runs the pipeline:
  - `zeroex_input_data_wrapper.py`: `read_input_data` (xlsx), `run_SMEW` and `create_plots`
  - `zeroex_input_data_wrapper_v2.py`: batch runs of one data sheet over scenario grids (e.g. application rate × surface area)
  - `yaml_input.py`: `read_input_yaml`, the YAML reader for the same inputs
- `docs/`: `SMEW_Complete_Guide.md`, the complete model guide (primer, code reference, chemistry, kinetics, outputs,
  CO₂ removal accounting, a worked example, troubleshooting and known limitations).
- `images/`: logos.

## Quick start

1. Run `Examples_v_release/Example.ipynb` to check the installation.
2. Copy a template from `Templates/`, fill in your site, and run it with `Templates/Run_SMEW_template.ipynb`.
3. Read `docs/SMEW_Complete_Guide.md` for what each input and switch does.

## Main changes with respect to `main`

The new modules are **opt-in** (off by default). Some corrections to the core, such as temperature-dependent constants
and the rainfall season, do change results with respect to `main`. Compare `Examples_original/` with
`Examples_v_release/` to see by how much.

- **Rebuilt numerical core.** The model state, parameters and forcing are explicit objects, and each time step is a
  pure `step()` function. The chemistry is solved for 8 log-unknowns with an analytic Jacobian and a fallback ladder
  (new guess → carbonate cubic → bounded least squares → sub-stepping), which makes runs much more robust.
- **Mass balance and CO₂ removal accounting.** `smew.ledger` checks that every element budget closes; `smew.cdr`
  computes the alkalinity budget and the CO₂ removed (treated − control).
- **Kinetics.** Mineral dissolution follows the KINEC v3 database (`weathering_kinec.py`), including enstatite,
  amorphous silica and a Ni-slag glass.
- **Chemistry.** Activity coefficients (`gamma_on`), temperature-dependent carbonate and Al constants, iron tracking
  (`fe_mode`), and conversion of an input pH measured in H₂O or CaCl₂ (`pH_method`).
- **Secondary minerals.** Precipitation of Al, Si and Fe phases and carbonates (`sec_phases`, `carb_scheme`).
- **Soil carbon and soil CO₂.** RothC-26.3 soil organic carbon pools with a soil-gas diffusion closure (`rothc.py`),
  so soil CO₂ is predicted instead of prescribed.
- **Nitrogen.** A light NH₄/NO₃ budget; the acidity of nitrification counts in alkalinity and CO₂ removal (`nitrogen`).
- **Soil water and rock surface.** A van Genuchten–Mualem retention curve (`retention.py`), soil–rock mixture
  porosity (`porosity.py`) and the wetted share of the rock surface (`wet_surface.py`).
- **Field-site inputs.** Frozen-soil handling (`freeze_on`), crop calendars with harvest, observed weather forcing,
  a second rock application, and exchange constants from the soil charge balance (`K_CEC_charge_balance`).
- **Fixes.** Among others, the seasonal rainfall now follows the start month of the run, and the unused
  `biogeochem2psd.py` was removed.

>
>There are several assumptions and caveats still within the model and the changes included – See the documentation `SMEW_Complete_Guide.md` for more details.

## License

This project is licensed under the GNU Affero General Public License v3.0 (AGPL-3.0). See `LICENSE.txt` for details.

## Contact

- Matteo Bertagni, @MatteoBertagni ([matteo.bertagni@polito.it](mailto:matteo.bertagni@polito.it)), for the SMEW model and the published research.
- Esteban Gaitan, ZeroEx ([gaitan@zeroex.com](mailto:gaitan@zeroex.com)), for this release.
