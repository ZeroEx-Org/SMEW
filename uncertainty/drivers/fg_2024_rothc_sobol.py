# SPDX-License-Identifier: AGPL-3.0-only
"""Stage 7 Sobol on the RothC parameter space, Earthstone FG 2024 (T14U), run 2026-12-02.

Space: uncertainty/spaces/smew_fg_2024_rothc.yaml with b_min 0.2 default, co2_Cm U(0.3, 1.0),
below_frac 0.2 fixed (commit d4f0483). Sampled = the Morris-retained union
(runs/FG_2024/2026-12-01/rothc_morris/retained_union.csv) minus 'variant', which is fixed to
V1_no_background (vault decision 42): 8 factors + Unit. Fixed factors sit at the Morris
conservative end; where mu* < 1 % (sign = noise) the same u as the 2026-11-12 Stage 7.
Design: 400 LHS train + 100 test, GP emulator per output, Sobol from the emulator.
Outputs (results.jsonl, design.json, sobol_*.csv, emulator_validation.csv) go to
Projects/Earthstone/runs/FG_2024/2026-12-02/rothc_sobol/ (git-ignored; field data).
Needs the local data sheet and CHIRPS cache; ~2 h on 12 workers.

Result (2026-12-02): 0 failed runs; emulator Q2 0.995 / 0.996 / 0.9999.
Total-effect ST (linear), RP1 net CDR: diss_f_glass 0.61, cec_fraction 0.28,
diss_f_forsterite 0.25, Unit 0.046, climate_water 0.039, ph_offset 0.038, Ks_mult 0.012,
co2_Cm 0.006. Soil CO2: Ks_mult 0.58, co2_Cm 0.35, climate 0.10; 5/50/95 % 8.4k/12.6k/20.5k
ppm = 0.7/1.2/2.3x Brook.

Finding: next to the dissolution constants (glass, forsterite), mineralogy and CEC retention,
soil CO2 is a minor driver of CDR. Regression over the 500 runs: CDR ~ CO2^0.56 (pH -0.19 per
decade CO2, buffered by the exchanger; weathering ~ CO2^0.33), but soil CO2 spans only 0.39
decades against ~2.5 decades of CDR from the dissolution factors, and CO2 is never limiting as
a reactant (~30 t CO2/ha/yr respired vs <= 0.06 t/ha captured). Caveat: a bias in the CO2
level still passes into CDR (2x CO2 -> ~1.5x CDR); low-CEC soils would show a larger CO2 index.
"""
import json
import pathlib
import sys

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from uncertainty.parameter_space import ParameterSpace  # noqa: E402
from uncertainty.emulator import SobolStudy  # noqa: E402
from uncertainty.executor import LocalExecutor  # noqa: E402
from uncertainty.rtm_model import build_smew_model  # noqa: E402

# v2 (2026-12-02, after 8d90c0b): FG crop calendar soy + safrinha maize; som_C_input sampled
# (added after the Morris screen, bfe8b68). v1 = rothc_sobol (soy only, input fixed at 630).
OUT = REPO / "Projects/Earthstone/runs/FG_2024/2026-12-02/rothc_sobol_v2"
SPACE = str(REPO / "uncertainty/spaces/smew_fg_2024_rothc.yaml")
SAMPLED = ["diss_f_forsterite", "diss_f_glass", "Ks_mult", "ph_offset", "cec_fraction",
           "rain_mult", "et0_mult", "co2_Cm", "som_C_input"]
FIXED = dict(soil_draw=1.0, t_app=1.0, sow_shift=0.0, tsoil_off=0.0, T_v_mult=0.0,  # Morris sign
             rho_bulk=1.0, harvest_index=1.0, dT=0.0, sec_rate_carbonate=1.0,      # as 2026-11-12
             sec_si_threshold_carbonate=0.0, sec_rate_clay=0.0)
OUTPUTS = ["RP1__net_cdr_t_ha", "run__net_cdr_t_ha", "diag_soil_co2_gs_ppm", "diag_R_s_gC_m2_yr"]


def main():
    import pandas as pd
    OUT.mkdir(parents=True, exist_ok=True)
    space = ParameterSpace.load(SPACE)
    st = SobolStudy(space, SAMPLED, FIXED, variant="V1_no_background")
    tasks = st.design(400, "train") + st.design(100, "test", seed=2)
    with open(OUT / "design.json", "w") as f:
        json.dump(dict(sampled=SAMPLED, fixed_u=FIXED, units=st.units, variant=st.variant,
                       space=SPACE, n_train=400, n_test=100), f, indent=1)
    kw = dict(space_path=SPACE, sheet=str(REPO / "Projects/Earthstone/Data_Sheet_Earthstone_FG.xlsx"),
              sheet_col="T14U",
              chirps_cache=str(REPO / "Projects/Earthstone/Field_data/chirps_v3_monthly_awn_stations.csv"))
    table = LocalExecutor(build_smew_model, kw, n_workers=12, timeout_s=600,
                          results=str(OUT / "results.jsonl")).run(tasks)
    bad = (table["status"] != "ok").sum()
    print(f"runs {len(table)}, failed {bad}", flush=True)
    val = []
    for out in OUTPUTS:
        if out not in table:
            print("missing output", out)
            continue
        emu = st.fit(table, out)
        v = st.validate(emu, table)
        val.append(v)
        print(out, {k: v[k] for k in ("n_test", "Q2_log10", "Q2_linear")}, flush=True)
        si = st.sobol(emu)
        si.to_csv(OUT / f"sobol_{out}.csv", index=False)
        print(si[si.scale == "linear"].sort_values("ST", ascending=False).to_string(index=False), flush=True)
    pd.DataFrame(val).to_csv(OUT / "emulator_validation.csv", index=False)


if __name__ == "__main__":
    main()
