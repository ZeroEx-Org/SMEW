# SPDX-License-Identifier: AGPL-3.0-only

import smew

from smew.biogeochem import (
    biogeochem_balance
)

from smew.constants import (
    D_0,
    Dw_0,
    CO2_atm,
    plant_nutr_f,
    soil_const,
    carb_weath_const,
    min_const,
    K_GT_CEC,
    K_Al,
    log_K_AlOH3,
    sec_phase,
    sec_log_K,
    sec_k,
    sec_k_ppt,
    sec_k_age,
    Fe3_free_fraction,
    FE3_SPECIES_Z_A0,
    FE_PHASES,
    CARB_PHASES,
    K_C,
    MM
)

from smew.hydroclimatic import (
    temp,
    ET0,
    rain_stoc,
    rain_stoc_season,
    soil_temp_obs,
    ET0_obs,
    forcing_obs
)

from smew.stoch_lambda_alpha import (
    stoch_lambda_alpha
)

from smew.ic import (
    conc_to_f_CEC,
    f_CEC_to_conc,
    total_to_f_CEC_and_conc,
    f_CEC_and_conc_to_K,
    calibrate_K_CEC,
    K_CEC_charge_balance,
    Amann,
    Kelland
)

from smew.activity import (
    ionic_strength,
    gammas,
    dh_coeffs,
    effective_constants
)

from smew.weathering import (
    psd_evol,
    sil_Wr,
    sil_Omega,
    carb_W
)

from smew.moisture import (
    moisture_balance
)

from smew.organic_carbon import (
    respiration
)

from smew.rothc import (
    rothc,
    gas_diffusivity,
    z_eff,
    efold_from_layers,
    efold_roots,
    brook_pco2,
    pco2_vs_brook,
    D_MODELS,
    C_INPUT_SOY_MAIZE
)

from smew.vegetation import (
    veg,
    veg_calendar,
    active_crop,
    crop_series,
    up_act
)

from smew.complementary import (
    fig_CEC,
    fig_IC,
    mov_avg
)

# plan item 1: retention curve and wet surface of the rock (smew.retention.*,
# smew.wet_surface.* are the full modules)
from smew import retention, wet_surface, porosity
from smew.retention import (
    pore_model_vg,
    pore_model_class,
    pore_model_table,
    zeta_w,
    wrc_vg,
    mualem_K
)
