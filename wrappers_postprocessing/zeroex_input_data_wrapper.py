import sys, pathlib

import os
import time; start_time = time.time()
import importlib as imp
import smew
from smew.biogeochem import _PH_TO_SOLUTION
#import figEW

import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib as mpl
import numpy as np
import warnings

# import dill
import pandas as pd
import json

from types import SimpleNamespace

# Plot styling.
#
# Categorical palette is Okabe-Ito (the CVD-safe scientific standard), with two
# substitutions for line legibility on a light surface: the pale yellow #F0E442
# (1.3:1 contrast, invisible as a thin line) becomes a dark gold, and pure black
# becomes a dark gray. Validated with the dataviz palette validator in all-pairs
# mode -- the mode that applies when every series shares one plot and the lines
# cross: worst normal-vision pair dE 15.6 (PASS), worst CVD pair dE 6.3 (warn
# band). The warn band is only legal with a secondary encoding, which is why
# _series_style() dashes slots 5-8: that splits every confusable pair
# (green/pink, orange/vermillion, gold/vermillion) across solid vs dashed.
#
# Colors are assigned by fixed slot order and never cycled, so the same slot
# means the same series across panels.
PALETTE = ['#0072B2',  # blue
           '#E69F00',  # orange
           '#009E73',  # green
           '#7A6A00',  # dark gold
           '#56B4E9',  # sky blue
           '#D55E00',  # vermillion
           '#CC79A7',  # pink
           '#333333',  # dark gray
           '#4b006e'   #royal purple
           ]  

# Stacked-area panels draw from this subset instead of the slot order above.
# The dark gold and dark gray are chosen for line legibility and turn muddy as
# large fills, so fills skip them: blue, orange, green, sky, pink, vermillion.
# Validated in adjacent-pair mode (the mode that applies to a stack): worst
# adjacent CVD dE 9.6, worst adjacent normal-vision dE 16.4 -- both PASS.
FILL_SLOTS = [0, 1, 2, 4, 6, 5]
INK = '#0b0b0b'
INK_SECONDARY = '#52514e'
INK_MUTED = '#898781'
GRID = '#e1e0d9'
AXIS = '#c3c2b7'
SURFACE = '#fcfcfb'

# Line weights. The series are ~260k points over 1800+ days, so dense
# oscillations blob together above ~1.2pt; thin lines with round caps stay
# legible where the trace is spiky.
LW_MAIN = 1.4      # single-series panels (pH, Alk, rock mass, vegetation)
LW_SERIES = 1.0    # multi-series line panels (ions, minerals)
LW_EDGE = 0.8      # boundary line on stacked fills
LW_CONTEXT = 0.9   # secondary/context traces (rain, temp behind vegetation)

XLABEL = 'Time [Days]'


def _apply_style():
    """Figure-wide rcParams. Set here rather than in main() so notebooks that
    call create_plots() directly get the same styling."""
    mpl.rcParams['font.family'] = 'sans-serif'
    mpl.rcParams['font.sans-serif'] = ['Lato', 'Helvetica Neue', 'Helvetica',
                                       'Avenir Next', 'Arial', 'DejaVu Sans']
    # Keep math ($\mu$, $\Omega$, subscripts) in the same face as the body text
    # instead of falling back to DejaVu.
    mpl.rcParams['mathtext.fontset'] = 'custom'
    mpl.rcParams['mathtext.rm'] = 'Helvetica Neue'
    mpl.rcParams['mathtext.it'] = 'Helvetica Neue:italic'
    mpl.rcParams['mathtext.bf'] = 'Helvetica Neue:bold'
    mpl.rcParams['axes.linewidth'] = 0.8
    mpl.rcParams['axes.axisbelow'] = True
    mpl.rcParams['lines.solid_capstyle'] = 'round'
    mpl.rcParams['lines.solid_joinstyle'] = 'round'
    mpl.rcParams['lines.dash_capstyle'] = 'round'
    mpl.rcParams['lines.antialiased'] = True


def _fill_color(i):
    """Color for band `i` of a stacked-area panel."""
    return PALETTE[FILL_SLOTS[i % len(FILL_SLOTS)]]


def _series_style(i):
    """Color + linestyle for categorical slot `i`.

    Slots 5-8 are dashed: the secondary encoding that makes the CVD warn-band
    pairs separable regardless of hue perception.
    """
    color = PALETTE[i % len(PALETTE)]
    linestyle = '-' if i % len(PALETTE) < 4 else (0, (5, 1.5))
    return color, linestyle


def _style_axis(ax):
    ax.set_facecolor(SURFACE)
    ax.spines['top'].set_visible(False)
    for spine in ax.spines.values():
        spine.set_color(AXIS)
        spine.set_linewidth(0.8)
    ax.tick_params(axis='x', colors=INK_SECONDARY, labelsize=8)
    ax.tick_params(axis='y', labelsize=8)
    ax.xaxis.label.set_color(INK)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def _add_legend(ax, ncol=1, **kwargs):
    """Legend above the axes, right-aligned.

    Placed outside the data area on purpose: these series (log-scale weathering
    rates, Omega square waves) fill the plot box, so any in-axes location sits
    on top of lines.
    """
    leg = ax.legend(loc='lower right', bbox_to_anchor=(1.0, 1.005), ncol=ncol,
                     frameon=False, fontsize=8, handlelength=1.7,
                     handletextpad=0.5, columnspacing=1.1, labelspacing=0.3,
                     borderaxespad=0.0, **kwargs)
    for text in leg.get_texts():
        text.set_color(INK_SECONDARY)
    return leg


def _panel_label(ax, label):
    """Panel letter above the axes on the left, opposite the legend."""
    ax.text(0.0, 1.005, label, transform=ax.transAxes, fontsize=11,
            fontweight='bold', color=INK, va='bottom', ha='left')


def _plot_hydroclimatic(ax, model_results):
    color_temp, color_rain, color_moist = PALETTE[5], PALETTE[0], PALETTE[8]

    ax.set_xlabel(XLABEL)
    ax.set_ylabel('Temp (°C)', color=color_temp)
    ax.plot(model_results['t'], model_results['temp_soil'], color=color_temp, linewidth=LW_MAIN, alpha=0.9)
    _style_axis(ax)
    ax.tick_params(axis='y', colors=color_temp, labelsize=8)

    ax_rain = ax.twinx()
    ax_rain.set_ylabel('Rain (mm)', color=color_rain)
    ax_rain.plot(model_results['t'], model_results['rain'] * 1e3, color=color_rain, linewidth=0.7, alpha=0.7)
    ax_rain.tick_params(axis='y', colors=color_rain, labelsize=8)
    ax_rain.grid(False)
    ax_rain.spines['top'].set_visible(False)

    ax_moist = ax.twinx()
    ax_moist.spines['right'].set_position(('outward', 55))
    ax_moist.set_ylabel('s (-)', color=color_moist)
    ax_moist.plot(model_results['t'], model_results['s'], color=color_moist, linewidth=LW_CONTEXT, alpha=0.85)
    ax_moist.tick_params(axis='y', colors=color_moist, labelsize=8)
    ax_moist.grid(False)
    ax_moist.spines['top'].set_visible(False)
    

def _plot_pH_alk(ax, model_results):
    color_pH, color_alk = PALETTE[1], PALETTE[0]

    ax.set_xlabel(XLABEL)
    ax.set_ylabel('pH', color=color_pH)
    ax.plot(model_results['t'], model_results['pH'], color=color_pH, linewidth=LW_MAIN)
    _style_axis(ax)
    ax.tick_params(axis='y', colors=color_pH, labelsize=8)

    ax_alk = ax.twinx()
    ax_alk.set_ylabel(r'[Alk] ($\mu$mol/l)', color=color_alk)
    ax_alk.plot(model_results['t'], model_results['Alk'], color=color_alk, linewidth=LW_MAIN, alpha=0.9)
    ax_alk.tick_params(axis='y', colors=color_alk, labelsize=8)
    ax_alk.grid(False)
    ax_alk.spines['top'].set_visible(False)
    return ax_alk


def _plot_cec(ax, model_results):
    elements = ['f_H', 'f_Na', 'f_K', 'f_Ca', 'f_Mg', 'f_Al']
    labels = [r'f$_\mathrm{H}$', r'f$_\mathrm{Na}$', r'f$_\mathrm{K}$', r'f$_\mathrm{Ca}$', r'f$_\mathrm{Mg}$', r'f$_\mathrm{Al}$']

    cumulative = np.zeros_like(model_results['t'])
    for i, (element, label) in enumerate(zip(elements, labels)):
        color = _fill_color(i)
        y = model_results[element]
        ax.plot(model_results['t'], cumulative + y, color=color, linewidth=LW_EDGE, label=label)
        ax.fill_between(model_results['t'], cumulative, cumulative + y, color=color, alpha=0.55, linewidth=0)
        cumulative = cumulative + y

    ax.set_ylabel('CEC fraction')
    ax.set_xlabel(XLABEL)
    ax.yaxis.tick_right()
    ax.yaxis.set_label_position('right')
    _style_axis(ax)
    return _add_legend(ax, ncol=6)


def _plot_ion_concentrations(ax, model_results):
    """Cation/anion concentration panel.

    Al and Al_w are solved internally in nmol/l (an extra `conv_Al` factor on
    top of the `conv_mol` scaling shared by Ca/Mg/Na/K/H/Si) -- see
    smew/ic.py `f_CEC_to_conc` and smew/biogeochem.py's `Al_s [mol-conv_Al]`
    residual scaling. Divide by `conv_Al` here so they plot on the same
    micromol/l axis as the other ions instead of appearing ~1000x too high.
    """
    ions = ['Ca', 'Mg', 'Na', 'K', 'H', 'Si', 'Al_w', 'Al']
    nmol_ions = {'Al_w', 'Al'}
    conv_Al = model_results['conv_Al']

    for i, ion in enumerate(ions):
        color, linestyle = _series_style(i)
        y = model_results[ion]
        if ion in nmol_ions:
            y = y / conv_Al
        ax.plot(model_results['t'], y, color=color, linestyle=linestyle,
                 linewidth=LW_SERIES, alpha=0.9, label=ion)

    ax.set_ylabel(r'Ion concentration ($\mu$mol/l)')
    ax.set_xlabel(XLABEL)
    _style_axis(ax)
    return _add_legend(ax, ncol=8)


def _plot_carbonate(ax, model_results):
    elements = ['CO3', 'HCO3', 'CO2_w', 'CO2_air']
    labels = [r'[CO$_3^{2-}$]', r'[HCO$_3^{-}$]', r'[CO$_2]_\mathrm{w}$', r'[CO$_2]_\mathrm{a}$']

    cumulative = np.zeros_like(model_results['t'])
    for i, (element, label) in enumerate(zip(elements, labels)):
        color = _fill_color(i)
        y = model_results[element]
        ax.plot(model_results['t'], cumulative + y, color=color, linewidth=LW_EDGE, label=label)
        ax.fill_between(model_results['t'], cumulative, cumulative + y, color=color, alpha=0.55, linewidth=0)
        cumulative = cumulative + y

    ax.set_ylabel(r'$\mu$mol/l')
    ax.set_xlabel(XLABEL)
    ax.yaxis.tick_right()
    ax.yaxis.set_label_position('right')
    _style_axis(ax)
    return _add_legend(ax, ncol=4)


def _plot_weathering_rate(ax, model_results):
    mineral = model_results['mineral']
    for i in range(len(mineral)):
        color, linestyle = _series_style(i)
        ax.plot(model_results['t'], model_results['EW'][i, :] / (model_results['conv_mol'] * 24 * 3600),
                 color=color, linestyle=linestyle, linewidth=LW_SERIES, alpha=0.9, label=mineral[i])

    ax.set_yscale('log')
    ax.set_ylabel(r'Weathering rate (mol m$^{-2}$ s$^{-1}$)')
    ax.set_xlabel(XLABEL)
    _style_axis(ax)
    return _add_legend(ax, ncol=min(len(mineral), 4))


def _plot_omega(ax, model_results):
    mineral = model_results['mineral']
    for i in range(len(mineral)):
        color, linestyle = _series_style(i)
        ax.plot(model_results['t'], model_results['Omega'][i, :], color=color,
                 linestyle=linestyle, linewidth=LW_SERIES, alpha=0.9, label=mineral[i])

    ax.set_ylabel(r'$\Omega$')
    ax.set_xlabel(XLABEL)
    ax.yaxis.tick_right()
    ax.yaxis.set_label_position('right')
    _style_axis(ax)
    return _add_legend(ax, ncol=min(len(mineral), 4))


def _plot_rock_mass(ax, model_results):
    # Normalise by the first nonzero mass: with interpolate_frozen=False, or an application
    # after the first step (t_app > dt), M_rock[0] is 0 and the curve would be all NaN.
    M = np.asarray(model_results['M_rock'], dtype=float)
    applied = M > 0
    if applied.any():
        ax.plot(model_results['t'][applied], M[applied] / M[applied][0] * 100,
                 color=PALETTE[0], linewidth=LW_MAIN)
    ax.set_ylabel('Rock mass (%)')
    ax.set_xlabel(XLABEL)
    _style_axis(ax)


def _plot_vegetation(ax, model_results):
    color_temp, color_veg = PALETTE[5], PALETTE[2]

    ax_temp = ax.twinx()
    ax_temp.set_ylabel('Temp (°C)', color=color_temp)
    ax_temp.plot(model_results['t'], model_results['temp_soil'], color=color_temp, linewidth=LW_CONTEXT, alpha=0.7)
    ax_temp.tick_params(axis='y', colors=color_temp, labelsize=8)
    ax_temp.grid(False)
    ax_temp.spines['top'].set_visible(False)

    ax.plot(model_results['t'], model_results['v'], color=color_veg, linewidth=LW_MAIN)
    ax.set_ylabel(r'Vegetation (g m$^{-2}$)', color=color_veg)
    ax.set_xlabel(XLABEL)
    _style_axis(ax)
    ax.tick_params(axis='y', colors=color_veg, labelsize=8)


def soil_texture_classifier(sand, clay):
    
    """
    Input parameters: typle or list of Sand, Silt, Clay - %
    
    Output - soil type
    
    """
    
    silt = 100 - sand - clay
    #     sand,silt,clay = list(soil_properties)
    assert (type(sand)==float)or(type(sand)==int), 'Houston, we have problems: Sand, Silt, Clay should be float or int (54,4% or 44%)'
    #     assert np.round(silt+clay+sand, decimals=1) == 100, 'Houston, we have problems: Sand, Silt, Clay should be bigger 0 and less 100'
    soil_type='random soil'
    if silt+(1.5*clay)<15:
        soil_type='sand'
    elif silt+(1.5*clay)>=15 and silt+2*clay<30:
        soil_type='loamy sand'
    elif (20>clay>=7 and sand>52 and silt+2*clay>=30) or \
         (clay<7 and silt<50 and silt + 2*clay > 30):
        soil_type='sandy loam'
    elif 7<=clay<27 and 28<=silt<50 and sand<=52:
        soil_type = 'loam'
    elif (50<=silt and 12<=clay<27) or (50<=silt<80 and clay<12):
        soil_type = 'silt loam'
    elif 80<=silt and clay<12:
        soil_type = 'silt'
    elif 20<=clay<=35 and silt<28 and sand>45:
        soil_type = 'sandy clay loam'
    elif 27<=clay<40 and 20<sand<=45:
        soil_type = 'clay loam'
    elif 27<=clay<40 and sand<=20:
        soil_type = 'silty clay loam'
    elif 35<=clay and 45<sand:
        soil_type = 'sandy clay'
    elif 40<=clay and 40<=silt:
        soil_type = 'silty clay'
    elif 40<=clay and sand<=45 and silt<40:
        soil_type = 'clay'
    else:
        soil_type = 'sandy loam'
    
    return soil_type

def read_input_data(project_name, value_col, input_file_name=None):
    # input_file_name: a sheet path that does not follow Projects/<name>/Data_Sheet_<name>.xlsx
    # (e.g. Projects/Earthstone/Data_Sheet_Earthstone_FG.xlsx); None keeps the convention.
    print('--------------------------------------------------------------------------------------')
    print('Reading input files for',project_name,'...')

    input_data = {}
    # Keep the column/field name with the inputs so it can travel through
    # run_SMEW into the results and label the figures.
    input_data['value_col'] = value_col

    repo_root = pathlib.Path(__file__).resolve().parents[1]
    if input_file_name is None:
        input_file_name = repo_root / 'Projects' / project_name / f'Data_Sheet_{project_name}.xlsx'

    # Read single value inputs
    climate_inputs = pd.read_excel(input_file_name,sheet_name='Climatic',usecols=['Parameter',value_col])
    soil_inputs = pd.read_excel(input_file_name,sheet_name='Soil',usecols=['Parameter',value_col])
    feedstock_inputs = pd.read_excel(input_file_name,sheet_name='Feedstock',usecols=['Parameter',value_col])
    plant_inputs = pd.read_excel(input_file_name,sheet_name='Plant',usecols=['Parameter',value_col])
    # Add all values into list
    for df in [climate_inputs,soil_inputs,feedstock_inputs,plant_inputs]:
        new_dict = dict(zip(df['Parameter'], df[value_col]))
        input_data = input_data | new_dict

    # Read multi value inputs
    # Stochastic rain
    rain = pd.read_excel(input_file_name,sheet_name='Rain')
    input_data['lambda_rain'] = np.array(rain['lambda (1/d)'].values)
    input_data['alfa_rain'] = np.array(rain['alfa (mm)'].values)

    # mineralogy
    mineralogy = pd.read_excel(input_file_name,sheet_name='Mineralogy')
    input_data['mineral'] = mineralogy['Mineral (%)'].values
    input_data['rock_f_in'] = np.array(mineralogy[value_col].values) / 100

    # particle size distribution
    psd = pd.read_excel(input_file_name,sheet_name='GrainSizeDistribution')
    input_data['d_in'] = psd['Diameter (μm)'].values*1e-6 # [m]
    input_data['psd_perc_in'] = psd['dist_percent'].values

    # Get texture class from % sand, % silt, % clay if not explicitly specified
    if pd.notna(input_data['texture']):
        input_data['soil'] = input_data['texture'] # use class if specified
    else:
        sand = float(soil_inputs.loc[soil_inputs['Parameter']=='sand',value_col].values[0])
        clay = float(soil_inputs.loc[soil_inputs['Parameter']=='clay',value_col].values[0])
        # Use functio
        input_data['soil'] = soil_texture_classifier(sand,clay)


    print('Input files read successfully.')
    print('--------------------------------------------------------------------------------------')

    return input_data

def _nitrogen_kw(nitrogen, crops, day1, t_end, dt):
    """run_SMEW's nitrogen dict -> biogeochem_balance's: the per-step uptake coefficient
    from the crop calendar (N_frac x (1 - f_BNF) of the crop in the field) unless given."""
    nk = dict(nitrogen)
    if "N_up_frac" not in nk and crops is not None:
        cr = [dict(c, N_up_frac=float(c.get("N_frac", 0.0)) * (1 - float(c.get("f_BNF", 0.0))))
              for c in crops]
        nk["N_up_frac"] = smew.crop_series(cr, "N_up_frac", day1, t_end, dt)
    return nk


def run_SMEW(project_name, input_data, interpolate_frozen=True, seed=None,
             freeze_on=False, rain=None, sec_phases=(), fe_mode="tracer",
             carb_scheme="legacy", sec_A_seed=None, crops=None, porosity=None,
             forcing=None, K_CEC=None, co2_air=None, keyword_add=1, Ks_mult=1.0,
             dt=None, max_substeps=None, sec_rate_mult=None, sec_si_threshold=None,
             som_model="legacy", rothc=None, xi_mode="linear", mix_alpha=1.0,
             pore_model=None, roughness="b20", lambda0=None, mix_form="geometric",
             wrc="laio", vg_params=None, wrc_psi=None, porosity_mix=None, z_mix=None,
             pore_update="auto", nitrogen=None):
    """Run the full SMEW pipeline for a project data sheet.

    nitrogen : item 8, light mineral-N budget (vault "Soil organic matter and
        respiration" §10), passed to smew.biogeochem_balance; None = off (bit-identical).
        Keys: CN, k_nit, Q10, dep_NH4_kgha_yr, dep_NO3_kgha_yr, NH4_0_kgha, NO3_0_kgha,
        N_up_frac. Without N_up_frac and with a crop calendar, the uptake coefficient
        comes from each crop's N_frac x (1 - f_BNF) [g N/g above-ground biomass].

    xi_mode, mix_alpha, mix_form, pore_model, roughness, lambda0 : plan item 1, passed to
        smew.biogeochem_balance (wet surface of the rock and its roughness). The
        defaults are bit-identical. With xi_mode="pore" and pore_model=None the pore
        model is the Carsel & Parrish (1988) class curve of the sheet's texture,
        smew.retention.pore_model_class(soil). With roughness="b20" and no measured
        SSA_in the default lambda = (r / 1 A)^0.35 is used (44-220 for 10 um-1 mm),
        which Kukla et al. (2026) show inflates the surface; a warning says so.

    interpolate_frozen : rewrite the 13 series listed below across frozen steps.
        True is the historical behaviour and stays the default. Pass False to
        get the raw biogeochem output, which is what a golden master needs --
        see the note at that block.
    seed : passed to rain_stoc_season. None keeps the unseeded default, so
        repeated runs differ; an int makes the run reproducible, which is what
        tests/freeze_cases.py uses.
    freeze_on : P4. Stop evaporation, transpiration and leakage while the soil
        is frozen, so the water stops moving at the same moment the chemistry
        is held. False is the historical behaviour and stays the default.
        Vulkaneifel is the only benchmark case that ever freezes, and it is
        frozen 30.6 % of its steps, 43.3 % of all its drainage.
    rain : rainfall [m per step] on the run's grid, np.arange(0, t_end, dt), e.g.
        observed station data. None keeps the stochastic series from the Rain sheet
        (rain_stoc_season), and seed is then the only thing that sets it.
    sec_phases, fe_mode, carb_scheme, sec_A_seed : passed to smew.biogeochem_balance (S1-S4).
        The defaults are bit-identical to runs without secondary phases. Fe(III)
        phases need fe_mode="oxic" and carbonates need carb_scheme="sec".
    crops : a yearly crop calendar for smew.veg_calendar, e.g. soybean then
        safrinha maize: [dict(sow=288, harvest=41, k_v=814, T_v=70), dict(...)].
        It replaces the Plant-sheet T_v, k_v, t0_v, v_in and t_harvest rows, and
        its per-step k_v goes to the moisture, respiration and chemistry. RAI
        and root_d still come from the sheet. None (default) keeps smew.veg.
    K_CEC : {"method": "charge_balance", "table_soil": class, "an_bg_ueq_l": x} (som_model
        "rothc", no porewater): Ca-H from the t0 charge balance (smew.K_CEC_charge_balance).
        Or [K_Ca_Mg, K_Ca_K, K_Ca_Na, K_Ca_Al, K_Ca_H] in model units, e.g. from
        smew.calibrate_K_CEC on a measured soil solution; it replaces the
        texture-class table (smew.K_GT_CEC) for the starting solution and the run.
        Pass the f_CEC that calibrate_K_CEC returned (it may add f_Na). None
        (default) keeps the table.
    co2_air : soil-air CO2 [mol-conv/l of air], the run-mean target of the respiration
        closure, e.g. from uncertainty.porewater.co2_from_alkalinity. None (default)
        keeps 10 x atmospheric.
    sec_rate_mult, sec_si_threshold : {phase: x} passed to biogeochem_balance: rate-constant
        multiplier per kinetic secondary phase and carbonate SI threshold (Model module
        Table 4). None = x1 and 0.
    dt : time step [d]; None (default) = 10 min. With `forcing`, it must be the grid the
        forcing was built on (the launch gate halves it to test convergence).
    max_substeps : passed to biogeochem_balance; None keeps its default (the launch gate's
        retry raises it).
    keyword_add : 1 (default) balances background solute losses, 0 switches it off
        (a structural variant: it changes the counterfactual).
    Ks_mult : multiplier on the texture-class saturated conductivity (default 1).
    som_model : "legacy" (default, smew.respiration: k_dec fitted to co2_air) or "rothc"
        (smew.rothc, item 7 stage O2: RothC-26.3 pools; soil CO2 is then predicted and
        co2_air is ignored). The legacy default is bit-identical to runs before it existed.
    rothc : dict of keyword arguments for smew.rothc (C_input [gC/m2/yr], IOM, dpm_rpm,
        temp_fn, b_min, input_profile, diffusivity, Cm, ...). diffusivity defaults to
        "MQ1961" (the legacy path's D); "SWLR" (Moldrup et al. 2013, Cm), "WLR_Marshall"
        and "Penman1940" are alternatives (vault note §8.10). co2_profile (dict:
        het_efold [m], root_beta, below_frac) sets the closure depth from where CO2 is
        produced (§8.11); None keeps Zr/2. Both reach biogeochem_balance (D_co2, Z_CO2).
        The rothc path also prints soil CO2 against Brook et al. (1983) at the run's AET
        and stores it as data['pco2_brook']. Its "clay" [%] key wins over the Soil-sheet
        `clay` row; one of the two is required. With neither IOM nor C_input given, the
        default is IOM="fit" with smew.rothc's literature soybean+maize input
        (C_INPUT_SOY_MAIZE), falling back to inverse mode, with a warning, when that input
        cannot be fitted. rothc={"IOM": None} forces inverse mode.
    wrc : plan item 1, W3. "laio" (default, bit-identical) is the Laio et al. (2001)
        class table: leakage K_s s^(3+2b), tabulated s_h, s_w, s_i. "vg": one van
        Genuchten curve gives Mualem leakage and s_h, s_w, s_i at the suction
        thresholds wrc_psi = (psi_h, psi_w, psi_i) [MPa] (default -10, -3, -0.03, as Laio 2001;
        smew.retention.wrc_vg). The curve is vg_params = (theta_r, theta_s, alpha
        [1/m], n_vg, K_s [m/d]) or, if None, the Carsel & Parrish (1988) class means
        of the sheet's texture. Ks_mult applies. Porosity is still set by `porosity`;
        the thresholds are water contents, s_x = theta(psi_x)/n. Respiration and
        RothC keep their Laio moisture thresholds (vault note, decision 9).
    porosity_mix : plan item 1, W4. None (default, bit-identical): the rock adds no
        volume. "fill" (grains sit in pores) or "dilute" (grains add bulk volume)
        lowers the layer porosity by V_rock/Zr or n0*V_rock/Zr (smew.porosity), from
        the porosity that `porosity` gives; moisture, respiration and chemistry all
        use it. Static: needs the application at t = 0 and no reapply (a step change
        later in the run is plan item 6). z_mix [m] is the incorporation depth (None
        = Zr); it sets the pore fill fraction of the mixed zone, printed, and with
        xi_mode="pore" and porosity_mix="fill" the pore curve of the mixed zone is
        updated (grains take their pores, smew.porosity.pore_model_filled) when
        pore_update is True, or "auto" and the fill fraction is above 5 %
        (Anand et al. 2026). Ignored when pore_model is given.
    porosity : None (default) keeps the texture-class value from soil_const;
        "measured" uses 1 - rho_bulk/rho_s (rho_s from an optional `rho_s` sheet
        row, default 2.65 g/cm3); a number is used as is.
    forcing : observed climate, the dict from uncertainty.ClimateForcing.smew_forcing
        (keys temp_air, temp_soil, temp_min, temp_max, ET0, rain on the model grid,
        n_days, day1). It replaces the Climatic-sheet sinusoid (smew.temp), the
        sheet-based ET0 and the stochastic rain, and sets the run length to n_days
        (n_years then only drives the yearly printout). The sheet's day1 must agree
        with the forcing's start within 1 day (leap years); the forcing's is used.
        None (default) keeps the sheet-driven forcing.
    """
    print('--------------------------------------------------------------------------------------')
    print('Running SMEW for',project_name,'...')

    # Unpack input variables
    data_in = SimpleNamespace(**input_data)


    # ---------------------------------------- #
    # TIME
    # ---------------------------------------- #

    t_end = 1*365 * data_in.n_years # [d]: number of simulated days
    dt = 1/(24*6) if dt is None else float(dt) # [time resolution (d)]
    if forcing is not None:
        # observed forcing: the run covers exactly the forcing period
        if rain is not None:
            raise ValueError("pass rain inside forcing, not both")
        if abs(int(forcing['day1']) - int(data_in.day1)) > 1:
            raise ValueError(f"sheet day1 {data_in.day1} vs forcing start doy {forcing['day1']}")
        data_in.day1 = int(forcing['day1'])
        t_end = int(forcing['n_days'])
    t=np.arange(0,t_end,dt)

    #units
    conv_mol = 1e6 # Conversion from moles to micromols 
    conv_Al = 1e3  #Conversion for Al species from micromols to nanomols; decreased as there seems to be an error in the Al species conversion. 

    #water balance
    keyword_wb = 1 # 1 = varying soil moisture. 0 = constant soil moisture

    #background inputs of cations and anions
    # keyword_add (argument): 1 = balance background losses, 0 = no addition

    # ---------------------------------------- #
    # HYDROCLIMATE AND WATER BALANCE
    # ---------------------------------------- #

    latitude = data_in.latitude*np.pi/180 # [radians]

    rho_bulk = data_in.rho_bulk*1e6 #soil dry mass (g/m3)   

    s_in = 0.5

    wind = 1*np.ones(len(t)) #[m/s]

    if forcing is not None:
        temp_air, temp_soil, temp_min, temp_max, ET0, rain = (
            np.asarray(forcing[k], dtype=float) for k in
            ('temp_air', 'temp_soil', 'temp_min', 'temp_max', 'ET0', 'rain'))
        for name, arr in (('temp_soil', temp_soil), ('ET0', ET0), ('rain', rain)):
            if len(arr) != len(t):
                raise ValueError(f"forcing {name} has {len(arr)} steps, the run has {len(t)}")
    else:
        #temp [Celsius]
        [temp_air,temp_soil,temp_min,temp_max] = smew.temp(latitude, data_in.temp_av, data_in.temp_ampl_yr, data_in.temp_ampl_d, data_in.Zr,t_end,dt,data_in.day1)

        #ET0 [m/d]
        ET0 = smew.ET0(latitude,data_in.altitude,temp_air,temp_soil,temp_min,temp_max, wind,data_in.albedo,data_in.Zr,data_in.coastal,t_end,dt,data_in.day1)


    #stochastic rain with seasonality [m] (only works with multi-year)
    alfa_rain = data_in.alfa_rain*10**(-3) # Convert from mm to m
    # day1 must be passed so the monthly lambda/alfa align with the start month
    if forcing is not None:
        pass  # rain already set from the observed forcing
    elif rain is None:
        rain = smew.rain_stoc_season(data_in.lambda_rain, alfa_rain, t_end, dt, data_in.day1, seed=seed)
    elif len(rain) != len(t):
        raise ValueError(f"rain has {len(rain)} steps, the run has {len(t)}")

    #vegetation [g/m2]
    # Optional Plant-sheet rows: v_in (biomass at t0_v; absent or empty -> 0, which is a
    # fixed point of smew.veg, i.e. no vegetation -- the historical behaviour),
    # t_harvest (day of year of a yearly harvest) and v_harvest (biomass left after it).
    v_in = getattr(data_in, 'v_in', 0)
    v_in = 0 if pd.isna(v_in) else float(v_in)
    t0_v = data_in.t0_v-data_in.day1
    doy_harvest = getattr(data_in, 't_harvest', np.nan)
    t_harvest = ()
    if pd.notna(doy_harvest):
        first = (float(doy_harvest) - data_in.day1) % 365   # simulation day of the first harvest
        t_harvest = np.arange(first, t_end, 365)
    if crops is None:
        v = smew.veg(v_in, data_in.T_v, data_in.k_v, t0_v, temp_soil, dt,
                     t_harvest=t_harvest, v_harvest=float(getattr(data_in, 'v_harvest', 0) or 0))
        k_v = data_in.k_v
    else:
        v, k_v = smew.veg_calendar(crops, data_in.day1, t_end, dt)

    # porosity: texture class (default), from the measured bulk density, or given
    if porosity is None:
        n_in = None
    elif porosity == "measured":
        rho_s = getattr(data_in, 'rho_s', np.nan)
        rho_s = 2.65 if pd.isna(rho_s) else float(rho_s)
        n_in = 1 - data_in.rho_bulk/rho_s
    else:
        n_in = float(porosity)

    # mixture porosity (plan item 1, W4): static, from the application at t = 0
    pore_fill = None
    if porosity_mix is not None:
        if float(data_in.t_app) > 0 or float(getattr(data_in, 'M_rock_re', 0) or 0) > 0:
            raise ValueError("porosity_mix is static: it needs t_app = 0 and no reapply "
                             "(a porosity step during the run is plan item 6)")
        n0_mix = smew.soil_const(data_in.soil)[5] if n_in is None else n_in
        z_mix_ = data_in.Zr if z_mix is None else float(z_mix)
        V_rock = float(smew.porosity.rock_volume(np.sum(np.atleast_1d(data_in.M_rock_in))))
        n_mix, n_in = smew.porosity.mixed_porosity(n0_mix, V_rock, z_mix_, data_in.Zr,
                                                  porosity_mix)
        pore_fill = smew.porosity.pore_fill_fraction(V_rock, n0_mix, z_mix_)
        print(f"porosity_mix={porosity_mix}: rock {V_rock*1e3:.2f} L/m2 fills "
              f"{100*pore_fill:.1f} % of the pore volume of the top {z_mix_:.2f} m; "
              f"n {n0_mix:.3f} -> mixed zone {n_mix:.3f}, layer {n_in:.3f}")

    # Optional Plant-sheet rows v_f_Ca, v_f_Mg, v_f_K, v_f_Si: measured tissue contents
    # [g/kg dry biomass] for the uptake demand. Absent/empty rows keep the smew default.
    plant_f = np.array([getattr(data_in, f'v_f_{el}', np.nan) for el in ('Ca', 'Mg', 'K', 'Si')],
                       dtype=float) / 1000
    plant_f = None if np.all(np.isnan(plant_f)) else plant_f

    # retention curve of the water balance (plan item 1, W3)
    if wrc == "laio":
        if vg_params is not None or wrc_psi is not None:
            raise ValueError("vg_params and wrc_psi are only used with wrc='vg'")
        wrc_arr = np.empty(0)
    elif wrc == "vg":
        psi = dict(zip(("psi_h", "psi_w", "psi_i"), wrc_psi)) if wrc_psi is not None else {}
        wrc_arr = (smew.retention.wrc_vg(params=vg_params, **psi) if vg_params is not None
                   else smew.retention.wrc_vg(data_in.soil, **psi))
    else:
        raise ValueError(f"wrc must be 'laio' or 'vg', got {wrc!r}")

    #moisture balance (I, Q [m], L, T, E [m/d])
    [s, s_w, s_i, I, L, T, E, Q, Irr, n] = smew.moisture_balance(
        rain, data_in.Zr, data_in.soil, ET0, v, k_v, keyword_wb, s_in,
        t_end, dt, temp_soil, freeze_on, -1.0 if n_in is None else n_in, float(Ks_mult),
        wrc_arr)

    # Set soil moisture to (almost) zero at negative soil temperatures = freezing
    #
    # This line predates P4 and does two jobs at once. It is a physical claim --
    # no liquid water when frozen -- and a plotting sentinel, since `mask =
    # s != 0.01` below builds the filtered series the figures use.
    #
    # With freeze_on the physical claim now lives in moisture_balance, where it
    # can actually stop the fluxes; this only rewrites `s` AFTER E, T and L have
    # been computed from it, so on its own it never stopped anything draining.
    # The chemistry never reads these values either -- through a frost the model
    # resumes from the last UNFROZEN step -- so it is left in place as the
    # plotting sentinel it effectively is, rather than quietly removed here.
    s[temp_soil<0]=0.01

    # Create filtered version for plots
    x = np.arange(len(s))
    mask = s != 0.01  # other parameters are zero where T_soil < 0
    s_filtered = np.interp(x, x[mask], s[mask])  # interpolation     

    # ---------------------------------------- #
    # ORGANIC CARBON and RESPIRATION
    # ---------------------------------------- #

    CO2_atm = smew.CO2_atm(conv_mol)

    #initial pCO2
    CO2_air_in = 10*CO2_atm if co2_air is None else float(co2_air) # CO2 in soil air [mol-conv/l] 
    ratio_aut_het = 1

    ###################### 

    #Initial organic carbon
    SOC_in = rho_bulk*data_in.SOC_perc/100 #[gOC/m3]

    #SOC balance and respiration
    rothc_info = None
    co2_closure = {}
    if som_model == "legacy":
        [SOC, r_het, r_aut, D] = smew.respiration(data_in.ADD, SOC_in, CO2_air_in, ratio_aut_het, data_in.soil, s, v, k_v, data_in.Zr, temp_soil,dt,conv_mol, n_in=n_in)
    elif som_model == "rothc":
        kw = dict(rothc or {})
        clay = kw.pop("clay", None)
        if clay is None:
            clay = getattr(data_in, 'clay', np.nan)
        if clay is None or pd.isna(clay):
            raise ValueError("som_model='rothc' needs clay [%]: a Soil-sheet `clay` row or rothc={'clay': ...}")
        # default initialisation (decision 2026-11-12): IOM fitted so a literature
        # soybean+maize input holds the measured SOC. If that input would hold MORE than
        # the measured SOC (soil still accumulating, or a wetter/warmer site), the fit is
        # impossible: fall back to inverse mode (Falloon IOM) and say so.
        if "IOM" not in kw and "C_input" not in kw:
            kw.update(IOM="fit", C_input=smew.C_INPUT_SOY_MAIZE)
            if abs(data_in.Zr - 0.3) > 1e-9:
                print(f"RothC: default C_input is for 0-30 cm; Zr = {data_in.Zr} m")
        rothc_args = (SOC_in, float(clay), temp_soil, s, v, k_v, data_in.Zr, data_in.soil, dt, conv_mol)
        try:
            SOC, r_het, r_aut, D, rothc_info = smew.rothc(
                *rothc_args, ratio_aut_het=ratio_aut_het, n_in=n_in, **kw)
            rothc_info["init"] = "IOM fit" if kw.get("IOM") == "fit" else (
                "inverse" if kw.get("C_input") is None else "given input")
        except ValueError as e:
            if kw.get("IOM") != "fit" or "IOM would be negative" not in str(e):
                raise
            print(f"RothC WARNING: {e}. Falling back to inverse mode (Falloon IOM).")
            kw.pop("IOM"); kw.pop("C_input")
            SOC, r_het, r_aut, D, rothc_info = smew.rothc(
                *rothc_args, ratio_aut_het=ratio_aut_het, n_in=n_in, **kw)
            rothc_info["init"] = "inverse (IOM fit impossible)"
        # the SOM module sets the soil-CO2 closure: D only if not biogeochem's own MQ,
        # Z_CO2 only if a production profile was given (else biogeochem's Zr/2)
        if rothc_info['diffusivity'] != "MQ1961":
            co2_closure['D_co2'] = D
        if rothc_info['Z_CO2'] is not None:
            co2_closure['Z_CO2'] = rothc_info['Z_CO2']
        print(f"RothC: input {rothc_info['C_input_g_m2_yr']:.4g} gC/m2/yr, IOM {rothc_info['IOM']:.4g} gC/m2, "
              f"mean modifier {rothc_info['m_mean']:.3g}, respired fraction {rothc_info['resp_frac']:.3f}, "
              f"D model {rothc_info['diffusivity']}")
    else:
        raise ValueError(f"som_model must be 'legacy' or 'rothc', got {som_model!r}")

    # ---------------------------------------- #
    # SOIL BIOGEOCHEMISTRY
    # ---------------------------------------- #

    #CEC 
    CEC_tot = data_in.CEC_tot*1e-5*rho_bulk*data_in.Zr*conv_mol # [mol_c]

    f_CEC_in = np.array([data_in.f_Ca_in, data_in.f_Mg_in, data_in.f_K_in, data_in.f_Na_in, data_in.f_Al_in, data_in.f_H_in]) 
    if abs(sum(f_CEC_in)-1) > 1e-3:
        raise ValueError("Sum of fractions must be 1")

    # pH_method (optional Soil-sheet row): the solution pH_in was measured in. biogeochem_balance
    # converts it to the soil-solution pH itself (P6); the starting solution is built here,
    # so it must get the same converted pH. Sheets without the row keep "solution" (no offset).
    pH_method = getattr(data_in, 'pH_method', 'solution')
    if not isinstance(pH_method, str):  # an empty cell reads as NaN
        pH_method = 'solution'
    pH_ic = data_in.pH_in - _PH_TO_SOLUTION[pH_method]

    # Optional second application of the same feedstock: M_rock_re [g/m2] at t_app_re [d]
    # (input_data keys, e.g. set by wrapper v2 scenarios). Absent or 0 -> single application.
    M_rock_re = float(getattr(data_in, 'M_rock_re', 0) or 0)
    reapply = (float(data_in.t_app_re), M_rock_re) if M_rock_re > 0 else None

    # K_CEC={"method": "charge_balance", "table_soil": ..., "an_bg_ueq_l": ...}: no porewater.
    # The t0 solution carries the alkalinity of the solution pH at the SOM module's day-0
    # soil CO2 (the same closure biogeochem starts from) plus background strong anions;
    # only Ca-H is set from that, the other selectivities are the texture table's.
    if isinstance(K_CEC, dict):
        if K_CEC.get("method") != "charge_balance" or som_model != "rothc":
            raise ValueError("K_CEC dict needs method 'charge_balance' and som_model='rothc'")
        Z0 = co2_closure.get('Z_CO2', data_in.Zr / 2 if data_in.Zr <= 0.3 else 0.15)
        D0 = (co2_closure['D_co2'] if 'D_co2' in co2_closure
              else smew.gas_diffusivity(s, n, "MQ1961"))[0]
        CO2_air0 = (r_het[0] + r_aut[0]) * Z0 / (1000 * D0) + smew.CO2_atm(conv_mol)
        k1, k2, k_w, k_H = smew.K_C(temp_soil[0] + 273.15, conv_mol)
        H0 = 10 ** (-pH_ic) * conv_mol
        co2_w0 = k_H * CO2_air0
        alk0 = k1 * co2_w0 / H0 + 2 * k1 * k2 * co2_w0 / H0 ** 2 - H0 + k_w / H0
        an_bg = float(K_CEC.get("an_bg_ueq_l", 0.0)) * conv_mol / 1e6
        # x(1 + 1e-6): with an_bg = 0 the cations equal Alk exactly, and biogeochem's own
        # t0 recomputation (other operation order) then gives An = -1e-16 in ~half the runs
        # ("Not enough cations"). 1 ppm of the charge is chemically nil.
        K_CEC = smew.K_CEC_charge_balance(f_CEC_in, pH_ic, max(alk0, 0.0) * (1 + 1e-6) + an_bg,
                                          K_CEC.get("table_soil", data_in.soil), conv_mol)
        if rothc_info is not None:
            rothc_info["ic"] = dict(CO2_air0_ppm=CO2_air0 / conv_mol * 22.41e6,
                                    alk0=alk0, an_bg=an_bg, K_CEC=list(K_CEC))

    # T_K: the starting solution is built with the Al ladder the model steps with,
    # at the temperature it starts at (see the note at the top of smew/ic.py)
    [conc_in, K_CEC] = smew.f_CEC_to_conc(f_CEC_in, pH_ic, data_in.soil, conv_mol, conv_Al,
                                          T_K=temp_soil[0] + 273.15, K_CEC=K_CEC)

    # ic_al_cap / ic_al_hold (optional Soil-sheet rows, S1.0): cap the initial dissolved Al at
    # the phase's solubility. Sheets give f_CEC and derive the water from it, so the default
    # keeps both and recalibrates K_Ca_Al. "none" in the ic_al_cap row switches the cap off.
    ic_al_cap = getattr(data_in, 'ic_al_cap', 'Al(OH)3(a)')
    if not isinstance(ic_al_cap, str):  # an empty cell reads as NaN
        ic_al_cap = 'Al(OH)3(a)'
    if ic_al_cap.strip().lower() == 'none':
        ic_al_cap = None
    ic_al_hold = getattr(data_in, 'ic_al_hold', 'K_Ca_Al')
    if not isinstance(ic_al_hold, str):
        ic_al_hold = 'K_Ca_Al'

    # BUG (L0019/L0020, see LEARNINGS.md): data_in.d_in is already converted
    # um->m in read_input_data (line 384). This re-multiplies by 1e-6, making
    # every diameter ~1e6x too small, which inflates the fractal SSA estimate
    # into the thousands-of-m2/g range and can crash biogeochem_balance on the
    # very first timestep for a large day-0 feedstock application.
    # d_in = data_in.d_in*1e-6 # [m]
    d_in = data_in.d_in # [m] -- already in meters from read_input_data
    psd_perc_in = data_in.psd_perc_in/100

    #print(sum(psd_perc_in))

    # plan item 1: wet surface and roughness
    if xi_mode == "pore" and pore_model is None:
        pore_model = smew.retention.pore_model_class(data_in.soil)
        if porosity_mix == "fill" and (pore_update is True or (
                pore_update == "auto" and pore_fill > smew.porosity.PORE_FILL_UPDATE)):
            a0 = float(np.atleast_1d(mix_alpha)[0])
            *pore_model, V_fill, V_disp = smew.porosity.pore_model_filled(
                pore_model, n0_mix, z_mix_, d_in, V_rock * psd_perc_in / np.sum(psd_perc_in),
                alpha=a0, form=mix_form, full=True)
            pore_model = tuple(pore_model)
            print(f"pore curve of the mixed zone updated: {100*V_fill/V_rock:.0f} % of the rock "
                  f"volume took pores, {100*V_disp/V_rock:.0f} % is coarser than the soil's "
                  f"pores and pushed it aside")
    if data_in.M_rock_in > 0 and not np.any(np.asarray(data_in.SSA_in, dtype=float) > 0) \
            and not (roughness == "const" and lambda0 is not None):
        warnings.warn("SSA_in (BET) is missing: the rock surface comes from the default "
                      "roughness lambda = (r/1 A)^0.35, 44-220 at 10 um-1 mm, which Kukla et "
                      "al. (2026) show inflates it; measure BET or pass roughness='const', "
                      "lambda0=1-10", stacklevel=2)

    data = smew.biogeochem_balance(
        n, s, L, T, I, v, k_v, data_in.RAI, data_in.root_d, data_in.Zr, r_het, r_aut, D, temp_soil, 
        data_in.pH_in, conc_in, f_CEC_in, K_CEC, CEC_tot, data_in.Si_in, data_in.CaCO3_in, data_in.MgCO3_in, 
        data_in.M_rock_in, data_in.t_app, data_in.mineral, data_in.rock_f_in, d_in, psd_perc_in, data_in.SSA_in, data_in.diss_f, dt, conv_Al, conv_mol, keyword_add,
        pH_method=pH_method, reapply=reapply, ic_al_cap=ic_al_cap, ic_al_hold=ic_al_hold,
        sec_phases=sec_phases, fe_mode=fe_mode, carb_scheme=carb_scheme, plant_f=plant_f,
        sec_A_seed=sec_A_seed, sec_rate_mult=sec_rate_mult, sec_si_threshold=sec_si_threshold,
        xi_mode=xi_mode, mix_alpha=mix_alpha, pore_model=pore_model,
        roughness=roughness, lambda0=lambda0, mix_form=mix_form,
        **({} if nitrogen is None else dict(nitrogen=_nitrogen_kw(nitrogen, crops, data_in.day1, t_end, dt))),
        **({} if max_substeps is None else dict(max_substeps=int(max_substeps))),
        **co2_closure)

    # Interpolate zeros during frozen periods
    #
    # NOTE: this rewrites the 13 series below in place, so the raw biogeochem
    # output is not recoverable from what this function returns. On a
    # Vulkaneifel-climate January start that is ~30% of the record, and up to
    # 7.6 pH units. It matters for golden-master tests, which otherwise pin the
    # model and this interpolation together and cannot tell a regression in one
    # from a change in the other.
    #
    # interpolate_frozen=False returns the raw series instead. Default unchanged.
    if interpolate_frozen:
        for  param in ['pH', 'Alk', 'M_rock', 'f_Ca', 'f_Mg', 'f_K', 'f_Na', 'f_H', 'f_Al', 'HCO3', 'CO3', 'CO2_air','CO2_w']:
            y = data[param]
            x = np.arange(len(y))
            # find where to interpolate
            mask = y != 0  # zero values where T_soil < 0
            data[param] = np.interp(x, x[mask], y[mask])  # interpolation

    # include parameters not returned by biogeochem
    data['t'] = t
    data['rain'] = rain
    data['ET0'] = ET0
    data['forcing_params'] = None if forcing is None else forcing.get('params')
    data['v'] = v
    data['s_filtered'] = s_filtered
    data['value_col'] = input_data.get('value_col')

    if som_model == "rothc":
        # only on the new path, so the legacy output (and the golden masters) keep their keys
        data['SOC'] = SOC             # [gOC/m3], for smew.ledger's organic-carbon row
        data['rothc'] = rothc_info    # pools, per-step input, modifiers
        # yardstick: Brook et al. (1983) soil pCO2 at this run's AET (vault note §8.11)
        data['pco2_brook'] = b = smew.pco2_vs_brook(data['CO2_air'], T, E, v, dt, conv_mol)
        # annual respiration [g C/m2/yr], run mean: the SRDB check (vault note §8.2 point 11;
        # Brazilian cropland Rs median 783, IQR 439-1149)
        MM_C = smew.MM(conv_mol)[5]
        data['resp_annual'] = r = dict(
            R_h=float(np.mean(r_het) * 365 * MM_C), R_a=float(np.mean(r_aut) * 365 * MM_C),
            C_input=float(rothc_info['C_input_g_m2_yr']))
        r['R_s'] = r['R_h'] + r['R_a']
        print(f"Respiration: R_h {r['R_h']:.0f}, R_a {r['R_a']:.0f}, R_s {r['R_s']:.0f} g C/m2/yr "
              f"(SRDB Brazilian cropland R_s median 783, IQR 439-1149)")
        print(f"Soil CO2: growing-season mean {b['smew_gs_mean_ppm']:.4g} ppm vs Brook (1983) "
              f"{b['brook_ppm']:.4g} ppm at AET {b['AET_mm_yr']:.0f} mm/yr (ratio {b['ratio']:.2f})")

    '''
    Print rock weathering fractions for every year
    '''
    # Relative to the applied mass: M_rock[0] is 0 when t_app > 0 (rock lands later in the run)
    applied = np.flatnonzero(np.asarray(data['M_rock']) > 0)
    for i in range(0,int(data_in.n_years)+1):
        idx = np.where(data['t'] == i*365)[0]
        if len(applied) == 0:
            break
        idx = np.maximum(idx, applied[0])  # before the application, report the applied state
        weathered_fraction = (1-data['M_rock'][idx]/data['M_rock'][applied[0]])*100
        print('Weathered fraction in year ',i,':',weathered_fraction,'idx:',idx)

    print('Model run finished.')
    print('--------------------------------------------------------------------------------------')

    return data

def create_plots(project_name, model_results, value_col=None, out_dir=None, title_suffix=None):
    """Draw the standard output figure set.

    value_col : the field/column being modelled, used in the figure title.
        Defaults to whatever read_input_data recorded and run_SMEW carried
        through, so callers normally do not need to pass it; pass it
        explicitly to override, or for results produced before that existed.
    out_dir : directory the figures are written to. None keeps the historical
        Projects/<project_name>/ (overwriting the tracked out*.png there); the
        batch wrapper passes one directory per run so runs don't overwrite
        each other.
    title_suffix : extra text appended to the figure title (e.g. the batch
        run's parameter values).
    """
    print('--------------------------------------------------------------------------------------')
    print('Plotting outputs for',project_name,'...')

    if value_col is None:
        value_col = model_results.get('value_col')

    repo_root = pathlib.Path(__file__).resolve().parents[1]
    project_path = repo_root / 'Projects' / project_name if out_dir is None else pathlib.Path(out_dir)
    project_path.mkdir(parents=True, exist_ok=True)

    _apply_style()

    # Create a figure and subplots
    #
    # Panel layout:
    #   1 (row 0, full width): hydroclimatic forcing
    #   2 (row 1): pH/Alk (left) | CEC (right)
    #   3 (row 2): ion concentrations (left) | carbonate system (right)
    #   4 (row 3): weathering rate, log scale (left) | Omega (right)
    #   5 (row 4): rock mass (left) | vegetation (right)
    fig = plt.figure(figsize=(12, 16))
    fig.patch.set_facecolor(SURFACE)
    gs = gridspec.GridSpec(5, 2)

    axs1 = plt.subplot(gs[0, :])
    _plot_hydroclimatic(axs1, model_results)

    axs2 = plt.subplot(gs[1, 0])
    _plot_pH_alk(axs2, model_results)
    axs3 = plt.subplot(gs[1, 1])
    _plot_cec(axs3, model_results)

    axs4 = plt.subplot(gs[2, 0])
    _plot_ion_concentrations(axs4, model_results)
    axs5 = plt.subplot(gs[2, 1])
    _plot_carbonate(axs5, model_results)

    axs6 = plt.subplot(gs[3, 0])
    _plot_weathering_rate(axs6, model_results)
    axs7 = plt.subplot(gs[3, 1])
    _plot_omega(axs7, model_results)

    axs8 = plt.subplot(gs[4, 0])
    _plot_rock_mass(axs8, model_results)
    axs9 = plt.subplot(gs[4, 1])
    _plot_vegetation(axs9, model_results)

    #-------------------------------------------------------------------
    #plot labels
    panel_axes = [axs1, axs2, axs3, axs4, axs5, axs6, axs7, axs8, axs9]
    panel_labels = ['(a)', '(b)', '(c)', '(d)', '(e)', '(f)', '(g)', '(h)', '(i)']
    for ax, label in zip(panel_axes, panel_labels):
        _panel_label(ax, label)

    #plotting
    # suptitle before tight_layout, with rect reserving the top strip -- called
    # after, it would sit on top of panel (a)'s legend row.
    title = f'Project: {project_name}'
    if value_col:
        title = f'{title} – {value_col}'
    if title_suffix:
        title = f'{title} – {title_suffix}'
    fig.suptitle(title, fontsize=14, fontweight='bold', color=INK, y=0.998)
    plt.tight_layout(pad=0.4, h_pad=1.6, rect=[0, 0, 1, 0.982])
    plt.savefig(project_path / 'out.png', dpi=300, facecolor=SURFACE)
    plt.close(fig)

    # ----------------------------------------------------------------------------------------------------------------------------
    # Separate exports for panels 2, 3 and 4, alongside the main figure
    # ----------------------------------------------------------------------------------------------------------------------------
    panel_exports = [
        ('out_panel2_pH_CEC.png', _plot_pH_alk, _plot_cec, ('(a)', '(b)')),
        ('out_panel3_ions_carbonate.png', _plot_ion_concentrations, _plot_carbonate, ('(a)', '(b)')),
        ('out_panel4_weathering_omega.png', _plot_weathering_rate, _plot_omega, ('(a)', '(b)')),
    ]
    for filename, plot_left, plot_right, labels in panel_exports:
        fig_p, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(12, 4.6))
        fig_p.patch.set_facecolor(SURFACE)
        plot_left(ax_left, model_results)
        plot_right(ax_right, model_results)
        _panel_label(ax_left, labels[0])
        _panel_label(ax_right, labels[1])
        plt.tight_layout(pad=0.4)
        plt.savefig(project_path / filename, dpi=300, facecolor=SURFACE)
        plt.close(fig_p)

    print('Figures completed.')
    print('--------------------------------------------------------------------------------------')




def main():
    # Set plot parameters (create_plots applies the same style itself, so
    # notebooks calling it directly get identical output)
    _apply_style()

    project = 'Vulkaneifel'
    field_name = 'Field C'

    input_data = read_input_data(project_name=project,value_col=field_name)
    output_data = run_SMEW(project_name=project,input_data=input_data)
    create_plots(project_name=project,model_results=output_data,value_col=field_name)

        




if __name__ == '__main__':
    main()


