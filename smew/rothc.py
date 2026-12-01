# SPDX-License-Identifier: AGPL-3.0-only
"""RothC-26.3 soil organic carbon turnover as SMEW's respiration source (item 7, stage O2).

A drop-in alternative to smew.respiration: same forcing in, same (SOC, r_het, r_aut, D)
out, so biogeochem_balance is untouched. Nothing calls it unless asked, so every
existing run is bit-identical.

The model (Coleman & Jenkinson 1996, RothC-26.3; constants as in the 2014 users' guide,
https://repository.rothamsted.ac.uk/id/eprint/32629):

  pools  DPM, RPM, BIO, HUM (decomposing) and IOM (inert)        [gC/m2]
  decay  each step a pool loses  Y*(1 - exp(-a*b*c*k*dt/365)),  k = 10, 0.3, 0.66, 0.02 /yr
  split  of what decays, x/(1+x) is respired, the rest goes 46 % BIO / 54 % HUM,
         x = 1.67*(1.85 + 1.60*exp(-0.0786*clay%))
  input  plant carbon, split DPM:RPM (1.44 for crops)

Departures from RothC, all forced by SMEW's daily-to-sub-daily step:
  * a(T) is evaluated on soil temperature at every step, not on monthly mean air
    temperature. The curve is RothC's own; only its argument changes.
  * b (moisture) is SMEW's Laio-point moisture factor f_s (the one smew.respiration
    uses) instead of RothC's monthly topsoil moisture deficit, which needs pan
    evaporation and a monthly bookkeeping that a sub-daily model does not have.
    b_min sets RothC's floor: 0.2 (the original) by default since 2026-12-01; 0 keeps f_s.
  * c (plant cover) is 0.6 while the crop is growing (v > 0) and 1.0 on bare soil,
    step by step rather than month by month.

Initialisation ("inverse mode", the standard RothC practice): the pools are put at
the equilibrium of the run's mean rate modifier, and the annual input is the one that
holds the measured SOC there. The system is linear, so this is one linear solve, no
spin-up loop. IOM follows Falloon et al. (1998), IOM = 0.049*SOC^1.139 [t C/ha].
"""
import numpy as np
from numba import njit

import smew

# RothC-26.3 rate constants [1/yr]: DPM, RPM, BIO, HUM
K_ROTHC = np.array([10.0, 0.3, 0.66, 0.02])
F_BIO = 0.46                 # share of the non-respired carbon going to BIO (rest HUM)
COVER_FACTOR = 0.6           # c under a growing crop (1.0 bare)
T_A_ONE = 9.2907             # [degC] where RothC's a(T) = 1, the reference of K_ROTHC
# Plant C input for a soybean + safrinha-maize no-till year, all residues kept, 0-30 cm
# [gC/m2/yr]: central of 530-700 from Bolinder et al. (2007) allometry and IPCC (2019)
# Tables 11.1a/11.2 at Goias yields (vault: "Soil organic matter and respiration" §8.3).
# A literature placeholder until yields or a respiration measurement exist.
C_INPUT_SOY_MAIZE = 630.0

# Soil-gas diffusivity models, D/D_0 as a function of air-filled porosity eps = n(1-s)
# and total porosity n. The soil CO2 closure (biogeochem.py) is set by D (vault note
# "Soil organic matter and respiration" §8.6, §8.9-8.10).
#   "MQ1961"       Millington & Quirk (1961): eps^(10/3)/n^2 = (1-s)^(10/3) n^(4/3),
#                  smew.respiration's form; the default (field checks: Tang et al. 2003
#                  -9 %, Pingintha et al. 2010 +70 % vs chamber, both dry soils)
#   "SWLR"         Moldrup et al. (2013, VZJ 12(3)) structure-dependent WLR:
#                  eps^(1 + Cm n) * (eps/n); Cm = 1 repacked, 2.1 average of 290 intact
#                  soil cores (their best model), 3 lower limit, 0.3 realistic upper limit
#   "WLR_Marshall" Moldrup et al. (2000): eps^2.5/n = SWLR at Cm = 1, n = 0.5; for sieved,
#                  repacked soil (Moldrup 2013: RMSE ~3x SWLR(2.1) on intact soils)
#   "Penman1940"   Penman (1940): 0.66 eps (upper bound; Moldrup 2013: "huge overpredictions")
D_MODELS = ("MQ1961", "SWLR", "WLR_Marshall", "Penman1940")


def gas_diffusivity(s, n, model="MQ1961", Cm=2.1):
    """Soil CO2 diffusivity [m2/d] for relative moisture s [-] and porosity n [-].
    Cm is the SWLR media complexity factor (used only by model="SWLR")."""
    s = np.asarray(s, dtype=float)
    D_0 = smew.D_0()
    eps = n * (1 - s)
    if model == "MQ1961":
        return D_0 * (1 - s) ** (10 / 3) * n ** (4 / 3)   # same operation order: bit-identical
    if model == "SWLR":
        return D_0 * eps ** (1 + Cm * n) * (eps / n)
    if model == "WLR_Marshall":
        return D_0 * eps ** 2.5 / n
    if model == "Penman1940":
        return D_0 * 0.66 * eps
    raise ValueError(f"diffusivity must be one of {D_MODELS}, got {model!r}")


def z_eff(Zr, efold=None, below_frac=0.0, n_grid=4001):
    """Effective depth [m] of the soil-CO2 closure for a production profile.

    Only D/Z_CO2 enters biogeochem (Fs = D/Z_CO2 * (CO2_air - CO2_atm)). For production
    density p(z) in a 0..Zr layer with a zero-flux base and uniform D, the layer-mean
    excess CO2 is F * Z_eff / D with Z_eff = int_0^Zr (1 - P(z)) (1 - z/Zr) dz, P the
    share produced above z (vault note §8.11).
      efold      : e-folding depth [m] of an exponential profile; None = uniform (Zr/3)
      below_frac : production below Zr, as a fraction of the in-layer production; it
                   crosses the whole layer and adds below_frac * Zr/2
    smew's default Z_CO2 = Zr/2 is a point source at mid-depth, read at or below it.
    """
    z = np.linspace(0.0, Zr, n_grid)
    if efold is None:
        one_minus_P = 1 - z / Zr
    else:
        if efold <= 0:
            raise ValueError(f"efold must be > 0 m, got {efold}")
        e = np.exp(-z / efold)
        one_minus_P = (e - e[-1]) / (1 - e[-1])
    if below_frac < 0:
        raise ValueError(f"below_frac must be >= 0, got {below_frac}")
    return float(np.trapezoid(one_minus_P * (1 - z / Zr), z) + below_frac * Zr / 2)


def efold_from_layers(c_upper, c_lower, dz):
    """e-folding depth [m] of an exponential whose means over two stacked layers of
    thickness dz [m] are c_upper and c_lower (e.g. SOC per volume at 0-15 and 15-30 cm)."""
    if not (c_upper > c_lower > 0):
        raise ValueError("needs c_upper > c_lower > 0 (a profile decreasing with depth)")
    return dz / np.log(c_upper / c_lower)


def efold_roots(beta):
    """e-folding depth [m] of the Gale & Grigal root profile Y = 1 - beta^d (d in cm);
    Jackson et al. (1996, Oecologia 108:389) Table 1: crops beta = 0.961."""
    return -0.01 / np.log(beta)


ROOT_BETA_CROPS = 0.961


def brook_pco2(aet_mm):
    """Mean growing-season soil pCO2 [ppm] from annual actual evapotranspiration [mm/yr]:
    log10 pCO2[atm] = -3.47 + 2.09 (1 - exp(-0.00172 AET)), Brook, Folkoff & Box (1983),
    ESPL 8:79-88, 19 regions. A yardstick with wide scatter, not a target to fit. The
    constant 0.00172 is inferred from the paper's stated ceiling (log pCO2 -1.45 at high
    AET; one abstract transcription prints 0.0172); full text not read (vault §8.11)."""
    aet_mm = np.asarray(aet_mm, dtype=float)
    return 10 ** (-3.47 + 2.09 * (1 - np.exp(-0.00172 * aet_mm))) * 1e6


def pco2_vs_brook(CO2_air, T, E, v, dt, conv_mol):
    """Compare a run's soil CO2 with Brook et al. (1983) at the run's own AET.
    CO2_air [mol-conv/l] (biogeochem output), T and E [m/d] (moisture_balance), v [g/m2],
    dt [d]. Growing season = steps with v > 0 (all steps if none). Returns a dict:
    AET [mm/yr], Brook [ppm], smew growing-season mean [ppm], ratio smew/Brook."""
    CO2_air = np.asarray(CO2_air, dtype=float)
    years = len(CO2_air) * dt / 365.0
    aet = float(np.sum(np.asarray(T) + np.asarray(E)) * dt * 1000 / years)
    gs = np.asarray(v) > 0
    if not gs.any():
        gs = np.ones_like(gs, dtype=bool)
    ppm = CO2_air / conv_mol * 22.41e6                 # as biogeochem's ppm conversion
    smew_ppm = float(np.nanmean(ppm[gs]))
    b = float(brook_pco2(aet))
    return {"AET_mm_yr": aet, "brook_ppm": b, "smew_gs_mean_ppm": smew_ppm,
            "ratio": smew_ppm / b}


def a_rothc(T):
    """RothC temperature rate modifier, T in degC. 0 at or below -18.27 degC."""
    T = np.asarray(T, dtype=float)
    a = np.zeros_like(T)
    m = T > -18.27
    a[m] = 47.91 / (1.0 + np.exp(106.06 / (T[m] + 18.27)))
    return a


def a_q10(T, Q10=2.0, T_ref=T_A_ONE):
    """Q10 temperature modifier, 0 for frozen soil (T < 0 degC). T_ref defaults to the
    temperature where a_rothc = 1, so RothC's k keep their meaning."""
    T = np.asarray(T, dtype=float)
    return np.where(T < 0, 0.0, Q10 ** ((T - T_ref) / 10.0))


def x_clay(clay):
    """RothC CO2:(BIO+HUM) ratio from clay [%]."""
    return 1.67 * (1.85 + 1.60 * np.exp(-0.0786 * clay))


def iom_falloon(soc_g_m2):
    """Inert organic matter [gC/m2] from total SOC [gC/m2] (Falloon et al. 1998,
    written in t C/ha; 1 t/ha = 100 g/m2)."""
    return 100.0 * 0.049 * (soc_g_m2 / 100.0) ** 1.139


def moisture_factor(s, soil, b_min=0.0):
    """SMEW's moisture factor f_s on the Laio points (as in smew.respiration), lifted to
    a floor b_min: b = b_min + (1-b_min)*f_s."""
    s_h, s_w, s_i = smew.soil_const(soil)[:3]
    s = np.asarray(s, dtype=float)
    f = np.zeros_like(s)
    f = np.where((s > s_h) & (s <= s_w), (s - s_h) / (s_w - s_h), f)
    f = np.where((s > s_w) & (s <= s_i), 1.0, f)
    f = np.where((s > s_i) & (s <= 1), (1 - s) / (1 - s_i), f)
    return b_min + (1.0 - b_min) * f


def transfer_matrix(clay):
    """A in dY/dt = A*m*Y + inputs for the four decomposing pools [1/yr] at m = 1."""
    x = x_clay(clay)
    f = 1.0 / (1.0 + x)                        # non-respired share
    A = -np.diag(K_ROTHC)
    A[2, :] += f * F_BIO * K_ROTHC
    A[3, :] += f * (1 - F_BIO) * K_ROTHC
    return A


def equilibrium(C_input, m_mean, clay, dpm_rpm=1.44):
    """Equilibrium pools [gC/m2] for a constant input [gC/m2/yr] and mean modifier."""
    split = np.array([dpm_rpm / (1 + dpm_rpm), 1 / (1 + dpm_rpm), 0.0, 0.0])
    return np.linalg.solve(-transfer_matrix(clay) * m_mean, C_input * split)


@njit(cache=True)
def _integrate(Y0, m, w, I_yr, k, dpm_frac, f_bio, resp_frac, dt):
    """Exact per-step exponential decay, then inputs and transfers (RothC's order).
    Returns pools at the START of each step and the carbon respired OVER each step."""
    n = m.shape[0]
    Y = np.empty((n, 4))
    co2 = np.empty(n)
    y = Y0.copy()
    dt_yr = dt / 365.0
    for i in range(n):
        for p in range(4):
            Y[i, p] = y[p]
        dec = np.empty(4)
        tot = 0.0
        for p in range(4):
            dec[p] = y[p] * (1.0 - np.exp(-k[p] * m[i] * dt_yr))
            tot += dec[p]
        inp = I_yr * w[i] * dt_yr
        for p in range(4):
            y[p] -= dec[p]
        y[0] += inp * dpm_frac
        y[1] += inp * (1.0 - dpm_frac)
        kept = tot * (1.0 - resp_frac)
        y[2] += kept * f_bio
        y[3] += kept * (1.0 - f_bio)
        co2[i] = tot * resp_frac
    return Y, co2


def rothc(SOC_in, clay, temp_soil, s, v, k_v, Zr, soil, dt, conv_mol, *,
          ratio_aut_het=1.0, C_input=None, input_profile=None, dpm_rpm=1.44,
          temp_fn="rothc", Q10=2.0, b_min=0.2, cover=True, IOM=None,
          pools_in=None, n_in=None, diffusivity="MQ1961", Cm=2.1,
          co2_profile=None):
    """RothC carbon turnover and the soil respiration it produces.

    SOC_in       : measured total SOC [gOC/m3 of soil] (as smew.respiration: rho_bulk*SOC%/100)
    clay         : clay content [%]
    temp_soil, s, v : per-step soil temperature [degC], relative soil moisture [-],
                   above-ground biomass [g/m2] (as for smew.respiration)
    k_v          : scalar or per-step full-canopy biomass [g/m2] (root respiration scaling)
    Zr           : layer depth [m];  soil : texture class (moisture factor, porosity)
    dt           : step [d];  conv_mol : unit factor (as everywhere in smew)
    ratio_aut_het: root respiration = ratio * r_het * v/k_v (as smew.respiration)
    C_input      : plant carbon input [gC/m2/yr]. None (default) = inverse mode: the input
                   that holds SOC_in at equilibrium under the run's mean modifiers.
    input_profile: per-step weights for when the input arrives (normalised to mean 1);
                   None = uniform; "crop_calendar" is reserved (raises NotImplementedError).
    dpm_rpm      : DPM:RPM ratio of the input (1.44 crops, 0.67 grassland, 0.25 woodland)
    temp_fn      : "rothc" (a(T), default) or "q10" (Q10 at T_ref = 9.29 degC, 0 if frozen)
    b_min        : floor of the moisture factor; default 0.2 (RothC original; NEON LAJA test,
                   vault §8.2 pt 12: with 0, smew's f_s switches RothC off in dry spells). 0 = f_s
    cover        : apply c = 0.6 while v > 0
    IOM          : inert carbon [gC/m2]; None = Falloon et al. (1998) from SOC_in;
                   "fit" = the IOM that makes C_input hold SOC_in at equilibrium (needs
                   C_input): measured SOC and a literature input together, when the
                   decomposing pools RothC implies from SOC alone would need an
                   implausible input (oxide-rich tropical soils)
    pools_in     : [DPM, RPM, BIO, HUM] [gC/m2] to start from instead of equilibrium
    n_in         : porosity override for the CO2 diffusivity (as smew.respiration)
    diffusivity  : soil-gas diffusivity model, one of D_MODELS (default "MQ1961", which
                   reproduces smew.respiration's D); Cm: SWLR media complexity factor
    co2_profile  : where in the layer the CO2 is produced, for the closure depth Z_CO2.
                   None (default) keeps biogeochem's Zr/2. A dict with any of
                     het_efold  [m] e-folding depth of heterotrophic production (e.g. the
                                SOC profile, efold_from_layers); None = uniform
                     root_beta  Jackson root-profile beta for r_aut (default 0.961, crops)
                     below_frac production below Zr / in-layer production (default 0)
                   gives Z_eff, weighted by the run's R_h and R_aut (info["Z_CO2"]).

    Returns SOC [gOC/m3] (total incl. IOM, at the start of each step), r_het and r_aut
    [mol-conv/m2/d], D [m2/d], and a dict with the pools [gC/m2], the per-step input
    [gC/m2/d], the modifiers, x and the input used [gC/m2/yr].
    """
    n_steps = len(s)
    temp_soil = np.asarray(temp_soil, dtype=float)
    s = np.asarray(s, dtype=float)
    v = np.asarray(v, dtype=float)
    k_v = np.broadcast_to(np.asarray(k_v, dtype=float), v.shape)

    # rate modifiers
    if temp_fn == "rothc":
        a = a_rothc(temp_soil)
    elif temp_fn == "q10":
        a = a_q10(temp_soil, Q10)
    else:
        raise ValueError(f"temp_fn must be 'rothc' or 'q10', got {temp_fn!r}")
    b = moisture_factor(s, soil, b_min)
    c = np.where(v > 0, COVER_FACTOR, 1.0) if cover else np.ones(n_steps)
    m = a * b * c
    m_mean = float(np.mean(m))
    if m_mean <= 0:
        raise ValueError("RothC: the rate modifier is zero over the whole run "
                         "(frozen or below the hygroscopic point throughout)")

    if input_profile is None:
        w = np.ones(n_steps)
    elif isinstance(input_profile, str):
        if input_profile == "crop_calendar":
            raise NotImplementedError(
                "input_profile='crop_calendar' is a placeholder: residues at each harvest and "
                "root/rhizodeposit input during growth are not built yet (vault note §8.4, "
                "decision 3). Use None (uniform) or pass a per-step array.")
        raise ValueError(f"unknown input_profile {input_profile!r}")
    else:
        w = np.asarray(input_profile, dtype=float)
        if w.shape != (n_steps,) or np.any(w < 0) or w.sum() <= 0:
            raise ValueError("input_profile must be non-negative, one value per step")
        w = w / w.mean()

    # initial state
    soc_area = float(SOC_in) * Zr                        # [gC/m2]
    unit = equilibrium(1.0, m_mean, clay, dpm_rpm)       # pools per 1 gC/m2/yr input
    if isinstance(IOM, str):
        if IOM != "fit" or C_input is None:
            raise ValueError("IOM='fit' needs C_input")
        iom = soc_area - C_input * unit.sum()
        if iom < 0:
            raise ValueError(f"RothC: C_input {C_input:.4g} gC/m2/yr holds more than the "
                             f"measured SOC at equilibrium ({C_input * unit.sum():.4g} > "
                             f"{soc_area:.4g} gC/m2); IOM would be negative")
    else:
        iom = iom_falloon(soc_area) if IOM is None else float(IOM)
    active = soc_area - iom
    if active <= 0:
        raise ValueError(f"RothC: IOM {iom:.4g} gC/m2 >= total SOC {soc_area:.4g}")
    if C_input is None:
        C_input = active / unit.sum()                    # inverse mode
    Y0 = (C_input * unit) if pools_in is None else np.asarray(pools_in, dtype=float)

    x = x_clay(clay)
    Y, co2 = _integrate(Y0.astype(float), m.astype(float), w, float(C_input), K_ROTHC,
                        dpm_rpm / (1 + dpm_rpm), F_BIO, x / (1 + x), float(dt))

    SOC = (Y.sum(axis=1) + iom) / Zr                     # [gOC/m3]
    MM_C = smew.MM(conv_mol)[5]
    r_het = co2 / dt / MM_C                              # [mol-conv/m2/d]
    r_aut = ratio_aut_het * r_het * v / k_v

    # CO2 diffusivity: the closure's control (MQ1961 = smew.respiration's form)
    n = smew.soil_const(soil)[5] if n_in is None else n_in
    D = gas_diffusivity(s, n, diffusivity, Cm)

    Z_CO2 = None
    if co2_profile is not None:
        cp = dict(co2_profile)
        unknown = set(cp) - {"het_efold", "root_beta", "below_frac"}
        if unknown:
            raise ValueError(f"co2_profile: unknown keys {sorted(unknown)}")
        fb = float(cp.get("below_frac", 0.0))
        z_h = z_eff(Zr, cp.get("het_efold"), fb)
        z_a = z_eff(Zr, efold_roots(cp.get("root_beta", ROOT_BETA_CROPS)), fb)
        Rh, Ra = float(np.sum(r_het)), float(np.sum(r_aut))
        Z_CO2 = (Rh * z_h + Ra * z_a) / (Rh + Ra) if Rh + Ra > 0 else z_h

    info = {"DPM": Y[:, 0], "RPM": Y[:, 1], "BIO": Y[:, 2], "HUM": Y[:, 3], "IOM": iom,
            "input_g_m2_d": C_input * w / 365.0, "C_input_g_m2_yr": float(C_input),
            "a": a, "b": b, "c": c, "m_mean": m_mean, "x": float(x),
            "resp_frac": float(x / (1 + x)), "diffusivity": diffusivity if diffusivity != "SWLR" else f"SWLR(Cm={Cm})",
            "Z_CO2": Z_CO2}
    return SOC, r_het, r_aut, D, info
