# SPDX-License-Identifier: AGPL-3.0-only
# -*- coding: utf-8 -*-
"""The state a SMEW timestep advances, and the constants it advances against.

Three containers, separated by how often each changes:

    SoilParams   resolved once per run and then never again -- unit
                 conversions, equilibrium constants, mineral stoichiometry,
                 rock geometry.
    StepForcing  one timestep's drivers, produced upstream by the hydroclimatic,
                 moisture and respiration stages: wetness, temperature, the
                 water fluxes, respiration.
    SoilState    the prognostic state at one instant -- everything the model has
                 to carry forward in order to take another step.

WHY THIS SPLIT, BEYOND TIDINESS
-------------------------------
biogeochem_balance could not advance a single timestep, could not be restarted
from a saved state, and could not carry a depth index, because all three of
these lived tangled together in one 460-line function's locals. With them
separated, one step is `step(state, params, now, prev, dt)`, and a depth-
resolved model (parent plan item 6) is N SoilStates against one SoilParams.

A NOTE ON numba
---------------
These are orchestration-layer objects and never cross the jit boundary. The
jitted helpers (_biogeochem_equations_numba and friends) still take plain floats
and plain arrays, exactly as before.

A NOTE ON MUTATION
------------------
SoilParams is frozen: it is shared by every step of a run, so nothing may edit
it in place. SoilState is not frozen, because `step` builds a new one field by
field and freezing would cost a dict round-trip per field; purity is enforced
instead by `step` never writing to its input, which tests/check_step.py checks
directly by round-tripping a state through step twice.

`slots=True` on all three: it makes attribute access materially cheaper in a
loop that runs ~5e4 times per simulated year, and it turns a typo in a field
name into an AttributeError instead of a silently-added attribute.
"""
from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True, slots=True)
class SoilParams:
    """Everything resolved once at the start of a run.

    Two of these fields exist to kill a live footgun. `conv_mol` and `conv_Al`
    are the unit conversions (moles -> micromoles, and micromoles -> nanomoles
    for aluminium). They currently have to be passed identically to six separate
    call sites, and nothing checks that they match; resolving them here once
    means a single source of truth for the whole run.
    """
    # --- units -----------------------------------------------------------
    conv_mol: float
    conv_Al: float
    # --- geometry and exchange capacity ----------------------------------
    n: float                     # porosity [-]
    Zr: float                    # rooting depth [m]
    CEC_tot: float               # cation exchange capacity [mol_c]
    Z_CO2: float                 # depth of the CO2 diffusion gradient [m]
    # --- vegetation ------------------------------------------------------
    k_v: float
    RAI: float
    root_d: float
    xi: np.ndarray               # nutrient content per g biomass [mol-conv/g]
    # --- atmosphere ------------------------------------------------------
    CO2_atm: float
    # --- aluminium hydrolysis --------------------------------------------
    # K1..K4 are NOT here: they are temperature-dependent as of P5b and live on
    # StepForcing, next to k1/k2/k_w and the carbonate solubility products.
    # --- Gaines-Thomas cation exchange selectivity ------------------------
    K_Ca_Mg: float
    K_Ca_K: float
    K_Ca_Na: float
    K_Ca_Al: float
    K_Ca_H: float
    # --- carbonate minerals ----------------------------------------------
    # K_CaCO3/K_MgCO3 are NOT here: they are temperature-dependent and live on
    # StepForcing, next to k1/k2/k_w. The rates and timescales below are not.
    r_CaCO3: float
    r_MgCO3: float
    tau_CaCO3: float
    tau_MgCO3: float
    # --- silicate minerals ------------------------------------------------
    mineral: tuple               # names, in the order every per-mineral array uses
    number_min: int
    MM_min: np.ndarray           # molar mass per mineral [g/mol-conv]
    min_st: np.ndarray           # stoichiometry [Ca, Mg, K, Na, Al, Si, Fe] per mineral
    K_sp: np.ndarray             # solubility product per mineral
    diss_f: np.ndarray           # dissolution scaling per mineral [-] (a scalar input is broadcast)
    # --- rock geometry ----------------------------------------------------
    rho_rock: float
    a: float                     # fractal prefactor, refined from measured SSA
    b: float                     # fractal exponent
    M_iner: float                # inert (non-dissolving) rock mass [g/m2]
    n_d_cl: int                  # number of particle-diameter classes
    tt_app: int                  # timestep index at which rock is applied
    has_rock: bool
    # --- background solute input, replacing what leaching removes ---------
    # Resolved from the initial state rather than from constants, so these are
    # filled in by a second dataclasses.replace() once the ICs exist.
    I_Ca: float = 0.0
    I_Mg: float = 0.0
    I_K: float = 0.0
    I_Na: float = 0.0
    I_Si: float = 0.0
    I_An: float = 0.0
    # --- iron --------------------------------------------------------------
    # The aqueous Fe handed to Omega_sil and the KINEC rate laws, still zero.
    # P3 tracks an Fe MASS pool, which is a different thing: it closes the rock
    # balance without claiming to know Fe's speciation. Kept zero until item 4
    # gives the model a redox state to compute it from.
    Fe: float = 0.0
    # --- F4: activities ----------------------------------------------------
    # False reproduces every result the model produced before F4, bit for bit,
    # because `activity.effective_constants` at gamma = 1 is an exact identity
    # (division by 1.0 is exact in IEEE, so this is not a tolerance claim).
    # That is the whole point of the flag: it is what lets an activity effect be
    # told apart from a bug for the rest of the block, so the flag-off path is
    # gated bit-identically at every step of F4, not only at the first.
    gamma_on: bool = False
    # Picard sweeps over gamma per timestep. 0 is LAGGED coupling -- gamma from
    # the previous state -- and is the default and what F4 is gated on. A
    # positive value re-solves with gamma recomputed from the step's own answer,
    # which is strictly better and still keeps gamma constant within each inner
    # solve, so the analytic Jacobian survives either way. Measured to change
    # nothing at this model's dt; see step().
    gamma_picard: int = 0
    # Ionic strength [mol/l] at which K_GT_CEC was MEASURED. The Gaines-Thomas
    # selectivity coefficients are concentration-based by their source's own
    # statement, so they are lifted to thermodynamic constants at this ionic
    # strength once per run, and brought back down at each step's own mu. Only
    # the difference between the two matters. An estimate; see activity.py.
    mu_ref_CEC: float = 5.0e-3
    # Which magnesium carbonate the model is allowed to precipitate.
    # "magnesite" is the historical default and is bit-identical. "nesquehonite"
    # is the phase that actually forms below ~100 C; it is ~1.8 log units more
    # soluble, so it precipitates far less readily. See constants.carb_weath_const.
    mg_phase: str = "magnesite"
    # How the input pH was measured, so it can be converted to the soil-solution
    # pH the model means. "solution" (default) subtracts nothing and reproduces
    # every pre-P6 run; "CaCl2" likewise, but on evidence rather than by
    # default; "H2O" subtracts an offset. See _PH_TO_SOLUTION in biogeochem.py.
    pH_method: str = "solution"
    # S1.0: cap the INITIAL dissolved aluminium at the solubility of this
    # Al(OH)3 phase ("Al(OH)3(a)" or "gibbsite"; see constants.log_K_AlOH3), and
    # re-partition the exchanger to match. None, the default, takes conc_in and
    # f_CEC_in at face value and is bit-identical. See _cap_initial_al.
    ic_al_cap: object = None
    # what the cap took out of Al_tot at t = 0 [mol-conv_Al-conv per m2]; 0 when
    # the cap is off or did not bind. Filled in by _initial_state.
    ic_al_removed: float = 0.0
    # S1.0: which input gives when the cap binds -- "totals" or "solution".
    # See _cap_initial_al. Ignored when ic_al_cap is None.
    ic_al_hold: str = "totals"
    # A second application of the same feedstock (biogeochem_balance's `reapply`).
    # n_blocks = 1 is the historical single application and is bit-identical. With
    # n_blocks = 2 the diameter classes are doubled: classes [0, n) carry the first
    # application and [n, 2n) the second, each block keeping its own class widths
    # because each starts from its own sorted diameters. The minerals stay pooled:
    # the added mass joins M_min, exactly as every class of one application already
    # shares the rock's mineral fractions.
    n_blocks: int = 1
    tt_app_re: int = -1          # timestep index of the second application; -1 = none
    # (M_min_add [g/m2 per mineral], d, delta_d, lamb, SSA, psd of the new block,
    #  M_iner_add [g/m2]); filled in by _initial_state once `a` is refined
    rock_re: tuple = ()
    # --- S1: secondary minerals -----------------------------------------------
    # The phases allowed to form in the soil, by constants._SEC_PHASES name, in
    # the order the limiter visits them (see biogeochem._secondary). () is the
    # model before S1 and is bit-identical: nothing below is touched.
    sec_phases: tuple = ()
    n_sec: int = 0
    sec_st: np.ndarray = None    # (n_sec, 7) stoichiometry, as min_st
    sec_A_seed: np.ndarray = None  # nucleation surface [m2 per m3 of soil]
    # the run's timestep [d]. The limiter sizes each step's precipitation for an
    # interval of THIS length; sub-steps are shorter, so they can only take less.
    dt_run: float = 0.0
    # S3: what the iron released by silicates IS. "tracer" (default) is P3's
    # mass pool, bit-identical. "oxic": Fe(III) at once -- no alkalinity, a
    # home in ferrihydrite (sec_phases must hold "Fe(OH)3(a)"). "reduced":
    # Fe(II) that stays -- +2 eq of alkalinity per Fe, P3's upper bound as a
    # run. The interval between the two IS the redox uncertainty, until plan
    # item 4 gives iron a rate instead of a switch.
    fe_mode: str = "tracer"
    # S4: who handles carbonates. "legacy" (default) is carb_W -- the Kirk et
    # al. (2015) empirical rate on the CaCO3/MgCO3 pools -- bit-identical.
    # "sec": carb_W is off and the carbonate phases in sec_phases (calcite,
    # nesquehonite, magnesite, dolomite) do it, through the same rate law and
    # limiter as every other secondary phase; CaCO3_in/MgCO3_in become their
    # initial inventory.
    carb_scheme: str = "legacy"
    sec_C: np.ndarray = None     # (n_sec,) carbonate ions per formula unit
    sec_M0: np.ndarray = None    # (n_sec,) initial inventory [mol-conv per m2]
    # Isometric Model module v1.0 Table 4 hooks (defaults change nothing):
    # rate-constant multiplier per kinetic phase (+-1-2 orders, log-uniform) and the
    # supersaturation threshold SI below which a carbonate does not precipitate (0-1).
    sec_k_mult: np.ndarray = None   # (n_sec,) [-], 1 = the table's rate
    sec_si_thr: np.ndarray = None   # (n_sec,) [log10 Omega], 0 = precipitate at saturation
    # --- Plan item 1 (W2): wet surface of the rock powder ----------------------
    # xi_mode "linear" (default) is the published SMEW: the rate is scaled by the
    # soil moisture s, bit-identical. "one": every grain always wet (zero-order,
    # Beerling 2020 / SCEPTER). "pore": xi from the pore-size distribution, the
    # grain sizes and the mixing degree (Anand et al. 2026; smew.wet_surface).
    xi_mode: str = "linear"
    mix_alpha: np.ndarray = None    # (n_blocks,) mixing degree per application, (0, 1]
    mix_form: str = "geometric"     # pore of a grain: d^a dmax^(1-a) | "anand" a d + (1-a) dmax
    pore_zeta: np.ndarray = None    # pore model: diameters [m] (smew.retention)
    pore_F: np.ndarray = None       #             cumulative pore-volume fraction [-]
    # roughness "b20" (default): lambda = a d^b, b = 0.35 -- the Beerling 2020 form;
    # "const": b = 0, one lambda per run (Kukla et al. 2026, CarbonPlan Modeling Bytes 02)
    roughness: str = "b20"
    # --- Item 8: light mineral-N budget (vault "Soil organic matter and respiration" §10)
    # n_on False (default): no N pools, bit-identical. True: NH4 and NO3 [mol-conv/m2],
    # held aqueous (not on the exchanger, not in the ionic strength, as the Fe tracer),
    # entering Alk_tot as + NH4_tot - NO3_tot. Rates: see biogeochem._nitrogen_fluxes.
    n_on: bool = False
    n_CN: float = 30.0          # C:N of net mineralisation: N_min = r_het / n_CN
    n_k_nit: float = 0.1        # nitrification rate at 25 degC, optimal moisture, pH [1/d]
    n_Q10: float = 2.0          # temperature response of nitrification
    n_dep_NH4: float = 0.0      # deposition [mol-conv/d per m2]
    n_dep_NO3: float = 0.0
    n_NH4_0: float = 0.0        # initial pools [mol-conv/m2]
    n_NO3_0: float = 0.0


@dataclass(slots=True)
class StepForcing:
    """One timestep's drivers. Read-only in practice; built once per timestep.

    Held as a per-step object rather than as arrays-plus-an-index because the
    freezing logic makes the "previous" step an arbitrary earlier index, not
    i-1: after a frost the model resumes from the last unfrozen step. Passing
    two of these makes that jump explicit at the call site instead of hiding it
    behind index arithmetic inside the physics.
    """
    s: float                     # relative soil moisture [-]
    v: float                     # above-ground biomass [g/m2]
    I: float                     # infiltration [m]
    L: float                     # leaching [m/d]
    T: float                     # transpiration [m/d]
    Dw: float                    # solute diffusivity in soil water [m2/d]
    D: float                     # CO2 diffusivity in soil air [m2/d]
    r_het: float                 # heterotrophic respiration [mol-conv/d]
    r_aut: float                 # autotrophic respiration [mol-conv/d]
    temp_soil: float             # [C]
    T_K: float                   # [K]
    k1: float                    # carbonate dissociation constants at T_K
    k2: float
    k_w: float
    k_H: float
    K_CaCO3: float               # calcite solubility product at T_K
    K_MgCO3: float               # Mg-carbonate solubility product at T_K
    K1: float                    # aluminium hydrolysis, stepwise, at T_K
    K2: float
    K3: float
    K4: float
    DIC_rain: float              # DIC of incoming rainwater [mol-conv/l]
    k_v: float                   # full-canopy biomass [g/m2]; per step for a crop calendar
    # Item 8: mineral N taken from the soil per g of above-ground biomass grown
    # [mol-conv N / g] = N fraction x (1 - share from fixation) / M_N. 0 = no uptake.
    N_up_frac: float = 0.0


# Series written once per executed timestep. Kept as module constants so the
# allocator, the writer and the reader cannot drift apart.
STATE_1D = (
    "pH", "pH_conc", "H", "f_H", "Alk", "Alk_tot", "An", "An_tot",
    "CO2_w", "CO2_air", "HCO3", "CO3", "DIC", "IC_tot", "Fs", "ADV",
    "Ca", "Ca_tot", "f_Ca", "Mg", "Mg_tot", "f_Mg",
    "K", "K_tot", "f_K", "Na", "Na_tot", "f_Na", "Si", "Si_tot",
    # P3: iron, tracked but not reacted. See the Fe_tot balance in biogeochem.py.
    "Fe", "Fe_tot",
    "Al", "AlOH", "AlOH2", "AlOH3", "AlOH4", "Al_w", "Al_tot", "f_Al",
    "R_alk", "M_rock", "CaCO3", "MgCO3", "W_CaCO3", "W_MgCO3",
    "Omega_CaCO3", "Omega_MgCO3", "SA",
    # F4: the activity model's own state. `mu` is ionic strength [mol/l] --
    # named mu, not I, because I is infiltration in the output contract and
    # I_Ca..I_An are the background input fluxes. gamma_H is carried because it
    # IS the activity-vs-concentration pH offset; every other gamma is a pure
    # function of (mu, temp_soil) and is recovered with activity.gammas().
    "mu", "gamma_H",
    # F2 positivity bookkeeping, all zero on a well-behaved step
    "clip_Ca", "clip_Mg", "clip_K", "clip_Na", "clip_Al", "clip_Si",
    "clip_An", "clip_C", "clip_Fe", "clip_CaCO3", "clip_MgCO3", "clip_psd",
    "dt_max", "n_substeps",
    # plan item 1: the wet share of the rock surface [-] and the largest water-filled
    # pore [m] (0 in xi_mode "linear", where xi_wet is just s; inf when all are full)
    "xi_wet", "zeta_w",
    # item 8: mineral N pools [mol-conv/m2] and concentrations [mol-conv/l], zero with
    # nitrogen off, and the fluxes of the transition into each state [mol-conv/d]
    "NH4", "NH4_tot", "NO3", "NO3_tot",
    "N_min", "N_nit", "N_up_NH4", "N_up_NO3", "N_leach", "clip_NH4", "clip_NO3",
)
STATE_MIN = ("EW", "Wr", "Omega", "M_min", "rock_f",
             "clip_M_min")                                # (n_mineral, n_steps)
STATE_PSD = ("d", "delta_d", "lamb", "SSA", "psd")        # (n_class,   n_steps)
# S1: per secondary phase. (0, n_steps) when no phase is on.
STATE_SEC = ("M_sec", "W_sec", "Omega_sec", "clip_sec", "lim_sec")
# plan item 1: per class, (n_class, n_steps) with xi_mode "one"/"pore", (0, n_steps) with
# "linear" -- an n_class x n_steps float array is ~200 MB on a 5-yr 10-min field run
STATE_WET = ("wet",)


@dataclass(slots=True)
class SoilState:
    """The prognostic state at one instant.

    "Prognostic" means: enough to take the next step from, with nothing else
    carried over. That is a stronger claim than "the variables the model plots",
    and it is what makes restart, sub-stepping (F2) and depth resolution
    possible at all.

    UP_Ca / UP_Mg / UP_K / UP_Si are the plant uptake fluxes of the transition
    INTO this state, not a property of the instant. They are carried here only
    so the caller can reproduce the legacy output layout -- see the note in
    biogeochem.biogeochem_balance about uptake being written at `last`.
    """
    # acid-base and the carbonate system
    #
    # F4: `pH` is the ACTIVITY pH, -log10(a_H+), which is what a pH electrode
    # measures and therefore what every Exp_Data overlay is compared against.
    # `pH_conc` is -log10([H+]/conv_mol), the concentration pH the model
    # reported before F4, kept permanently so past runs stay comparable. The
    # two are identical on a gamma_on=False run.
    pH: float; pH_conc: float; H: float; f_H: float; Alk: float; Alk_tot: float
    An: float; An_tot: float
    CO2_w: float; CO2_air: float; HCO3: float; CO3: float; DIC: float
    IC_tot: float; Fs: float; ADV: float
    # cations
    Ca: float; Ca_tot: float; f_Ca: float
    Mg: float; Mg_tot: float; f_Mg: float
    K: float; K_tot: float; f_K: float
    Na: float; Na_tot: float; f_Na: float
    Si: float; Si_tot: float
    # P3: iron released by silicate dissolution. A TRACER -- see biogeochem.py.
    Fe: float; Fe_tot: float
    # aluminium
    Al: float; AlOH: float; AlOH2: float; AlOH3: float; AlOH4: float
    Al_w: float; Al_tot: float; f_Al: float
    # exchange reserve
    R_alk: float
    # F4: ionic strength [mol/l] and the H+ activity coefficient used this step
    mu: float
    gamma_H: float
    # carbonate solids
    CaCO3: float; MgCO3: float
    Omega_CaCO3: float; Omega_MgCO3: float
    W_CaCO3: float; W_MgCO3: float
    # silicate solids, per mineral
    M_rock: float; SA: float
    M_min: np.ndarray; rock_f: np.ndarray
    EW: np.ndarray; Wr: np.ndarray; Omega: np.ndarray
    # particle size distribution, per diameter class
    d: np.ndarray; delta_d: np.ndarray
    lamb: np.ndarray; SSA: np.ndarray; psd: np.ndarray
    # uptake fluxes of the transition into this state
    UP_Ca: float = 0.0; UP_Mg: float = 0.0; UP_K: float = 0.0; UP_Si: float = 0.0

    # -- F2: what the positivity limiter had to do to get here ---------------
    # clip_* is mass the explicit update would have removed but could not,
    # because the pool would have gone negative [mol, or g for clip_M_min].
    # It is a real loss of conservation, so it is recorded rather than hidden:
    # smew.ledger carries each one as its own row and closure still has to hold.
    # Zero on every step of every benchmark case -- see check_dt.py.
    clip_Ca: float = 0.0; clip_Mg: float = 0.0; clip_K: float = 0.0
    clip_Na: float = 0.0; clip_Al: float = 0.0; clip_Si: float = 0.0
    clip_An: float = 0.0; clip_C: float = 0.0; clip_Fe: float = 0.0
    clip_CaCO3: float = 0.0; clip_MgCO3: float = 0.0
    clip_M_min: np.ndarray = None
    # clip_psd is the same idea for the OTHER account of the rock [g]: mass
    # dropped from the particle size distribution because a diameter class
    # shrank to d <= 0. M_rock and sum(psd*delta_d) are two representations of
    # one rock and agree to first order by construction; this is the only term
    # that makes them disagree, so it is recorded rather than absorbed.
    clip_psd: float = 0.0
    # dt_max is the largest timestep this state could have been advanced by
    # without any pool going negative [d]; n_substeps is how many sub-intervals
    # the step actually needed (1 when nothing was wrong).
    dt_max: float = float("inf")
    n_substeps: float = 1.0
    # plan item 1 (W2). wet: 1 for each diameter class in a water-filled pore, 0 if
    # not; empty in xi_mode "linear", which does not use it. Carried because the
    # NEXT step shrinks only the classes that were wet when EW was computed.
    xi_wet: float = 0.0
    zeta_w: float = 0.0
    wet: np.ndarray = None
    # item 8: mineral N (all zero with nitrogen off). NH4/NO3 [mol-conv/l],
    # *_tot [mol-conv/m2]; N_* fluxes of the transition into this state [mol-conv/d]
    NH4: float = 0.0; NH4_tot: float = 0.0; NO3: float = 0.0; NO3_tot: float = 0.0
    N_min: float = 0.0; N_nit: float = 0.0; N_up_NH4: float = 0.0; N_up_NO3: float = 0.0
    N_leach: float = 0.0; clip_NH4: float = 0.0; clip_NO3: float = 0.0

    # -- S1: secondary minerals, one entry per phase in SoilParams.sec_phases --
    # M_sec      the solid formed so far [mol-conv per m2]
    # W_sec      its dissolution rate [mol-conv/d]; NEGATIVE is precipitation.
    #            The carbonate convention (W_CaCO3): computed from this state's
    #            solution and applied over the NEXT step, which is where the
    #            ledger reads it.
    # Omega_sec  saturation ratio of this state's solution [-], in activities
    # clip_sec   solid the explicit update could not remove [mol-conv]: F2's
    #            record, for a pool the limiter already keeps non-negative, so
    #            float noise at most
    # lim_sec    0 where the rate law set W_sec (or nothing happened); 1 where
    #            the saturation limiter did; 2 where the solid ran out. How
    #            often 1 binds is the diagnostic for whether the rate
    #            constants matter at all
    M_sec: np.ndarray = field(default_factory=lambda: np.zeros(0))
    W_sec: np.ndarray = field(default_factory=lambda: np.zeros(0))
    Omega_sec: np.ndarray = field(default_factory=lambda: np.zeros(0))
    clip_sec: np.ndarray = field(default_factory=lambda: np.zeros(0))
    lim_sec: np.ndarray = field(default_factory=lambda: np.zeros(0))

    # -- array <-> state ---------------------------------------------------
    # These loop over the STATE_* name tuples with getattr rather than assigning
    # 56 fields by hand, so that adding a field cannot leave the writer and the
    # reader disagreeing. Measured at 0.26 s of a 6.2 s year-long run (~4%),
    # against 1.5 s saved by making the residual pure -- so the generic version
    # is affordable. Revisit if a field count or a step count grows a lot.

    def write_into(self, out, i):
        """Store this state at index i of the output arrays.

        Deliberately does NOT write the UP_* fluxes: biogeochem.py writes those
        at `last`, not at i, and that layout is part of the frozen output.
        """
        for k in STATE_1D:
            out[k][i] = getattr(self, k)
        for k in STATE_MIN + STATE_PSD + STATE_SEC + STATE_WET:
            out[k][:, i] = getattr(self, k)

    @classmethod
    def from_arrays(cls, out, i):
        """Rebuild the state stored at index i.

        Needed only where the previous step is not i-1: after a frost the model
        resumes from the last unfrozen step, and that state has to be read back
        out of the output arrays.
        """
        kw = {k: out[k][i] for k in STATE_1D}
        kw.update({k: out[k][:, i].copy() for k in STATE_MIN + STATE_PSD + STATE_SEC + STATE_WET})
        return cls(**kw)

    def copy(self):
        from dataclasses import replace
        return replace(self)
