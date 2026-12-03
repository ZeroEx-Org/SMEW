# SPDX-License-Identifier: AGPL-3.0-only
# -*- coding: utf-8 -*-
"""Mass-balance ledger: rebuild every source and sink of every element pool and
check that they add up.

WHAT THIS IS FOR
----------------
tests/golden/*.npz answer a comparison question -- "did anything change since
the reference commit?" -- and need a stored reference to answer it. This module
answers an invariant question -- "does this run conserve mass?" -- and needs no
reference at all, because the right answer is known in advance: zero.

NOTE (2026-12-03): `biogeochem.py:NNN` references below are line numbers of the
pre-F1 biogeochem.py (commit 94ba4ab era). The same balances now live in
biogeochem._step_once (explicit totals, Alk_tot definition) and the freeze
handling in biogeochem_balance; the physics they point to is unchanged.

That makes it the only check here that keeps working as new processes are added.
Every new source or sink becomes one more named row, and the total still has to
balance.

HOW IT WORKS, AND WHY IT IS DONE THIS WAY
-----------------------------------------
biogeochem_balance ends with `data = {k: v for k, v in locals().items()}`, so
every ingredient of every balance survives the run. This module reads that
dictionary and rebuilds each balance from the outside.

The obvious alternative -- having the model add up its own fluxes as it steps --
cannot fail. Writing `ledger_Ca += flux*dt` beside `Ca_tot[i] = Ca_tot[last] +
flux*dt` re-uses the same `flux`, so the two agree whatever `flux` is, including
when it is wrong. It would confirm that addition works and nothing else.

Rebuilding from the outside is a second, independent reading of the scheme. If
it agrees to roundoff, then the balance in the code and the balance we believe
is in the code are the same balance.

WHAT EACH POOL IS
-----------------
For each element the model carries ONE total per square metre of soil surface,
in moles: dissolved in the soil water PLUS held on the exchange sites of clay
and organic matter. Concentrations are recovered from that total each step by
the implicit solver. So wetting and drying dilute or concentrate the solution
without changing the pool -- which is why no dilution term appears anywhere
below. The pool is an inventory, not a concentration.

USAGE
-----
    from smew import ledger
    led = ledger.build(data, water={"E": E}, oc={"SOC": SOC})
    print(ledger.report(led))
    ok = ledger.passed(led)
"""
import numpy as np

import smew

# The eight pools with a balance of their own. Alkalinity is deliberately absent:
# biogeochem.py:400 DEFINES it from these, so it gets an identity check instead
# (see _alkalinity_identity).
ELEMENTS = ("Ca", "Mg", "K", "Na", "Al", "Si", "An", "C")

# column of min_st (the mineral formula written as coefficients) per element
MIN_ST_COL = {"Ca": 0, "Mg": 1, "K": 2, "Na": 3, "Al": 4, "Si": 5, "Fe": 6}

# Cations the model does not track, per formula unit, with their charge. The rock
# loses its full formula mass when it dissolves, but these never arrive in
# solution. Maintained by hand from the formula comments in constants.min_const,
# for species min_st has no column for.
#
# IRON LEFT THIS TABLE IN P3. It now has a min_st column and a pool of its own,
# so its MASS is accounted and appears in the element balances below. Its
# CHARGE is still excluded from alkalinity on purpose -- Fe2+ from a silicate
# generates alkalinity exactly as Mg2+ does, but oxidation to Fe(OH)3 consumes
# it again, and which happens is redox. So the charge row stays, as the bound on
# what is still not decided; the mass row is gone because it is no longer
# missing.
UNMODELLED = {
    # mineral        : {species: (stoichiometry, charge)}
    "basalt_glass":   {"Ti": (0.02, 4)},    # SiTi0.02Al0.36Fe0.19Mg0.28Ca0.26Na0.08K0.008O3.364
    "hydroxyapatite": {"PO4": (3, -3),      # Ca5(OH)(PO4)3
                       "OH": (1, -1)},
    "ni_slag_glass":  {"Cr": (0.02, 3),     # SiMg0.58Fe0.24Al0.13Ca0.02Cr0.02Mn0.01O3.07
                       "Mn": (0.01, 2)},
}

# Iron's charge, per formula unit, assuming Fe(II) -- the valence it leaves a
# silicate in. This is the alkalinity the model does not credit, and the upper
# bound of the interval P3 leaves open.
FE_CHARGE = {"augite": (0.275, 2), "olivine": (0.2, 2), "basalt_glass": (0.19, 2),
             "ni_slag_glass": (0.24, 2)}

# Closure gates. The reconstruction re-uses the same stored floats, so the only
# difference from the model's own arithmetic is the order of additions -- both
# residuals are therefore pure roundoff, and the thresholds are set from what
# roundoff can actually do rather than picked round.
#
# RTOL_STEP  per-step, normalised by the POOL as well as by the step's own
#            throughput. It has to include the pool because the storage change
#            is X[i] - X[last], a difference of two numbers ~1e5 times larger
#            than the change itself: that subtraction alone carries ~eps*pool of
#            roundoff, which is ~1e-11 of one step's throughput and has nothing
#            to do with whether the balance is right. Observed ~1e-16.
# RTOL_RUN   cumulative, normalised by throughput. Roundoff accumulates roughly
#            as sqrt(N)*eps, which for 5e4 steps is ~5e-14. Observed 1e-15 to
#            1e-17, so 1e-11 leaves room for longer runs and is still far below
#            any physically meaningful error.
RTOL_STEP = 1e-12
RTOL_RUN = 1e-11

# A pool whose entire activity sits below this fraction of the run's largest pool
# is at that pool's own roundoff and cannot be checked at all -- aluminium in a
# forsterite-only run, carbonate carbon with no carbonates. Reported as inactive
# rather than gated, so noise divided by noise is never called a failure.
ACTIVITY_FLOOR = 1e-16


# ---------------------------------------------------------------------------
# the freezing index mapping
# ---------------------------------------------------------------------------

def executed_steps(temp_soil):
    """Which steps the model actually integrated, and what each stepped FROM.

    Below zero the model stops the chemistry rather than integrating through it
    (biogeochem.py:370-379). The mechanism: on the last unfrozen step before a
    frost it records that index in idx_before_freezing; frozen steps are skipped
    entirely, so those array positions keep the zeros they were allocated with;
    on the first unfrozen step afterwards it steps from idx_before_freezing-1
    instead of from i-1.

    Three consequences the ledger has to respect:
      1. the pool is HELD -- state after thaw equals state before the freeze;
      2. the flux at idx_before_freezing-1 is consumed TWICE, once into the
         freeze and once out of it;
      3. the executed sequence is not contiguous and jumps BACKWARDS, so adding
         up per-step changes does not give final minus initial.

    (3) is why the gate is per-step. That statement holds however the indices
    jump, so freezing cannot raise a false alarm.

    Returns (steps, lasts): the integrated indices i, and their source index.
    """
    temp_soil = np.asarray(temp_soil, dtype=float)
    n = len(temp_soil)
    steps, lasts = [], []
    # same fallback as biogeochem.py:367 -- a run that starts frozen resumes
    # from the initial conditions
    idx_before_freezing = 1
    for i in range(1, n):
        if temp_soil[i] > 0:
            # the model mutates idx_before_freezing BEFORE reading it, so the
            # order of these two blocks matters
            if i < n - 1 and temp_soil[i + 1] < 0:
                idx_before_freezing = i
            last = idx_before_freezing - 1 if temp_soil[i - 1] < 0 else i - 1
            steps.append(i)
            lasts.append(last)
    return np.asarray(steps, dtype=np.int64), np.asarray(lasts, dtype=np.int64)


def _uptake(data, steps, lasts):
    """Recompute active plant uptake for every executed step.

    Why recompute rather than read data["UP_Ca"]: the model writes uptake at
    index `last`, not `i` (biogeochem.py:390). At a thaw step last is
    idx_before_freezing-1, so that slot is OVERWRITTEN with a value computed
    from the thaw step's biomass, and the value actually used one step before
    the freeze is gone. Reading the returned array would therefore reconstruct
    the wrong number at exactly the pre-freeze steps.

    smew.up_act is pure and deterministic, so recomputing reproduces it exactly
    -- and, being a second reading, it also checks the call site.
    """
    v, xi, Dw = data["v"], data["xi"], data["Dw"]
    T, dt, Zr = data["T"], data["dt"], data["Zr"]
    k_v, RAI, root_d = data["k_v"], data["RAI"], data["root_d"]
    Ca, Mg, K, Si = data["Ca"], data["Mg"], data["K"], data["Si"]

    k_v = np.broadcast_to(np.asarray(k_v, dtype=float), np.shape(v))  # scalar or per step
    up = np.zeros((len(steps), 4))  # [Ca, Mg, K, Si]
    for k, (i, j) in enumerate(zip(steps, lasts)):
        up[k] = smew.up_act(v[i], v[i] - v[j], xi, dt, T[j], Ca[j], Mg[j],
                            K[j], Si[j], Dw[j], Zr, k_v[i], RAI, root_d)
    return up


# ---------------------------------------------------------------------------
# the ledger itself
# ---------------------------------------------------------------------------

def build(data, water=None, oc=None):
    """Rebuild every balance in biogeochem.py:392-401 as named per-step series.

    data  : the dict biogeochem_balance returns
    water : {"E": E} -- bare evaporation, the one series the model never sees
            (it is not an argument to biogeochem_balance). Enables the water
            balance; omit to skip it.
    oc    : {"SOC": SOC} -- soil organic carbon stock. Enables the organic
            carbon balance; omit to skip it. With smew.rothc add
            "input": info["input_g_m2_d"] (per-step plant input), and the
            balance is checked against that series instead of a constant.

    Every term is in moles per square metre PER STEP (already multiplied by dt
    where the model multiplies by dt), so a term and a storage change are
    directly comparable.
    """
    d = data
    steps, lasts = executed_steps(d["temp_soil"])
    i, j = steps, lasts                      # short names, used heavily below
    dt, n_por, Zr = d["dt"], d["n"], d["Zr"]
    L, T, I = d["L"], d["T"], d["I"]
    min_st, EW = np.atleast_2d(d["min_st"]), np.atleast_2d(d["EW"])
    up = _uptake(d, steps, lasts)

    def mineral(el):
        """Element released by silicate dissolution, mol/m2 per step.

        EW[m, k] = Wr * SA * rock_f is moles of FORMULA UNITS of mineral m
        dissolving per day. min_st[m, col] is that formula written as
        coefficients [Ca, Mg, K, Na, Al, Si], so forsterite Mg2SiO4 is
        [0,2,0,0,0,1]: two magnesium and one silicon per unit dissolved.
        """
        return (min_st[:, MIN_ST_COL[el]] @ EW[:, j]) * dt

    def clipped(el):
        """Mass the F2 positivity limiter could not remove, per step [mol].

        A SOURCE row, not a sink: the explicit update intended to remove some
        amount, found the pool would go negative, and removed less. What it did
        not remove stayed in the pool, so it enters the balance with the same
        sign as an input. Recording it is what keeps closure honest -- clamping
        a pool at zero and saying nothing destroys mass silently, which is
        exactly the failure this ledger exists to catch.

        Zero on every step of every benchmark case. Absent entirely from result
        dicts produced before F2, hence the .get.
        """
        key = "clip_" + el
        if key not in data:
            return np.zeros(len(i))
        return np.asarray(data[key], dtype=float)[i]

    # S1: secondary minerals. W_sec[m, k] is phase m DISSOLVING at index k
    # [mol-conv/d], negative when it precipitates, and -- like W_CaCO3 -- it
    # acts over the step that starts at k. sec_st is its formula over min_st's
    # columns. Results from before S1, or with no phase on, carry none of it,
    # and then no row is added at all, so their reports read exactly as before.
    sec_names = tuple(d.get("sec_phases", ()))
    sec_st = np.asarray(d.get("sec_st", np.zeros((0, 7))), dtype=float)
    W_sec = np.asarray(d.get("W_sec", np.zeros((0, len(d["temp_soil"])))), dtype=float)

    def with_sec(sources, el_name, unit=1.0):
        """Add the secondary-mineral source row to one element's sources."""
        if sec_names:
            sources["secondary"] = (sec_st[:, MIN_ST_COL[el_name]] @ W_sec[:, j]) * dt * unit
        return sources

    # water carried out of the layer, per step, in litres per m2
    drain = L[j] * 1000 * dt                 # below the root zone
    transp = T[j] * 1000 * dt                # pulled through the plant
    # evaporation is deliberately absent: it removes pure water and leaves the
    # solutes behind

    el = {}

    # --- calcium ------------------------------------------------------------
    # W_CaCO3 is calcite dissolving: CaCO3 + CO2 + H2O -> Ca2+ + 2HCO3-. One
    # mole of calcium here and one mole of carbon in the carbon pool below. The
    # CO2 the reaction consumes needs no term of its own: it was already inside
    # the carbon pool. Only the carbon that came OUT OF THE MINERAL is new.
    el["Ca"] = _pool(
        d["Ca_tot"], i, j,
        sources=with_sec({"background": d["I_Ca"] * dt * np.ones(len(i)),
                 "mineral": mineral("Ca"),
                 "carbonate": d["W_CaCO3"][j] * dt,
                 "clipping_retained": clipped("Ca")}, "Ca"),
        sinks={"drainage": drain * d["Ca"][j],
               "transpiration": transp * d["Ca"][j],
               "uptake_active": up[:, 0] * dt})

    # --- magnesium ----------------------------------------------------------
    el["Mg"] = _pool(
        d["Mg_tot"], i, j,
        sources=with_sec({"background": d["I_Mg"] * dt * np.ones(len(i)),
                 "mineral": mineral("Mg"),
                 "carbonate": d["W_MgCO3"][j] * dt,
                 "clipping_retained": clipped("Mg")}, "Mg"),
        sinks={"drainage": drain * d["Mg"][j],
               "transpiration": transp * d["Mg"][j],
               "uptake_active": up[:, 1] * dt})

    # --- potassium ----------------------------------------------------------
    el["K"] = _pool(
        d["K_tot"], i, j,
        sources=with_sec({"background": d["I_K"] * dt * np.ones(len(i)),
                 "mineral": mineral("K"),
                 "clipping_retained": clipped("K")}, "K"),
        sinks={"drainage": drain * d["K"][j],
               "transpiration": transp * d["K"][j],
               "uptake_active": up[:, 2] * dt})

    # --- sodium -------------------------------------------------------------
    # no uptake row of either kind: plants do not require sodium
    el["Na"] = _pool(
        d["Na_tot"], i, j,
        sources=with_sec({"background": d["I_Na"] * dt * np.ones(len(i)),
                 "mineral": mineral("Na"),
                 "clipping_retained": clipped("Na")}, "Na"),
        sinks={"drainage": drain * d["Na"][j],
               "transpiration": transp * d["Na"][j]})

    # --- aluminium ----------------------------------------------------------
    # conv_Al because aluminium is carried in different units from the other
    # cations. Drainage removes Al_w, the dissolved total, as of P2; it used to
    # remove only Al + AlOH4 and leave three of the five species behind. Still
    # no background input and still no transpiration term, unlike every other
    # cation -- quantified in diagnostics, not judged here.
    el["Al"] = _pool(
        d["Al_tot"], i, j,
        sources=with_sec({"mineral": mineral("Al") * d["conv_Al"],
                          "clipping_retained": clipped("Al")}, "Al", d["conv_Al"]),
        sinks={"drainage": drain * d["Al_w"][j]})

    # --- iron ---------------------------------------------------------------
    # P3's tracer pool. Released by dissolution, removed by drainage, touching
    # nothing else -- no exchanger, no uptake, no background input, no
    # transpiration term. Gated like any other element: the point of adding it
    # was to make the rock-to-solution balance closeable, so it has to close.
    el["Fe"] = _pool(
        d["Fe_tot"], i, j,
        sources=with_sec({"mineral": mineral("Fe"),
                 "clipping_retained": clipped("Fe")}, "Fe"),
        sinks={"drainage": drain * d["Fe"][j]})

    # --- silicon ------------------------------------------------------------
    el["Si"] = _pool(
        d["Si_tot"], i, j,
        sources=with_sec({"background": d["I_Si"] * dt * np.ones(len(i)),
                 "mineral": mineral("Si"),
                 "clipping_retained": clipped("Si")}, "Si"),
        sinks={"drainage": drain * d["Si"][j],
               "transpiration": transp * d["Si"][j],
               "uptake_active": up[:, 3] * dt})

    # --- lumped anion charge ------------------------------------------------
    # A bookkeeping device, in moles of CHARGE. At the start An[0] = 2Mg + 2Ca +
    # Na + K - Alk: whatever negative charge makes the solution electrically
    # neutral given the cations and the alkalinity implied by the starting pH.
    # Physically chloride, sulfate and nitrate; the model does not resolve them,
    # so it carries one number. It has no chemistry -- one input, one washout.
    # Its real job is setting pH: given total carbon and total cations, the size
    # of this pool fixes how much alkalinity is left over.
    el["An"] = _pool(
        d["An_tot"], i, j,
        sources={"background": d["I_An"] * dt * np.ones(len(i)),
                 "clipping_retained": clipped("An")},
        sinks={"drainage": drain * d["An"][j],
               "transpiration": transp * d["An"][j]})

    # --- item 8: mineral nitrogen (NH4 + NO3), only when the run carried it ----
    # Nitrification moves N between the two and is not a term here. Mineralisation
    # and leaching are rebuilt from the outside (r_het / C:N, drainage x NO3); uptake
    # is the model's own flux (its cap at 90 % of the pools is the model's choice).
    if d.get("n_on", False):
        el["N"] = _pool(
            np.asarray(d["NH4_tot"]) + np.asarray(d["NO3_tot"]), i, j,
            sources={"mineralisation": d["r_het"][j] / d["n_CN"] * dt,
                     "deposition": (d["n_dep_NH4"] + d["n_dep_NO3"]) * dt * np.ones(len(i)),
                     "clipping_retained": clipped("NH4") + clipped("NO3")},
            sinks={"uptake": (d["N_up_NH4"][i] + d["N_up_NO3"][i]) * dt,
                   "drainage": drain * d["NO3"][j]})

    # --- inorganic carbon ---------------------------------------------------
    # IC_tot is dissolved CO2 + bicarbonate + carbonate in the water, PLUS CO2
    # in the air-filled pores.
    #
    # Two terms carry no dt, and that is correct. moisture.py:60 updates wetness
    # as s[i+1] = s[i] + rain[i+1]/(n*Zr) - (E+T+L)/(n*Zr)*dt: rain is added
    # without dt and the fluxes are multiplied by it, so rain -- and therefore
    # I = rain - Q -- is a DEPTH PER STEP in metres, while L and T are RATES in
    # m/d. ADV is likewise already a per-step amount, being a difference.
    #
    # ADV is labelled advection but is the displacement of soil gas by water:
    # drying opens air-filled pore space that fills with outside air (carbon in),
    # wetting squeezes that air out at the current soil concentration (carbon
    # out). Signed, so it appears as a negative sink when it is a source.
    c_src = {}
    sec_C = np.asarray(d.get("sec_C", np.zeros(0)), dtype=float)
    if sec_names and np.any(sec_C):
        # S4: a carbonate phase dissolving returns its carbon (W > 0), one
        # forming takes it (W < 0) -- the "carbonate" row's job, for carb_W
        c_src["secondary"] = (sec_C @ W_sec[:, j]) * dt
    el["C"] = _pool(
        d["IC_tot"], i, j,
        sources={**c_src, "rain": I[i] * 1000 * d["DIC_rain"][i],
                 "respiration_het": d["r_het"][j] * dt,
                 "respiration_aut": d["r_aut"][j] * dt,
                 "carbonate": (d["W_CaCO3"][j] + d["W_MgCO3"][j]) * dt,
                 "clipping_retained": clipped("C")},
        sinks={"efflux": d["Fs"][j] * dt,
               "drainage": drain * d["DIC"][j],
               "gas_displacement": d["ADV"][i]})

    # --- S1: the secondary solids, one pool each ----------------------------
    # The other side of every "secondary" row above: what a phase precipitates
    # leaves the solution and arrives here. Moles of formula units, so this is
    # a balance of the phase itself, not of an element.
    for m, name in enumerate(sec_names):
        clip = np.asarray(d["clip_sec"], dtype=float)[m, i]
        el["sec:" + name] = _pool(
            np.asarray(d["M_sec"], dtype=float)[m], i, j,
            sources={"clipping_retained": clip},
            sinks={"dissolution": W_sec[m, j] * dt})

    led = {"steps": steps, "lasts": lasts, "elements": el,
           "n_steps": len(d["temp_soil"]), "dt": dt,
           "rtol_step": RTOL_STEP, "rtol_run": RTOL_RUN}
    led["identities"] = _identities(d, i, j)
    led["charge"] = _charge(d, i, j, min_st, EW, drain, transp, up, dt)
    led["diagnostics"] = _diagnostics(d, i, j, min_st, EW, dt)
    if water is not None:
        led["water"] = _water(d, water)
    if oc is not None:
        led["organic_carbon"] = _organic_carbon(d, oc)
    return led


def _pool(tot, i, j, sources, sinks):
    """One pool: named per-step sources and sinks, and the storage change they
    are supposed to explain.

    Storage change is X[i] - X[last], NOT X[i] - X[i-1]: at a thaw step the
    model steps from before the freeze, so i-1 would be a skipped index still
    holding its allocated zero.
    """
    tot = np.asarray(tot, dtype=float)
    return {"sources": {k: np.asarray(v, dtype=float) for k, v in sources.items()},
            "sinks": {k: np.asarray(v, dtype=float) for k, v in sinks.items()},
            "delta": tot[i] - tot[j],
            "storage": tot}


# ---------------------------------------------------------------------------
# alkalinity, charge, diagnostics
# ---------------------------------------------------------------------------

def _identities(d, i, j):
    """Relations the code asserts by construction rather than by integrating.

    Alkalinity: biogeochem.py:400 is Alk_tot = 2Mg_tot + 2Ca_tot + Na_tot +
    K_tot - An_tot. That is the charge-balance definition -- alkalinity is the
    excess of conservative cation charge over conservative anion charge. Because
    it is DEFINED from pools that are integrated, it never gets a balance of its
    own; it is recomputed arithmetically each step. So it gets an exact identity
    check, at step 0 and at every executed step.
    """
    # S3: under fe_mode="reduced" the Fe pool is Fe+2 and enters the definition
    # (2 eq per Fe); "tracer"/"oxic" and pre-S3 results carry no Fe charge.
    fe2 = d.get("fe_mode", "tracer") == "reduced"

    # item 8: NH4 is a cation and NO3 a strong anion of the definition
    n_on = bool(d.get("n_on", False))

    def alk_from_cations(k):
        alk = (2 * d["Mg_tot"][k] + 2 * d["Ca_tot"][k]
               + d["Na_tot"][k] + d["K_tot"][k] - d["An_tot"][k])
        alk = alk + 2 * d["Fe_tot"][k] if fe2 else alk
        return alk + d["NH4_tot"][k] - d["NO3_tot"][k] if n_on else alk

    res_run = d["Alk_tot"][i] - alk_from_cations(i)
    res_ic = float(d["Alk_tot"][0] - alk_from_cations(0))
    scale = max(float(np.max(np.abs(d["Alk_tot"][i]))) if len(i) else 0.0, 1e-300)
    return {"alkalinity_definition": {
        "max_abs": float(np.max(np.abs(res_run))) if len(i) else 0.0,
        "at_step_0": res_ic,
        "rel": max(float(np.max(np.abs(res_run))) if len(i) else 0.0,
                   abs(res_ic)) / scale}}


def _charge(d, i, j, min_st, EW, drain, transp, up, dt):
    """Where alkalinity comes from and goes, in moles of charge.

    This is the heart of the enhanced-weathering claim. Silicate dissolution
    consumes protons in proportion to the cation charge released, and because
    those protons come from carbonic acid, consuming them converts CO2 into
    bicarbonate. In the code it happens implicitly: released cations raise
    Alk_tot at line 400, and the implicit solver then redistributes carbon among
    dissolved CO2, bicarbonate and carbonate. Nothing names the step.

    Arithmetically this is a linear combination of the element balances above,
    so it cannot fail independently -- it is here because it is the row a reader
    actually wants, and because it exposes two things the element rows hide:

      * aluminium charge, which the alkalinity definition excludes entirely;
      * cations the model drops at dissolution (see UNMODELLED).
    """
    cat_charge = 2 * min_st[:, 0] + 2 * min_st[:, 1] + min_st[:, 2] + min_st[:, 3]
    # Al charge released, in the SAME units as everything else here (i.e. NOT
    # scaled by conv_Al, unlike the aluminium pool itself) so it is comparable
    al_charge = 3 * min_st[:, 4]

    conc = d["Ca"], d["Mg"], d["K"], d["Na"]
    leached = (drain + transp) * (2 * conc[0][j] + 2 * conc[1][j]
                                 + conc[2][j] + conc[3][j])

    rows = {
        "from_minerals": (cat_charge @ EW[:, j]) * dt,
        "from_carbonates": 2 * (d["W_CaCO3"][j] + d["W_MgCO3"][j]) * dt,
        "from_background": (2 * d["I_Ca"] + 2 * d["I_Mg"] + d["I_K"]
                            + d["I_Na"] - d["I_An"]) * dt * np.ones(len(i)),
        "lost_cations_leached": leached,
        "lost_uptake_active": (2 * up[:, 0] + 2 * up[:, 1] + up[:, 2]) * dt,
        "regained_anions_leached": (drain + transp) * d["An"][j],
    }
    delta = d["Alk_tot"][i] - d["Alk_tot"][j]
    net = (rows["from_minerals"] + rows["from_carbonates"] + rows["from_background"]
           - rows["lost_cations_leached"] - rows["lost_uptake_active"]
           + rows["regained_anions_leached"])

    # item 8: N moves alkalinity through its pools. Per N: ammonification +1,
    # deposition NH4 +1 / NO3 -1, nitrification -2, uptake NH4 -1 / NO3 +1, NO3
    # leached +1 (the anion leaves; the cation charge it balanced stays)
    if d.get("n_on", False):
        n_rows = {
            "N_mineralisation": d["N_min"][i] * dt,
            "N_deposition": (d["n_dep_NH4"] - d["n_dep_NO3"]) * dt * np.ones(len(i)),
            "N_nitrification": -2 * d["N_nit"][i] * dt,
            "N_uptake": (d["N_up_NO3"][i] - d["N_up_NH4"][i]) * dt,
            "N_nitrate_leached": d["N_leach"][i] * dt,
            "N_clipping": (np.asarray(d["clip_NH4"])[i] - np.asarray(d["clip_NO3"])[i]),
        }
        rows.update(n_rows)
        net = net + sum(n_rows.values())

    out = {"rows": {k: float(np.sum(v)) for k, v in rows.items()},
           "delta_alkalinity": float(np.sum(delta)),
           "residual": float(np.max(np.abs(net - delta))) if len(i) else 0.0}

    # charge released as aluminium, which generates no alkalinity here
    out["aluminium_charge_excluded"] = float(np.sum((al_charge @ EW[:, j]) * dt))

    # The alkalinity iron would generate if none of it oxidised, which the model
    # does not credit. P3 accounts iron's mass; this is the charge it still does
    # not account, and it is the upper bound of the open interval -- zero if all
    # the Fe(II) oxidises and precipitates as Fe(OH)3, this much if none does.
    fe_chg = 0.0
    for m_idx, name in enumerate(list(d.get("mineral", []) or [])):
        if m_idx >= EW.shape[0]:
            break
        st, chg = FE_CHARGE.get(str(name), (0.0, 0))
        fe_chg += float(np.sum(EW[m_idx, j] * dt)) * st * chg
    out["iron_charge_excluded"] = fe_chg

    # cations the rock loses but the solution never receives
    dropped_mol, dropped_chg = {}, 0.0
    minerals = list(d.get("mineral", []) or [])
    for m_idx, name in enumerate(minerals):
        # with M_rock_in == 0 the model allocates EW as a single zero row
        # (biogeochem.py:128) while `mineral` may still name several minerals
        if m_idx >= EW.shape[0]:
            break
        for sp, (st, chg) in UNMODELLED.get(str(name), {}).items():
            amount = float(np.sum(EW[m_idx, j] * dt) * st)
            dropped_mol[f"{name}.{sp}"] = amount
            dropped_chg += amount * chg
    out["dropped_species_mol"] = dropped_mol
    out["dropped_charge"] = dropped_chg
    return out


def _diagnostics(d, i, j, min_st, EW, dt):
    """Numbers that are NOT gated, because they measure approximations the model
    makes on purpose, or gaps that are a modelling question rather than a bug.
    """
    dg = {}
    temp = np.asarray(d["temp_soil"], dtype=float)
    dt_, L, T = d["dt"], d["L"], d["T"]

    # --- F2 sub-stepping ----------------------------------------------------
    # Every balance below reconstructs ONE forward-Euler step from `last` to i,
    # using the concentrations stored at `last`. Where F2 sub-divided the
    # interval, the model instead took several shorter steps with concentrations
    # that changed along the way, so that reconstruction does not describe what
    # happened and its residual is meaningless. Those steps are counted and
    # named here, and closure() refuses to gate a run containing any of them,
    # rather than reporting a failure the model did not commit.
    #
    # n_substeps == 0 marks a step where sub-dividing did not rescue the pool
    # and the clamp was used after all; that step IS a single Euler step, so it
    # is reconstructible and only the clipping rows are needed.
    ns = np.asarray(d.get("n_substeps", np.ones(len(temp))), dtype=float)
    sub = np.nonzero(ns[i] > 1)[0] if len(i) else np.array([], dtype=int)
    dg["n_substepped_steps"] = int(len(sub))
    dg["substepped_indices"] = [int(i[k]) for k in sub[:20]]
    dg["n_clamped_steps"] = int(np.count_nonzero(ns[i] == 0)) if len(i) else 0

    # total mass the limiter destroyed, per pool, over the run
    clipped_tot = {}
    for _el in ELEMENTS:
        _k = "clip_" + _el
        if _k in d:
            _v = float(np.sum(np.asarray(d[_k], dtype=float)[i])) if len(i) else 0.0
            if _v != 0.0:
                clipped_tot[_el] = _v
    dg["clipped_total"] = clipped_tot

    # --- freezing -----------------------------------------------------------
    frozen = np.where(temp[1:] <= 0)[0] + 1
    dg["n_frozen_steps"] = int(len(frozen))
    dg["frozen_fraction"] = float(len(frozen) / max(len(temp) - 1, 1))
    # Each thaw step is where the mapping jumps backwards. There j = h - 1, so
    # h = j + 1 is the index whose state the pool is held at -- read off the
    # mapping itself rather than re-derived from temperature.
    thaws = np.where(j != i - 1)[0]
    dg["n_freeze_intervals"] = int(len(thaws))

    # What the skipped steps WOULD have moved had they been integrated: the size
    # of the approximation. Leaching uses the real L and T over the interval at
    # the HELD concentration -- concentrations at frozen indices are the
    # allocated zeros and cannot be used. Dissolution likewise uses the held
    # rate.
    #
    # THIS IS THE ROW THAT FOUND P4. With moisture_balance unaware of freezing,
    # these numbers reported more cation leaching skipped than the model
    # integrated -- 125 % for Ca, 134 % for Si on a two-winter run -- because
    # the water drained straight through a frost the chemistry was held for.
    # With `freeze_on` they go to zero by construction: L and T are zero while
    # frozen, so there is no unaccounted flux left to report. Keeping the row
    # is what makes that checkable rather than asserted, and it still measures
    # the real approximation on a freeze_on=False run. Respiration needs no row: f_T is clipped at
    # zero (organic_carbon.py:41), so decomposition genuinely stops.
    # Each interval is the indices strictly between the previous executed step
    # and the thaw, and the state to evaluate it at is j -- the same index the
    # model's own balance reads (Ca[last] etc). j is always a valid state: an
    # unfrozen step, or 0 when the run STARTS frozen and resumes from the
    # initial conditions. Using held = j+1 instead would land on a skipped index
    # holding its allocated zero in exactly that start-frozen case.
    unacc = {}
    dg["frozen_steps_covered"] = 0
    if len(thaws):
        spans = [(int(i[k - 1]) + 1 if k > 0 else 1, int(i[k]), int(j[k]))
                 for k in thaws]
        for name, col, conc in (("Ca", 0, d["Ca"]), ("Mg", 1, d["Mg"]),
                                ("K", 2, d["K"]), ("Na", 3, d["Na"]),
                                ("Si", 5, d["Si"])):
            leach = rel = 0.0
            for f0, f1, h in spans:
                leach += float(np.sum((L[f0:f1] + T[f0:f1]) * 1000 * dt_)) * float(conc[h])
                rel += float(min_st[:, col] @ EW[:, h]) * dt_ * (f1 - f0)
            unacc[name] = {"leached_if_run": leach, "released_if_run": rel}
        c_leach = c_eff = 0.0
        for f0, f1, h in spans:
            c_leach += float(np.sum(L[f0:f1] * 1000 * dt_)) * float(d["DIC"][h])
            c_eff += float(d["Fs"][h]) * dt_ * (f1 - f0)
        unacc["C"] = {"drained_if_run": c_leach, "effluxed_if_run": c_eff}
        dg["frozen_steps_covered"] = int(sum(f1 - f0 for f0, f1, _ in spans))
    dg["frozen_flux_unaccounted"] = unacc

    # --- pools going negative ----------------------------------------------
    # the balances are explicit Euler with losses at the previous step and no
    # positivity clamp, so if dt x loss exceeds the pool it goes negative and
    # the implicit solve receives a negative total
    pools = {name: np.asarray(d[name], dtype=float)
             for name in ("Ca_tot", "Mg_tot", "K_tot", "Na_tot", "Al_tot",
                          "Si_tot", "An_tot", "IC_tot")}
    run_scale = max(float(np.max(np.abs(v))) for v in pools.values())
    neg = {}
    for name, tot in pools.items():
        # a pool that is zero plus roundoff reports spurious negatives -- the
        # same activity floor the closure gate uses
        if float(np.max(np.abs(tot))) < ACTIVITY_FLOOR * run_scale:
            continue
        seen = tot[i]
        bad = seen < 0
        if bad.any():
            neg[name] = {"n_steps": int(bad.sum()), "min": float(seen.min()),
                         "first_step": int(i[np.argmax(bad)])}
    dg["negative_pools"] = neg

    # --- aluminium drainage -------------------------------------------------
    # `mol_omitted` is what the pre-P2 term would have left behind, kept as the
    # size of the defect that was fixed rather than deleted with it. The
    # transpiration row is still live: Al has no such sink while every other
    # cation does, and that is one of the two halves of the open transpiration
    # question.
    would_have_missed = d["L"][j] * 1000 * dt * (d["AlOH"][j] + d["AlOH2"][j]
                                                 + d["AlOH3"][j])
    removed = d["L"][j] * 1000 * dt * d["Al_w"][j]
    dg["aluminium_drainage_omitted"] = {
        "mol_omitted_before_P2": float(np.sum(would_have_missed)) * d["conv_Al"],
        "mol_removed": float(np.sum(removed)) * d["conv_Al"],
        "no_transpiration_term_mol": float(np.sum(T[j] * 1000 * dt * d["Al_w"][j])) * d["conv_Al"],
    }

    # --- carbon leaves by drainage, alkalinity leaves by drainage AND
    #     transpiration ----------------------------------------------------
    dg["carbon_transpiration_omitted_mol"] = float(np.sum(T[j] * 1000 * dt * d["DIC"][j]))

    # --- how much of the carbon input is the rain term ----------------------
    # moisture.py assigns I two different meanings: `I = rain - Q` in the
    # dynamic branch is a depth per step, but `I = E+T+L` in the constant-
    # moisture branch (moisture.py:88) is a RATE. biogeochem.py:401 consumes
    # I[i] without dt, so in constant-moisture runs this term is larger than the
    # depth interpretation by 1/dt. Reported as a share of total carbon input so
    # the consequence is visible either way.
    rain_c = float(np.sum(d["I"][i] * 1000 * d["DIC_rain"][i]))
    other_c = float(np.sum((d["r_het"][j] + d["r_aut"][j]
                            + d["W_CaCO3"][j] + d["W_MgCO3"][j]) * dt))
    dg["carbon_input_share"] = {
        "rain_mol": rain_c,
        "respiration_and_carbonate_mol": other_c,
        "rain_fraction": rain_c / max(abs(rain_c) + abs(other_c), 1e-300),
        "rain_mol_if_dt_applied": rain_c * dt,
    }
    return dg


def _water(d, water):
    """The water balance. It closes.

    moisture.py runs two clamps in sequence. If wetness would exceed 1 the
    excess becomes runoff Q and wetness is set to 1. The second, the 0.98
    ceiling kept "to avoid numerical issues", used to drop a further
    0.02*n*Zr with no record anywhere -- and since every solute concentration
    in this model is a pool over a water volume, water removed silently
    concentrates everything left behind.

    Both clamps now route their water to Q, so the identity from moisture.py's
    update, with I = rain - Q,

        (s[i+1] - s[i]) * n * Zr = I[i+1] - (E[i] + T[i] + L[i]) * dt

    holds at EVERY step rather than everywhere except the ceiling. This function
    used to be written to report a known leak; it is a closure test now, and
    `unexplained_rel` is the gate for all steps, not just the ones off the
    ceiling.

    `n_at_ceiling` is kept -- how often the ceiling binds is a real modelling
    choice and should stay visible rather than becoming invisible the moment it
    stopped being a bug.
    """
    s = np.asarray(d["s"], dtype=float)
    E = np.asarray(water["E"], dtype=float)
    if len(E) != len(s):
        return {"skipped": f"E has length {len(E)}, s has {len(s)}"}
    if np.allclose(s, s[0]):
        return {"skipped": "constant-moisture run (keyword_wb=0): "
                           "no water balance is integrated"}

    nZr, dt = d["n"] * d["Zr"], d["dt"]
    L, T = np.asarray(d["L"], dtype=float), np.asarray(d["T"], dtype=float)
    I = np.asarray(d["I"], dtype=float)

    k = np.arange(0, len(s) - 1)
    residual = (I[k + 1] - (E[k] + T[k] + L[k]) * dt) - (s[k + 1] - s[k]) * nZr
    at_ceiling = np.isclose(s[k + 1], 0.98, rtol=0, atol=1e-15)

    # The water the ceiling removes is no longer recoverable here, and that is
    # the point: it used to BE this residual, and now it is inside Q. So what is
    # reported is how often the ceiling bound, not how much it destroyed --
    # there is nothing left to destroy. `rain` is not in the output contract, so
    # Q cannot be reconstructed from `d` to split it back out; if that number is
    # ever wanted, pass Q the way E is passed.
    scale = max(float(np.max(np.abs(I))), 1e-300)
    return {
        "n_steps": len(k),
        "n_at_ceiling": int(at_ceiling.sum()),
        # Gated over EVERY step now, not just the ones off the ceiling.
        "unexplained_max_m": float(np.max(np.abs(residual))),
        "unexplained_rel": float(np.max(np.abs(residual))) / scale,
    }


def _organic_carbon(d, oc):
    """The soil organic carbon balance.

    organic_carbon.py:117 steps the stock as
        SOC[i] = SOC[i-1] + (ADD/Zr - r*DEC[i-1])*dt
    and reports respiration as r_het = r*DEC*Zr/MM_C. Substituting,

        (SOC[i] - SOC[i-1]) * Zr = (ADD - r_het[i-1]*MM_C) * dt

    which needs no knowledge of ADD, r or DEC -- rearranging gives ADD back, and
    ADD is a constant, so checking that the implied value does not vary is a
    STRONGER test than comparing against a number we were handed.

    Two things worth stating so nobody later "fixes" them:
      * DEC is a GROSS decomposition rate, of which only r = 0.7 is realised as
        loss. The other 30% is not a leak; it is simply never subtracted,
        because DEC is not itself a flux out of the pool.
      * r_aut (root respiration) is a carbon source to the soil air with NO soil
        pool behind it -- that carbon comes from the plant, which the model does
        not track. So it is legitimately external, and soil carbon plus gas
        carbon cannot be closed as one system.
    """
    SOC = np.asarray(oc["SOC"], dtype=float)
    r_het = np.asarray(d["r_het"], dtype=float)
    if len(SOC) != len(r_het):
        return {"skipped": f"SOC has length {len(SOC)}, r_het has {len(r_het)}"}
    Zr, dt = d["Zr"], d["dt"]
    MM_C = smew.MM(d["conv_mol"])[5]

    k = np.arange(1, len(SOC))
    stock_step = (SOC[k] - SOC[k - 1]) * Zr          # gC/m2 gained this step
    resp_step = r_het[k - 1] * MM_C * dt             # gC/m2 respired this step
    add_step = stock_step + resp_step                # = ADD*dt if the balance holds

    # Two things must be in the denominator, for two different reasons.
    #
    # The fluxes, because all four comparison notebooks set ADD = 0: add_step is
    # then zero plus roundoff, and judging its spread against its own size
    # divides noise by noise -- the same trap as an inactive pool.
    #
    # The STOCK, because stock_step is SOC[i] - SOC[i-1], a difference of two
    # numbers ~5e5 times larger than the difference itself. That subtraction
    # carries eps*stock of roundoff whatever the balance does. Measured on
    # Vials_Dietzen: worst add_step 1.45e-12 against eps*stock = 2.93e-12, i.e.
    # below one unit in the last place of the stock, yet 1.0e-10 of a step's
    # respiration. Exactly the same arithmetic as the pool differences in
    # closure(), in a second place.
    stock_scale = float(np.max(np.abs(SOC))) * Zr
    flux_scale = max(float(np.max(np.abs(resp_step))),
                     float(np.max(np.abs(stock_step))), 1e-300)
    scale = max(flux_scale, stock_scale, 1e-300)
    if "input" in oc:
        # smew.rothc: the input is a per-step series (it may follow a crop
        # calendar), so it is not constant -- compare against it instead. The
        # residual takes the place of the spread, so the same gate applies.
        inp = np.asarray(oc["input"], dtype=float)[k - 1] * dt
        add_step = add_step - inp
        spread = float(np.max(np.abs(add_step)))
        add_step = add_step + inp           # report the implied input itself
    else:
        spread = float(np.max(add_step) - np.min(add_step))
    return {
        "add_implied_g_m2_d": float(np.mean(add_step)) / dt,
        "add_implied_spread_g_m2_d": spread / dt,
        "add_implied_rel": spread / scale,
        # how many times larger the stock is than one step's respiration: the
        # sharpness limit of this check, same meaning as `resolution` in closure()
        "resolution": stock_scale / flux_scale,
        "stock_change_gC_m2": float((SOC[-1] - SOC[0]) * Zr),
        "respired_gC_m2": float(np.sum(resp_step)),
        "root_respiration_no_pool_gC_m2": float(np.sum(d["r_aut"][:-1]) * MM_C * dt),
    }


# ---------------------------------------------------------------------------
# closure
# ---------------------------------------------------------------------------

def closure(led):
    """Per-element residuals, gated per-step and cumulatively.

    Normalisation matters more than the tolerance, and it is different for the
    two gates.

    Cumulative: over a long run, drainage can exceed the pool many times over --
    the pool turns over. Dividing by pool size would read as failure caused by
    cancellation between two large numbers rather than by any error. So the
    denominator is actual throughput.

    Per-step: the storage change is X[i] - X[last], and the pool is ~1e5 times
    larger than what moves in one step, so that subtraction carries ~eps*pool of
    roundoff all on its own. Measured on the example case, the worst per-step
    residual is 4.7e-10 against eps*pool = 1.3e-9 -- below one unit in the last
    place of the pool. Normalising by throughput alone would therefore report a
    floor of ~1e-11 that is a property of the arithmetic, not of the balance. The
    denominator includes the pool.

    A consequence worth knowing: because the pool dwarfs the per-step change, a
    systematic per-step error smaller than ~1e-11 of a step's throughput is
    invisible to the per-step gate. It is not invisible to the cumulative one,
    which is why both are checked. `resolution` records that ratio per element.
    """
    scales, per = {}, {}
    names = ELEMENTS + tuple(k for k in led["elements"] if k.startswith("sec:"))
    for name in names:
        p = led["elements"][name]
        src = sum(p["sources"].values()) if p["sources"] else np.zeros(len(led["steps"]))
        snk = sum(p["sinks"].values()) if p["sinks"] else np.zeros(len(led["steps"]))
        per[name] = (src, snk, src - snk - p["delta"])
        scales[name] = max(float(np.sum(np.abs(src))), float(np.sum(np.abs(snk))),
                           abs(float(np.sum(p["delta"]))),
                           float(np.max(np.abs(p["storage"]))), 0.0)
    run_scale = max(scales.values()) if scales else 0.0

    rows = []
    for name in names:
        p = led["elements"][name]
        src, snk, step_res = per[name]
        tot_src, tot_snk = float(np.sum(src)), float(np.sum(snk))
        tot_del = float(np.sum(p["delta"]))
        residual = tot_src - tot_snk - tot_del
        scale = max(scales[name], 1e-300)
        inactive = scales[name] < ACTIVITY_FLOOR * run_scale

        # per-step denominator: the step's own throughput OR the pool it is
        # differenced from, whichever limits resolution
        pool = np.maximum(np.abs(p["storage"][led["steps"]]),
                          np.abs(p["storage"][led["lasts"]]))
        step_scale = np.maximum(np.maximum(np.abs(src), np.abs(snk)), pool)
        step_scale = np.maximum(step_scale, scale * 1e-16)
        thru = np.maximum(np.maximum(np.abs(src), np.abs(snk)), 1e-300)

        has = len(step_res) > 0
        step_rel = float(np.max(np.abs(step_res) / step_scale)) if has else 0.0
        rows.append({
            "element": name,
            "sources": tot_src,
            "sinks": tot_snk,
            "delta": tot_del,
            "residual": residual,
            "rel": abs(residual) / scale,
            "step_max_abs": float(np.max(np.abs(step_res))) if has else 0.0,
            "step_rel": step_rel,
            "worst_step": int(led["steps"][np.argmax(np.abs(step_res))]) if has else -1,
            # how many times larger the pool is than one step's throughput: the
            # sharpness limit of the per-step gate
            "resolution": float(np.median(pool / thru)) if has else 0.0,
            "inactive": bool(inactive),
            "ok": bool(inactive or (step_rel <= led["rtol_step"]
                                    and abs(residual) / scale <= led["rtol_run"])),
        })
    return rows


def failures(led, rows=None):
    """Every gated check that did not clear its threshold, as readable reasons."""
    rows = rows if rows is not None else closure(led)
    out = []

    # A sub-stepped interval is not a single Euler step, so the reconstruction
    # below does not describe it and its residual means nothing. Say so once,
    # loudly, instead of reporting eight element failures the model did not
    # commit. Nothing in the benchmark suite sub-steps, so this never fires
    # there; it fires on deliberately over-long dt, which is the point.
    ns = led["diagnostics"].get("n_substepped_steps", 0)
    if ns:
        idx = led["diagnostics"].get("substepped_indices", [])
        out.append(f"not reconstructible: {ns} step(s) were sub-divided by the "
                   f"positivity limiter (indices {idx[:6]}"
                   f"{', ...' if len(idx) > 6 else ''}); the ledger rebuilds "
                   f"single forward-Euler steps and cannot verify these")

    for r in rows:
        if r["inactive"] or r["ok"]:
            continue
        why = []
        if r["step_rel"] > led["rtol_step"]:
            why.append(f"per-step {r['step_rel']:.2e} at step {r['worst_step']}")
        if r["rel"] > led["rtol_run"]:
            why.append(f"cumulative {r['rel']:.2e}")
        out.append(f"{r['element']}: " + ", ".join(why))

    ai = led["identities"]["alkalinity_definition"]
    if ai["rel"] > led["rtol_step"]:
        out.append(f"alkalinity definition: {ai['rel']:.2e} relative")

    w = led.get("water", {})
    if w and "skipped" not in w:
        if w["unexplained_rel"] > 1e-10:
            out.append(f"water: unexplained {w['unexplained_rel']:.2e} relative")

    o = led.get("organic_carbon", {})
    if o and "skipped" not in o:
        if o["add_implied_rel"] > 1e-10:
            out.append(f"organic carbon: implied input varies by "
                       f"{o['add_implied_rel']:.2e} relative")
    return out


def passed(led, rows=None):
    """True when every gated check clears its threshold."""
    return not failures(led, rows)


def report(led, terms=True):
    """Human-readable ledger."""
    rows = closure(led)
    dg = led["diagnostics"]
    out = []

    out.append(f"executed {len(led['steps'])} of {led['n_steps']-1} steps "
               f"({dg['n_frozen_steps']} frozen, {dg['frozen_fraction']*100:.1f}%, "
               f"{dg['n_freeze_intervals']} freeze/thaw transitions)")
    out.append("")
    out.append(f"{'element':>8} {'sum sources':>14} {'sum sinks':>14} "
               f"{'d storage':>14} {'run rel':>10} {'step rel':>10} {'pool/step':>10}")
    for r in rows:
        tag = ("  inactive" if r["inactive"]
               else ("" if r["ok"] else "  <-- FAIL"))
        out.append(f"{r['element']:>8} {r['sources']:>14.6e} {r['sinks']:>14.6e} "
                   f"{r['delta']:>14.6e} {r['rel']:>10.2e} "
                   f"{r['step_rel']:>10.2e} {r['resolution']:>10.1e}{tag}")
    out.append(f"{'':>8} gates: run <= {led['rtol_run']:.0e}, "
               f"per-step <= {led['rtol_step']:.0e}")

    if terms:
        out.append("")
        out.append("named terms (mol/m2 over the run; C in mol-conv)")
        for name in ELEMENTS:
            p = led["elements"][name]
            if not p["sources"] and not p["sinks"]:
                continue
            out.append(f"  {name}")
            for k, v in p["sources"].items():
                out.append(f"      + {k:<22s} {float(np.sum(v)):>14.6e}")
            for k, v in p["sinks"].items():
                out.append(f"      - {k:<22s} {float(np.sum(v)):>14.6e}")

    ai = led["identities"]["alkalinity_definition"]
    out.append("")
    out.append(f"alkalinity definition (biogeochem._step_once) holds to "
               f"{ai['rel']:.2e} relative (step 0: {ai['at_step_0']:.3e})")

    c = led["charge"]
    out.append("")
    out.append("charge / alkalinity generation [mol_c/m2]")
    for k, v in c["rows"].items():
        out.append(f"      {k:<28s} {v:>14.6e}")
    out.append(f"      {'= d alkalinity':<28s} {c['delta_alkalinity']:>14.6e} "
               f"(residual {c['residual']:.2e})")
    out.append(f"      {'aluminium charge excluded':<28s} "
               f"{c['aluminium_charge_excluded']:>14.6e}")
    if c["dropped_species_mol"]:
        out.append(f"      {'cations dropped at dissolution':<28s} "
                   f"{c['dropped_charge']:>14.6e} mol_c")
        for k, v in c["dropped_species_mol"].items():
            out.append(f"          {k:<24s} {v:>14.6e} mol")

    out.append("")
    out.append("diagnostics (not gated)")
    if dg["negative_pools"]:
        for k, v in dg["negative_pools"].items():
            out.append(f"      NEGATIVE POOL {k:<12s} {v['n_steps']} steps, "
                       f"min {v['min']:.3e}, first at step {v['first_step']}")
    else:
        out.append("      no pool went negative")
    al = dg["aluminium_drainage_omitted"]
    out.append(f"      Al drained {al['mol_removed']:.3e} (P2 added "
               f"{al['mol_omitted_before_P2']:.3e} that used to be left behind), "
               f"no transpiration term {al['no_transpiration_term_mol']:.3e} mol")
    out.append(f"      carbon not removed by transpiration "
               f"{dg['carbon_transpiration_omitted_mol']:.3e} mol")
    ci = dg["carbon_input_share"]
    out.append(f"      carbon input: rain {ci['rain_mol']:.3e} "
               f"({ci['rain_fraction']*100:.1f}%), "
               f"respiration+carbonate {ci['respiration_and_carbonate_mol']:.3e}; "
               f"rain x dt would be {ci['rain_mol_if_dt_applied']:.3e}")
    if dg["frozen_flux_unaccounted"]:
        out.append(f"      flux the frozen steps skipped, over the "
                   f"{dg['frozen_steps_covered']} of {dg['n_frozen_steps']} frozen "
                   f"steps that end in a thaw (held state x the water flux that "
                   f"still ran):")
        for k, v in dg["frozen_flux_unaccounted"].items():
            terms = "  ".join(f"{kk} {vv:.4e}" for kk, vv in v.items())
            out.append(f"          {k:<4s} {terms}")

    w = led.get("water")
    if w:
        out.append("")
        if "skipped" in w:
            out.append(f"water balance: skipped -- {w['skipped']}")
        else:
            out.append(f"water balance: closes to {w['unexplained_rel']:.2e} relative; "
                       f"{w['n_at_ceiling']} of {w['n_steps']} steps hit the 0.98 "
                       f"ceiling, and that water is now inside Q")

    o = led.get("organic_carbon")
    if o:
        out.append("")
        if "skipped" in o:
            out.append(f"organic carbon: skipped -- {o['skipped']}")
        else:
            out.append(f"organic carbon: implied input "
                       f"{o['add_implied_g_m2_d']:.6g} g/m2/d, constant to "
                       f"{o['add_implied_rel']:.2e}; stock change "
                       f"{o['stock_change_gC_m2']:.4g} gC/m2, respired "
                       f"{o['respired_gC_m2']:.4g}, root respiration with no pool "
                       f"{o['root_respiration_no_pool_gC_m2']:.4g} "
                       f"(stock/step {o['resolution']:.1e})")

    out.append("")
    out.append("CLOSED" if passed(led, rows) else "NOT CLOSED")
    return "\n".join(out)


# ---------------------------------------------------------------------------
# proving the ledger can actually fail
# ---------------------------------------------------------------------------

def self_test(led, factor=1.001):
    """Perturb each term in turn and check that closure breaks.

    A ledger that closes proves nothing on its own: it might close because a row
    is quietly zero, or because two mistakes cancel. So multiply the LEDGER's
    copy of one term by a small factor and require the gate to fail. Any term
    that can be perturbed without breaking closure is not doing its job.

    Same trick harness.py already uses with --diss-f to prove the frozen files
    detect change.

    Returns (survivors, inactive): terms that failed to break closure, and terms
    that are identically zero in this case and therefore legitimately cannot be
    detected (mineral release with no rock applied, carbonate weathering with no
    carbonates, and so on).
    """
    survivors, inactive = [], []
    # a pool the gate skips as inactive cannot have its terms detected either,
    # by construction -- report those as inactive rather than as holes
    skip = {r["element"] for r in closure(led) if r["inactive"]}
    for name in ELEMENTS:
        pool = led["elements"][name]
        for kind in ("sources", "sinks"):
            for term in list(pool[kind]):
                label = f"{name}.{kind}.{term}"
                original = pool[kind][term]
                if name in skip or not np.any(original):
                    inactive.append(label)
                    continue
                pool[kind][term] = original * factor
                try:
                    still_ok = all(r["ok"] for r in closure(led)
                                   if r["element"] == name)
                finally:
                    pool[kind][term] = original
                if still_ok:
                    survivors.append(label)
    return survivors, inactive
