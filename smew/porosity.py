# SPDX-License-Identifier: AGPL-3.0-only
# -*- coding: utf-8 -*-
"""Plan item 1, W4: porosity of the soil-rock mixture.

Adding rock powder adds solid to the soil. Where the grains go decides the
porosity, between two bounds (vault note "Wet surface and water retention" §3.4):

  "fill"    grains sit in existing pores:      n_mix = n0 - V_rock / z_mix
  "dilute"  grains add bulk volume (the soil   n_mix = n0 * z_mix / (z_mix + V_rock)
            surface rises, nothing is filled):

V_rock = M_rock / rho_rock [m3/m2] and z_mix [m] is the incorporation depth
(z_mix <= Zr). Over a fixed model layer of depth Zr the layer-average porosity
is then, exactly,

  fill:    n = n0 - V_rock / Zr              dilute:   n = n0 - n0 * V_rock / Zr

(dilute: the mixed zone grows by V_rock and pushes the same thickness of plain
soil out of the bottom of the layer). Dissolution returns pore volume and
secondary precipitates take it back:

  n(t) = n_app + (V_rock,0 - V_rock(t)) / Zr - V_sec(t) / Zr

Anand et al. (2026, WRR, doi:10.1029/2025WR041479) SI Table S1 summarise the
"fraction of the original soil pore volume occupied by rock powder",
V_rock / (n0 z_mix): ~1-5 % for Dietzen (2018) and Kelland (2020), 12-13 % for
te Pas (2023). Below ~5 % they keep the soil's pore-size curve; above, the
curve should be updated (pore_model_filled).

Every function is a pure function of one cell's numbers (no Zr-wide state), so
a layered model (plan item 6) calls them per node with its own z_mix share.
"""

import numpy as np

# Rock density SMEW uses for every primary mineral (biogeochem SoilParams.rho_rock) [g/m3]
RHO_ROCK = 3.0e6

# Molar volumes of secondary phases [cm3/mol], from phreeqc.dat (-Vm; Parkhurst &
# Appelo 2013, USGS TM 6-A43, the database shipped with PHREEQC 3). Only phases with
# a -Vm entry there; the others are reported as unaccounted by porosity_path.
VM_SEC = {
    "calcite": 36.9,       # phreeqc.dat: MW 100.09 g/mol / rho 2.71 g/cm3
    "kaolinite": 99.35,
    "gibbsite": 32.22,
}

PORE_FILL_UPDATE = 0.05     # Anand et al.: above ~5 % pore fill, update the pore curve


def rock_volume(M_rock, rho_rock=RHO_ROCK):
    """Solid volume [m3/m2] of a rock load M_rock [g/m2]."""
    return np.asarray(M_rock, dtype=float) / rho_rock


def pore_fill_fraction(V_rock, n0, z_mix):
    """Share of the original pore volume of the mixed zone the rock would fill [-]."""
    return V_rock / (n0 * z_mix)


def mixed_porosity(n0, V_rock, z_mix, Zr, mode="fill"):
    """(n_mix, n_layer): porosity of the mixed zone and the Zr-layer average [-]."""
    if not (0 < z_mix <= Zr):
        raise ValueError(f"need 0 < z_mix <= Zr, got z_mix={z_mix}, Zr={Zr}")
    if not (0 < n0 < 1) or V_rock < 0:
        raise ValueError(f"bad n0={n0} or V_rock={V_rock}")
    if mode == "fill":
        n_mix = n0 - V_rock / z_mix
        if n_mix <= 0:
            raise ValueError(f"rock volume {V_rock:.3g} m3/m2 exceeds the pore volume of the "
                             f"mixed zone ({n0 * z_mix:.3g}); use mode='dilute' or a deeper z_mix")
        return n_mix, n0 - V_rock / Zr
    if mode == "dilute":
        if V_rock >= Zr:
            raise ValueError("rock layer thicker than the model layer")
        return n0 * z_mix / (z_mix + V_rock), n0 - n0 * V_rock / Zr
    raise ValueError(f"mode must be 'fill' or 'dilute', got {mode!r}")


def porosity_path(n_app, Zr, M_rock, M_sec=None, sec_phases=(), conv_mol=1e6,
                  rho_rock=RHO_ROCK):
    """Layer porosity n(t) after the application, from biogeochem_balance output.

    n_app : layer porosity right after application (mixed_porosity(...)[1]).
    M_rock : rock mass per step [g/m2] (data["M_rock"]); dissolution returns pore volume.
    M_sec : (n_sec, nt) secondary-phase amounts [mol-conv/m2] (data["M_sec"]), with
        their names in sec_phases. Phases without a VM_SEC entry are left out.
    Returns (n, unaccounted): the series [-] and the names of phases left out.
    """
    M_rock = np.asarray(M_rock, dtype=float)
    n = np.full(len(M_rock), float(n_app))
    if np.any(M_rock > 0):
        i0 = int(np.argmax(M_rock > 0))                 # application step
        n[i0:] += (rock_volume(M_rock[i0], rho_rock) - rock_volume(M_rock[i0:], rho_rock)) / Zr
    missing = []
    if M_sec is not None:
        for j, name in enumerate(sec_phases):
            if name not in VM_SEC:
                missing.append(name)
                continue
            V = np.asarray(M_sec[j], dtype=float) / conv_mol * VM_SEC[name] * 1e-6   # [m3/m2]
            n = n - V / Zr
    return n, missing


def pore_model_filled(model, n0, z_mix, d, vol_k, alpha=1.0, form="geometric", full=False):
    """Pore model of the mixed zone after the grains take their pores (fill mode).

    model (zeta, F) : the soil's pore model (smew.retention).
    d [m], vol_k [m3/m2] : grain diameters per class and the solid volume of each.
    Each class's volume is removed from the pores it sits in (the same placement
    as the wet surface, wet_surface.pore_of_grain), from that pore size upward
    while that pore volume lasts. Rock that finds no pore at or above its own
    (grains coarser than the soil's pores) pushes the soil aside instead: it is
    counted as displaced (dilution) and removes no pore volume.
    Returns (zeta, F_new), F_new relative to the remaining pore volume of the
    mixed zone, n0 z_mix - V_filled; with full=True also (V_filled, V_displaced)
    [m3/m2]. A construction for W4, not from the paper.
    """
    from smew import wet_surface, retention
    zeta, F = retention._check(*model)
    d = np.asarray(d, dtype=float)
    vol_k = np.asarray(vol_k, dtype=float)
    live = d > 0
    zk = np.full(len(d), np.inf)
    zk[live] = wet_surface.pore_of_grain(d[live], alpha, form)
    # pore volume per grid interval of the mixed zone [m3/m2]
    dV = np.diff(F) * n0 * z_mix
    taken = np.zeros_like(dV)
    displaced = 0.0
    for z, v in sorted(zip(zk[live], vol_k[live])):
        i = max(int(np.searchsorted(zeta, z, side="right")) - 1, 0)
        while v > 0 and i < len(dV):
            free = dV[i] - taken[i]
            dv = min(free, v)
            taken[i] += dv
            v -= dv
            i += 1
        displaced += max(v, 0.0)
    filled = float(np.sum(taken))
    left = dV - taken
    F_new = np.concatenate([[F[0] * n0 * z_mix], F[0] * n0 * z_mix + np.cumsum(left)])
    # relative to the remaining pore volume of the zone; like F, it may end below 1
    # (pores beyond the grid)
    F_new = F_new / (n0 * z_mix - filled)
    return (zeta, F_new, filled, displaced) if full else (zeta, F_new)
