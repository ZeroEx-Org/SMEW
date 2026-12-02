# SPDX-License-Identifier: AGPL-3.0-only
# -*- coding: utf-8 -*-
"""Plan item 1, W2: the wet share xi of the rock-powder surface.

Anand, S. K., Bertagni, M., Aburto, F., & Calabrese, S. (2026). Soil structure and
mixing controls on water-rock contact: Implications for enhanced weathering.
Water Resour. Res. 62, e2025WR041479. doi:10.1029/2025WR041479

A grain dissolves only where water touches it. At relative saturation s the
pores up to zeta_w(s) are full (smew.retention). A grain of diameter d sits in a
pore of size

    zeta(d) = d**alpha * d_max**(1 - alpha)       form="geometric" (default)
    zeta(d) = alpha * d + (1 - alpha) * d_max     form="anand"  (Anand Eq. 4 inverted)

with alpha the mixing degree: 1 = each grain in a pore its own size (perfect
mixing), lower = grains pushed toward the pore of the largest grain (e.g. surface
spread). The grain is wet if zeta(d) <= zeta_w.

Why geometric (vault note, decision 8, 2026-12-02): with a field PSD's coarse
tail the arithmetic form puts every grain in a pore of at least (1-alpha)*d_max
(Vulkaneifel: d_max 3.3 mm, alpha 0.75 -> 823 um, wet only at s > 0.995), so
alpha acts as an on/off switch. The geometric mean interpolates on the log-size
axis, where both the PSD and the pore-size curve live: alpha shifts each class
by a factor (d_max/d)**(1-alpha) instead of an additive offset set by the tail.
Both forms agree at alpha = 1. The geometric form is not in the paper. The wet share of the surface is Anand Eq. 3 on SMEW's
size classes:

    xi = sum_k SA_k * wet_k / sum_k SA_k,     SA_k = SSA_k * psd_k * delta_d_k

DIFFERENCES FROM ANAND ET AL.'s CODE (SMEW_SS, read 2026-12-02)
- They weight classes by number * d^2 (smooth spheres) and multiply the result
  by the global, roughness-scaled SA. Here the weight is the class's own
  BET-consistent area SA_k, so the surface that is wet is the surface that
  reacts. With roughness="const" (lambda independent of d) the two agree.
- They shrink every class by xi * rate. Here only the wet classes shrink
  (biogeochem._step_once), at the full rate, so the rock mass lost and the
  particle-size account stay consistent class by class.
- d_max is the CURRENT largest diameter of each application block, as in
  their code (d[-1] at each step).
- Indicator per class, not their Simpson-integrated cumulative curve: with
  50-100 classes the step in xi(s) is at most one class's share.

Pure functions of one cell's geometry: a layered model calls them per node.
"""

import numpy as np


def block_slices(n_d_cl, n_blocks):
    """Class index ranges of each application block (biogeochem's reapply layout)."""
    w = n_d_cl // n_blocks
    return [slice(b * w, (b + 1) * w) for b in range(n_blocks)]


MIX_FORMS = ("geometric", "anand")


def pore_of_grain(db, alpha, form="geometric"):
    """Pore diameter [m] each live grain class of one block sits in."""
    dmax = np.max(db)
    if form == "geometric":
        return db ** alpha * dmax ** (1.0 - alpha)
    if form == "anand":
        return alpha * db + (1.0 - alpha) * dmax
    raise ValueError(f"mix_form must be one of {MIX_FORMS}, got {form!r}")


def wet_classes(d, zeta_w, alpha, n_blocks=1, form="geometric"):
    """1.0 for each diameter class sitting in a water-filled pore, else 0.0.

    d [m] per class (0 = empty class); zeta_w [m] from retention.zeta_w;
    alpha one mixing degree per block, in (0, 1]; form see pore_of_grain.
    """
    d = np.asarray(d, dtype=float)
    wet = np.zeros(len(d))
    if zeta_w <= 0.0:
        return wet
    for b, sl in enumerate(block_slices(len(d), n_blocks)):
        db = d[sl]
        live = db > 0
        if not np.any(live):
            continue
        if np.isinf(zeta_w):
            wet[sl] = live.astype(float)
            continue
        zeta_k = np.full(len(db), np.inf)
        zeta_k[live] = pore_of_grain(db[live], alpha[b], form)
        wet[sl] = (live & (zeta_k <= zeta_w)).astype(float)
    return wet


def wet_share(SSA, psd, delta_d, wet):
    """(xi, SA_wet): wet share of the surface and the wet area [m2]."""
    SA_k = SSA * psd * delta_d
    SA = np.sum(SA_k)
    SA_wet = np.sum(SA_k * wet)
    return (SA_wet / SA if SA > 0 else 0.0), SA_wet


def xi_curve(s_grid, model, d, SSA, psd, delta_d, alpha, n_blocks=1, form="geometric"):
    """xi at each s of s_grid for a fixed geometry: the Anand Fig. 3 curve. Diagnostic."""
    from smew import retention
    out = np.zeros(len(s_grid))
    for i, s in enumerate(s_grid):
        wet = wet_classes(d, retention.zeta_w(s, model), alpha, n_blocks, form)
        out[i] = wet_share(SSA, psd, delta_d, wet)[0]
    return out
