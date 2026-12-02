# SPDX-License-Identifier: AGPL-3.0-only
# -*- coding: utf-8 -*-
"""Plan item 1, W1: the soil water retention curve as a pore-size distribution.

WHAT THIS IS FOR
----------------
The wet surface of the rock powder (smew.wet_surface, Anand et al. 2026, WRR 62,
e2025WR041479) needs one thing from the soil: at relative saturation s, what is
the largest pore that is still full of water, zeta_w(s)? Pores fill from the
smallest upward, so zeta_w is where the cumulative pore-volume distribution
F_p(zeta) reaches s (Anand Eq. 2).

Every retention model reduces to that same object, so a PoreModel here is just
a table: pore diameters `zeta` [m], increasing, and `F` = F_p(zeta) [-],
non-decreasing, both 1-D numpy arrays. It is a function of one soil's
properties only -- no Zr, no global state -- so a layered model (plan item 6)
holds one per cell.

Builders:
  pore_model_vg(theta_r, theta_s, alpha_vg, n_vg)   van Genuchten (1980)
  pore_model_class(soil)                            VG by texture class, Carsel & Parrish (1988)
  pore_model_table(zeta, pdf)                       a measured or published pore-size pdf
                                                    (e.g. the double-exponential loam of Anand et al.)

UNITS AND CONVENTIONS
---------------------
- h is suction head [m], positive (|psi| / (rho_w g)).
- Capillary (Young-Laplace) rule for a cylindrical pore of DIAMETER zeta,
  contact angle 0: zeta = 4 sigma / (rho_w g h) = CAP / h, CAP ~ 2.97e-5 m2
  (sigma = 0.0728 N/m, 20 C). h = 3.4 m (field capacity) -> ~9 um;
  h = 153 m (wilting, 1.5 MPa) -> ~0.2 um.
- SMEW's s is theta / n. VG's theta_s plays the role of n here: F_p(zeta) =
  theta(h(zeta)) / theta_s, so a fully wet VG soil is s = 1, and the residual
  water theta_r sits in pores below the grid (F_p(zeta_min) = theta_r/theta_s).
  Run porosity n (soil_const or measured) is NOT used to rescale the curve;
  only its shape matters for zeta_w(s).
"""

import numpy as np

# 4 sigma cos(theta) / (rho_w g): sigma 0.0728 N/m, rho_w 998.2 kg/m3, g 9.81
CAP = 4 * 0.0728 / (998.2 * 9.81)          # [m2], ~2.974e-5

# Pore-diameter grid used by the builders [m]: 1 nm to 10 mm, log spaced. Below
# 1 nm the water is adsorbed, not capillary; above 10 mm is a crack, not a pore.
ZETA_GRID = np.logspace(-9, -2, 1401)

# Carsel & Parrish (1988), Water Resour. Res. 24, 755-769, doi:10.1029/WR024i005p00755.
# Class means: theta_r [-], theta_s [-], alpha [1/m], n [-], K_s [m/d].
# Values as in the HYDRUS soil catalogue (K_s in cm/h x 24 / 100); cross-checked
# 2026-10-02 against Meyer et al. (1997) NUREG/CR-6565 App. A (<= ~5 %, except
# clay K_s, which the refit gives as 3.2 cm/d). Keys are the soil strings used by
# constants.soil_const and the wrapper's soil_texture_classifier.
VG_CARSEL_PARRISH = {
    "sand":            (0.045, 0.43, 14.5, 2.68, 7.128),
    "loamy sand":      (0.057, 0.41, 12.4, 2.28, 3.502),
    "sandy loam":      (0.065, 0.41, 7.5, 1.89, 1.061),
    "loam":            (0.078, 0.43, 3.6, 1.56, 0.2496),
    "silt loam":       (0.067, 0.45, 2.0, 1.41, 0.1080),
    "silt":            (0.034, 0.46, 1.6, 1.37, 0.0600),
    "sandy clay loam": (0.100, 0.39, 5.9, 1.48, 0.3144),
    "clay loam":       (0.095, 0.41, 1.9, 1.31, 0.0624),
    "silty clay loam": (0.089, 0.43, 1.0, 1.23, 0.0168),
    "sandy clay":      (0.100, 0.38, 2.7, 1.23, 0.0288),
    "silty clay":      (0.070, 0.36, 0.5, 1.09, 0.0048),
    "clay":            (0.068, 0.38, 0.8, 1.09, 0.0480),
}


def capillary_diameter(h):
    """Largest water-filled pore diameter [m] at suction head h [m] > 0."""
    h = np.asarray(h, dtype=float)
    return CAP / h


def suction_head(zeta):
    """Suction head [m] at which a pore of diameter zeta [m] drains."""
    zeta = np.asarray(zeta, dtype=float)
    return CAP / zeta


def vg_theta(h, theta_r, theta_s, alpha_vg, n_vg):
    """van Genuchten (1980) water content at suction head h [m] >= 0."""
    m = 1.0 - 1.0 / n_vg
    Se = (1.0 + (alpha_vg * np.asarray(h, dtype=float)) ** n_vg) ** (-m)
    return theta_r + (theta_s - theta_r) * Se


def _check(zeta, F):
    zeta = np.asarray(zeta, dtype=float)
    F = np.asarray(F, dtype=float)
    if zeta.ndim != 1 or zeta.shape != F.shape or len(zeta) < 2:
        raise ValueError("a pore model is two 1-D arrays of equal length >= 2")
    if np.any(np.diff(zeta) <= 0) or zeta[0] < 0:
        raise ValueError("pore diameters zeta must be >= 0 and strictly increasing")
    if np.any(np.diff(F) < -1e-12) or F[0] < -1e-12 or F[-1] > 1 + 1e-9:
        raise ValueError("F must be a non-decreasing cumulative fraction in [0, 1]")
    return zeta, np.clip(F, 0.0, 1.0)


def pore_model_vg(theta_r, theta_s, alpha_vg, n_vg, zeta=None):
    """PoreModel (zeta [m], F [-]) from van Genuchten parameters.

    alpha_vg in 1/m (NOT the mixing degree alpha of wet_surface), n_vg > 1.
    F(zeta) = theta(CAP/zeta) / theta_s.
    """
    if not (0 <= theta_r < theta_s <= 1 and alpha_vg > 0 and n_vg > 1):
        raise ValueError(f"bad VG parameters: theta_r={theta_r}, theta_s={theta_s}, "
                         f"alpha_vg={alpha_vg}, n_vg={n_vg}")
    zeta = ZETA_GRID if zeta is None else np.asarray(zeta, dtype=float)
    F = vg_theta(suction_head(zeta), theta_r, theta_s, alpha_vg, n_vg) / theta_s
    return _check(zeta, F)


def vg_class(soil):
    """Carsel & Parrish (1988) class means: (theta_r, theta_s, alpha_vg [1/m], n_vg, K_s [m/d])."""
    try:
        return VG_CARSEL_PARRISH[soil]
    except KeyError:
        raise ValueError(f"Unknown soil type {soil!r} for the retention table; known: "
                         f"{sorted(VG_CARSEL_PARRISH)}") from None


def pore_model_class(soil, zeta=None):
    """PoreModel from the Carsel & Parrish (1988) class means for texture `soil`."""
    th_r, th_s, a, n, _ = vg_class(soil)
    return pore_model_vg(th_r, th_s, a, n, zeta)


def pore_model_table(zeta, pdf):
    """PoreModel from a pore-size pdf f_p(zeta) [1/m] on a grid zeta [m].

    Integrated with the trapezoid rule and normalised to 1 at the last point, so
    the pdf needs no particular normalisation (Anand et al.'s loam pdf, for
    instance, comes on a 0-1 mm grid).
    """
    zeta = np.asarray(zeta, dtype=float)
    pdf = np.asarray(pdf, dtype=float)
    if np.any(pdf < 0):
        raise ValueError("pore-size pdf must be >= 0")
    F = np.concatenate([[0.0], np.cumsum(0.5 * (pdf[1:] + pdf[:-1]) * np.diff(zeta))])
    if F[-1] <= 0:
        raise ValueError("pore-size pdf integrates to zero")
    return _check(zeta, F / F[-1])


def zeta_w(s, model):
    """Largest water-filled pore [m] at relative saturation s (Anand Eq. 2).

    0 below the smallest tabulated saturation (only sub-grid pores hold water);
    +inf at s >= F[-1] (every pore is full, so every grain is wet).
    """
    zeta, F = model
    if s >= F[-1]:
        return np.inf
    if s < F[0]:
        return 0.0
    # F can have flat stretches (no pores of that size); take the smallest zeta
    # that reaches s, which is what "pores fill from the smallest up" means.
    i = int(np.searchsorted(F, s, side="left"))
    if i == 0:
        return float(zeta[0])
    f0, f1 = F[i - 1], F[i]
    w = 0.0 if f1 == f0 else (s - f0) / (f1 - f0)
    return float(zeta[i - 1] + w * (zeta[i] - zeta[i - 1]))


def s_of_h(h, model):
    """Relative saturation at suction head h [m], read off the pore model."""
    zeta, F = model
    return float(np.interp(capillary_diameter(h), zeta, F, left=F[0], right=F[-1]))


# ---------------------------------------------------------------------------
# W3: the same VG curve as the water balance's retention and conductivity
# ---------------------------------------------------------------------------
# Suction thresholds [MPa] for the bucket's three points: the ones Laio et al.
# (2001, Adv. Water Resour. 24, 707-723, doi:10.1016/S0309-1708(01)00005-7) Table 1
# used to compute SMEW's tabulated s_h, s_w, s* on the Clapp & Hornberger curve:
# psi(s_h) = -10 MPa, psi(s_w) = -3 MPa (water-limited plants; -1.5 MPa is the
# temperate-crop convention), psi(s*) = -0.03 MPa. With these defaults wrc="vg"
# differs from the Laio table only in the curve. All three are arguments.
PSI_H, PSI_W, PSI_I = -10.0, -3.0, -0.03
M_PER_MPA = 1e6 / (998.2 * 9.81)           # suction head [m] per MPa, ~102.1
MUALEM_L = 0.5                             # Mualem (1976) pore-connectivity exponent

# Layout of the array moisture_balance takes as `wrc` (numba: one float64 array).
# Water contents are absolute [m3/m3]: the bucket divides by its own porosity n, so
# the same suction gives the same water whatever n the run uses (soil_const, measured
# bulk density, or theta_s).
WRC_FIELDS = ("theta_r", "alpha_vg", "n_vg", "K_s", "l",
              "theta_h", "theta_w", "theta_i", "theta_s")


def mualem_K(theta, theta_r, theta_s, n_vg, K_s, l=MUALEM_L):
    """Mualem-van Genuchten conductivity [m/d] at water content theta [m3/m3].

    Se = (theta - theta_r)/(theta_s - theta_r), clipped to [0, 1]: water above
    theta_s (a run porosity n > theta_s) drains at K_s.
    """
    m = 1.0 - 1.0 / n_vg
    Se = np.clip((np.asarray(theta, dtype=float) - theta_r) / (theta_s - theta_r), 0.0, 1.0)
    return K_s * Se ** l * (1.0 - (1.0 - Se ** (1.0 / m)) ** m) ** 2


def wrc_vg(soil=None, *, params=None, psi_h=PSI_H, psi_w=PSI_W, psi_i=PSI_I,
           l=MUALEM_L):
    """The `wrc` array for smew.moisture_balance (field order WRC_FIELDS).

    soil : texture string (Carsel & Parrish class means), or
    params : (theta_r, theta_s, alpha_vg [1/m], n_vg, K_s [m/d]) measured or from
        a pedotransfer function (Rosetta).
    psi_* [MPa, < 0] : suction at which E stops (theta_h), T stops (theta_w) and
        T/E start to be limited (theta_i); moisture_balance turns them into
        s_h, s_w, s_i by dividing by its porosity n.
    """
    if (soil is None) == (params is None):
        raise ValueError("give either soil or params")
    src = vg_class(soil) if params is None else params
    th_r, th_s, a, n_vg, K_s = (float(x) for x in src)
    if not (0 <= th_r < th_s <= 1 and a > 0 and n_vg > 1 and K_s > 0 and l > -5):
        raise ValueError(f"bad VG parameters {(th_r, th_s, a, n_vg, K_s, l)}")
    if not (psi_h < psi_w < psi_i < 0):
        raise ValueError("need psi_h < psi_w < psi_i < 0 [MPa]")
    pts = [float(vg_theta(-p * M_PER_MPA, th_r, th_s, a, n_vg)) for p in (psi_h, psi_w, psi_i)]
    return np.array([th_r, a, n_vg, K_s, l, *pts, th_s], dtype=np.float64)
