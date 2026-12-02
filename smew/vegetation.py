# SPDX-License-Identifier: AGPL-3.0-only
# -*- coding: utf-8 -*-

import numpy as np

#------------------------------------------------------------------------------
 # vegetation growth
    
def veg(v_in, T_v, k_v, t0_v, temp_soil,dt, *, t_harvest=(), v_harvest=0.0):

    # t_harvest [d, simulation time]: optional harvest days. At each, the
    # biomass is cut back to v_harvest [g/m2] (stubble/regrowth left in the
    # field) and logistic growth restarts from it -- e.g. a ratoon crop like
    # sugarcane. The cut biomass is exported: the nutrients up_act took into
    # it do not return to the soil. Empty (default) is the original behaviour.
    t_harvest = np.atleast_1d(np.asarray(t_harvest, dtype=float))
    if len(t_harvest) and not v_harvest > 0:
        raise ValueError("v_harvest must be > 0: v = 0 is a fixed point of the "
                         "logistic growth, so nothing would regrow after harvest")
    i_harvest = set(int(round(th/dt)) for th in t_harvest)

    v = np.zeros(len(temp_soil))
    i_in = int(t0_v/dt)
    v[i_in] = v_in

    for i in range(i_in+1, len(temp_soil)):

        if i in i_harvest:
            v[i] = min(v_harvest, v[i-1])
        else:
            v[i] = v[i-1] + (6/(T_v*k_v))*v[i-1]*(k_v-v[i-1])*dt

    return(v)

#------------------------------------------------------------------------------
 # crop calendar: several crops per year (e.g. soybean then safrinha maize)

def active_crop(crops, day1, t_end, dt):
    """Index of the crop in the field at each step of np.arange(0, t_end, dt); -1 = fallow.
    Same season rule as veg_calendar (sow <= DOY < harvest, across the new year)."""
    nt = len(np.arange(0, t_end, dt))
    doy = (day1 - 1 + np.arange(nt) * dt) % 365 + 1          # [1, 366)
    crop = -np.ones(nt, dtype=int)                           # active crop, -1 = fallow
    for c, cr in enumerate(crops):
        sw, hv = float(cr["sow"]), float(cr["harvest"])
        inside = (doy >= sw) & (doy < hv) if sw < hv else (doy >= sw) | (doy < hv)
        if np.any(inside & (crop >= 0)):
            raise ValueError("crop seasons overlap")
        crop[inside] = c
    return crop


def crop_series(crops, key, day1, t_end, dt, default=0.0):
    """Per-step value of crops[c][key] for the crop in the field (default in a fallow or
    where the crop has no such key). E.g. item 8's N uptake coefficient:
    crop_series(crops, "N_up_frac", ...)."""
    crop = active_crop(crops, day1, t_end, dt)
    vals = np.array([float(cr.get(key, default)) for cr in crops] + [float(default)])
    return vals[crop]                                        # crop -1 -> the default


def veg_calendar(crops, day1, t_end, dt):
    """Biomass and full-canopy biomass for a repeating yearly crop calendar.

    crops : list of dicts, one per crop in the year, each with
        sow, harvest : day of year [1-365] of sowing and harvest. A season may
                       cross the new year (sow 288, harvest 41).
        k_v          : full-canopy (maximum) above-ground biomass [g/m2]
        T_v          : growth time [d], as in veg(): logistic rate 6/T_v
        v0_frac      : optional, biomass at sowing as a fraction of k_v (default 0.01)
    day1 : day of year of the first simulated day (as in the data sheet).

    Each season starts at v0_frac*k_v on the sowing day, grows logistically
    (the same law as veg()) and is cut to 0 on the harvest day; between
    seasons the soil is bare (v = 0). Harvest exports the biomass: what
    up_act took into it does not return to the soil (as in veg()).
    If the run starts inside a season, that crop starts at v0 on day 0.

    Returns (v, k_v): two arrays on np.arange(0, t_end, dt). k_v is the active
    crop's k_v (in a fallow, the next crop's), so v/k_v is the canopy cover
    of whichever crop is in the field -- pass it as k_v to moisture_balance,
    respiration and biogeochem_balance.
    """
    nt = len(np.arange(0, t_end, dt))
    crop = active_crop(crops, day1, t_end, dt)
    k_arr = np.array([float(cr["k_v"]) for cr in crops])
    if np.any(k_arr <= 0):
        raise ValueError("k_v must be > 0 for every crop")
    # k_v series: the active crop, or in a fallow the next crop to be sown
    k_v = np.empty(nt)
    nxt = crop[np.flatnonzero(crop >= 0)[0]] if np.any(crop >= 0) else 0
    for i in range(nt - 1, -1, -1):
        if crop[i] >= 0:
            nxt = crop[i]
        k_v[i] = k_arr[nxt]
    v = np.zeros(nt)
    for i in range(nt):
        c = crop[i]
        if c < 0:
            continue
        k, T_v = k_arr[c], float(crops[c]["T_v"])
        if i == 0 or crop[i - 1] != c:                       # sowing (or run starts in season)
            v[i] = crops[c].get("v0_frac", 0.01) * k
        else:
            v[i] = v[i - 1] + (6 / (T_v * k)) * v[i - 1] * (k - v[i - 1]) * dt
    return v, k_v

#------------------------------------------------------------------------------
 # active uptake [Ca, Mg, K, Si] inspired by Porporato et al (2003, AWR)  and Porporato (2021, ecohydrology book)
def up_act(v, delta_v, xi, dt, T, Ca, Mg, K, Si, Dw, Zr, k_v, RAI, root_d):
    
    UP_act = np.zeros(len(xi))
    
    #demand for growth
    dem = xi*delta_v/dt # [mol-conv/d] 
    
    #passive uptake
    conc = np.array([Ca, Mg, K, Si])
    UP_p = conc*T*1000 # [mol-conv/d] passive uptake
    
    #active uptake
    for j in range(0, len(dem)):
        if UP_p[j] > dem[j] or UP_p[j]==0:
            UP_act[j] = 0
        else: 
            UP_act[j] = min(v/k_v*RAI*Dw*conc[j]*1000/(root_d*Zr/(v/k_v*RAI))**(1/2), dem[j] - UP_p[j])
        
    return UP_act