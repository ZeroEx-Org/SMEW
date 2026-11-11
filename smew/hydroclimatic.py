# SPDX-License-Identifier: AGPL-3.0-only
# -*- coding: utf-8 -*-
"""
Created on Thu Dec 12 10:30:44 2019
"""
import numpy as np
import pyeto as eto
import scipy.stats


#--------------------------------------------------------------------------------------------------
# air and soil temperature

def temp(latitude,temp_av, temp_ampl_yr, temp_ampl_d, Zr,t_end,dt,day1):
         
    #air temperature
    x0 = 2*np.pi*day1/365 #initial day
    TT = (365/dt)
    x = x0 + (2*np.pi)*np.arange(0, t_end/dt)/TT #argument of sin and cos
    if latitude<0:
        x_max = 20*2*np.pi/365 #day of max temperature
    elif latitude>0:
        x_max = 200*2*np.pi/365
    phi = np.pi/2-x_max # Phase lag
    temp_air = temp_av + temp_ampl_yr*np.sin(x+phi) # [°C]
    temp_min = temp_air-temp_ampl_d/2 
    temp_max = temp_air + temp_ampl_d/2 
    
    # soil temperature
    TD = 0.203    # Thermal diffusivity [mm^2/s]
    TD = TD / 10**6 * 86400 # convert to m^2/d
    dd = (365*TD/np.pi)**(1/2) # Damping depth [m]
    temp_soil = temp_av + dd*temp_ampl_yr/(2*Zr)*(np.sin(x+phi)-np.cos(x+phi)+np.exp(-Zr/dd)*(np.cos(x-Zr/dd+phi)-np.sin(x-Zr/dd+phi)))
                                                        
    return(temp_air,temp_soil,temp_min,temp_max)


#--------------------------------------------------------------------------------------------------    
# ET0 with Penman-Monteith approach (standard grass ref - FAO - Allen et al., 1998, https://www.fao.org/3/X0490E/x0490e00.htm#Contents)

def ET0(latitude,altitude,temp_air,temp_soil,temp_min,temp_max, wind,albedo,Zr,coastal,t_end,dt,day1):
    
    # initialization
    ET0 = np.zeros(len(temp_air))
        
    for i in range(0, len(ET0)):

        #atmosphere
        atm_p = eto.atm_pressure(altitude) # atmospheric pressure [kPa]
        svp = eto.svp_from_t(temp_air[i]) # saturation vapor pressure [kPa]
        avp = eto.avp_from_tmin(temp_min[i]) # actual vapor pressure [kPa]
        delta_svp = eto.delta_svp(temp_air[i]) # Slope of saturation vapour pressure curve [kPa C-1]
        psy = eto.psy_const(atm_p) #psychrometric constant [kPa degC-1].
        
        #sun/light
        j = day1+np.floor(dt*i)
        j = j - np.floor((j-1)/365)*365
        sol_dec = eto.sol_dec(j) # solar declination [radians]
        ird = eto.inv_rel_dist_earth_sun(j) #Inverse relative distance between earth and the sun
        sha = eto.sunset_hour_angle(latitude, sol_dec) # Sunset hour angle [rad]
        
        #radiation
        et_rad = eto.et_rad(latitude, sol_dec, sha, ird) # Extraterrestrial radiation [MJ m-2 d-1]
        cs_rad = eto.cs_rad(altitude, et_rad) # Clear sky radiation [MJ m-2 day-1]
        sol_rad = eto.sol_rad_from_t(et_rad, cs_rad, temp_min[i], temp_max[i], coastal) # Gross incoming solar radiation [MJ m-2 d-1]
        ni_sw_rad = eto.net_in_sol_rad(sol_rad, albedo) # net-incoming shortwave rad [MJ m-2 day-1]
        no_lw_rad = eto.net_out_lw_rad(273+temp_min[i], 273+temp_max[i], sol_rad, cs_rad, avp) # net outgoing long wave rad [MJ m-2 d-1]
        net_rad = eto.net_rad(ni_sw_rad,no_lw_rad) # net incoming solar radiation [MJ m-2 day-1]
        shf = 0 # Soil heat flux (G) [MJ m-2 day-1]

        #potential ET
        ET0[i] = eto.fao56_penman_monteith(net_rad, temp_air[i]+273.15, wind[i], svp, avp, delta_svp, psy, shf) #[mm d-1]
    
    ET0 = ET0/1000 #[m d-1]
    
    return(ET0)


#--------------------------------------------------------------------------------------------------
# stochastic rain 

def rain_stoc(lamda, alfa, t_end, dt, seed = None):
    
    # seed = None  -> draws from numpy's global random state, series differs every call (legacy behaviour)
    # seed = <int> -> draws from a local generator, series is bit-for-bit reproducible and
    #                 independent of any other random call elsewhere in the program
    rng = None if seed is None else np.random.default_rng(seed)
    
    # simulated event number. 2x the expected count (lamda*t_end) is a buffer for the
    # Poisson spread in the realized count; the +10 protects short runs, where the plain
    # 2x buffer is exhausted often enough to matter (lamda*t_end ~ 8 -> ~1% of
    # realizations) and the series was then silently truncated before t_end.
    nb_ev = int(2*lamda*t_end) + 10
    
    # interarrival time [d]
    tau = scipy.stats.expon.rvs(scale = 1/lamda, loc = 0, size = int(nb_ev), random_state = rng)

    # intensity [m]
    h = scipy.stats.expon.rvs(scale = alfa, loc = 0, size = int(nb_ev), random_state = rng)

    # rainfall [m]
    rain = np.zeros(int(t_end/dt))
    t_event = 0. # storm arrival time [d], accumulated in continuous time
    for i in range(0, nb_ev):
        # accumulate the arrival time in days and snap to the grid once, at the end.
        # Snapping inside the running sum (t_event = int(t_event + tau/dt)) truncated
        # up to one timestep off every interarrival time, which compressed the storm
        # sequence by ~dt/2 per event and made the annual total depend on dt.
        t_event = t_event + tau[i]
        idx = int(t_event/dt)
        if idx < len(rain): # strict '<': idx == len(rain) indexed one past the end
            # '+=', not '=': two storms falling in the same timestep must add. With '='
            # the earlier one was silently overwritten and its depth lost -- common at
            # coarse dt, and the second reason the annual total drifted with dt (it
            # pulled the total down while the truncation above pulled it up).
            rain[idx] += h[i]
        else:
            break
                
    return rain


#--------------------------------------------------------------------------------------------------
# stochastic rain with seasonality 

def rain_stoc_season(lamda, alfa, t_end, dt, day1, seed = None):
    
    # lamda and alfa are 12-element arrays, one entry per month.
    # day1 = first day of the simulation, required and positional exactly as in temp()
    # and ET0(). Deliberately given no default: a default of 1 (January) is correct for
    # one site only, and a caller that forgot it would silently get the wrong season
    # rather than a TypeError.
    # see rain_stoc for the meaning of seed. One generator is shared across all
    # months/years, so the whole multi-year series is reproducible as a unit.
    rng = None if seed is None else np.random.default_rng(seed)
    
    days = np.array([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]) # month days
    
    # lamda/alfa are indexed January..December, but a simulation can start in any
    # month. Rotate all three arrays so that index 0 is the month containing day1.
    # Without this the first month of the run always drew January's rain statistics:
    # a run starting in October (day1 = 291, as in Projects/Vulkaneifel) got the whole
    # seasonal cycle shifted by nine months relative to its temperature and ET0.
    # Whole months only -- the run is taken to begin on the 1st of that month.
    month0 = int(np.searchsorted(np.cumsum(days), (day1 - 1) % 365 + 1))
    days  = np.roll(days, -month0)
    lamda = np.roll(np.asarray(lamda, dtype = float), -month0)
    alfa  = np.roll(np.asarray(alfa,  dtype = float), -month0)
    
    # note: only whole years are generated (int(t_end/365)), so a t_end that is not a
    # multiple of 365 d returns a rain array shorter than np.arange(0, t_end, dt).
    rain = np.array([]) # np.array() with no argument raises TypeError

    for j in range(0, int(t_end/365)):#year
        for i in range(0, len(days)):#month
            
            # simulated rainfall events per month (see rain_stoc for the +10 buffer)
            nb_ev = int(2*lamda[i]*days[i]) + 10
    
            # interarrival time [d]
            tau = scipy.stats.expon.rvs(scale = 1/lamda[i], loc = 0, size = int(nb_ev), random_state = rng)

            # intensity [m]
            h = scipy.stats.expon.rvs(scale = alfa[i], loc = 0, size = int(nb_ev), random_state = rng)

            # rainfall array [m]
            rain_month = np.zeros(int(days[i]/dt))
            t_event = 0. # storm arrival time [d] within the month, continuous
            for ii in range(0, nb_ev):
                t_event = t_event + tau[ii] # accumulate in days, snap to the grid once
                idx = int(t_event/dt)
                if idx < len(rain_month):
                    rain_month[idx] += h[ii] # '+=' so coincident storms add, not overwrite
                else:
                    break # t_event is monotonic, so every later draw is past month end
            rain = np.append(rain, rain_month)
    return rain

#--------------------------------------------------------------------------------------------------
# observed forcing: measured daily weather in place of the sinusoid of temp() and the
# stochastic rain of rain_stoc_season(). The credited Monte Carlo (Isometric module v1.0,
# R-8GG6-0) is run with the forcing actually observed during the Reporting Period.

def soil_temp_obs(temp_air_d, Zr, TD=0.203, z_bot=4.0, dz=0.02, spinup_days=365):
    """Depth-averaged soil temperature over 0..Zr from a daily air-temperature series.

    temp() can only damp a pure sinusoid analytically. Here the same physics -- 1-D heat
    conduction with the air temperature imposed at the surface and the same thermal
    diffusivity TD [mm^2/s] -- is solved numerically (backward Euler, daily step,
    zero-flux base at z_bot [m], which is ~3 damping depths of the annual wave), so any
    measured series can be used. For a sinusoidal input it converges to temp()'s
    temp_soil (tests/check_forcing.py). The profile starts at the series mean and is spun
    up by cycling the first `spinup_days` once.

    temp_air_d : daily mean air temperature [degC], no NaN.  Zr : layer depth [m].
    Returns the daily depth-averaged soil temperature [degC], same length as temp_air_d.
    """
    temp_air_d = np.asarray(temp_air_d, dtype=float)
    if np.isnan(temp_air_d).any():
        raise ValueError("temp_air_d contains NaN: gap-fill it first")
    K = TD / 1e6 * 86400              # [m^2/d]
    z = np.arange(dz, z_bot + dz / 2, dz)   # unknown nodes; the surface node z=0 is the BC
    nz = len(z)
    r = K * 1.0 / dz**2               # dt = 1 d
    # tridiagonal system (backward Euler): -r T[k-1] + (1+2r) T[k] - r T[k+1] = T_old[k]
    lower = np.full(nz, -r); diag = np.full(nz, 1 + 2 * r); upper = np.full(nz, -r)
    diag[-1] = 1 + r                  # zero-flux base (mirror node)
    ab = np.zeros((3, nz)); ab[0, 1:] = upper[:-1]; ab[1] = diag; ab[2, :-1] = lower[1:]
    from scipy.linalg import solve_banded
    # depth-average weights over 0..Zr (trapezoid on the full grid incl. the surface node)
    zz = np.concatenate(([0.0], z))
    w = np.zeros(len(zz))
    inside = zz <= Zr + 1e-12
    idx = np.where(inside)[0]
    for a, b in zip(idx[:-1], idx[1:]):
        h = zz[b] - zz[a]; w[a] += h / 2; w[b] += h / 2
    if zz[idx[-1]] < Zr:              # partial last interval
        a = idx[-1]; h = Zr - zz[a]; w[a] += h / 2; w[a + 1] += h / 2
    w /= w.sum()

    T = np.full(nz, temp_air_d.mean())
    n_spin = min(spinup_days, len(temp_air_d))
    out = np.empty(len(temp_air_d))
    for phase, series in (("spin", temp_air_d[:n_spin]), ("run", temp_air_d)):
        for i, Ts in enumerate(series):
            rhs = T.copy(); rhs[0] += r * Ts
            T = solve_banded((1, 1), ab, rhs)
            if phase == "run":
                out[i] = w[0] * Ts + w[1:] @ T
    return out


def ET0_obs(latitude, altitude, doy, temp_min_d, temp_max_d, rh_min_d=None, rh_max_d=None,
            sol_rad_d=None, wind_d=2.0, albedo=0.23, coastal=False):
    """Daily FAO-56 Penman-Monteith reference ET [m/d] from measured daily weather.

    latitude [rad], altitude [m], doy = day of year of each day (1..366).
    Mean temperature is (Tmin+Tmax)/2 and es the mean of es(Tmin), es(Tmax) (FAO-56 Eq. 12).
    ea comes from RHmin/RHmax when given (FAO-56 Eq. 17), else from Tmin (Eq. 48), as in ET0().
    sol_rad_d [MJ m-2 d-1]: None estimates Rs from the temperature range (FAO-56 Eq. 50,
    kRs 0.16 interior / 0.19 coastal), the FAO-56 procedure for missing radiation; pass
    measured Rs only if the pyranometer is trusted. wind_d [m/s at 2 m]: scalar or array,
    2 m/s is the FAO-56 default when wind is missing or unreliable. albedo 0.23 is the
    FAO-56 grass reference value (ET0 is by definition the grass reference; the crop enters
    through v/k_v in moisture_balance).
    """
    tmin = np.asarray(temp_min_d, dtype=float); tmax = np.asarray(temp_max_d, dtype=float)
    n = len(tmin)
    doy = np.asarray(doy, dtype=int)
    wind = np.broadcast_to(np.asarray(wind_d, dtype=float), (n,))
    out = np.empty(n)
    atm_p = eto.atm_pressure(altitude)
    psy = eto.psy_const(atm_p)
    for i in range(n):
        tmean = 0.5 * (tmin[i] + tmax[i])
        es_min, es_max = eto.svp_from_t(tmin[i]), eto.svp_from_t(tmax[i])
        es = 0.5 * (es_min + es_max)
        if rh_min_d is not None and rh_max_d is not None \
                and np.isfinite(rh_min_d[i]) and np.isfinite(rh_max_d[i]):
            ea = eto.avp_from_rhmin_rhmax(es_min, es_max, rh_min_d[i], rh_max_d[i])
        else:
            ea = eto.avp_from_tmin(tmin[i])
        sd = eto.sol_dec(doy[i])
        ra = eto.et_rad(latitude, sd, eto.sunset_hour_angle(latitude, sd), eto.inv_rel_dist_earth_sun(doy[i]))
        rso = eto.cs_rad(altitude, ra)
        if sol_rad_d is None or not np.isfinite(sol_rad_d[i]):
            rs = eto.sol_rad_from_t(ra, rso, tmin[i], tmax[i], coastal)
        else:
            rs = min(sol_rad_d[i], rso)
        rn = eto.net_rad(eto.net_in_sol_rad(rs, albedo),
                         eto.net_out_lw_rad(tmin[i] + 273.15, tmax[i] + 273.15, rs, rso, ea))
        out[i] = eto.fao56_penman_monteith(rn, tmean + 273.15, wind[i], es, ea,
                                           eto.delta_svp(tmean), psy, 0)
    return np.maximum(out, 0.0) / 1000


def forcing_obs(latitude, altitude, Zr, dt, doy, temp_min_d, temp_max_d, rain,
                rh_min_d=None, rh_max_d=None, sol_rad_d=None, wind_d=2.0, albedo=0.23,
                coastal=False, temp_soil_offset=0.0):
    """Observed hydroclimatic forcing on the model grid, the observed-data twin of
    temp() + ET0() + rain_stoc_season().

    All *_d inputs are daily (one value per day, same length, no NaN in T): the run lasts
    t_end = len(doy) days and the grid is np.arange(0, t_end, dt), with 1/dt an integer.
    rain [m]: either per model step (len = t_end/dt, e.g. a measured counter binned to
    the grid) or daily totals (len = t_end days), which are put as one pulse at the
    start of each day, like the event pulses of rain_stoc_season.
    temp_soil_offset [degC] is added to the depth-averaged soil temperature (an MC
    parameter: soil vs air temperature is not measured on site).

    Returns temp_air, temp_soil, temp_min, temp_max [degC], ET0 [m/d], rain [m per step],
    every array of length t_end/dt; the daily values are held constant within the day,
    as in temp(), which also has no diurnal cycle.
    """
    spd = 1.0 / dt
    if abs(spd - round(spd)) > 1e-9:
        raise ValueError("1/dt must be an integer number of steps per day")
    spd = int(round(spd))
    tmin = np.asarray(temp_min_d, dtype=float); tmax = np.asarray(temp_max_d, dtype=float)
    n = len(tmin)
    if len(tmax) != n or len(doy) != n:
        raise ValueError("daily inputs must all have the same length")
    if np.isnan(tmin).any() or np.isnan(tmax).any():
        raise ValueError("temp_min_d/temp_max_d contain NaN: gap-fill them first")
    tair_d = 0.5 * (tmin + tmax)
    tsoil_d = soil_temp_obs(tair_d, Zr) + temp_soil_offset
    et0_d = ET0_obs(latitude, altitude, doy, tmin, tmax, rh_min_d, rh_max_d, sol_rad_d,
                    wind_d, albedo, coastal)
    hold = lambda x: np.repeat(np.asarray(x, dtype=float), spd)  # noqa: E731
    rain = np.asarray(rain, dtype=float)
    if len(rain) == n * spd:
        rain_g = rain.copy()
    elif len(rain) == n:
        rain_g = np.zeros(n * spd); rain_g[::spd] = rain
    else:
        raise ValueError(f"rain has {len(rain)} values: expected {n} days or {n*spd} steps")
    if np.isnan(rain_g).any() or (rain_g < 0).any():
        raise ValueError("rain contains NaN or negative values")
    return hold(tair_d), hold(tsoil_d), hold(tmin), hold(tmax), hold(et0_d), rain_g
