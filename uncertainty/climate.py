# SPDX-License-Identifier: AGPL-3.0-only
"""Observed climate forcing for SMEW from the farm weather stations (lakehouse `aa`, schema awn).

The credited Monte Carlo is run with the forcing observed during the Reporting Period
(Isometric module v1.0 R-8GG6-0; vault note "Monte Carlo - RTM" §3.3). Its uncertainty is
measurement and gap-filling uncertainty, drawn once per MC iteration and shared by every Unit:

    from uncertainty import load_awn, ClimateForcing
    obs, devices = load_awn()
    cf = ClimateForcing(obs, devices, "FG")          # QC + daily series + gap filling
    cf.summary()                                     # what was observed / filled, per month
    p = cf.sample(np.random.default_rng(1))          # one MC draw of the climate parameters
    f = cf.smew_forcing("2024-09-01", "2026-08-31", dt=1/144, Zr=0.3, params=p)
    data = run_SMEW(..., forcing=f)

Steps (all in local time, UTC-3):
1. QC of the 5-min records: duplicate timestamps, physical bounds, records identical to
   another station's at the same time (copied during backfills), rain-counter resets.
2. Daily Tmin/Tmax/RHmin/RHmax/Rs/u (a day is valid when every 6-h quarter has data and
   >= `min_cover` of the expected records exist). Rain from the station's lifetime counter
   `totalrain_mm`: increments over short intervals keep their 5-min timing; over a data gap
   the counter still brackets the gap total ("counter_total"), which is redistributed
   with a donor's daily pattern; only unbracketed days are missing.
3. Gap filling, nearest station first: T/RH by linear regression on the overlap ("donor"),
   the same calendar day of another year when no donor has that day ("analog"), and rain
   from a donor scaled by the target/donor ratio on the overlap ("donor_scaled").
   The fill statistics (residual SD of daily and 30-day means, SD of the log monthly rain
   ratio) set the size of the extra MC error on filled days.
"""
from __future__ import annotations

import dataclasses
import numpy as np
import pandas as pd

LOCAL_OFFSET = pd.Timedelta(hours=-3)      # America/Sao_Paulo, no DST since 2019
REC_PER_DAY = 288                          # 5-min cadence
BOUNDS = {"temp_c": (-5.0, 50.0), "humidity": (1.0, 100.0), "solarradiation": (0.0, 1400.0),
          "windspeed_ms": (0.0, 40.0)}
T_VARS = ["tmin", "tmax", "rh_min", "rh_max"]


def _haversine_km(lat1, lon1, lat2, lon2):
    p = np.radians
    a = (np.sin((p(lat2) - p(lat1)) / 2) ** 2
         + np.cos(p(lat1)) * np.cos(p(lat2)) * np.sin((p(lon2) - p(lon1)) / 2) ** 2)
    return 6371 * 2 * np.arcsin(np.sqrt(a))


@dataclasses.dataclass
class ClimateRanges:
    """MC ranges, uniform (module §9.3: unknown distribution -> uniform over the full range).

    rain_mult   gauge error on observed rain (vault §3.3: 5-15 %).
    dT          temperature sensor/siting offset [degC] (§3.3: +-0.5).
    et0_mult    ET0 method uncertainty; the FG estimates span 2.9-4.8 mm/d around the
                FAO-56 PM-with-estimated-Rs value (~4.5) -> about +-30 % (§3.3: 25-35 %).
    tsoil_off   soil minus modelled soil temperature [degC]. PLACEHOLDER: no soil probes on
                site; to be justified (or replaced by measurements) before crediting.
    """
    rain_mult: tuple = (0.90, 1.10)
    dT: tuple = (-0.5, 0.5)
    et0_mult: tuple = (0.70, 1.30)
    tsoil_off: tuple = (-1.0, 2.0)


class ClimateForcing:
    def __init__(self, obs, devices, farm, donors=None, min_cover=0.5, max_gap_h=3.0, altitude=None,
                 external_rain=None, external_monthly=None):
        self.farm = farm
        self.devices = devices.set_index("farm_code")
        self.min_cover = min_cover
        self.max_gap = pd.Timedelta(hours=max_gap_h)
        me = self.devices.loc[farm]
        self.lat, self.lon = float(me.latitude), float(me.longitude)
        # awn.devices has no elevation for FG: pass the data-sheet value (650 m)
        self.altitude = altitude if altitude is not None else (
            None if pd.isna(me.elevation_m) else float(me.elevation_m))
        others = [f for f in self.devices.index if f != farm]
        dist = {f: _haversine_km(self.lat, self.lon, self.devices.loc[f].latitude,
                                 self.devices.loc[f].longitude) for f in others}
        self.donor_km = dict(sorted(dist.items(), key=lambda kv: kv[1]))
        self.donors = list(donors) if donors is not None else list(self.donor_km)
        # external_rain: daily rain [mm] at the target from a gridded product (e.g. CHIRPS v3,
        # uncertainty.gridded.chirps_daily), a pd.Series indexed by day. It is the first rain
        # donor (it sits on the station's own pixel); the stations follow, nearest first.
        self.external_rain = None if external_rain is None else external_rain.astype(float)
        self.rain_donors = (["CHIRPS"] if external_rain is not None else []) + self.donors
        # external_monthly: monthly rain [mm] at the target from a gridded product (CHIRPS v3
        # monthly, uncertainty.gridded.chirps_monthly), a pd.Series indexed by month start.
        # Months that are mostly filled are rescaled to its total, after correcting it by the
        # gauge/product ratio on the station's complete months (see _constrain_months).
        self.external_monthly = None if external_monthly is None else external_monthly.astype(float)

        self.qc_records = self._qc(obs)
        clean = {f: g for f, g in self.qc_records.groupby("farm_code")}
        self.station_daily = {f: self._daily(g) for f, g in clean.items()}
        self.rain_bins = {}
        for f, g in clean.items():
            daily_rain, bins, segs = self._rain(g)
            self.station_daily[f] = self.station_daily[f].join(daily_rain, how="outer")
            self.rain_bins[f] = bins
            if f == farm:
                self.segments = segs
        self._flag_stuck_gauges()
        self.fill_stats = {}
        self.daily = None

    def _flag_stuck_gauges(self, window=30, dead_mm=2.0, others_mm=60.0):
        """A gauge reading ~0 for `window` days while another station gets > others_mm is dead
        (e.g. FL from Dec 2025). Those days become unknown."""
        roll = {f: s.rain_known.where(s.rain_cover > 0.99).rolling(window, min_periods=window // 2).sum()
                for f, s in self.station_daily.items()}
        allr = pd.concat(roll, axis=1)
        self.stuck_days = {}
        for f in roll:
            others = allr.drop(columns=f).max(axis=1)
            stuck = (allr[f] <= dead_mm) & (others > others_mm)
            # extend back over the whole window that produced the zero sum
            stuck = stuck[::-1].rolling(window, min_periods=1).max()[::-1].astype(bool)
            idx = stuck[stuck].index.intersection(self.station_daily[f].index)
            self.station_daily[f].loc[idx, "rain_bad"] = True
            self.stuck_days[f] = len(idx)

    # ---------------------------------------------------------------- QC
    def _qc(self, obs):
        o = obs.copy()
        o["flag"] = ""
        dup = o.duplicated(["farm_code", "observation_time"], keep=False)
        o.loc[dup, "flag"] += "dup_time;"
        for c, (lo, hi) in BOUNDS.items():
            bad = o[c].notna() & ((o[c] < lo) | (o[c] > hi))
            o.loc[bad, c] = np.nan
            o.loc[bad, "flag"] += f"bounds_{c};"
        # records identical to another station's at the same time (backfill copies)
        key = o.dropna(subset=["temp_c", "humidity", "totalrain_mm"])
        key = key[key.totalrain_mm > 0]
        sig = key.groupby(["observation_time", "temp_c", "humidity", "totalrain_mm"]).farm_code.transform("nunique")
        copied = key.index[sig > 1]
        o.loc[copied, "flag"] += "copied;"
        o = o[~o.flag.str.contains("dup_time|copied")].copy()   # dropped from every station involved
        o["local"] = o.observation_time + LOCAL_OFFSET
        o["day"] = o.local.dt.normalize()
        self.qc_summary = (pd.DataFrame({"farm_code": obs.farm_code, "dropped": ~obs.index.isin(o.index)})
                           .groupby("farm_code").agg(records=("dropped", "size"), dropped=("dropped", "sum")))
        self.copied_by_month = (obs.loc[copied].assign(m=lambda d: d.observation_time.dt.to_period("M"))
                                .groupby(["farm_code", "m"]).size().rename("copied"))
        return o

    # ---------------------------------------------------------------- daily T, RH, Rs, u
    def _daily(self, g):
        def agg(col, how):
            x = g.dropna(subset=[col])
            q = x.groupby(["day", x.local.dt.hour // 6]).size().unstack(fill_value=0)
            ok = (q.reindex(columns=range(4), fill_value=0) > 0).all(axis=1) \
                & (x.groupby("day").size() >= self.min_cover * REC_PER_DAY)
            v = x.groupby("day")[col].agg(how)
            if isinstance(v, pd.Series):
                v = v.where(ok)
            else:
                v = v.where(ok, axis=0)
            return v
        t = agg("temp_c", ["min", "max"]).rename(columns={"min": "tmin", "max": "tmax"})
        rh = agg("humidity", ["min", "max"]).rename(columns={"min": "rh_min", "max": "rh_max"})
        rs = (agg("solarradiation", "mean") * 0.0864).rename("rs")          # W/m2 -> MJ m-2 d-1
        u = agg("windspeed_ms", "mean").rename("u")
        return pd.concat([t, rh, rs, u], axis=1)

    # ---------------------------------------------------------------- rain from the counter
    def _rain(self, g, max_rate_mm_h=300.0):
        x = g.dropna(subset=["totalrain_mm"]).sort_values("observation_time")
        t = x.local.to_numpy(); tot = x.totalrain_mm.to_numpy()
        t0, t1, inc = t[:-1], t[1:], np.diff(tot)
        dur_h = (t1 - t0) / np.timedelta64(1, "h")
        short = dur_h <= self.max_gap / pd.Timedelta(hours=1)
        # a negative increment is a counter reset or two stations' series interleaved (backfill);
        # an implausible rate is the other half of such a jump. Both make the day unknown.
        bad = (inc < 0) | (short & (inc > max_rate_mm_h * np.maximum(dur_h, 1 / 12)))
        day0 = t0.astype("datetime64[D]"); day1 = t1.astype("datetime64[D]")
        days = pd.date_range(pd.Timestamp(t.min()).normalize(), pd.Timestamp(t.max()).normalize(), freq="D")
        di = lambda dd: ((dd - days[0].to_datetime64().astype("datetime64[D]")) / np.timedelta64(1, "D")).astype(int)  # noqa: E731
        cover = np.zeros(len(days)); known = np.zeros(len(days))
        ok = ~bad
        # coverage: split each good interval at midnight
        same = ok & (day0 == day1)
        np.add.at(cover, di(day0[same]), ((t1 - t0)[same] / np.timedelta64(1, "D")))
        cross = np.where(ok & (day0 != day1))[0]
        for k in cross:
            d0, d1 = di(day0[k:k + 1])[0], di(day1[k:k + 1])[0]
            cover[d0] += (day0[k] + np.timedelta64(1, "D") - t0[k]) / np.timedelta64(1, "D")
            cover[d1] += (t1[k] - day1[k]) / np.timedelta64(1, "D")
            cover[d0 + 1:d1] += 1.0
        sh = ok & short
        np.add.at(known, di(day1[sh]), inc[sh])
        bad_days = np.unique(np.concatenate([di(day0[bad]), di(day1[bad])]))
        cover[bad_days] = 0.0
        seg_ix = np.where(ok & ~short)[0]
        segs = [(pd.Timestamp(t0[k]), pd.Timestamp(t1[k]), float(inc[k])) for k in seg_ix]
        seg_days = set()
        for a_, b_, _ in segs:
            seg_days.update(pd.date_range(a_.normalize(), b_.normalize(), freq="D"))
        bins = (pd.Series(inc[sh], index=pd.DatetimeIndex(t1[sh]).floor("10min"))
                .loc[lambda z: z > 0].groupby(level=0).sum())
        out = pd.DataFrame({"rain_known": known, "rain_cover": np.minimum(cover, 1.0)}, index=days)
        out["rain_in_seg"] = out.index.isin(sorted(seg_days))
        out["rain_bad"] = False
        out.iloc[bad_days, out.columns.get_loc("rain_bad")] = True
        return out, bins, segs

    # ---------------------------------------------------------------- gap filling
    def fill(self, start, end):
        """Daily series of the target station over [start, end], every gap filled and tagged."""
        days = pd.date_range(pd.Timestamp(start), pd.Timestamp(end), freq="D")
        tgt = self.station_daily[self.farm].reindex(days)
        d = pd.DataFrame(index=days)
        for v in T_VARS + ["rs", "u"]:
            d[v] = tgt[v]; d[v + "_src"] = np.where(tgt[v].notna(), "obs", "")
        allt = self.station_daily[self.farm]
        for v in T_VARS:
            fits = {}
            for f in self.donors:
                don = self.station_daily[f]
                ov = pd.concat([allt[v], don[v]], axis=1, keys=["y", "x"]).dropna()
                if len(ov) < 60:
                    continue
                b, a = np.polyfit(ov.x, ov.y, 1)
                res = ov.y - (a + b * ov.x)
                sd30 = res.rolling(30, min_periods=20).mean().std()
                self.fill_stats[(v, f)] = dict(n=len(ov), slope=b, intercept=a, r=np.corrcoef(ov.x, ov.y)[0, 1],
                                               resid_sd=res.std(), resid_sd30=sd30)
                fits[f] = (a, b)
            for f, (a, b) in fits.items():           # same day at a donor, nearest first
                same = self.station_daily[f][v].reindex(days)
                use = d[v].isna() & same.notna()
                d.loc[use, v] = a + b * same[use]; d.loc[use, v + "_src"] = f"donor:{f}"
            for f, (a, b) in fits.items():           # same calendar day of another year at a donor
                an = pd.Series(d.index.dayofyear, index=d.index).map(_doy_clim(self.station_daily[f][v]))
                use = d[v].isna() & an.notna()
                d.loc[use, v] = a + b * an[use]; d.loc[use, v + "_src"] = f"analog:{f}"
            miss = d[v].isna()                       # last resort: the target's own climatology
            if miss.any():
                an = pd.Series(d.index.dayofyear, index=d.index).map(_doy_clim(allt[v]))
                d.loc[miss, v] = an[miss]; d.loc[miss & an.notna(), v + "_src"] = "climatology"
        d["tmax"] = np.maximum(d.tmax, d.tmin + 0.1)
        d["rh_max"] = np.minimum(np.maximum(d.rh_max, d.rh_min), 100.0)

        d = d.join(self._fill_rain(days))
        self.daily = d
        return d

    def _rain_pattern(self, days):
        """Daily rain pattern on `days`, per day: same day at the nearest donor with valid data,
        else the same calendar day of another year (target first, then donors), else the
        target's mean daily rain of that month. Returns (values, source per day)."""
        val = pd.Series(np.nan, index=days); src = pd.Series("", index=days, dtype=object)
        for f in self.rain_donors:
            r = self._valid_rain(f).reindex(days)
            use = val.isna() & r.notna()
            val[use] = r[use]; src[use] = f"donor:{f}"
        for f in [self.farm] + self.rain_donors:
            an = pd.Series(days.dayofyear, index=days).map(_doy_analog(self._valid_rain(f)))
            use = val.isna() & an.notna()
            val[use] = an[use]; src[use] = f"analog:{f}"
        if val.isna().any():
            own = self._valid_rain(self.farm).dropna()
            mm = own.groupby(own.index.month).mean()
            fill = pd.Series(days.month, index=days).map(mm)
            use = val.isna()
            val[use] = fill[use]; src[use] = "month_mean"
        return val.fillna(0.0), src

    def _valid_rain(self, f):
        if f == "CHIRPS":
            return self.external_rain
        s = self.station_daily[f]
        return s.rain_known.where((s.rain_cover > 0.99) & ~s.rain_bad & ~s.rain_in_seg)

    def _fill_rain(self, days):
        s = self.station_daily[self.farm].reindex(days)
        rain = self._valid_rain(self.farm).reindex(days)
        src = pd.Series(np.where(rain.notna(), "obs", ""), index=days, dtype=object)
        partial = s.rain_known.fillna(0.0).copy()
        # 1) counter-bracketed gaps: total is known, distribute it with a donor pattern
        for t0, t1, tot in self.segments:
            sd = pd.date_range(t0.normalize(), t1.normalize(), freq="D")
            pat, how_d = self._rain_pattern(sd)
            how = "+".join(sorted(set(how_d)))
            frac = pd.Series([_overlap(t0, t1, dd) for dd in sd], index=sd)
            w = (pat * frac).clip(lower=0)
            w = w / w.sum() if w.sum() > 0 else frac / frac.sum()
            share = (tot * w).reindex(days).dropna()
            if s.rain_bad.reindex(sd).fillna(False).any():
                continue                              # segment touches a corrupted day: leave missing
            for dd, val in share.items():
                partial[dd] = partial.get(dd, 0.0) + val
                rain[dd] = partial[dd]
                src[dd] = f"counter_total({how})"
        # 2) days not bracketed by the counter: donor scaled by the overlap ratio
        tgt_valid = self._valid_rain(self.farm)
        for f in self.rain_donors:
            miss = rain.isna()
            if not miss.any():
                break
            don = self._valid_rain(f)
            ov = pd.concat([tgt_valid, don], axis=1, keys=["y", "x"]).dropna()
            if len(ov) < 90 or ov.x.sum() <= 0:
                continue
            ratio = ov.y.sum() / ov.x.sum()
            mon = ov.resample("MS").agg(["sum", "count"])
            mon = mon[(mon[("y", "count")] >= 20) & (mon[("x", "sum")] > 20) & (mon[("y", "sum")] > 0)]
            lr = np.log(mon[("y", "sum")] / mon[("x", "sum")])
            self.fill_stats[("rain", f)] = dict(n_days=len(ov), ratio=ratio, n_months=len(lr),
                                                sd_log_month=float(lr.std()) if len(lr) > 2 else np.nan,
                                                r_daily=float(np.corrcoef(ov.x, ov.y)[0, 1]))
            use = miss & don.reindex(days).notna()
            rain[use] = ratio * don.reindex(days)[use]
            src[use] = f"donor_scaled:{f}"
        miss = rain.isna()
        if miss.any():                       # analog year at the target, else donor analog
            pat, how_d = self._rain_pattern(days[miss.to_numpy()])
            rain[miss] = pat.to_numpy(); src[miss] = ("fill_" + how_d).to_numpy()
        if self.external_monthly is not None:
            rain, src = self._constrain_months(rain, src)
        return pd.DataFrame({"rain_mm": rain, "rain_src": src})

    def _calibrate_monthly(self, min_valid=27):
        """Gauge vs external monthly totals on the target's (nearly) complete months."""
        v = self._valid_rain(self.farm).dropna()
        g = v.groupby(v.index.to_period("M")).agg(["sum", "count"])
        g = g[g["count"] >= min_valid]
        ndays = np.asarray(g.index.to_timestamp().days_in_month, dtype=float)
        gauge = g["sum"] * ndays / g["count"]          # small correction for 1-4 missing days
        ext = self.external_monthly.copy(); ext.index = ext.index.to_period("M")
        both = pd.concat([gauge.rename("gauge"), ext.rename("ext")], axis=1).dropna()
        if len(both) < 3 or both.ext.sum() <= 0:
            return None
        wet = both[(both.gauge > 20) & (both.ext > 20)]
        st = dict(n_months=len(both), ratio=float(both.gauge.sum() / both.ext.sum()),
                  sd_log_month=float(np.log(wet.gauge / wet.ext).std()) if len(wet) > 2 else np.nan,
                  months=[str(m) for m in both.index])
        self.fill_stats[("rain", "CHIRPS_month")] = st
        self.monthly_comparison = both
        return st

    def _constrain_months(self, rain, src, min_filled=15):
        st = self._calibrate_monthly()
        if st is None:
            return rain, src
        ext = self.external_monthly.copy(); ext.index = ext.index.to_period("M")
        filled = src.str.startswith(("donor_scaled", "fill_"))
        for m, idx in rain.groupby(rain.index.to_period("M")).groups.items():
            f = filled[idx]
            if f.sum() < min_filled or m not in ext.index or not np.isfinite(ext[m]):
                continue
            target = st["ratio"] * ext[m]
            known = rain[idx][~f].sum()
            new_f = max(target - known, 0.0)
            cur = rain[idx][f].sum()
            fi = f[f].index
            rain[fi] = rain[fi] * (new_f / cur) if cur > 0 else new_f / len(fi)
            src[fi] = src[fi] + "+chirps_month"
        return rain, src

    # ---------------------------------------------------------------- reporting
    def summary(self):
        """Per month: share of observed days per variable, rain total and how it was obtained."""
        if self.daily is None:
            raise RuntimeError("call fill(start, end) first")
        d = self.daily
        g = d.groupby(d.index.to_period("M"))
        out = pd.DataFrame({
            "days": g.size(),
            "T_obs": g.tmin_src.apply(lambda s: (s == "obs").mean()).round(2),
            "RH_obs": g.rh_min_src.apply(lambda s: (s == "obs").mean()).round(2),
            "rain_obs": g.rain_src.apply(lambda s: (s == "obs").mean()).round(2),
            "rain_mm": g.rain_mm.sum().round(0),
            "Tmean": g.apply(lambda x: ((x.tmin + x.tmax) / 2).mean()).round(1),
            "fill": g.apply(lambda x: ", ".join(sorted(set(x.tmin_src[x.tmin_src != "obs"])
                                                       | set(x.rain_src[x.rain_src != "obs"])))),
        })
        return out

    def envelope(self):
        """Monthly T mean/min/max and cumulative P: the meteorological envelope (R-8GG6-0)."""
        d = self.daily.assign(tmean=lambda x: (x.tmin + x.tmax) / 2)
        m = d.groupby(d.index.to_period("M")).agg(T_mean=("tmean", "mean"), T_min=("tmin", "min"),
                                                  T_max=("tmax", "max"), P=("rain_mm", "sum"))
        m["P_cum"] = m.P.cumsum()
        return m

    # ---------------------------------------------------------------- MC
    def rain_fill_sd(self, src):
        """Log-SD of monthly rain for each day's fill source: the donor's own fit when it has
        one, else the largest of the fitted donors (conservative = wider)."""
        fits = {f: s_["sd_log_month"] for (v, f), s_ in self.fill_stats.items()
                if v == "rain" and np.isfinite(s_["sd_log_month"])}
        worst = max(fits.values()) if fits else 0.0
        def one(x):
            if x == "obs" or x.startswith("counter_total"):
                return 0.0
            if x.endswith("+chirps_month") and "CHIRPS_month" in fits:
                return fits["CHIRPS_month"]
            for f, v in fits.items():
                if x.endswith(":" + f):
                    return v
            return worst
        return np.array([one(x) for x in src])

    def sample(self, rng, ranges=ClimateRanges()):
        """One MC draw of the climate parameters (global: shared by all Units of an iteration)."""
        p = {k: float(rng.uniform(*getattr(ranges, k))) for k in ("rain_mult", "dT", "et0_mult", "tsoil_off")}
        # systematic error of filled values: one draw per iteration, scaled by the fill statistics
        sdT = [s["resid_sd30"] for (v, f), s in self.fill_stats.items() if v in ("tmin", "tmax")]
        p["dT_fill"] = float(rng.normal(0, np.nanmax(sdT))) if sdT else 0.0
        # filled rain: one lognormal multiplier per calendar month (monthly errors between
        # stations are large, ~0.5 in log, but independent month to month), SD from the donor fit
        # rain_fill_sd None = per day, the log-SD of the donor that filled that day
        p["rain_fill_sd"] = None
        p["rain_fill_z"] = rng.normal(0, 1, 120).tolist()     # month k of the run uses z[k]
        return p

    def smew_forcing(self, start, end, dt, Zr, params=None, rain_subdaily=True,
                     use_measured_rs=False, measured_wind=False, albedo=0.23):
        """Arrays for run_SMEW(forcing=...): the output of smew.forcing_obs plus metadata.

        start/end are inclusive local dates; the run has (end-start+1) days.
        params: one draw of sample(); None = no perturbation (the reference run).
        """
        import smew
        if self.altitude is None:
            raise ValueError(f"station {self.farm} has no elevation in awn.devices: pass altitude=")
        d = self.fill(start, end).copy()
        p = dict(rain_mult=1.0, dT=0.0, et0_mult=1.0, tsoil_off=0.0, dT_fill=0.0,
                 rain_fill_sd=0.0, rain_fill_z=[0.0] * 120)
        p.update(params or {})
        filled_T = d.tmin_src != "obs"
        for v in ("tmin", "tmax"):
            d[v] = d[v] + p["dT"] + np.where(filled_T, p["dT_fill"], 0.0)
        filled_R = d.rain_src.str.startswith(("donor_scaled", "fill_"))
        month_k = (d.index.year - d.index[0].year) * 12 + d.index.month - d.index[0].month
        z = np.asarray(p["rain_fill_z"])[month_k]
        sd = (self.rain_fill_sd(d.rain_src) if p["rain_fill_sd"] is None
              else np.full(len(d), float(p["rain_fill_sd"])))
        fill_mult = np.exp(sd * z)
        rain_d = d.rain_mm * p["rain_mult"] * np.where(filled_R, fill_mult, 1.0)

        spd = int(round(1 / dt))
        n = len(d)
        rain_d = rain_d.to_numpy()
        if rain_subdaily:
            # observed days keep the counter's 10-min timing (rescaled to the day's total so the
            # mass is exact); every other day gets its total as one pulse at 00:00 (local)
            rain_g = np.zeros(n * spd)
            rain_g[::spd] = rain_d
            obs_day = (d.rain_src == "obs").to_numpy()
            b = self.rain_bins[self.farm]
            k = ((b.index - d.index[0]) / pd.Timedelta(days=dt)).to_numpy()
            k = np.floor(k + 1e-9).astype(int)
            inside = (k >= 0) & (k < n * spd)
            k, val = k[inside], b.to_numpy()[inside]
            keep = obs_day[k // spd]
            sub = np.zeros(n * spd); np.add.at(sub, k[keep], val[keep])
            for j in np.where(obs_day & (rain_d > 0))[0]:
                tot = sub[j * spd:(j + 1) * spd].sum()
                if tot > 0:
                    rain_g[j * spd:(j + 1) * spd] = sub[j * spd:(j + 1) * spd] * rain_d[j] / tot
            rain_in = rain_g / 1000
        else:
            rain_in = rain_d / 1000
        f = smew.forcing_obs(np.radians(self.lat), self.altitude, Zr, dt, d.index.dayofyear.to_numpy(),
                             d.tmin.to_numpy(), d.tmax.to_numpy(), rain_in,
                             rh_min_d=d.rh_min.to_numpy(), rh_max_d=d.rh_max.to_numpy(),
                             sol_rad_d=d.rs.to_numpy() if use_measured_rs else None,
                             wind_d=np.nan_to_num(d.u.to_numpy(), nan=2.0) if measured_wind else 2.0,
                             albedo=albedo, temp_soil_offset=p["tsoil_off"])
        temp_air, temp_soil, temp_min, temp_max, ET0, rain = f
        return dict(temp_air=temp_air, temp_soil=temp_soil, temp_min=temp_min, temp_max=temp_max,
                    ET0=ET0 * p["et0_mult"], rain=rain, start_date=d.index[0], n_days=n,
                    day1=int(d.index[0].dayofyear), params=p, daily=d)


def _overlap(t0, t1, day):
    a = max(t0, day); b = min(t1, day + pd.Timedelta(days=1))
    return max((b - a) / pd.Timedelta(days=1), 0.0)


def _doy_clim(s):
    """Mean by day of year, smoothed over +-7 days (circular)."""
    s = s.dropna()
    if s.empty:
        return pd.Series(dtype=float)
    m = s.groupby(s.index.dayofyear).mean().reindex(range(1, 367))
    ext = pd.concat([m.iloc[-15:], m, m.iloc[:15]])
    sm = ext.rolling(15, center=True, min_periods=3).mean().iloc[15:-15]
    sm.index = range(1, 367)
    return sm


def _doy_analog(s):
    """Rain on the same day of year in the most recent observed year (a real sequence, not a mean)."""
    s = s.dropna()
    return s.groupby(s.index.dayofyear).last().reindex(range(1, 367))
