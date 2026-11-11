# SPDX-License-Identifier: AGPL-3.0-only
"""Step 1 of the Monte Carlo wrapper: InputUncertainty.

Describes every measured input per Unit, separates spatial spread from analytical error,
runs the protocol checks that decide how each Unit is sampled, and writes the parameter
space for Step 2 (sensitivity analysis) and Step 3 (Monte Carlo).

Protocol references (Isometric):
  EW v1.3 §10.1.2.2  rarefaction (G-TYZ3-0), power analysis (G-AAD3-0, Eq. 11)
  EW v1.3 §10.1.4.1  analytical error = greater of duplicate RSD and CRM error (G-R5WB-0)
  EW v1.3 §10.1.4.3  Moran's I with inverse-distance weights, permutation test,
                     Benjamini-Hochberg, n_eff (Eqs. 15-17)
  EW v1.3 §11.4      outliers are flagged and reported, never dropped
  Module v1.0 §5.5, §9.3, §9.4  SA range covers all conditions; distributions documented

Vault note decisions used here: 23 (baseline = earliest campaign per farm x plot type;
later campaigns are the benchmark), 25 (texture sets a class, is not sampled), 26 (SOC
described but non-influential under the current CO2 closure).

Units of the exchange complex stay per volume (cmolc/dm3), as the lab reports them.
"""
import datetime as _dt
import math
import pathlib
import warnings

import numpy as np
import pandas as pd
from scipy import stats

from uncertainty.spec import DEFAULT_SPEC, DERIVED, PH_METHODS, spec_with_ph

_Z975 = stats.norm.ppf(0.975)


class InputUncertainty:
    """Baseline soil inputs of every Unit, and the statistics Step 1 needs.

    Parameters
    ----------
    data : long DataFrame shaped like results.soil (one row per measurement), with at least
        farm, type, location_id, barcode, sample_type, parent_barcode, lat, lon,
        date_collected, depth_cm, parameter, method_code, value, unit, lab.
    spec : tuple of VariableSpec (default DEFAULT_SPEC).
    lab : the lab whose results are the model inputs (one lab: methods are not pooled).
    depth : sampling depth used (ESALQ samples 0-15 cm only).
    anchor : variable whose presence marks a chemistry sample (used to find campaigns).
    seed : seed of every random draw in this class, for reproducibility.
    ph_method : "CaCl2" (default) or "H2O": which lab pH is the model pH ("pH", drawn with
        the rest of each sample). The other stays as a described column (pH_H2O or
        pH_CaCl2). Pass the same method to run_SMEW as pH_method.
    """

    def __init__(self, data, spec=DEFAULT_SPEC, lab="ESALQ", depth="0-15", anchor="Ca", seed=42,
                 farms=None, unit_cols=("farm", "field", "type"), texture_scope="farm",
                 pool_controls=True, deployment=None, ph_method="CaCl2"):
        self.ph_method = ph_method
        self.spec = {v.name: v for v in spec_with_ph(ph_method, spec)}
        self.texture_scope = texture_scope   # "farm" (decision 27) or "unit"
        self.lab, self.depth, self.anchor, self.seed = lab, depth, anchor, seed
        self.unit_cols = tuple(c for c in unit_cols if c in data.columns)
        self._memo = {}
        # Lab precision is a property of the lab and method, not of the farm: duplicates (and
        # their parents) come from the whole lab dataset even when one farm is analysed.
        lab_all = data[(data["lab"] == lab) & (data["depth_cm"] == depth)]
        self._dups = lab_all[lab_all["sample_type"] == "pulp_duplicate"]
        self._dup_parents = lab_all[lab_all["sample_type"] == "field_sample"]
        if farms is not None:
            data = data[data["farm"].isin([farms] if isinstance(farms, str) else farms)]
        self.raw = data
        d = data[(data["lab"] == lab) & (data["depth_cm"] == depth)].copy()
        self._check_units(d)
        self._field = d[d["sample_type"] == "field_sample"]

        wide = self._pivot(self._field)
        # Decision 27: a Unit is one field (field_id) x plot type; fields of one farm can be
        # sampled in different years and must not be merged.
        wide["unit"] = wide[list(self.unit_cols)].astype(str).agg("-".join, axis=1)
        wide["campaign"] = wide["date"].dt.to_period("M")
        for name, expr in DERIVED.items():
            wide[name] = wide.eval(expr)
        self.wide = wide

        # Decision 23: baseline = earliest campaign (month) per Unit among chemistry samples.
        chem = wide[wide[anchor].notna()]
        first = chem.groupby("unit")["campaign"].min().rename("baseline_campaign")
        if pool_controls:
            # Decision 28: control areas are small (~5 % of treatment), so per-field controls
            # rarely reach n*. Controls are pooled per farm x baseline month of their field:
            # every control field first sampled in the same month forms one control Unit, and
            # its later campaigns go to that Unit's benchmark.
            ctl = wide["type"] == "C"
            fb = wide.loc[ctl, "unit"].map(first)
            wide["field_unit"] = wide["unit"]
            wide.loc[ctl, "unit"] = (wide.loc[ctl, "farm"].astype(str) + "-C-"
                                     + fb.astype(str))
            chem = wide[wide[anchor].notna()]
            first = chem.groupby("unit")["campaign"].min().rename("baseline_campaign")
        else:
            wide["field_unit"] = wide["unit"]
        wide = wide.join(first, on="unit")
        is_base = wide[anchor].notna() & (wide["campaign"] == wide["baseline_campaign"])
        self.rows = wide[is_base].copy()             # model inputs
        self.benchmark = wide[~is_base & wide[anchor].notna()].copy()   # validation, later
        self.baseline_campaign = first
        if deployment is not None:
            # Decision 29: each deployment (baseline year) is its own analysis. Texture stays
            # farm-wide (self.wide is not filtered), lab precision stays lab-wide.
            keep = first[first.dt.year == int(deployment)].index
            self.rows = self.rows[self.rows["unit"].isin(keep)].copy()
            self.benchmark = self.benchmark[self.benchmark["unit"].isin(keep)].copy()
            self.baseline_campaign = first = first[keep]
        self.deployment = deployment
        self.units = sorted(self.rows["unit"].unique())
        self.pool_controls = pool_controls

    def representativeness(self, fingerprint=("pH", "CEC7", "BS7"), k=2.0,
                           references=("control", "all_baseline")):
        """EW G-EKTR-0 (§10.1.2.3, Eqs 10, 12) for every treatment Unit (one field each).

        Fingerprint = Unit mean of `fingerprint` (baseline). Distance = Mahalanobis (Eq. 10)
        with S = pooled within-Unit covariance of all baseline samples of the Removal Area
        (here: the selected farm and deployment). A reference passes if
        D_CT <= k * mean pairwise distance between the samples inside the treatment field.

        references:
          "control"      -> the control Unit matched by control_map() (decision 28);
          "all_baseline" -> all baseline samples of the deployment, treatment + control
                            pooled (pre-application, decision 30). Note: this only shows
                            that the baseline state is comparable; the counterfactual change
                            over the Reporting Period must still come from control plots (or
                            from the model's no-rock run).
        """
        fp = list(fingerprint)
        R = self.rows.dropna(subset=fp)
        X = R[fp].to_numpy(float)
        groups = R["unit"].to_numpy()
        dev = np.vstack([X[groups == g] - X[groups == g].mean(0) for g in np.unique(groups)])
        S = dev.T @ dev / (len(X) - len(np.unique(groups)))
        Si = np.linalg.inv(S)

        def d(a, b):
            v = a - b
            return float(np.sqrt(v @ Si @ v))

        cmap = self.control_map().set_index("treatment")
        out = []
        for t in cmap.index:
            Xt = X[groups == t]
            diff = Xt[:, None, :] - Xt[None, :, :]
            pair = np.sqrt(np.einsum("ijk,kl,ijl->ij", diff, Si, diff))
            dw = pair[np.triu_indices(len(Xt), 1)].mean()
            for ref in references:
                if ref == "control":
                    c = cmap.at[t, "control"]
                    if not isinstance(c, str):
                        continue
                    xr, name = X[groups == c].mean(0), c
                else:
                    xr, name = X.mean(0), "all baseline (T+C)"
                dct = d(Xt.mean(0), xr)
                out.append(dict(treatment=t, reference=name, D_CT=dct, D_within=dw,
                                ratio=dct / (k * dw), passes=bool(dct <= k * dw)))
        return pd.DataFrame(out)

    def control_map(self, before_months=6, after_months=1):
        """Which control Unit each treatment Unit is compared with (EW R-SZ02-0).

        The control baseline must be sampled at most `before_months` before or
        `after_months` after the treatment baseline, on the same farm. Among the controls
        that qualify, the closest in time is taken. A treatment Unit with none is flagged.
        """
        b = self.baseline_campaign
        farm = self.rows.groupby("unit")["farm"].first()
        typ = self.rows.groupby("unit")["type"].first()
        ctl = [u for u in self.units if typ[u] == "C"]
        out = []
        for t in (u for u in self.units if typ[u] == "T"):
            cands = []
            for c in ctl:
                if farm[c] != farm[t]:
                    continue
                gap = (b[c] - b[t]).n            # months, + = control sampled later
                cands.append((abs(gap), gap, c))
            ok = [x for x in cands if -before_months <= x[1] <= after_months]
            best = min(ok) if ok else (min(cands) if cands else None)
            out.append(dict(treatment=t, control=best[2] if ok else None,
                            gap_months=best[1] if best else None,
                            meets_R_SZ02_0=bool(ok),
                            nearest_failing=None if ok or not best else best[2],
                            n_treatment=int((self.rows["unit"] == t).sum()),
                            n_control=int((self.rows["unit"] == best[2]).sum()) if ok else 0,
                            control_fields=", ".join(sorted(self.rows.loc[
                                self.rows["unit"] == best[2], "field_unit"].unique())) if ok else None))
        return pd.DataFrame(out)

    # ------------------------------------------------------------------ data shaping
    def _check_units(self, d):
        for v in self.spec.values():
            sel = self._select(d, v)
            seen = set(sel["unit"].dropna().unique())
            if seen and seen != {v.unit_in}:
                warnings.warn(f"{v.name}: expected unit {v.unit_in!r}, found {sorted(seen)}")

    @staticmethod
    def _select(d, v):
        sel = d[d["parameter"] == v.parameter]
        if v.method_code is not None:
            sel = sel[sel["method_code"] == v.method_code]
        return sel

    def _pivot(self, d):
        """One row per sample (barcode), one column per variable, converted units."""
        extra = {c: (c, "first") for c in self.unit_cols if c not in ("farm", "type")}
        meta = (d.groupby("barcode")
                 .agg(farm=("farm", "first"), type=("type", "first"), **extra,
                      location_id=("location_id", "first"), lat=("lat", "first"),
                      lon=("lon", "first"), date=("date_collected", "min")))
        cols = {}
        for v in self.spec.values():
            sel = self._select(d, v)
            cols[v.name] = sel.groupby("barcode")["value"].mean() * v.factor
        return meta.join(pd.DataFrame(cols))

    def _vars(self, variables=None, roles=("row",)):
        if variables is not None:
            return list(variables)
        return [n for n, v in self.spec.items() if v.role in roles]

    def _rng(self, salt=0):
        return np.random.default_rng([self.seed, salt])

    def _x(self, unit, var, frame=None):
        frame = self.rows if frame is None else frame
        return frame.loc[frame["unit"] == unit, var].dropna().to_numpy(float)

    # ------------------------------------------------------------------ description
    def describe(self, variables=None, n_boot=2000):
        """Per Unit and variable: n, centre, spread, and the bootstrap 95 % CI of the mean.

        The CI of the mean is the uncertainty the Monte Carlo carries (the model is a column
        standing for a Unit average); P2.5-P97.5 is the spread of individual samples.
        """
        variables = self._vars(variables, roles=("row", "describe")) + list(DERIVED)
        out = []
        for ui, u in enumerate(self.units):
            for vi, var in enumerate(variables):
                x = self._x(u, var)
                if len(x) == 0:
                    continue
                means = self._rng(1000 * ui + vi).choice(x, (n_boot, len(x))).mean(1)
                q = np.percentile(x, [2.5, 25, 50, 75, 97.5])
                sd = x.std(ddof=1) if len(x) > 1 else np.nan
                out.append(dict(unit=u, var=var, n=len(x), mean=x.mean(), median=q[2], sd=sd,
                                cv_pct=100 * sd / x.mean() if x.mean() else np.nan,
                                se=sd / math.sqrt(len(x)), p2_5=q[0], q25=q[1], q75=q[3],
                                p97_5=q[4], iqr=q[3] - q[1], min=x.min(), max=x.max(),
                                skew=stats.skew(x) if len(x) > 2 else np.nan,
                                mean_ci_lo=np.percentile(means, 2.5),
                                mean_ci_hi=np.percentile(means, 97.5)))
        return pd.DataFrame(out)

    def texture(self):
        """Texture class per Unit from a mean sand/clay % (decision 25: not sampled in the MC).

        texture_scope="farm" (decision 27, default): every Unit of a farm gets the class of the
        farm-wide mean over all its texture samples and campaigns (e.g. FG: Sao Tomas has no
        texture, so it takes the FG mean, which is the Sao Pedro data). texture_scope="unit":
        each Unit uses only its own samples. Texture hardly changes over a Reporting Period,
        so every campaign is used. `share_same_class` is the fraction of the pooled samples
        whose own class equals the assigned class: a low share means the soil straddles a
        class boundary and the choice must be justified. `unit_class` is the class from the
        Unit's own samples, if it has any, for comparison.
        """
        classify = _texture_classifier()
        rows = self.wide.dropna(subset=["sand", "clay"])
        key = "farm" if self.texture_scope == "farm" else "unit"
        unit_key = self.wide.groupby("unit")[key].first()
        out = []
        for u in self.units:
            t = rows[rows[key] == unit_key[u]]
            own_t = rows[rows["unit"] == u]
            unit_cls = (classify(float(own_t["sand"].mean()), float(own_t["clay"].mean()))
                        if len(own_t) else None)
            if t.empty:
                out.append(dict(unit=u, scope=key, n=0, texture_class=None, unit_class=None,
                                note="no texture data: source still needed"))
                continue
            sand, clay = t["sand"].mean(), t["clay"].mean()
            cls = classify(float(sand), float(clay))
            own = [classify(float(s), float(c)) for s, c in zip(t["sand"], t["clay"])]
            out.append(dict(unit=u, scope=key, source_units=", ".join(sorted(t["unit"].unique())),
                            n=len(t), sand=sand, silt=t["silt"].mean(), clay=clay,
                            sd_sand=t["sand"].std(), sd_clay=t["clay"].std(),
                            texture_class=cls, share_same_class=np.mean([c == cls for c in own]),
                            unit_class=unit_cls, n_unit=len(own_t),
                            campaigns=", ".join(sorted(t["campaign"].astype(str).unique()))))
        return pd.DataFrame(out)

    def correlations(self, variables=None, method="spearman"):
        """Long table of pairwise correlations per Unit (rows are bootstrapped whole, so these
        are preserved in the MC; the SA must sample jointly to keep them)."""
        variables = self._vars(variables)
        out = []
        for u in self.units:
            c = self.rows.loc[self.rows["unit"] == u, variables].corr(method=method)
            for i, a in enumerate(variables):
                for b in variables[i + 1:]:
                    out.append(dict(unit=u, var_a=a, var_b=b, r=c.loc[a, b]))
        return pd.DataFrame(out)

    def fit(self, variables=None, dists=("norm", "lognorm", "gamma")):
        """Best-fit distribution per Unit and variable, by AIC, with the Anderson-Darling
        statistic. For description and the parametric fallback only -- the MC bootstraps."""
        variables = self._vars(variables)
        out = []
        for u in self.units:
            for var in variables:
                x = self._x(u, var)
                if len(x) < 8:
                    continue
                for name in dists:
                    if name != "norm" and np.any(x <= 0):
                        continue
                    dist = getattr(stats, name)
                    kw = {} if name == "norm" else {"floc": 0}
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        par = dist.fit(x, **kw)
                    ll = dist.logpdf(x, *par).sum()
                    k = len(par) - len(kw)
                    out.append(dict(unit=u, var=var, dist=name, params=tuple(map(float, par)),
                                    loglik=ll, aic=2 * k - 2 * ll,
                                    ad_stat=_anderson_darling(x, dist(*par).cdf)))
        df = pd.DataFrame(out)
        if not df.empty:
            df["best"] = df.groupby(["unit", "var"])["aic"].transform("min") == df["aic"]
        return df

    # ------------------------------------------------------------------ analytical error
    def duplicates(self):
        """Precision from lab pulp duplicates, per variable.

        SD from pairs = sqrt(mean(d^2)/2); RSD likewise on d / pair mean. Pulp duplicates
        measure lab precision only, not field sub-sampling.
        """
        par = self._dup_parents[["barcode", "parameter", "method_code", "value"]]
        out = []
        for v in self.spec.values():
            dup = self._select(self._dups, v)
            if dup.empty:
                continue
            m = dup.merge(self._select(par, v), left_on="parent_barcode", right_on="barcode",
                          suffixes=("_dup", "_par"))
            if m.empty:
                continue
            a, b = m["value_par"].to_numpy(float) * v.factor, m["value_dup"].to_numpy(float) * v.factor
            mid = (a + b) / 2
            ok = mid != 0
            out.append(dict(var=v.name, n_pairs=len(m), sd=math.sqrt(np.mean((a - b) ** 2) / 2),
                            rsd_pct=100 * math.sqrt(np.mean(((a - b)[ok] / mid[ok]) ** 2) / 2)
                            if ok.any() else np.nan, n_zero_pairs=int((~ok).sum())))
        return pd.DataFrame(out)

    def analytical_error(self, lab_stated=None):
        """Random analytical error per variable = the greater of duplicate RSD and the
        lab-stated (or CRM-derived) RSD (EW G-R5WB-0).

        lab_stated : {var: rsd_pct}. Variables with neither source are returned with
        rsd_pct = NaN and must be filled before the MC.
        """
        lab_stated = lab_stated or {}
        dup = self.duplicates().set_index("var") if not self.duplicates().empty else pd.DataFrame()
        out = []
        for name, v in self.spec.items():
            if v.role == "describe":
                continue
            r_dup = dup["rsd_pct"].get(name, np.nan) if len(dup) else np.nan
            r_lab = lab_stated.get(name, np.nan)
            cand = {"duplicates": r_dup, "lab_stated": r_lab}
            cand = {k: x for k, x in cand.items() if pd.notna(x)}
            src = max(cand, key=cand.get) if cand else None
            out.append(dict(var=name, rsd_duplicates=r_dup, rsd_lab_stated=r_lab,
                            rsd_pct=cand[src] if src else np.nan, source=src or "missing"))
        return pd.DataFrame(out)

    # ------------------------------------------------------------------ QC
    def outliers(self, k=3.0):
        """Samples to report (EW §11.4): |z| > k within their Unit, plus physical-rule
        violations. Nothing is removed."""
        out = []
        for var in self._vars(roles=("row", "describe")) + ["sand", "silt", "clay"]:
            for u in self.units:
                sub = self.rows[self.rows["unit"] == u][[var]].dropna()
                if len(sub) < 3:
                    continue
                z = (sub[var] - sub[var].mean()) / sub[var].std(ddof=1)
                for bc in z[z.abs() > k].index:
                    out.append(dict(barcode=bc, unit=u, var=var, value=sub.at[bc, var],
                                    z=z[bc], rule=f"|z| > {k:g}"))
        w = self.wide
        rules = {
            "silt < 0": w["silt"] < 0,
            "sand+silt+clay off 100 by > 2 %": (w[["sand", "silt", "clay"]].sum(1, min_count=3)
                                                - 100).abs() > 2,
            "H+Al = 0 (implausible for a pH-7 buffer in acid soil)": w["H_Al"] == 0,
            "CEC7 differs from Ca+Mg+K+H_Al by > 10 %": (w["CEC7_calc"] / w["CEC7"] - 1).abs() > 0.10,
        }
        for name, v in self.spec.items():
            if v.lower is not None:
                rules[f"{name} < {v.lower}"] = w[name] < v.lower
            if v.upper is not None:
                rules[f"{name} > {v.upper}"] = w[name] > v.upper
        for rule, mask in rules.items():
            for bc in w.index[mask.fillna(False)]:
                out.append(dict(barcode=bc, unit=w.at[bc, "unit"], var=None, value=None, z=None,
                                rule=rule, baseline=bc in self.rows.index))
        df = pd.DataFrame(out)
        if not df.empty and "baseline" in df:
            df["baseline"] = df["baseline"].fillna(True)
        return df

    # ------------------------------------------------------------------ protocol checks
    def rarefaction(self, variables=None, step=1, reps=1000, tol=0.05, start=5, replace=True):
        """EW G-TYZ3-0. Returns (summary, curves).

        For subset sizes start..n (every `step`), draw `reps` subsets and take the 95 % width
        of their means. n* = the smallest size from which every later step changes the width by
        < tol x the observed range (max - min). The Unit's n* is the largest over variables;
        the Unit passes if n >= n*.

        replace=True draws subsets with replacement (a bootstrap of size m). Without
        replacement the width collapses to 0 at m = n, which makes the last steps look unstable
        and fails small Units spuriously (vault note §2.7.8).
        """
        key = ("rarefaction", tuple(self._vars(variables)), step, reps, tol, start, replace)
        if key in self._memo:
            return self._memo[key]
        variables = self._vars(variables)
        summ, curves = [], []
        for ui, u in enumerate(self.units):
            rec = dict(unit=u, n=int((self.rows["unit"] == u).sum()))
            for vi, var in enumerate(variables):
                x = self._x(u, var)
                if len(x) < start:
                    rec[f"nstar_{var}"] = np.nan
                    continue
                rng = self._rng(10_000 + 100 * ui + vi)
                sizes = list(range(start, len(x) + 1, step))
                if sizes[-1] != len(x):
                    sizes.append(len(x))
                widths = []
                for m in sizes:
                    means = rng.choice(x, (reps, m), replace=True).mean(1) if replace else \
                        np.array([rng.choice(x, m, replace=False).mean() for _ in range(reps)])
                    lo, hi = np.percentile(means, [2.5, 97.5])
                    widths.append(hi - lo)
                widths = np.array(widths)
                span = x.max() - x.min()
                rec[f"nstar_{var}"] = _first_stable(sizes, widths, tol * span) if span > 0 else start
                rec[f"width_pct_{var}"] = 100 * widths[-1] / span if span > 0 else 0.0
                curves.append(pd.DataFrame(dict(unit=u, var=var, size=sizes, width=widths,
                                                width_pct=100 * widths / span if span else 0.0)))
            nst = [rec.get(f"nstar_{v}") for v in variables]
            rec["nstar"] = np.nan if any(pd.isna(s) for s in nst) else max(nst)
            rec["passes"] = bool(pd.notna(rec["nstar"]) and rec["n"] >= rec["nstar"])
            summ.append(rec)
        res = (pd.DataFrame(summ), pd.concat(curves, ignore_index=True) if curves else pd.DataFrame())
        self._memo[key] = res
        return res

    def morans_i(self, variables=None, perms=999, alpha=0.05, z_min=2.0):
        """Global Moran's I per Unit and variable (EW Eqs. 15-17).

        Inverse-distance weights (w_ij = 1/d_ij, w_ii = 0), row-normalised; significance by a
        permutation test (`perms` >= 1000 recommended by the protocol; 999 + the observed = 1000),
        Benjamini-Hochberg over all tests, and |z_I| >= z_min. Where significant,
        n_eff = n(1 - I)/(1 + I), capped at n.

        The protocol computes I on the CHANGE between baseline and end of the Reporting
        Period. No end-of-period data exist yet, so this runs on baseline values and says so
        (column `on`). Sample pairs at identical coordinates get weight 0 and are counted.
        """
        key = ("moran", tuple(self._vars(variables)), perms, alpha, z_min)
        if key in self._memo:
            return self._memo[key]
        variables = self._vars(variables)
        out = []
        for ui, u in enumerate(self.units):
            sub = self.rows[self.rows["unit"] == u]
            for vi, var in enumerate(variables):
                s = sub[["lat", "lon", var]].dropna()
                n = len(s)
                if n < 10:
                    out.append(dict(unit=u, var=var, n=n, note="fewer than 10 located samples"))
                    continue
                W, n_coincident = _idw_weights(s["lat"].to_numpy(), s["lon"].to_numpy())
                z = s[var].to_numpy(float)
                z = z - z.mean()
                I_obs = _moran(W, z[None, :])[0]
                rng = self._rng(20_000 + 100 * ui + vi)
                Zp = np.stack([rng.permutation(z) for _ in range(perms)])
                I_perm = _moran(W, Zp)
                e, sd = I_perm.mean(), I_perm.std(ddof=1)
                p = (np.sum(np.abs(I_perm - e) >= abs(I_obs - e)) + 1) / (perms + 1)
                out.append(dict(unit=u, var=var, n=n, I=I_obs, E_I_perm=e, sd_I_perm=sd,
                                z_I=(I_obs - e) / sd if sd > 0 else np.nan, p=p,
                                n_coincident_pairs=n_coincident, on="baseline values"))
        df = pd.DataFrame(out)
        if "p" in df:
            ok = df["p"].notna()
            df.loc[ok, "p_bh"] = _bh(df.loc[ok, "p"].to_numpy())
            df["significant"] = (df["p_bh"] < alpha) & (df["z_I"].abs() >= z_min)
            neff = df["n"] * (1 - df["I"]) / (1 + df["I"])
            df["n_eff"] = np.where(df["significant"], np.minimum(df["n"], np.floor(neff)), df["n"])
        self._memo[key] = df
        return df

    def power(self, delta, alpha=0.05, power=0.8):
        """EW Eq. 11: samples needed to detect an expected change `delta` = {var: change, same
        units}, with the baseline SD of each Unit. N = 2 sigma^2 (z_{1-a/2} + z_{1-b})^2 / delta^2."""
        za, zb = stats.norm.ppf(1 - alpha / 2), stats.norm.ppf(power)
        out = []
        for u in self.units:
            for var, d in delta.items():
                x = self._x(u, var)
                if len(x) < 2 or not d:
                    continue
                sd = x.std(ddof=1)
                need = math.ceil(2 * sd ** 2 * (za + zb) ** 2 / d ** 2)
                out.append(dict(unit=u, var=var, delta=d, sd=sd, n=len(x), n_required=need,
                                sufficient=len(x) >= need))
        return pd.DataFrame(out)

    def variance_components(self, variables=None, analytical=None):
        """Split the spread of each variable into between-Unit, within-Unit and the analytical
        part of within-Unit (analytical variance = (RSD x mean)^2 from duplicates/lab).

        A large between-Unit share is what makes path B (one model per Unit) worth its cost;
        it is also why the SA range must span the Unit means, not one Unit's bootstrap.
        """
        variables = self._vars(variables)
        if analytical is None:
            analytical = self.analytical_error().set_index("var")["rsd_pct"].to_dict()
        out = []
        for var in variables:
            groups = [self._x(u, var) for u in self.units]
            groups = [g for g in groups if len(g) > 1]
            if len(groups) < 2:
                continue
            means = np.array([g.mean() for g in groups])
            within = sum((len(g) - 1) * g.var(ddof=1) for g in groups) / sum(len(g) - 1 for g in groups)
            between = means.var(ddof=1)
            rsd = analytical.get(var, np.nan)
            ana = np.nanmean([(rsd / 100 * g.mean()) ** 2 for g in groups]) if pd.notna(rsd) else np.nan
            tot = between + within
            out.append(dict(var=var, var_between=between, var_within=within, var_analytical=ana,
                            share_between=between / tot, share_within=within / tot,
                            analytical_share_of_within=ana / within if within else np.nan))
        return pd.DataFrame(out)

    # ------------------------------------------------------------------ proxies
    def ph_offset(self):
        """pH(H2O) - pH(CaCl2) on paired baseline samples, per Unit and pooled.

        Evidence for the pH proxy mapping (module §5.3.3, R-7ZQQ-0); SMEW currently fixes
        the H2O offset at 0.5 (biogeochem._PH_TO_SOLUTION)."""
        other = PH_METHODS["H2O" if self.ph_method == "CaCl2" else "CaCl2"]
        r = self.rows.dropna(subset=["pH", other])
        d = (r[other] - r["pH"]) if self.ph_method == "CaCl2" else (r["pH"] - r[other])
        g = d.groupby(r["unit"])
        out = pd.DataFrame(dict(n=g.size(), mean=g.mean(), sd=g.std(), p2_5=g.quantile(0.025),
                                p97_5=g.quantile(0.975))).reset_index()
        pooled = dict(unit="all", n=len(d), mean=d.mean(), sd=d.std(), p2_5=d.quantile(0.025),
                      p97_5=d.quantile(0.975))
        return pd.concat([out, pd.DataFrame([pooled])], ignore_index=True)

    def om_to_oc(self, oc_lab="ALS", oc_parameter="carbon_organic", window_days=31):
        """Organic matter (this lab) / organic carbon (combustion, `oc_lab`) on samples taken
        at the same location within `window_days`, any campaign (the factor is a property of
        the two methods, not of time). OC is converted mg/kg -> g/kg."""
        oc = self.raw[(self.raw["lab"] == oc_lab) & (self.raw["parameter"] == oc_parameter)
                      & (self.raw["sample_type"] == "field_sample")
                      & (self.raw["depth_cm"] == self.depth)]
        if oc.empty:
            return pd.DataFrame()
        oc = (oc.groupby(["location_id", "date_collected"])["value"].mean() / 1000).rename("OC").reset_index()
        om = self.wide.dropna(subset=["OM"])[["location_id", "date", "unit", "OM"]]
        m = om.merge(oc, on="location_id")
        m = m[(m["date"] - m["date_collected"]).abs() <= pd.Timedelta(days=window_days)]
        m = m[m["OC"] > 0]
        m["ratio"] = m["OM"] / m["OC"]
        g = m.groupby("unit")
        out = pd.DataFrame(dict(n_pairs=g.size(), ratio_mean=g["ratio"].mean(),
                                ratio_sd=g["ratio"].std(), ratio_median=g["ratio"].median(),
                                ratio_of_means=g["OM"].mean() / g["OC"].mean(),
                                r=g.apply(lambda t: t["OM"].corr(t["OC"]), include_groups=False))
                           ).reset_index()
        pooled = dict(unit="all", n_pairs=len(m), ratio_mean=m["ratio"].mean(),
                      ratio_sd=m["ratio"].std(), ratio_median=m["ratio"].median(),
                      ratio_of_means=m["OM"].mean() / m["OC"].mean(), r=m["OM"].corr(m["OC"]))
        return pd.concat([out, pd.DataFrame([pooled])], ignore_index=True)

    # ------------------------------------------------------------------ ranges and output
    def ranges(self, variables=None, q=(0.5, 99.5), n_boot=4000):
        """The two ranges of the plan (vault note §2.6, corrected 2026-11-09):

        mc_lo/mc_hi    per Unit: percentiles q of the bootstrap distribution of the Unit mean
                       -> what the credited Monte Carlo samples.
        sa_env_lo/hi   across Units: min/max of the Unit means -> the minimum SA range
                       ("full range of conditions under which the model is applied").
        sa_ind_lo/hi   across Units: P2.5-P97.5 of all individual baseline samples -> a wider,
                       still observed, alternative for the SA.
        """
        variables = self._vars(variables)
        out = []
        for vi, var in enumerate(variables):
            unit_means = {}
            for ui, u in enumerate(self.units):
                x = self._x(u, var)
                if len(x) == 0:
                    continue
                means = self._rng(30_000 + 100 * ui + vi).choice(x, (n_boot, len(x))).mean(1)
                unit_means[u] = x.mean()
                out.append(dict(var=var, unit=u, n=len(x), mean=x.mean(),
                                mc_lo=np.percentile(means, q[0]), mc_hi=np.percentile(means, q[1])))
            allx = self.rows[var].dropna().to_numpy(float)
            for r in out:
                if r["var"] == var:
                    r.update(sa_env_lo=min(unit_means.values()), sa_env_hi=max(unit_means.values()),
                             sa_ind_lo=np.percentile(allx, 2.5), sa_ind_hi=np.percentile(allx, 97.5))
        return pd.DataFrame(out)

    def to_space(self, path=None, sa_basis="envelope", lab_stated=None):
        """Write (and return) the parameter-space dictionary for Step 2/3 as YAML.

        Path B layout: every measured variable is a *local* parameter (one draw per Unit per
        iteration, from that Unit's bootstrap). Path A (area-weighted project mean) needs Unit
        areas and the bootstrap engine; it is built by HierarchicalBootstrap.
        """
        rng_df = self.ranges()
        rar, _ = self.rarefaction()
        mor = self.morans_i()
        ana = self.analytical_error(lab_stated).set_index("var")
        tex = self.texture().set_index("unit")
        pho = self.ph_offset().set_index("unit")
        omoc = self.om_to_oc()
        sa_cols = {"envelope": ("sa_env_lo", "sa_env_hi"), "individual": ("sa_ind_lo", "sa_ind_hi")}[sa_basis]

        cmap = self.control_map().set_index("treatment")
        fields = self.rows.groupby("unit")["field_unit"].unique()
        units = {}
        for u in self.units:
            r = rar.set_index("unit").loc[u]
            neff = mor[(mor["unit"] == u)].set_index("var")["n_eff"].dropna().to_dict() if "n_eff" in mor else {}
            # Conservative reading: the bootstrap draws n_eff rows, so n_eff must also reach n*.
            short = sorted(k for k, v in neff.items() if pd.notna(r["nstar"]) and v < r["nstar"])
            units[u] = dict(
                baseline_campaign=str(self.baseline_campaign[u]),
                n_baseline=int(r["n"]),
                rarefaction=dict(nstar=_py(r["nstar"]), passes=bool(r["passes"]),
                                 n_eff_below_nstar=short or None),
                sampling=("parametric_fallback" if not r["passes"] else
                          "bootstrap (n_eff < n* for some variables: pool or justify)" if short
                          else "bootstrap"),
                n_eff=_py(neff),
                fields=sorted(map(str, fields[u])),
                control=(None if u not in cmap.index else dict(
                    unit=_py(cmap.at[u, "control"]), gap_months=_py(cmap.at[u, "gap_months"]),
                    meets_R_SZ02_0=bool(cmap.at[u, "meets_R_SZ02_0"]))),
                texture_class=_py(tex["texture_class"].get(u)) if u in tex.index else None,
                texture_mean_pct=None if u not in tex.index or pd.isna(tex.at[u, "texture_class"]) else
                {k: round(float(tex.at[u, k]), 2) for k in ("sand", "silt", "clay")},
            )

        params = []
        for var in self._vars():
            v = self.spec[var]
            sub = rng_df[rng_df["var"] == var]
            if sub.empty:
                continue
            params.append(dict(
                name=var, units=v.unit_out, category="measured", scope="local",
                lab=self.lab, method=v.method_code or v.parameter, depth_cm=self.depth,
                source="bootstrap of complete baseline rows (EW §10.1.4.3.2)",
                mc={row.unit: dict(mean=_py(row.mean), lo=_py(row.mc_lo), hi=_py(row.mc_hi))
                    for row in sub.itertuples()},
                sa=dict(lo=_py(sub[sa_cols[0]].iloc[0]), hi=_py(sub[sa_cols[1]].iloc[0]),
                        basis=sa_basis, physical_bounds=[v.lower, v.upper], log_scale=v.log_scale),
                analytical=dict(rsd_pct=_py(ana["rsd_pct"].get(var)), source=_py(ana["source"].get(var))),
                note=v.note or None,
            ))

        space = dict(
            meta=dict(created=_dt.date.today().isoformat(), lab=self.lab, depth_cm=self.depth,
                      baseline_rule="earliest sampling campaign (month) per field x plot type "
                                    "(decisions 23, 27); later campaigns = benchmark",
                      units_of_exchange="cmolc/dm3 (per volume, as reported)",
                      seed=self.seed),
            units=units,
            parameters=params,
            not_sampled=dict(
                texture=f"fixed per Unit from the mean sand/clay % (decision 25), scope={self.texture_scope} (decision 27)",
                OM="described only; no effect on SMEW output under the fixed soil-CO2 closure "
                   "(decision 26)",
            ),
            step2_factors=dict(
                cec_method_fraction=dict(
                    distribution="uniform", lo=0.0, hi=1.0, category="structural",
                    note="0 = effective CEC (bases + Al), 1 = CEC at pH 7 (bases + H+Al); "
                         "SMEW CEC is constant (vault note §2.7.6)"),
                pH_H2O_minus_CaCl2=dict(
                    evidence=_py(pho[["n", "mean", "sd"]].to_dict("index")),
                    note="evidence for the pH proxy mapping; the CaCl2 -> porewater offset range "
                         "is set in Step 2 (module §5.3.3)"),
                om_to_oc=_py(omoc.set_index("unit")[["n_pairs", "ratio_mean", "ratio_sd"]].to_dict("index"))
                if not omoc.empty else None,
                ph_method=dict(value=self.ph_method,
                               note="lab pH used as the model pH; run_SMEW pH_method must match"),
                soil_co2=dict(status="from control porewater alkalinity and the drawn pH, per "
                                     "iteration (decision 33; uncertainty.porewater)"),
            ),
            known_gaps=[
                "Na not measured by ESALQ: sums of bases exclude Na",
                "samples are 0-15 cm, the SMEW box is 0-30 cm: depth-scaling factor still needed",
                "deployment_date is empty: baseline-before-spreading not verified",
                "Moran's I is on baseline values (no end-of-period data yet)",
            ],
        )
        if path is not None:
            import yaml
            path = pathlib.Path(path)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(yaml.safe_dump(space, sort_keys=False, allow_unicode=True))
        return space

    def report(self, out_dir, lab_stated=None, delta=None, figures=True):
        """Run everything and write CSVs, parameter_space.yaml and figures to out_dir."""
        out = pathlib.Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        rar, curves = self.rarefaction()
        tables = dict(
            describe=self.describe(), texture=self.texture(), duplicates=self.duplicates(),
            analytical_error=self.analytical_error(lab_stated), outliers=self.outliers(),
            rarefaction_summary=rar, rarefaction_curves=curves, morans_i=self.morans_i(),
            variance_components=self.variance_components(), fits=self.fit(),
            correlations=self.correlations(), ph_offset=self.ph_offset(),
            om_to_oc=self.om_to_oc(), ranges=self.ranges(), control_map=self.control_map(),
            representativeness=self.representativeness(),
        )
        if delta:
            tables["power"] = self.power(delta)
        for name, df in tables.items():
            df.to_csv(out / f"{name}.csv", index=False)
        self.to_space(out / "parameter_space.yaml", lab_stated=lab_stated)
        if figures:
            from uncertainty import plots
            plots.box_by_unit(self, out / "box_by_unit.png")
            plots.rarefaction_curves(curves, rar, out / "rarefaction.png")
        return tables


# ---------------------------------------------------------------------- helpers
def _texture_classifier():
    """SMEW's own texture classifier (wrapper), so the class matches what the model uses."""
    import sys
    repo = pathlib.Path(__file__).resolve().parents[1]
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    from wrappers_postprocessing.zeroex_input_data_wrapper import soil_texture_classifier
    return soil_texture_classifier


def _first_stable(sizes, widths, abs_tol):
    d = np.abs(np.diff(widths))
    for i in range(len(d)):
        if np.all(d[i:] < abs_tol):
            return sizes[i]
    return np.nan


def _idw_weights(lat, lon):
    """Row-normalised inverse-distance weights from lat/lon (local metric projection)."""
    lat0 = np.deg2rad(np.mean(lat))
    x = np.deg2rad(lon) * 6_371_000 * np.cos(lat0)
    y = np.deg2rad(lat) * 6_371_000
    d = np.hypot(x[:, None] - x[None, :], y[:, None] - y[None, :])
    with np.errstate(divide="ignore"):
        W = np.where(d > 0, 1.0 / d, 0.0)
    n_coincident = int((np.triu(d == 0, 1)).sum())
    rs = W.sum(1, keepdims=True)
    W = np.divide(W, rs, out=np.zeros_like(W), where=rs > 0)
    return W, n_coincident


def _moran(W, Z):
    """Moran's I for each row of Z (already centred), Eq. 15 with S0 = sum of weights."""
    n, s0 = W.shape[0], W.sum()
    num = np.einsum("ki,ij,kj->k", Z, W, Z)
    return (n / s0) * num / np.einsum("ki,ki->k", Z, Z)


def _bh(p):
    """Benjamini-Hochberg adjusted p-values."""
    p = np.asarray(p, float)
    order = np.argsort(p)
    ranked = p[order] * len(p) / np.arange(1, len(p) + 1)
    adj = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty_like(adj)
    out[order] = np.minimum(adj, 1.0)
    return out


def _anderson_darling(x, cdf):
    x = np.sort(x)
    n = len(x)
    F = np.clip(cdf(x), 1e-12, 1 - 1e-12)
    i = np.arange(1, n + 1)
    return float(-n - np.mean((2 * i - 1) * (np.log(F) + np.log(1 - F[::-1]))))


def _py(o):
    """numpy / pandas scalars and containers -> plain Python (for YAML)."""
    if isinstance(o, dict):
        return {str(k): _py(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_py(v) for v in o]
    if o is None or (isinstance(o, float) and math.isnan(o)):
        return None
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        return None if np.isnan(o) else round(float(o), 6)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    try:
        if pd.isna(o):
            return None
    except (TypeError, ValueError):
        pass
    return o
