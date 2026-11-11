# SPDX-License-Identifier: AGPL-3.0-only
"""Step 1b: HierarchicalBootstrap -- the Monte Carlo input means per Unit (plan §2.3, path B).

For every MC iteration i and every Unit u it returns one set of *Unit means* (pH, Ca, Mg, K,
H+Al, Al, CEC7, OM and the derived sums). The model is a 1-D box standing for a Unit average,
so its inputs carry the uncertainty of the mean, not the spread of single samples.

Per iteration and Unit (EW v1.3 §10.1.4.3):
  1. Field resampling is skipped: a Unit is one field (decision 27), or one pooled control.
  2. Draw m complete baseline rows with replacement. By default m = the
     smallest Moran n_eff over the target variables (EW Eq. 17; autocorrelated samples
     carry less information, so the mean is less certain).
  3. Values below the lab's limit of quantification (LQ) are kept as the lab reported them
     (decision 30). Option censoring="uniform": each is replaced by a uniform draw on [0, LQ),
     keyed on the sample within the iteration (a row drawn twice gets the same value).
  4. Optional keyed random analytical noise (off by default: the bootstrap spread already
     contains it, EW G-R5WB-0) and an optional shared lab x analyte bias offset per iteration
     (plan §2.1 caveat), the same for every Unit of that lab in that iteration.
  5. Means of the drawn rows; derived quantities (SB, ECEC, BS7, ...) are recomputed from the
     means, so the exchanger stays internally consistent (re-closure). "pH" is the lab pH of
     iu.ph_method (CaCl2 or H2O); "pH_solution" is it converted as SMEW does at t0.
Units that fail rarefaction use the parametric fallback (§10.1.4.3.3): a multivariate normal
of the mean, covariance S/m, inflated by (t_0.975,n-1 / 1.96)^2 when n < 5.
"""
from __future__ import annotations

import math
import pathlib

import numpy as np
import pandas as pd
from scipy import stats

from uncertainty.spec import DERIVED

# ESALQ limits of quantification, in the package's output units (lab reports P_21831/P_22143).
ESALQ_LQ = {"Ca": 0.1, "Mg": 0.1, "Al": 0.1, "H_Al": 0.7, "K": 5 / 391, "OM": 2.4}
TARGETS = ("pH", "Ca", "Mg", "K", "H_Al", "CEC7")   # decision 24; n_eff is taken over these


class HierarchicalBootstrap:
    """Draw MC input means per Unit from an InputUncertainty object.

    iu        : InputUncertainty (baseline rows, rarefaction, Moran's I, control map).
    n_iter    : number of MC iterations.
    size      : "n_eff" (default: the smallest Moran n_eff over `neff_vars`) or "n".
    censoring : "as_reported" (default, decision 30: keep the lab's values, including those
                below LQ, e.g. Al 0.0) or "uniform" (values < LQ -> U(0, LQ), keyed).
    lq        : {var: LQ} in output units.
    noise_rsd : {var: RSD %} keyed random analytical noise; None = off (default).
    bias_rsd  : {var: RSD %} shared lab x analyte bias per iteration; None = off (default,
                no lab statement yet).
    """

    def __init__(self, iu, n_iter=1000, size="n_eff", censoring="as_reported", lq=None,
                 noise_rsd=None, bias_rsd=None, neff_vars=TARGETS, seed=None):
        self.iu, self.n_iter, self.size, self.censoring = iu, n_iter, size, censoring
        self.lq = dict(ESALQ_LQ if lq is None else lq)
        self.noise_rsd = noise_rsd or {}
        self.bias_rsd = bias_rsd or {}
        self.neff_vars = [v for v in neff_vars]
        self.seed = iu.seed if seed is None else seed
        self.vars = iu._vars()                         # row variables
        self.ph_method = getattr(iu, "ph_method", "CaCl2")
        self._draws = None

    # ------------------------------------------------------------------ plan
    def plan(self):
        """Per Unit: n, rarefaction verdict, draw size m and method."""
        rar, _ = self.iu.rarefaction()
        rar = rar.set_index("unit")
        mor = self.iu.morans_i()
        out = []
        for u in self.iu.units:
            n = int((self.iu.rows["unit"] == u).sum())
            ne = mor[(mor["unit"] == u) & mor["var"].isin(self.neff_vars)]["n_eff"].dropna()
            neff = int(min(ne.min(), n)) if len(ne) else n
            m = n if self.size == "n" else max(neff, 2)
            passes = bool(rar.at[u, "passes"]) if u in rar.index else False
            out.append(dict(unit=u, n=n, nstar=rar.at[u, "nstar"] if u in rar.index else np.nan,
                            passes=passes, n_eff_min=neff, m=m,
                            method="bootstrap" if passes else "parametric_fallback"))
        return pd.DataFrame(out)

    # ------------------------------------------------------------------ draws
    def draw(self):
        """Long table: iteration, unit, one column per variable (Unit means) + derived."""
        if self._draws is not None:
            return self._draws
        rng = np.random.default_rng([self.seed, 7])
        # shared bias per iteration and variable (same for all Units of the lab)
        bias = {v: 1 + rng.normal(0, self.bias_rsd[v] / 100, self.n_iter)
                for v in self.vars if self.bias_rsd.get(v)}
        frames = []
        for k, p in enumerate(self.plan().itertuples()):
            X = self.iu.rows.loc[self.iu.rows["unit"] == p.unit, self.vars].to_numpy(float)
            r = np.random.default_rng([self.seed, 11, k])
            means = (self._bootstrap(X, p.m, r) if p.method == "bootstrap"
                     else self._parametric(X, p.m, r))
            df = pd.DataFrame(means, columns=self.vars)
            for v, b in bias.items():
                df[v] = df[v] * b
            df.insert(0, "unit", p.unit)
            df.insert(0, "iteration", np.arange(self.n_iter))
            frames.append(df)
        d = pd.concat(frames, ignore_index=True)
        for v in self.vars:                               # physical bounds
            sp = self.iu.spec[v]
            d[v] = d[v].clip(lower=sp.lower, upper=sp.upper)
        for name, expr in DERIVED.items():               # re-closure from the means
            d[name] = d.eval(expr)
        # soil-solution pH, with the offset SMEW itself applies to this method at t0
        from smew.biogeochem import _PH_TO_SOLUTION
        d["pH_solution"] = d["pH"] - _PH_TO_SOLUTION[self.ph_method]
        self._draws = d
        return d

    def _bootstrap(self, X, m, r):
        n, p = X.shape
        lq = np.array([self.lq.get(v, 0.0) for v in self.vars])
        rsd = np.array([self.noise_rsd.get(v, 0.0) for v in self.vars]) / 100
        out = np.empty((self.n_iter, p))
        for i in range(self.n_iter):
            Y = X.copy()
            # keyed on the sample: one value per row and iteration, reused if drawn twice
            if self.censoring == "uniform":
                cens = Y < lq
                Y[cens] = (r.uniform(0, 1, Y.shape) * lq)[cens]
            if rsd.any():
                Y = Y * (1 + r.normal(0, 1, Y.shape) * rsd)
            idx = r.integers(0, n, m)
            out[i] = np.nanmean(Y[idx], axis=0)
        return out

    def _parametric(self, X, m, r):
        n = len(X)
        mu = np.nanmean(X, axis=0)
        if n < 2:
            raise ValueError("parametric fallback needs n >= 2; pool this Unit (decision 28)")
        S = pd.DataFrame(X).cov().fillna(0).to_numpy()
        k = (stats.t.ppf(0.975, n - 1) / 1.96) ** 2 if n < 5 else 1.0
        return r.multivariate_normal(mu, S * k / m, self.n_iter, method="eigh")

    # ------------------------------------------------------------------ outputs
    def summary(self, q=(2.5, 16, 50, 84, 97.5)):
        """Per Unit and variable: data mean, MC mean and percentiles of the drawn means."""
        d = self.draw()
        rows = []
        for u, g in d.groupby("unit"):
            data = self.iu.rows[self.iu.rows["unit"] == u]
            for v in list(self.vars) + list(DERIVED):
                x = g[v].to_numpy()
                pc = np.percentile(x, q)
                rows.append(dict(unit=u, var=v, data_mean=data[v].mean() if v in data else np.nan,
                                 mc_mean=x.mean(), mc_sd=x.std(ddof=1),
                                 **{f"p{str(a).replace('.', '_')}": b for a, b in zip(q, pc)}))
        return pd.DataFrame(rows)

    def to_parquet(self, path):
        path = pathlib.Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            self.draw().to_parquet(path, index=False)
        except ImportError:                  # no pyarrow/fastparquet: compressed CSV instead
            path = path.with_suffix(".csv.gz")
            self.draw().to_csv(path, index=False)
        return path
