# SPDX-License-Identifier: AGPL-3.0-only
"""Stage 7: Gaussian-process emulator + Sobol indices on the Morris-retained factors (vault §3.2).

    st = SobolStudy(space, sampled=[...], fixed_u={...}, variant="V1_no_background")
    tasks = st.design(400, "train") + st.design(100, "test", seed=2)
    table = LocalExecutor(...).run(tasks)
    emu = st.fit(table, "RP1__net_cdr_t_ha")          # trained on the 'train' rows
    q = st.validate(emu, table)                         # Q2 on the held-out 'test' rows (> 0.9)
    si = st.sobol(emu)                                  # S1, ST, bootstrap CIs (linear and log10)

Design:
  * One structural variant (decision 42: issuance from V1_no_background), so the variant is
    not a factor here.
  * Factors not retained by Morris (decision 41) are FIXED at a u in fixed_u: their low-CDR
    end (R-9Q9H-0), from the Morris sign or, where the sign is noise, from the physics.
  * Sampled factors: an LHS on [0, 1]^d. Unit (path B) is one more coordinate, mapped to the
    Unit list exactly as in Morris; the emulator sees it one-hot encoded.
  * Morris groups (climate_water = rain_mult + et0_mult) stay groups in Sobol.
  * The emulator is fitted on log10(net CDR): CDR spans ~4 orders and is multiplicative in the
    dissolution factors, so log is close to additive. Indices are reported for both log10 CDR
    and linear CDR (the credited quantity).
  * Q2 = 1 - SSE/SST on held-out runs; > 0.9 required before the indices are used
    (Model module R-XWXN-0: an emulator is allowed if its accuracy is shown).
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from SALib.analyze import sobol as sobol_analyze
from SALib.sample import sobol as sobol_sample
from scipy.stats import qmc
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel


def _pick(seq, u):
    return seq[min(int(u * len(seq)), len(seq) - 1)]


class GPEmulator:
    """ARD Matern-5/2 GP (+ white noise) on log10(y)."""

    def __init__(self, seed=0, n_restarts=4):
        self.seed, self.n_restarts = seed, n_restarts

    def fit(self, F, y):
        self.ymin = float(np.min(y[y > 0])) if np.any(y > 0) else 1e-12
        z = np.log10(np.maximum(y, self.ymin))
        self.mu, self.sd = float(z.mean()), float(z.std() or 1.0)
        d = F.shape[1]
        k = ConstantKernel(1.0, (1e-3, 1e3)) * Matern(np.ones(d), (1e-2, 1e3), nu=2.5) \
            + WhiteKernel(1e-3, (1e-8, 1e-1))
        self.gp = GaussianProcessRegressor(k, normalize_y=False, n_restarts_optimizer=self.n_restarts,
                                           random_state=self.seed)
        self.gp.fit(F, (z - self.mu) / self.sd)
        return self

    def predict_log(self, F):
        return self.gp.predict(F) * self.sd + self.mu

    def predict(self, F):
        return 10 ** self.predict_log(F)


def q2(y, yhat):
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    return float(1 - np.sum((y - yhat) ** 2) / np.sum((y - y.mean()) ** 2))


class SobolStudy:
    def __init__(self, space, sampled, fixed_u, units=None, variant="V1_no_background", seed=7):
        self.space, self.variant, self.seed = space, variant, seed
        self.units = list(units or space.spec["units"])
        self.sampled = list(sampled)
        missing = set(space.names) - set(self.sampled) - set(fixed_u)
        if missing:
            raise ValueError(f"factors neither sampled nor fixed: {sorted(missing)}")
        both = set(self.sampled) & set(fixed_u)
        if both:
            raise ValueError(f"factors both sampled and fixed: {sorted(both)}")
        self.fixed_u = {k: float(v) for k, v in fixed_u.items()}
        self.dims = self.sampled + ["unit"]
        self.groups = [space.factors[n].get("group", n) for n in self.sampled] + ["unit"]

    # ---- design -------------------------------------------------------------------------
    def design(self, n, prefix, seed=None):
        U = qmc.LatinHypercube(d=len(self.dims), optimization="random-cd",
                               seed=self.seed if seed is None else seed).random(n)
        return [self._task(f"{prefix}|{i}", row) for i, row in enumerate(U)]

    def _task(self, run_id, row):
        theta = dict(self.fixed_u)
        theta.update({n: float(x) for n, x in zip(self.sampled, row[:-1])})
        return dict(run_id=run_id, unit=_pick(self.units, float(row[-1])), variant=self.variant,
                    theta=theta)

    # ---- emulator -----------------------------------------------------------------------
    def features(self, U):
        """[0, 1]^d rows (self.dims order) -> sampled coordinates + one-hot Unit."""
        U = np.atleast_2d(U)
        idx = np.minimum((U[:, -1] * len(self.units)).astype(int), len(self.units) - 1)
        return np.hstack([U[:, :-1], np.eye(len(self.units))[idx]])

    def _rows(self, table, prefix, output):
        t = table[table["run_id"].str.startswith(prefix + "|") & (table["status"] == "ok")]
        t = t[pd.notna(t[output])]
        th = t["theta"].map(lambda s: s if isinstance(s, dict) else json.loads(s))
        U = np.array([[d[n] for n in self.sampled] + [(self.units.index(u) + 0.5) / len(self.units)]
                      for d, u in zip(th, t["unit"])])
        return U, t[output].to_numpy(float), int(len(table[table["run_id"].str.startswith(prefix + "|")]) - len(t))

    def fit(self, table, output, prefix="train", **kw):
        U, y, n_bad = self._rows(table, prefix, output)
        emu = GPEmulator(**kw).fit(self.features(U), y)
        emu.output, emu.n_train, emu.n_dropped = output, len(y), n_bad
        return emu

    def validate(self, emu, table, prefix="test"):
        U, y, n_bad = self._rows(table, prefix, emu.output)
        F = self.features(U)
        zl = emu.predict_log(F)
        return dict(output=emu.output, n_test=len(y), dropped=n_bad,
                    Q2_log10=q2(np.log10(np.maximum(y, emu.ymin)), zl),
                    Q2_linear=q2(y, 10 ** zl),
                    rmse_log10=float(np.sqrt(np.mean((np.log10(np.maximum(y, emu.ymin)) - zl) ** 2))),
                    kernel=str(emu.gp.kernel_))

    # ---- Sobol --------------------------------------------------------------------------
    def problem(self):
        return dict(num_vars=len(self.dims), names=self.dims, bounds=[[0.0, 1.0]] * len(self.dims),
                    groups=self.groups)

    def sobol(self, emu, n=2 ** 13, n_boot=1000):
        """S1, ST and 95 % bootstrap CIs per group, for log10 CDR and linear CDR."""
        pb = self.problem()
        X = sobol_sample.sample(pb, n, calc_second_order=False, seed=self.seed)
        z = emu.predict_log(self.features(X))
        out = []
        for scale, Y in (("log10", z), ("linear", 10 ** z)):
            S = sobol_analyze.analyze(pb, Y, calc_second_order=False, num_resamples=n_boot,
                                      seed=self.seed)
            names = list(dict.fromkeys(self.groups))
            out.append(pd.DataFrame(dict(scale=scale, factor=names, S1=S["S1"], S1_conf=S["S1_conf"],
                                         ST=S["ST"], ST_conf=S["ST_conf"])))
        res = pd.concat(out, ignore_index=True)
        res.attrs["n_model_evals"] = len(X)
        return res

    @staticmethod
    def retained(si, st_min=0.05, scale="linear"):
        """Vault §3.2: ST >= 0.05 -> sampled in the MC (on the credited, linear scale by default)."""
        r = si[si["scale"] == scale].copy()
        r["retained"] = r["ST"] >= st_min
        return r.sort_values("ST", ascending=False).reset_index(drop=True)
