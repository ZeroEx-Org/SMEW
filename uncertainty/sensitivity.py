# SPDX-License-Identifier: AGPL-3.0-only
"""Stage 6: Tier 1 Morris screening over the pooled parameter space (vault §3.2).

    sa = SensitivityAnalysis(space, r=20, seed=42)
    tasks = sa.tasks()                       # r x (groups + 1) model calls
    table = LocalExecutor(...).run(tasks)    # or LaunchGate layer 1 first
    res = sa.analyze(table, output="RP1__net_cdr_t_ha")
    sa.retained(res)                         # mu* >= 5-10 % of the largest, or sigma/mu* high

Design (vault §3.2, decision 38):
  * ONE Morris on the pooled space: Unit identity (path B) and the structural variant enter as
    categorical factors, so the SA covers every Unit and variant without repeating per Unit.
  * Morris groups from the space file (soil_state, porewater, climate_water) move together.
  * num_levels = 6: the grid {0, .2, .4, .6, .8, 1} reaches all 6 Units and both variants (V0, V1).
  * Retention (decision 39): mu* >= 10 % of the largest mu*; decision 41: union over the
    screened outputs (RP1 and run total), see retained_union().
  * Output: net CDR of RP1 (the credited window) by default; any results-table column works
    (run total, per-cation CDR, calibration targets).
  * Failures: a trajectory with a failed or timed-out point cannot give elementary effects;
    it is dropped from the indices and REPORTED. > 2 % failed points means fix the numerics
    before trusting any index (§3.2).
  * sigma per group is computed here from the elementary effects (SALib leaves it NaN for groups).
  * Signs: mu (signed mean effect) -> the conservative end of every factor that ends up fixed
    (R-9Q9H-0: fixed parameters sit at their low-CDR end).
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from SALib.analyze import morris as morris_analyze
from SALib.sample import morris as morris_sample

LEVELS = 6


class SensitivityAnalysis:
    def __init__(self, space, units=None, variants=None, r=20, num_levels=LEVELS, seed=42):
        self.space = space
        self.units = list(units or space.spec["units"])
        self.variants = list(variants or space.variants)
        self.r, self.levels, self.seed = r, num_levels, seed
        self.names = list(space.names) + ["unit", "variant"]
        groups = [space.factors[n].get("group", n) for n in space.names] + ["unit", "variant"]
        self.problem = dict(num_vars=len(self.names), names=self.names,
                            bounds=[[0.0, 1.0]] * len(self.names), groups=groups)
        self.n_groups = len(dict.fromkeys(groups))
        self.X = morris_sample.sample(self.problem, N=r, num_levels=num_levels, seed=seed)

    @staticmethod
    def _pick(seq, u):
        return seq[min(int(u * len(seq)), len(seq) - 1)]

    def tasks(self, prefix="morris"):
        out = []
        for i, row in enumerate(self.X):
            theta = {n: float(x) for n, x in zip(self.space.names, row[:len(self.space.names)])}
            out.append(dict(run_id=f"{prefix}|{i}", unit=self._pick(self.units, row[-2]),
                            variant=self._pick(self.variants, row[-1]), theta=theta))
        return out

    def matrix(self):
        return pd.DataFrame(self.X, columns=self.names)

    def analyze(self, table, output="RP1__net_cdr_t_ha", prefix="morris"):
        """Morris indices of one output column. Drops (and reports) trajectories with failures."""
        t = table.set_index("run_id")
        n_per = self.n_groups + 1
        rows = [f"{prefix}|{i}" for i in range(len(self.X))]
        y = np.array([float(t.loc[r_, output]) if r_ in t.index and t.loc[r_, "status"] == "ok"
                      and pd.notna(t.loc[r_, output]) else np.nan for r_ in rows])
        traj_ok = [np.all(np.isfinite(y[k * n_per:(k + 1) * n_per])) for k in range(self.r)]
        keep = np.concatenate([np.arange(k * n_per, (k + 1) * n_per) for k in range(self.r) if traj_ok[k]]) \
            if any(traj_ok) else np.array([], int)
        n_fail = int(np.sum(~np.isfinite(y)))
        info = dict(output=output, points=len(y), failed_points=n_fail,
                    failed_share=n_fail / len(y), trajectories_used=int(sum(traj_ok)),
                    trajectories_dropped=int(self.r - sum(traj_ok)),
                    numerics_ok=n_fail / len(y) <= 0.02)
        if not len(keep):
            raise RuntimeError(f"no complete trajectory for {output}: {info}")
        X, Y = self.X[keep], y[keep]
        S = morris_analyze.analyze(self.problem, X, Y, num_levels=self.levels, seed=self.seed)
        # sigma per group from the elementary effects (SALib returns NaN for grouped factors)
        names = list(S["names"])
        ee = {g: [] for g in names}
        gidx = {g: [i for i, gg in enumerate(self.problem["groups"]) if gg == g] for g in names}
        for k in range(len(keep) // n_per):
            Xi, Yi = X[k * n_per:(k + 1) * n_per], Y[k * n_per:(k + 1) * n_per]
            for j in range(n_per - 1):
                dX = Xi[j + 1] - Xi[j]
                moved = [g for g in names if np.any(np.abs(dX[gidx[g]]) > 1e-12)]
                if len(moved) == 1:
                    g = moved[0]
                    delta = float(dX[gidx[g]][np.argmax(np.abs(dX[gidx[g]]))])
                    ee[g].append((Yi[j + 1] - Yi[j]) / delta)
        res = pd.DataFrame(dict(factor=names, mu=np.asarray(S["mu"], float),
                                mu_star=np.asarray(S["mu_star"], float),
                                mu_star_conf=np.asarray(S["mu_star_conf"], float),
                                sigma=[float(np.std(ee[g], ddof=1)) if len(ee[g]) > 1 else np.nan
                                       for g in names],
                                n_effects=[len(ee[g]) for g in names]))
        top = res["mu_star"].max()
        res["mu_star_rel"] = res["mu_star"] / top if top > 0 else 0.0
        res["sigma_over_mu_star"] = res["sigma"] / res["mu_star"].where(res["mu_star"] > 0)
        res["sign"] = np.sign(res["mu"]).astype(int)
        res = res.sort_values("mu_star", ascending=False).reset_index(drop=True)
        res.attrs["info"] = info
        return res

    @staticmethod
    def retained(res, rel=0.10, sigma_ratio=None):
        """Factors kept for Tier 2 (Sobol): mu* >= rel x max mu* (decision 39: 10 %).

        sigma_ratio (optional, off by default): also keep factors with sigma/mu* >= sigma_ratio
        and mu* >= rel/5. Off because on FG 2024 sigma/mu* was 1.2-2.8 for nearly every factor
        (CDR is multiplicative in the rates), so the clause kept everything."""
        keep = res["mu_star_rel"] >= rel
        if sigma_ratio is not None:
            keep = keep | ((res["sigma_over_mu_star"] >= sigma_ratio) & (res["mu_star_rel"] >= rel / 5))
        out = res.copy()
        out["retained"] = keep
        out["conservative_end"] = np.where(out["sign"] > 0, "low", np.where(out["sign"] < 0, "high", "-"))
        return out

    @classmethod
    def retained_union(cls, results, rel=0.10):
        """Decision 41: a factor is retained if it passes in ANY of the screened outputs
        (on FG 2024: RP1 and the run total, since later RPs are credited too).

        results: {output name: analyze() frame}. Returns one row per factor with the max
        mu*_rel, the outputs it passed on, and the conservative end from the first output."""
        rows = {}
        for out, res in results.items():
            r = cls.retained(res, rel=rel)
            for _, x in r.iterrows():
                d = rows.setdefault(x["factor"], dict(factor=x["factor"], mu_star_rel_max=0.0,
                                                      passed_on=[], conservative_end=x["conservative_end"]))
                d["mu_star_rel_max"] = max(d["mu_star_rel_max"], float(x["mu_star_rel"]))
                if x["retained"]:
                    d["passed_on"].append(out)
        out = pd.DataFrame(rows.values())
        out["retained"] = out["passed_on"].map(bool)
        out["passed_on"] = out["passed_on"].map(", ".join)
        return out.sort_values("mu_star_rel_max", ascending=False).reset_index(drop=True)

    def save(self, path):
        self.matrix().to_csv(path, index=False)
        with open(str(path) + ".json", "w") as fh:
            json.dump(dict(r=self.r, levels=self.levels, seed=self.seed, problem=self.problem,
                           units=self.units, variants=self.variants), fh, indent=1)
