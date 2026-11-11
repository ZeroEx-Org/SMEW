# SPDX-License-Identifier: AGPL-3.0-only
"""Gate: HierarchicalBootstrap on synthetic data with known answers.

    .venv/bin/python tests/check_bootstrap.py

  (a) SE. With size="n" and no censoring, the SD of the drawn means = sd/sqrt(n) (within 8 %).
  (b) N_EFF. size="n_eff" widens it by sqrt(n/m).
  (c) CENSORING. Values below LQ become U(0, LQ): a column of zeros with LQ = 0.1 has mean
      draws ~ 0.05, never above 0.1; "as_reported" keeps 0.
  (d) KEYED. A row drawn twice in one iteration carries the same censored value: with one
      row only, every drawn mean equals that row's single draw (zero within-iteration spread).
  (e) RE-CLOSURE. SB = Ca + Mg + K holds exactly on the drawn means.
  (f) FALLBACK. n = 3 parametric: SD of the means = sd/sqrt(m) * t(0.975, 2)/1.96.
  (g) BIAS. A shared bias offset moves all Units together (corr of Unit means > 0.9).
  (h) REPRODUCIBLE. Same seed -> identical draws.
"""
import math
import os
import sys
import warnings

import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")
REPO = os.environ.get("SMEW_REPO", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "tests"))

from uncertainty import InputUncertainty, HierarchicalBootstrap   # noqa: E402
from check_uncertainty import synthetic                           # noqa: E402

FAILS = []


def check(name, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {name}  {detail}")
    if not ok:
        FAILS.append(name)


class FakePlan(HierarchicalBootstrap):
    """Force the method/size of every Unit (to test fallback on chosen data)."""
    def __init__(self, *a, method="bootstrap", m=None, **k):
        super().__init__(*a, **k)
        self._method, self._m = method, m

    def plan(self):
        rows = []
        for u in self.iu.units:
            n = int((self.iu.rows["unit"] == u).sum())
            rows.append(dict(unit=u, n=n, nstar=5, passes=True, n_eff_min=n,
                             m=self._m or n, method=self._method))
        return pd.DataFrame(rows)


def main():
    df = synthetic(np.random.default_rng(1))
    iu = InputUncertainty(df)
    x = iu._x("F1-T", "Ca")

    print("(a) standard error of the mean")
    hb = FakePlan(iu, n_iter=3000, censoring="as_reported")
    d = hb.draw()
    sd = d.loc[d.unit == "F1-T", "Ca"].std()
    se = x.std(ddof=0) / math.sqrt(len(x))
    check("SD of means = sd/sqrt(n)", abs(sd / se - 1) < 0.08, f"{sd:.4f} vs {se:.4f}")

    print("(b) n_eff")
    m = 30
    d2 = FakePlan(iu, n_iter=3000, m=m, censoring="as_reported").draw()
    sd2 = d2.loc[d2.unit == "F1-T", "Ca"].std()
    check("widened by sqrt(n/m)", abs(sd2 / (x.std(ddof=0) / math.sqrt(m)) - 1) < 0.08,
          f"{sd2:.4f} vs {x.std(ddof=0) / math.sqrt(m):.4f}")
    p = HierarchicalBootstrap(iu, size="n_eff").plan().set_index("unit")
    check("plan uses n_eff <= n", (p["m"] <= p["n"]).all(), str(p[["n", "m"]].values.tolist()))

    print("(c) censoring")
    al = d.loc[d.unit == "F1-T", "Al"]          # synthetic Al = 0 everywhere, LQ 0.1
    check("as_reported keeps 0", (al == 0).all())
    dc = FakePlan(iu, n_iter=2000, censoring="uniform").draw()
    alc = dc.loc[dc.unit == "F1-T", "Al"]
    check("uniform: mean ~ LQ/2, max < LQ", abs(alc.mean() - 0.05) < 0.002 and alc.max() < 0.1,
          f"mean {alc.mean():.4f} max {alc.max():.4f}")

    print("(d) keyed censoring")
    one = iu.rows[iu.rows.unit == "F1-T"].iloc[:1].assign(unit="ONE")
    iu1 = InputUncertainty(df)
    iu1.rows, iu1.units = one, ["ONE"]
    d1 = FakePlan(iu1, n_iter=200, m=50, censoring="uniform").draw()
    # with a single row, a fresh value per draw would average towards 0.05; keyed it stays U(0,0.1)
    check("one row drawn 50x keeps one value per iteration",
          d1["Al"].std() > 0.025, f"sd of means {d1['Al'].std():.4f} (fresh draws would give ~0.004)")

    print("(e) re-closure")
    check("SB = Ca + Mg + K", np.allclose(d["SB"], d["Ca"] + d["Mg"] + d["K"]))

    print("(f) parametric fallback, n = 3")
    three = iu.rows[iu.rows.unit == "F1-T"].iloc[[0, 60, 120]].assign(unit="THREE")
    iu3 = InputUncertainty(df)
    iu3.rows, iu3.units = three, ["THREE"]
    d3 = FakePlan(iu3, n_iter=20000, method="parametric_fallback", censoring="as_reported").draw()
    s3 = three["Ca"].std(ddof=1) / math.sqrt(3) * stats.t.ppf(0.975, 2) / 1.96
    check("SD = s/sqrt(m) * t/1.96", abs(d3["Ca"].std() / s3 - 1) < 0.05, f"{d3['Ca'].std():.4f} vs {s3:.4f}")

    print("(g) shared bias")
    db = FakePlan(iu, n_iter=2000, bias_rsd={"Ca": 20}, censoring="as_reported").draw()
    w = db.pivot(index="iteration", columns="unit", values="Ca")
    c = np.corrcoef(w.iloc[:, 0], w.iloc[:, 1])[0, 1]
    check("Units move together", c > 0.9, f"corr {c:.3f}")

    print("(h) reproducible")
    check("same seed, same draws", FakePlan(iu, n_iter=50).draw().equals(FakePlan(iu, n_iter=50).draw()))

    print("\nALL PASS" if not FAILS else f"\nFAILED: {FAILS}")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
