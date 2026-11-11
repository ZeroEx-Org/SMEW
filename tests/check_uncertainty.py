# SPDX-License-Identifier: AGPL-3.0-only
"""Gate: Step 1 InputUncertainty on synthetic data with known answers.

    .venv/bin/python tests/check_uncertainty.py

  (a) BASELINE. The earliest campaign per Unit is the baseline; later ones are benchmark.
  (b) UNITS. K mg/dm3 -> cmolc/dm3 (/391); texture g/kg -> %; derived sums.
  (c) DUPLICATES. Pair SD = sqrt(mean(d^2)/2) on a constructed pair set.
  (d) RAREFACTION. With replacement, the 95 % width at full n ~ 3.92 sd / sqrt(n).
  (e) MORAN. A smooth spatial gradient is significant and positive; white noise is not;
      n_eff follows Eq. 17.
  (f) POWER. Eq. 11 for sigma = delta = 1: N = ceil(2 (1.96 + 0.8416)^2) = 16.
  (g) BH and the Anderson-Darling statistic against scipy.
  (h) to_space writes valid YAML with every row variable and both ranges.
"""
import math
import os
import sys
import tempfile
import warnings

import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")
REPO = os.environ.get("SMEW_REPO", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)

from uncertainty import InputUncertainty                           # noqa: E402
from uncertainty.input_stats import _bh, _anderson_darling         # noqa: E402

FAILS = []


def check(name, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {name}  {detail}")
    if not ok:
        FAILS.append(name)


PARAMS = {  # name -> (parameter, method, unit, generator)
    "pH": ("pH", "CaCl2", "-"), "pH_H2O": ("pH", "H2O", "-"),
    "Ca": ("calcium_exchangeable", None, "cmolc/L"), "Mg": ("magnesium_exchangeable", None, "cmolc/L"),
    "K": ("potassium_available", "Mehlich-1", "mg/L"), "H_Al": ("potential_acidity", None, "cmolc/L"),
    "Al": ("aluminum_exchangeable", None, "cmolc/L"), "CEC7": ("cation_exchange_capacity_ph7", None, "cmolc/L"),
    "OM": ("organic_matter", None, "g/kg"), "sand": ("sand_total", None, "g/kg"),
    "silt": ("silt", None, "g/kg"), "clay": ("clay", None, "g/kg"),
}


def synthetic(rng, n=121, field="gradient"):
    """Two Units (F1-T baseline 2024-08 + later 2025-03; F1-C baseline 2024-09), on a grid."""
    rows = []

    def sample(unit_type, bc, date, x, y, vals, stype="field_sample", parent=None):
        for name, v in vals.items():
            par, meth, unit = PARAMS[name]
            rows.append(dict(farm="F1", type=unit_type, location_id=f"L{bc.split('_')[0]}",
                             barcode=bc, sample_type=stype, parent_barcode=parent,
                             lat=-17.0 + y * 1e-4, lon=-50.0 + x * 1e-4, date_collected=date,
                             depth_cm="0-15", parameter=par, method_code=meth, value=v, unit=unit,
                             lod=False, lab="ESALQ"))

    side = int(math.sqrt(n))
    for t, d0 in (("T", "2024-08-10"), ("C", "2024-09-05")):
        for k in range(side * side):
            x, y = k % side, k // side
            g = (x + y) / (2 * side) if field == "gradient" else rng.uniform()
            ca = 3 + 2 * g + rng.normal(0, 0.05)
            vals = dict(pH=5.5 + g + rng.normal(0, 0.02), pH_H2O=6.0 + g, Ca=ca, Mg=1.2, K=78.2,
                        H_Al=2.0, Al=0.0, CEC7=ca + 1.2 + 0.2 + 2.0, OM=30.0,
                        sand=400.0, silt=100.0, clay=500.0)
            sample(t, f"{t}{k}_0", pd.Timestamp(d0), x, y, vals)
            if t == "T":   # a later campaign at the same locations -> benchmark
                sample(t, f"{t}{k}_1", pd.Timestamp("2025-03-01"), x, y, dict(vals, Ca=ca + 1))
    # duplicates: 10 pairs with Ca difference 0.2 -> SD = sqrt(0.04/2) = 0.1414
    for k in range(10):
        sample("T", f"D{k}_d", pd.Timestamp("2024-08-10"), 0, 0, dict(Ca=3.0 + 0.2),
               stype="pulp_duplicate", parent=None)
        rows[-1]["parent_barcode"] = "PAR" + str(k)
        sample("T", f"PAR{k}", pd.Timestamp("2030-01-01"), 0, 0, dict(Ca=3.0))
    return pd.DataFrame(rows)


def main():
    rng = np.random.default_rng(1)
    df = synthetic(rng)
    iu = InputUncertainty(df)

    print("(a) baseline selection")
    camp = iu.baseline_campaign.astype(str).to_dict()
    check("earliest campaign per Unit", camp == {"F1-C-2024-09": "2024-09", "F1-T": "2024-08"}, str(camp))
    check("later campaign is benchmark only",
          (iu.rows["campaign"].astype(str) != "2025-03").all()
          and (iu.benchmark["campaign"].astype(str) == "2025-03").sum() == 121)

    cm = iu.control_map().set_index("treatment")
    check("pooled control matched to T under R-SZ02-0",
          cm.at["F1-T", "control"] == "F1-C-2024-09" and cm.at["F1-T", "gap_months"] == 1
          and bool(cm.at["F1-T", "meets_R_SZ02_0"]), str(cm.loc["F1-T"].to_dict()))
    # two control fields first sampled in the same month pool into one Unit
    df2 = df.copy()
    df2["field"] = np.where(df2["barcode"].str.extract(r"(\d+)")[0].fillna("0").astype(int) % 2, "A", "B")
    iu2 = InputUncertainty(df2)
    ctl = [u for u in iu2.units if "-C-" in u]
    check("controls pooled across fields", ctl == ["F1-C-2024-09"] and
          (iu2.rows["unit"] == ctl[0]).sum() == 121, str(ctl))

    iu24 = InputUncertainty(df, deployment=2024)
    iu25 = InputUncertainty(df, deployment=2025)
    check("deployment filter keeps only that baseline year",
          iu24.units == ["F1-C-2024-09", "F1-T"] and iu25.units == [] and (iu24.benchmark["campaign"].astype(str) == "2025-03").sum() == 121)

    rep = iu.representativeness().set_index("reference")
    check("G-EKTR-0: same-distribution control passes", bool(rep.at["F1-C-2024-09", "passes"]),
          f"ratio {rep.at['F1-C-2024-09', 'ratio']:.2f}")
    far = df.copy()
    far.loc[(far["type"] == "C") & (far["parameter"] == "pH"), "value"] += 4
    repf = InputUncertainty(far).representativeness().set_index("reference")
    check("G-EKTR-0: control shifted by 4 pH units fails", not bool(repf.at["F1-C-2024-09", "passes"]),
          f"ratio {repf.at['F1-C-2024-09', 'ratio']:.2f}")

    print("(b) units")
    check("K 78.2 mg/dm3 = 0.2 cmolc/dm3", np.allclose(iu.rows["K"], 0.2))
    check("clay 500 g/kg = 50 %", np.allclose(iu.wide["clay"].dropna(), 50.0))
    r = iu.rows.iloc[0]
    check("SB = Ca + Mg + K", math.isclose(r["SB"], r["Ca"] + 1.4))
    check("CEC7_calc = SB + H_Al", math.isclose(r["CEC7_calc"], r["SB"] + 2.0))
    tex = iu.texture().set_index("unit")
    check("texture class from mean", tex.at["F1-T", "texture_class"] == "clay",
          tex.at["F1-T", "texture_class"])
    # farm scope: a Unit with no texture of its own takes the farm-wide mean
    df_nt = df[~((df["type"] == "C") & df["parameter"].isin(["sand_total", "silt", "clay"]))]
    tf = InputUncertainty(df_nt).texture().set_index("unit")
    tu = InputUncertainty(df_nt, texture_scope="unit").texture().set_index("unit")
    check("farm scope fills a Unit without texture",
          tf.at["F1-C-2024-09", "texture_class"] == "clay" and pd.isna(tu.at["F1-C-2024-09", "texture_class"]))

    print("(c) duplicates")
    dup = iu.duplicates().set_index("var")
    check("pair SD", math.isclose(dup.at["Ca", "sd"], math.sqrt(0.02), rel_tol=1e-9),
          f"{dup.at['Ca', 'sd']:.4f}")
    ae = iu.analytical_error({"Ca": 50.0}).set_index("var")
    check("greater-of rule picks lab-stated 50 %", ae.at["Ca", "source"] == "lab_stated")

    print("(d) rarefaction")
    summ, curves = iu.rarefaction(variables=["Ca"], reps=400)
    x = iu._x("F1-T", "Ca")
    full = curves[(curves["unit"] == "F1-T")].iloc[-1]["width"]
    expect = 2 * 1.96 * x.std(ddof=0) / math.sqrt(len(x))
    check("width at full n ~ 3.92 sd/sqrt(n)", abs(full / expect - 1) < 0.15,
          f"{full:.4f} vs {expect:.4f}")
    check("Units pass", bool(summ["passes"].all()), str(summ[["unit", "nstar"]].values.tolist()))

    print("(e) Moran's I")
    m = iu.morans_i(variables=["Ca"], perms=499).set_index("unit")
    check("gradient: significant, I > 0", bool(m.at["F1-T", "significant"]) and m.at["F1-T", "I"] > 0,
          f"I={m.at['F1-T', 'I']:.3f} z={m.at['F1-T', 'z_I']:.1f}")
    I = m.at["F1-T", "I"]
    check("n_eff = n(1-I)/(1+I)", m.at["F1-T", "n_eff"] == math.floor(121 * (1 - I) / (1 + I)))
    # white noise: the false-positive rate over many fields must sit near alpha (0.05)
    sig, e_i = [], []
    for s in range(25):
        mn = InputUncertainty(synthetic(np.random.default_rng(100 + s), field="noise")).morans_i(
            variables=["Ca"], perms=499)
        sig += list(mn["significant"])
        e_i += list(mn["E_I_perm"])
    check("white noise: false-positive rate <= 0.10", np.mean(sig) <= 0.10, f"{np.mean(sig):.3f}")
    check("E[I] under randomness ~ -1/(n-1)", abs(np.mean(e_i) + 1 / 120) < 0.005,
          f"{np.mean(e_i):.4f} vs {-1 / 120:.4f}")

    print("(f) power")
    iu2 = InputUncertainty(df)
    iu2.rows = iu2.rows.assign(Ca=np.tile([0.0, 2.0], len(iu2.rows))[:len(iu2.rows)])
    sd = iu2._x("F1-T", "Ca").std(ddof=1)
    p = iu2.power({"Ca": sd}).set_index("unit")
    check("Eq. 11 with sigma = delta", p.at["F1-T", "n_required"] == 16, str(p.at["F1-T", "n_required"]))

    print("(g) helpers")
    pv = np.array([0.01, 0.04, 0.03, 0.5])
    check("BH matches scipy", np.allclose(_bh(pv), stats.false_discovery_control(pv)))
    z = np.random.default_rng(3).normal(size=200)
    ref = stats.anderson(z, "norm").statistic
    check("AD statistic (normal, fitted)", abs(_anderson_darling(z, stats.norm(z.mean(), z.std(ddof=1)).cdf) - ref) < 0.05)

    print("(h) parameter space")
    with tempfile.TemporaryDirectory() as tmp:
        import yaml
        space = iu.to_space(os.path.join(tmp, "ps.yaml"))
        back = yaml.safe_load(open(os.path.join(tmp, "ps.yaml")))
    names = [p["name"] for p in back["parameters"]]
    check("all row variables present", set(names) == set(iu._vars()), str(names))
    ca = next(p for p in back["parameters"] if p["name"] == "Ca")
    check("MC range inside SA range is not required, both present",
          "F1-T" in ca["mc"] and ca["sa"]["lo"] is not None)

    print("\nALL PASS" if not FAILS else f"\nFAILED: {FAILS}")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
