# SPDX-License-Identifier: AGPL-3.0-only
"""Which lab parameters feed Step 1, and how they are converted.

One VariableSpec per model-facing variable. It names the row(s) in the long lab table
(`parameter`, optionally `method_code`), the conversion to the unit used downstream, and
the role the variable plays:

    "row"      -- measured on every baseline sample; bootstrapped as part of complete rows
    "texture"  -- a site attribute; only the Unit mean is used, to set the SMEW texture
                  class (decision 25: texture is NOT sampled in the Monte Carlo)
    "describe" -- described and reported, but not a model input on its own
                  (e.g. pH in water, used only for the pH-method offset)

Units: ESALQ reports the exchange complex per volume of soil (cmolc/dm3, Brazilian
"scoop" method), not per mass. They are kept per volume here; the conversion to SMEW's
CEC_tot happens when the inputs are built (vault note §2.7.3).
"""
from dataclasses import dataclass, replace
from typing import Optional


@dataclass(frozen=True)
class VariableSpec:
    name: str                      # column name used everywhere downstream
    parameter: str                 # results.soil `parameter`
    unit_in: str                   # results.soil `unit` expected (checked on load)
    unit_out: str                  # unit after conversion
    factor: float = 1.0            # value_out = value_in * factor
    method_code: Optional[str] = None
    role: str = "row"              # "row" | "texture" | "describe"
    lower: Optional[float] = None  # physical lower bound (for SA widening and QC)
    upper: Optional[float] = None  # physical upper bound
    log_scale: bool = False        # sample / compare on a log scale (positive skewed)
    note: str = ""


# 1 cmolc of K+ = 0.01 mol x 39.098 g/mol = 0.391 g = 391 mg
_K_MG_PER_CMOLC = 391.0

DEFAULT_SPEC = (
    VariableSpec("pH", "pH", "-", "-", method_code="CaCl2", lower=3.0, upper=9.0,
                 note="pH in 0.01 M CaCl2; the input mapped to SMEW porewater pH (module §5.3.3)"),
    VariableSpec("pH_H2O", "pH", "-", "-", method_code="H2O", role="describe", lower=3.0, upper=9.5,
                 note="only for the pH(H2O) - pH(CaCl2) proxy offset"),
    VariableSpec("Ca", "calcium_exchangeable", "cmolc/L", "cmolc/dm3", lower=0.0, log_scale=True),
    VariableSpec("Mg", "magnesium_exchangeable", "cmolc/L", "cmolc/dm3", lower=0.0, log_scale=True),
    VariableSpec("K", "potassium_available", "mg/L", "cmolc/dm3", factor=1 / _K_MG_PER_CMOLC,
                 method_code="Mehlich-1", lower=0.0, log_scale=True,
                 note="Mehlich-1 K converted mg/dm3 -> cmolc/dm3 (/391)"),
    VariableSpec("H_Al", "potential_acidity", "cmolc/L", "cmolc/dm3", lower=0.0,
                 note="potential acidity (H+Al), buffered at pH 7"),
    VariableSpec("Al", "aluminum_exchangeable", "cmolc/L", "cmolc/dm3", lower=0.0,
                 note="KCl-exchangeable Al; ~0 on all aa farms"),
    VariableSpec("CEC7", "cation_exchange_capacity_ph7", "cmolc/L", "cmolc/dm3", lower=0.0,
                 log_scale=True, note="CEC at pH 7 (T) as reported by the lab"),
    VariableSpec("OM", "organic_matter", "g/kg", "g/kg", lower=0.0, log_scale=True,
                 note="non-influential under SMEW's current CO2 closure (decision 26)"),
    VariableSpec("sand", "sand_total", "g/kg", "%", factor=0.1, role="texture", lower=0, upper=100),
    VariableSpec("silt", "silt", "g/kg", "%", factor=0.1, role="texture", lower=0, upper=100),
    VariableSpec("clay", "clay", "g/kg", "%", factor=0.1, role="texture", lower=0, upper=100),
)

# Derived per sample (all cmolc/dm3 except BS, %). Na is not measured by ESALQ and is
# left out of the sums; that omission is reported, not hidden (vault note §2.7.3).
DERIVED = {
    "SB": "Ca + Mg + K",                       # sum of bases (Na missing)
    "ECEC": "Ca + Mg + K + Al",                # effective CEC, t
    "CEC7_calc": "Ca + Mg + K + H_Al",         # CEC at pH 7 recomputed, T
    "BS7": "100 * (Ca + Mg + K) / CEC7",       # base saturation on T (lab definition, V%)
}


# pH methods the lab reports, and the name the non-selected one keeps (role "describe").
PH_METHODS = {"CaCl2": "pH_CaCl2", "H2O": "pH_H2O"}


def spec_with_ph(method="CaCl2", spec=DEFAULT_SPEC):
    """The spec with `method` ("CaCl2" or "H2O") as the model pH.

    The selected method becomes the row variable "pH" (bootstrapped with the rest of the
    sample, so pH stays paired with that sample's exchanger); the other is kept, as
    "describe", under PH_METHODS[other] for the H2O - CaCl2 offset. SMEW converts the drawn
    pH to soil-solution pH with biogeochem._PH_TO_SOLUTION[method] (pass the same method
    as run_SMEW's pH_method).
    """
    if method not in PH_METHODS:
        raise ValueError(f"pH method must be one of {sorted(PH_METHODS)}, not {method!r}")
    other = "H2O" if method == "CaCl2" else "CaCl2"
    by_code = {v.method_code: v for v in spec if v.parameter == "pH"}
    if set(by_code) != {"CaCl2", "H2O"}:
        raise ValueError("the spec needs both pH rows (method_code CaCl2 and H2O)")
    sel, oth = by_code[method], by_code[other]
    out = []
    for v in spec:
        if v is sel:
            out.append(replace(v, name="pH", role="row",
                               note=f"pH in {method}; the model pH (solution offset "
                                    f"biogeochem._PH_TO_SOLUTION['{method}'])"))
        elif v is oth:
            out.append(replace(v, name=PH_METHODS[other], role="describe",
                               note="only for the pH(H2O) - pH(CaCl2) offset"))
        else:
            out.append(v)
    return tuple(out)
