# SPDX-License-Identifier: AGPL-3.0-only
"""Uncertainty framework for model-based ERW quantification (Isometric module v1.0).

Step 1 of the Monte Carlo wrapper: describe each measured input, its spatial spread and
its analytical error, and produce the parameter space the sensitivity analysis and the
Monte Carlo draw from. The plan lives in the ERW vault, "RTM - Models/Monte Carlo - RTM.md".

    from uncertainty import InputUncertainty, load_results_soil
    df = load_results_soil()                 # Fabric lakehouse "aa", results.soil (cached)
    iu = InputUncertainty(df)                # baseline = earliest campaign per farm x type
    iu.describe(); iu.rarefaction(); iu.morans_i(); iu.to_space("parameter_space.yaml")
"""
from uncertainty.spec import VariableSpec, DEFAULT_SPEC
from uncertainty.io_fabric import load_results_soil, load_awn
from uncertainty.climate import ClimateForcing, ClimateRanges
from uncertainty.gridded import chirps_daily, chirps_monthly
from uncertainty.input_stats import InputUncertainty
from uncertainty.bootstrap import HierarchicalBootstrap
from uncertainty.porewater import load_results_porewater, ControlPorewater, co2_from_alkalinity
from uncertainty.initial_state import smew_initial_state, farm_co2
from uncertainty.spec import spec_with_ph

__all__ = ["VariableSpec", "DEFAULT_SPEC", "load_results_soil", "InputUncertainty", "HierarchicalBootstrap",
           "load_awn", "ClimateForcing", "ClimateRanges", "chirps_daily", "chirps_monthly",
           "load_results_porewater", "ControlPorewater", "co2_from_alkalinity", "smew_initial_state", "farm_co2",
           "spec_with_ph"]
