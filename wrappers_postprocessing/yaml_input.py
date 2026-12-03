# SPDX-License-Identifier: AGPL-3.0-only
"""Read a SMEW site description from YAML.

The YAML twin of zeroex_input_data_wrapper.read_input_data: it returns the same
input_data dict, so the result goes straight into
zeroex_input_data_wrapper.run_SMEW. A YAML file can also carry run options
(seed, freeze_on, som_model, ...) under `options:`; these are returned
separately and passed to run_SMEW as keyword arguments.

    import yaml_input, zeroex_input_data_wrapper as wp   # wrappers_postprocessing/ on sys.path
    input_data, options = yaml_input.read_input_yaml('Templates/SMEW_input_template.yaml')
    out = wp.run_SMEW('Example', input_data, **options)

See Templates/SMEW_input_template.yaml for the layout and units.
"""

import pathlib

import numpy as np
import yaml

try:
    from .zeroex_input_data_wrapper import soil_texture_classifier
except ImportError:
    # imported as a top-level module (wrappers_postprocessing/ on sys.path)
    from zeroex_input_data_wrapper import soil_texture_classifier

# Sections holding single values; their keys are the input_data keys as such.
_SCALAR_SECTIONS = ("climate", "soil", "feedstock", "plant")


def read_input_yaml(path):
    """Return (input_data, options) from a SMEW YAML site file."""
    path = pathlib.Path(path)
    with open(path, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)

    input_data = {"value_col": cfg.get("site", path.stem)}
    for sec in _SCALAR_SECTIONS:
        for key, val in (cfg.get(sec) or {}).items():
            input_data[key] = np.nan if val is None else val

    # Rain: 12 monthly values each, January .. December (rain_stoc_season rotates
    # them to the month of day1 itself).
    rain = cfg["rain"]
    for key, name in (("lambda_per_day", "lambda_rain"), ("alfa_mm", "alfa_rain")):
        arr = np.asarray(rain[key], dtype=float)
        if arr.shape != (12,):
            raise ValueError(f"rain.{key} needs 12 monthly values (Jan..Dec), got {arr.size}")
        input_data[name] = arr

    # Mineralogy: {mineral name: mass % of the feedstock}; the rest is inert.
    minerals = cfg["mineralogy"]
    input_data["mineral"] = np.array(list(minerals.keys()), dtype=object)
    input_data["rock_f_in"] = np.array(list(minerals.values()), dtype=float) / 100

    # Grain size distribution: diameters [um] and % of mass in each class.
    psd = cfg["grain_size"]
    d = np.asarray(psd["diameter_um"], dtype=float)
    p = np.asarray(psd["percent"], dtype=float)
    if d.shape != p.shape:
        raise ValueError("grain_size.diameter_um and grain_size.percent must have the same length")
    input_data["d_in"] = d * 1e-6  # [m], as read_input_data does
    input_data["psd_perc_in"] = p

    # Texture class, or the USDA class from sand/clay % when it is left empty.
    texture = input_data.get("texture")
    if isinstance(texture, str) and texture.strip():
        input_data["soil"] = texture.strip()
    else:
        input_data["soil"] = soil_texture_classifier(float(input_data["sand"]),
                                                     float(input_data["clay"]))

    options = dict(cfg.get("options") or {})
    return input_data, options
