# SPDX-License-Identifier: AGPL-3.0-only
"""Read results.soil from the Fabric lakehouse SQL endpoint, with a local cache.

Uses `sqlcmd` with the az CLI login (run `az login` first). The data are field data:
the cache goes to Projects/<name>/Field_data/, which is gitignored -- never commit it.
"""
import os
import pathlib
import subprocess

import pandas as pd

HOST = os.environ.get(
    "FABRIC_SQL_HOST",
    "okgdjx2esoee5d2szccd6nh4t4-wteefwzxknhu5ktda2n7r5ymqu.datawarehouse.fabric.microsoft.com")
DB = os.environ.get("FABRIC_DB", "aa")
REPO = pathlib.Path(__file__).resolve().parents[1]
DEFAULT_CACHE = REPO / "Projects" / "Earthstone" / "Field_data" / "results_soil_step1.pkl"

# results.soil was re-built on 2026-11-09 (farm -> farm_id, farm_name -> field_id, lab names in
# lower case). SOURCE_COLUMNS are the table's names; COLUMNS the names used in this package.
SOURCE_COLUMNS = ["farm_id", "field_id", "type", "location_id", "barcode", "sample_type", "parent_barcode",
                  "lat", "lon", "date_collected", "depth_cm", "parameter", "method_code", "value", "unit",
                  "lod", "lab", "report_id", "source"]
COLUMNS = ["farm", "field", "type", "location_id", "barcode", "sample_type", "parent_barcode",
           "lat", "lon", "date_collected", "depth_cm", "parameter", "method_code", "value", "unit",
           "lod", "lab", "report_id", "source"]
NUMERIC = ["lat", "lon", "value"]


def _sqlcmd(sql):
    r = subprocess.run(
        ["sqlcmd", "-S", HOST, "-d", DB, "--authentication-method", "ActiveDirectoryAzCli", "-C",
         "-s", "\t", "-y", "0", "-W", "-h", "-1", "-Q", "SET NOCOUNT ON; " + sql],
        capture_output=True, text=True)
    if r.returncode != 0 or "AADSTS" in r.stdout + r.stderr:
        raise RuntimeError("sqlcmd failed (token expired? run `az login`): "
                           + (r.stdout + r.stderr)[:500])
    return r.stdout.split("\n")


def _parse(lines, ncol):
    # Values can contain embedded newlines; glue continuation lines until a row is complete.
    rows, buf = [], ""
    for line in lines:
        if not buf and not line.strip():
            continue
        buf = line if not buf else buf + " " + line
        if len(buf.split("\t")) >= ncol:
            parts = buf.split("\t")
            if len(parts) == ncol:
                rows.append(parts)
            buf = ""
    return rows


def load_results_soil(labs=("ESALQ", "ALS"), parameters=None, cache=DEFAULT_CACHE, refresh=False):
    """Long table of results.soil rows needed for Step 1.

    parameters=None loads every parameter of DEFAULT_SPEC plus ALS `carbon_organic`
    (for the organic-matter to organic-carbon factor). Returns one row per measurement.
    """
    cache = pathlib.Path(cache)
    if cache.exists() and not refresh:
        return pd.read_pickle(cache)
    if parameters is None:
        from uncertainty.spec import DEFAULT_SPEC
        parameters = sorted({v.parameter for v in DEFAULT_SPEC} | {"carbon_organic"})
    in_list = lambda xs: ", ".join("'" + x.replace("'", "''") + "'" for x in xs)  # noqa: E731
    where = f"parameter IN ({in_list(parameters)})"
    if labs:
        where += f" AND UPPER(lab) IN ({in_list([x.upper() for x in labs])})"
    sel = ", ".join(f"ISNULL(CAST([{c}] AS varchar(400)), 'NULL')" for c in SOURCE_COLUMNS)
    rows = _parse(_sqlcmd(f"SELECT {sel} FROM results.soil WHERE {where}"), len(COLUMNS))
    expected = int(_sqlcmd(f"SELECT COUNT(*) FROM results.soil WHERE {where}")[0].strip())
    if len(rows) != expected:
        raise RuntimeError(f"parsed {len(rows)} rows but COUNT(*) is {expected}")
    df = pd.DataFrame(rows, columns=COLUMNS).replace("NULL", pd.NA)
    for c in NUMERIC:
        df[c] = pd.to_numeric(df[c])
    df["date_collected"] = pd.to_datetime(df["date_collected"])
    df["lod"] = df["lod"].map({"1": True, "0": False, "True": True, "False": False})
    df["lab"] = df["lab"].str.upper()
    names = dict(r.split("\t") for r in _sqlcmd(
        "SELECT field_id, field_name FROM dictionaries.fields") if r.count("\t") == 1)
    df["field_name"] = df["field"].map(names)
    cache.parent.mkdir(parents=True, exist_ok=True)
    df.to_pickle(cache)
    return df


# ------------------------------------------------------------------------------------------------
# Weather: schema awn (Ambient Weather Network stations, one per farm). results.weather is a
# long-format copy of awn.observations; the wide table is read here because it is ~15x smaller.
# observation_time is UTC; the stations' local time is UTC-3 (America/Sao_Paulo, no DST since 2019).

AWN_DEFAULT_CACHE = REPO / "Projects" / "Earthstone" / "Field_data" / "awn_observations.pkl"
AWN_COLUMNS = ["mac_address", "observation_time", "temp_c", "humidity", "solarradiation",
               "windspeed_ms", "totalrain_mm", "dailyrain_mm"]


def load_awn_devices():
    """awn.devices: one row per station (farm_code, mac_address, lat/lon, elevation)."""
    cols = ["mac_address", "device_name", "farm_code", "farm_name", "latitude", "longitude",
            "elevation_m", "municipality", "date_created"]
    sel = ", ".join(f"ISNULL(CAST([{c}] AS varchar(200)), 'NULL')" for c in cols)
    rows = _parse(_sqlcmd(f"SELECT {sel} FROM awn.devices"), len(cols))
    df = pd.DataFrame(rows, columns=cols).replace("NULL", pd.NA)
    for c in ("latitude", "longitude", "elevation_m"):
        df[c] = pd.to_numeric(df[c])
    return df


def load_awn(cache=AWN_DEFAULT_CACHE, refresh=False):
    """All 5-min records of every awn station (the columns SMEW forcing needs), cached.

    Returns (obs, devices). obs has observation_time in UTC and a farm_code column.
    """
    cache = pathlib.Path(cache)
    if cache.exists() and not refresh:
        return pd.read_pickle(cache)
    devices = load_awn_devices()
    sel = ", ".join(f"ISNULL(CAST([{c}] AS varchar(40)), 'NULL')" for c in AWN_COLUMNS)
    rows = _parse(_sqlcmd(f"SELECT {sel} FROM awn.observations"), len(AWN_COLUMNS))
    expected = int(_sqlcmd("SELECT COUNT(*) FROM awn.observations")[0].strip())
    if len(rows) != expected:
        raise RuntimeError(f"parsed {len(rows)} rows but COUNT(*) is {expected}")
    obs = pd.DataFrame(rows, columns=AWN_COLUMNS).replace("NULL", pd.NA)
    obs["observation_time"] = pd.to_datetime(obs["observation_time"])
    for c in AWN_COLUMNS[2:]:
        obs[c] = pd.to_numeric(obs[c])
    obs["farm_code"] = obs["mac_address"].map(dict(zip(devices.mac_address, devices.farm_code)))
    obs = obs.sort_values(["farm_code", "observation_time"]).reset_index(drop=True)
    cache.parent.mkdir(parents=True, exist_ok=True)
    pd.to_pickle((obs, devices), cache)
    return obs, devices
