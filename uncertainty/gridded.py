# SPDX-License-Identifier: AGPL-3.0-only
"""Daily CHIRPS v3 rainfall at a point, as a gap-filling donor for ClimateForcing.

CHIRPS (Climate Hazards Center InfraRed Precipitation with Station data, UCSB) v3.0 blends
satellite rainfall with station data at 0.05 deg (~5.5 km) resolution. It is fundamentally a
pentadal (5-day) and monthly product: the daily values distribute each pentad total over its
days using NASA IMERG ("sat") or ERA5 ("rnl") timing (CHC daily readme). So CHIRPS is a good
donor for amounts over a few days to a month and a weaker one for the timing of single
storms. Days are UTC calendar days.

Only public, global files are read, with HTTP byte-range requests: the TIFF header and the
one internal tile that holds the requested pixel. No coordinates are sent to the server.
Values are cached per station under Projects/<project>/Field_data/ (gitignored).

    from uncertainty.gridded import chirps_daily
    df = chirps_daily({"FG": (-17.96, -50.93)}, "2024-09-01", "2026-09-30", cache=path)  # mm/d
"""
from __future__ import annotations

import pathlib
import struct
import time
import urllib.error
import urllib.request
import zlib

import numpy as np
import pandas as pd

BASE = "https://data.chc.ucsb.edu/products/CHIRPS/v3.0/daily"
USER_AGENT = "smew-uncertainty/1.0 (research use)"
_TYPES = {1: ("B", 1), 2: ("s", 1), 3: ("H", 2), 4: ("I", 4), 5: ("II", 8), 6: ("b", 1),
          7: ("B", 1), 8: ("h", 2), 9: ("i", 4), 11: ("f", 4), 12: ("d", 8), 16: ("Q", 8)}


def _get(url, start=None, end=None, retries=6, pause=1.0):
    """GET (optionally a byte range) with polite pacing and back-off on HTTP 429/5xx."""
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    if start is not None:
        req.add_header("Range", f"bytes={start}-{end}")
    for k in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                data = r.read()
            time.sleep(pause)
            return data
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            if e.code in (429, 500, 502, 503, 504):
                time.sleep(20 * (k + 1))
                continue
            raise
        except urllib.error.URLError:
            time.sleep(min(30 * 2 ** k, 600))
    raise RuntimeError(f"gave up on {url}")


def _parse_ifd(b, valid=None):
    """First IFD of a (Big)TIFF held in bytes b. Returns {tag: value or ('@', offset, type, count)}.

    valid(p, n) says whether bytes p..p+n of b were actually fetched (b may be a sparse buffer
    holding only the file head and the IFD block); values outside are returned as '@' refs."""
    valid = valid or (lambda p_, n_: p_ + n_ <= len(b))
    bo = "<" if b[:2] == b"II" else ">"
    magic = struct.unpack(bo + "H", b[2:4])[0]
    big = magic == 43
    if magic not in (42, 43):
        raise ValueError("not a TIFF")
    if big:
        off = struct.unpack(bo + "Q", b[8:16])[0]
        n = struct.unpack(bo + "Q", b[off:off + 8])[0]; hdr, ent, vlen = 8, 20, 8
    else:
        off = struct.unpack(bo + "I", b[4:8])[0]
        n = struct.unpack(bo + "H", b[off:off + 2])[0]; hdr, ent, vlen = 2, 12, 4
    tags = {}
    for i in range(n):
        e = b[off + hdr + ent * i: off + hdr + ent * (i + 1)]
        if big:
            tag, typ, cnt = struct.unpack(bo + "HHQ", e[:12]); val = e[12:20]
        else:
            tag, typ, cnt = struct.unpack(bo + "HHI", e[:8]); val = e[8:12]
        fmt, size = _TYPES[typ]
        nbytes = size * cnt
        if nbytes <= vlen:
            raw = val[:nbytes]
        else:
            p = struct.unpack(bo + ("Q" if big else "I"), val)[0]
            if not valid(p, nbytes):
                tags[tag] = ("@", p, typ, cnt)
                continue
            raw = b[p:p + nbytes]
        tags[tag] = raw if typ == 2 else struct.unpack(bo + fmt * cnt, raw)
    return bo, tags


def _lzw_decode(data):
    """TIFF-flavour LZW (MSB first, early change)."""
    out = bytearray(); table = [bytes([i]) for i in range(256)] + [b"", b""]
    bitpos, nbits, prev = 0, 9, None
    total = len(data) * 8
    while bitpos + nbits <= total:
        byte = bitpos >> 3
        chunk = int.from_bytes(data[byte:byte + 3].ljust(3, b"\0"), "big")
        code = (chunk >> (24 - (bitpos & 7) - nbits)) & ((1 << nbits) - 1)
        bitpos += nbits
        if code == 256:
            table = table[:258]; nbits = 9; prev = None; continue
        if code == 257:
            break
        if prev is None:
            entry = table[code]
        elif code < len(table):
            entry = table[code]; table.append(prev + entry[:1])
        else:
            entry = prev + prev[:1]; table.append(entry)
        out += entry; prev = entry
        if len(table) + 1 >= (1 << nbits) and nbits < 12:
            nbits += 1
    return bytes(out)


class _Cog:
    """Point reader for one (cloud-optimised or tiled/stripped) single-band GeoTIFF over HTTP."""

    def __init__(self, url, head_bytes=65536, pause=3.0):
        self.pause = pause
        b = _get(url, 0, head_bytes - 1, pause=pause)
        if b is None:
            raise FileNotFoundError(url)
        self.url = url
        bo = "<" if b[:2] == b"II" else ">"
        big = struct.unpack(bo + "H", b[2:4])[0] == 43
        off = struct.unpack(bo + ("Q" if big else "I"), b[8:16] if big else b[4:8])[0]
        if off + 16 > len(b):
            # IFD at the end of a plain (non-cloud-optimised) TIFF: fetch only that block and
            # place it in a sparse buffer, never the whole file
            blk = _get(url, off, off + 65535, pause=pause)
            buf = bytearray(off + len(blk)); buf[:len(b)] = b; buf[off:] = blk
            head_n = len(b)
            valid = lambda p_, n_: p_ + n_ <= head_n or (p_ >= off and p_ + n_ <= off + len(blk))  # noqa: E731
            self.bo, t = _parse_ifd(bytes(buf), valid)
        else:
            self.bo, t = _parse_ifd(b)
        self.head = b
        self.W, self.H = t[256][0], t[257][0]
        self.comp = t.get(259, (1,))[0]
        self.pred = t.get(317, (1,))[0]
        self.fmt = t.get(339, (1,))[0]               # 1 uint, 2 int, 3 float
        self.bits = t[258][0]
        scale, tie = t[33550], t[33922]              # ModelPixelScale, ModelTiepoint
        self.dx, self.dy = scale[0], scale[1]
        self.x0, self.y0 = tie[3], tie[4]            # upper-left corner (pixel-is-area)
        self.nodata = float(t[42113].decode().strip("\0")) if 42113 in t else None
        self.tiled = 322 in t
        if self.tiled:
            self.tw, self.th = t[322][0], t[323][0]
            self.offs, self.cnts = self._arr(t[324]), self._arr(t[325])
        else:
            self.tw, self.th = self.W, t.get(278, (self.H,))[0]
            self.offs, self.cnts = self._arr(t[273]), self._arr(t[279])

    def _arr(self, v):
        if v[0] != "@":
            return v
        _, p, typ, cnt = v
        fmt, size = _TYPES[typ]
        raw = _get(self.url, p, p + size * cnt - 1, pause=self.pause)
        return struct.unpack(self.bo + fmt * cnt, raw)

    def values(self, points):
        """{name: (lat, lon)} -> {name: value [mm]}; one range request per tile touched."""
        loc = {}
        for name, (lat, lon) in points.items():
            col = int((lon - self.x0) / self.dx); row = int((self.y0 - lat) / self.dy)
            if not (0 <= col < self.W and 0 <= row < self.H):
                raise ValueError(f"{name} outside the grid")
            tpr = -(-self.W // self.tw) if self.tiled else 1
            k = (row // self.th) * tpr + (col // self.tw if self.tiled else 0)
            loc[name] = (k, row % self.th, col % self.tw)
        out = {}
        for k in sorted({v[0] for v in loc.values()}):
            tile = self._tile(k)
            for name, (kk, r, c) in loc.items():
                if kk == k:
                    v = float(tile[r, c])
                    out[name] = np.nan if (self.nodata is not None and v == self.nodata) or v < -1 else v
        return out

    def _tile(self, k):
        raw = _get(self.url, self.offs[k], self.offs[k] + self.cnts[k] - 1, pause=self.pause)
        if self.comp == 8 or self.comp == 32946:
            raw = zlib.decompress(raw)
        elif self.comp == 5:
            raw = _lzw_decode(raw)
        elif self.comp != 1:
            raise NotImplementedError(f"TIFF compression {self.comp}")
        dt = {(3, 32): "f4", (3, 64): "f8", (1, 16): "u2", (2, 16): "i2", (2, 32): "i4"}[(self.fmt, self.bits)]
        nb = self.bits // 8
        if self.pred == 3:                           # floating-point predictor
            a = np.frombuffer(raw, np.uint8)[:self.th * self.tw * nb].reshape(self.th, self.tw * nb)
            a = np.cumsum(a, axis=1, dtype=np.uint8)
            a = a.reshape(self.th, nb, self.tw).transpose(0, 2, 1)
            return np.ascontiguousarray(a).view(">" + dt).reshape(self.th, self.tw)
        tile = np.frombuffer(raw[:self.th * self.tw * nb], self.bo + dt).reshape(self.th, self.tw)
        if self.pred == 2:
            tile = np.cumsum(tile, axis=1, dtype=tile.dtype)
        return tile


def _url(day, product):
    y = day.year; ds = day.strftime("%Y.%m.%d")
    return [f"{BASE}/final/{product}/cogs/{y}/chirps-v3.0.{product}.{ds}.cog",
            f"{BASE}/final/{product}/{y}/chirps-v3.0.{product}.{ds}.tif",
            f"{BASE}/prelim/{product}/{y}/chirps-v3.0.prelim.{ds}.tif"]


def chirps_daily(points, start, end, product="sat", cache=None, verbose=True, pause=3.0):
    """Daily CHIRPS v3 rain [mm] at named points for start..end (UTC days).

    points : {name: (lat, lon)}, e.g. the four farm stations; they share one 25.6-degree tile,
        so each day costs two small range requests (header + tile), paced `pause` s apart
        (the server answers HTTP 429 to fast clients).
    cache : csv with one column per point plus `version`; re-running only downloads the
        missing days and replaces 'prelim' days once their final file exists.
    Returns a DataFrame indexed by day: one column per point and `version` (final/prelim).
    Days not yet published are absent.
    """
    days = pd.date_range(start, end, freq="D")
    names = list(points)
    have = pd.DataFrame(columns=names + ["version"])
    if cache is not None and pathlib.Path(cache).exists():
        have = pd.read_csv(cache, index_col=0, parse_dates=True)
    todo = [d for d in days if d not in have.index or have.loc[d, "version"] == "prelim"
            or have.loc[d, names].isna().any()]
    rows = {}

    def flush():
        nonlocal have, rows
        if not rows:
            return
        new = pd.DataFrame.from_dict(rows, orient="index")
        have = pd.concat([have.drop(index=new.index, errors="ignore"), new]).sort_index()
        if cache is not None:
            pathlib.Path(cache).parent.mkdir(parents=True, exist_ok=True)
            have.to_csv(cache)
        rows = {}

    for i, d in enumerate(todo):
        for url in _url(d, product):
            try:
                vals = _Cog(url, pause=pause).values(points)
            except FileNotFoundError:
                continue
            rows[d] = {**vals, "version": "prelim" if "/prelim/" in url else "final"}
            break
        if verbose and (i % 25 == 0 or i == len(todo) - 1):
            print(f"chirps {d.date()} ({i + 1}/{len(todo)})", flush=True)
        if i % 25 == 0:
            flush()
    flush()
    return have.reindex(have.index.intersection(days))


def chirps_monthly(points, start, end, region="latam", cache=None, verbose=True, pause=3.0):
    """Monthly CHIRPS v3 rain [mm/month] at named points, months start..end (e.g. "2024-09").

    The monthly product is CHIRPS' native, station-blended one (the daily values are a
    disaggregation of it), and a month costs two small range requests instead of ~60 for
    the daily files. Same `points`, `cache` and pacing conventions as chirps_daily.
    Returns a DataFrame indexed by the first day of each month.
    """
    months = pd.date_range(pd.Timestamp(start).to_period("M").to_timestamp(),
                           pd.Timestamp(end).to_period("M").to_timestamp(), freq="MS")
    names = list(points)
    have = pd.DataFrame(columns=names)
    if cache is not None and pathlib.Path(cache).exists():
        have = pd.read_csv(cache, index_col=0, parse_dates=True)
    todo = [m for m in months if m not in have.index or have.loc[m, names].isna().any()]
    rows = {}
    for i, m in enumerate(todo):
        url = f"{BASE.rsplit('/', 1)[0]}/monthly/{region}/tifs/chirps-v3.0.{m.year}.{m.month:02d}.tif"
        try:
            rows[m] = _Cog(url, pause=pause).values(points)
        except FileNotFoundError:
            if verbose:
                print(f"chirps monthly {m:%Y-%m} not published")
            continue
        if verbose:
            print(f"chirps monthly {m:%Y-%m} ({i + 1}/{len(todo)})", flush=True)
        if cache is not None:                         # save after every month (slow server)
            new = pd.DataFrame.from_dict(rows, orient="index")
            have = pd.concat([have.drop(index=new.index, errors="ignore"), new]).sort_index()
            pathlib.Path(cache).parent.mkdir(parents=True, exist_ok=True)
            have.to_csv(cache)
            rows = {}
    if rows:
        new = pd.DataFrame.from_dict(rows, orient="index")
        have = pd.concat([have.drop(index=new.index, errors="ignore"), new]).sort_index()
        if cache is not None:
            pathlib.Path(cache).parent.mkdir(parents=True, exist_ok=True)
            have.to_csv(cache)
    return have.reindex(have.index.intersection(months))
