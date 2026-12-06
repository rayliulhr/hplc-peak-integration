"""Reading and writing chromatogram CSV exports.

Chromatography data systems export a time/signal trace in slightly different
layouts: some write metadata lines first ("Sample Name,Lot 12" or "# Injection: 3"),
some use semicolons or tabs, some write time in seconds. ``read_chromatogram``
handles the common cases:

* comment lines starting with ``#`` and ``key,value`` metadata lines before the
  data block are collected into ``Chromatogram.metadata``;
* the header row (if any) directly above the first numeric row names the columns;
* the delimiter is guessed from the first numeric row (``,`` ``;`` or tab);
* the time and signal columns are picked by name, or given explicitly.

It does not read vendor binary formats; export to CSV/text first.
"""

from __future__ import annotations

import io as _io
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

TIME_KEYS = ("time", "rt", "retention", "min", "sec")
SIGNAL_KEYS = ("signal", "absorb", "mau", "au", "intensity", "response", "uv", "dad", "value")


@dataclass
class Chromatogram:
    """A single detector trace. ``time`` is in minutes."""

    time: np.ndarray
    signal: np.ndarray
    name: str = ""
    metadata: dict = field(default_factory=dict)

    def __post_init__(self):
        self.time = np.asarray(self.time, dtype=float)
        self.signal = np.asarray(self.signal, dtype=float)
        if self.time.shape != self.signal.shape or self.time.ndim != 1:
            raise ValueError("time and signal must be 1-D arrays of equal length")
        if len(self.time) < 10:
            raise ValueError("chromatogram has fewer than 10 points")
        if np.any(np.diff(self.time) <= 0):
            raise ValueError("time must be strictly increasing")

    @property
    def dt(self) -> float:
        return float(np.median(np.diff(self.time)))

    @property
    def is_synthetic(self) -> bool:
        text = " ".join(f"{k} {v}" for k, v in self.metadata.items()).lower()
        return "synthetic" in text or "simulated" in text


def _is_number(s: str) -> bool:
    s = s.strip().replace(",", ".")
    try:
        float(s)
        return True
    except ValueError:
        return False


def _split(line: str, delim: str) -> list[str]:
    return [c.strip().strip('"') for c in line.rstrip("\r\n").split(delim)]


def _guess_delimiter(line: str) -> str:
    counts = {d: line.count(d) for d in (";", "\t", ",")}
    # Prefer ; or tab when present: they allow a decimal comma.
    for d in (";", "\t"):
        if counts[d] > 0:
            return d
    return ","


def _pick_column(names: list[str], keys: tuple[str, ...], exclude: set[int]) -> int | None:
    for key in keys:
        for i, n in enumerate(names):
            if i not in exclude and key in n.lower():
                return i
    return None


def read_chromatogram(
    path: str | Path,
    time_col: str | int | None = None,
    signal_col: str | int | None = None,
    time_unit: str | None = None,
    name: str | None = None,
) -> Chromatogram:
    """Read a time/signal CSV export.

    Parameters
    ----------
    time_col, signal_col
        Column name or 0-based index. Guessed from the header when omitted.
    time_unit
        ``"min"`` or ``"s"``. When omitted, a header containing ``(s)``, ``sec``
        or ``second`` is read as seconds; everything else as minutes.
    """
    path = Path(path)
    lines = path.read_text(encoding="utf-8-sig", errors="replace").splitlines()

    first_data = None
    delim = ","
    for i, line in enumerate(lines):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        d = _guess_delimiter(line)
        cells = [c for c in _split(line, d) if c != ""]
        if len(cells) >= 2 and sum(_is_number(c) for c in cells) >= 2:
            first_data, delim = i, d
            break
    if first_data is None:
        raise ValueError(f"{path}: no numeric data rows found")

    header = None
    meta: dict[str, str] = {}
    pre = lines[:first_data]
    # Header = last non-comment, non-empty line before the data with >= 2 cells.
    hdr_idx = None
    for j in range(len(pre) - 1, -1, -1):
        s = pre[j].strip()
        if not s or s.startswith("#"):
            continue
        cells = _split(pre[j], delim)
        if len(cells) >= 2:
            header, hdr_idx = cells, j
        break
    for j, line in enumerate(pre):
        s = line.strip()
        if not s or j == hdr_idx:
            continue
        s = s.lstrip("#").strip()
        m = re.match(r"^([^:=,;\t]+)[:=,;\t]\s*(.*)$", s)
        if m:
            meta[m.group(1).strip()] = m.group(2).strip().strip('"')
        elif s:
            meta.setdefault("comment", "")
            meta["comment"] = (meta["comment"] + " " + s).strip()

    body = "\n".join(l for l in lines[first_data:] if l.strip() and not l.lstrip().startswith("#"))
    decimal = "," if delim in (";", "\t") and re.search(r"\d,\d", body) else "."
    df = pd.read_csv(_io.StringIO(body), sep=delim, header=None, decimal=decimal, engine="python")
    df = df.dropna(axis=1, how="all")
    names = list(header[: df.shape[1]]) if header else [f"col{i}" for i in range(df.shape[1])]
    names += [f"col{i}" for i in range(len(names), df.shape[1])]
    df.columns = names

    def resolve(col, keys, exclude, default):
        if isinstance(col, int):
            return col
        if isinstance(col, str):
            if col not in names:
                raise KeyError(f"column {col!r} not in {names}")
            return names.index(col)
        found = _pick_column(names, keys, exclude) if header else None
        return default if found is None else found

    ti = resolve(time_col, TIME_KEYS, set(), 0)
    si = resolve(signal_col, SIGNAL_KEYS, {ti}, 1 if ti == 0 else 0)
    t = pd.to_numeric(df.iloc[:, ti], errors="coerce").to_numpy(float)
    y = pd.to_numeric(df.iloc[:, si], errors="coerce").to_numpy(float)
    ok = np.isfinite(t) & np.isfinite(y)
    t, y = t[ok], y[ok]
    order = np.argsort(t, kind="stable")
    t, y = t[order], y[order]
    keep = np.concatenate([[True], np.diff(t) > 0])
    t, y = t[keep], y[keep]

    if time_unit is None:
        tname = names[ti].lower()
        time_unit = "s" if re.search(r"\(s\)|\bs\b|sec", tname) else "min"
    if time_unit == "s":
        t = t / 60.0
    elif time_unit != "min":
        raise ValueError("time_unit must be 'min' or 's'")

    meta.setdefault("source_file", path.name)
    meta["time_column"] = names[ti]
    meta["signal_column"] = names[si]
    return Chromatogram(t, y, name=name or meta.get("Sample Name", path.stem), metadata=meta)


def write_chromatogram(chrom: Chromatogram, path: str | Path, signal_name: str = "Signal (mAU)") -> None:
    """Write a CSV with ``# key: value`` metadata lines and a two-column body."""
    path = Path(path)
    with path.open("w", encoding="utf-8") as fh:
        for k, v in chrom.metadata.items():
            if k in ("source_file", "time_column", "signal_column"):
                continue
            fh.write(f"# {k}: {v}\n")
        fh.write(f"Time (min),{signal_name}\n")
        for ti, yi in zip(chrom.time, chrom.signal):
            fh.write(f"{ti:.5f},{yi:.5f}\n")
