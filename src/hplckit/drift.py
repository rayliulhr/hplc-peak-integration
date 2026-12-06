"""Retention-time drift and replicate precision across a batch of runs.

Peaks are matched to a reference run in two passes: first the largest peak of
each run gives a global shift, then every peak is matched to the nearest
reference peak (after that shift) within ``tol`` minutes, one-to-one.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .suitability import percent_rsd


@dataclass
class DriftResult:
    table: pd.DataFrame  # one row per run × reference peak
    summary: pd.DataFrame  # one row per reference peak
    per_run: pd.DataFrame  # one row per run: median shift vs reference
    slope_per_injection: float  # min / injection, from the main peak
    reference: int


def match(ref_rts: np.ndarray, rts: np.ndarray, tol: float, shift: float = 0.0) -> list[int]:
    """For each ref peak, the index of the matched peak in ``rts`` or -1."""
    pairs = []
    for i, r in enumerate(ref_rts):
        for j, x in enumerate(rts):
            d = abs(x - shift - r)
            if d <= tol:
                pairs.append((d, i, j))
    pairs.sort()
    out = [-1] * len(ref_rts)
    used = set()
    for d, i, j in pairs:
        if out[i] == -1 and j not in used:
            out[i] = j
            used.add(j)
    return out


def rt_drift(runs, reference: int = 0, tol: float = 0.15) -> DriftResult:
    """``runs`` is a list of RunResult (see pipeline)."""
    ref = runs[reference]
    ref_rts = np.array([p.rt for p in ref.peaks])
    ref_main = ref.main_index
    rows = []
    for k, run in enumerate(runs):
        rts = np.array([p.rt for p in run.peaks])
        shift = run.peaks[run.main_index].rt - ref_rts[ref_main] if run.peaks else 0.0
        idx = match(ref_rts, rts, tol, shift)
        for i, j in enumerate(idx):
            rows.append(
                {
                    "run": k,
                    "name": run.chrom.name,
                    "ref_peak": i,
                    "ref_rt": ref_rts[i],
                    "rt": run.peaks[j].rt if j >= 0 else np.nan,
                    "delta_rt": run.peaks[j].rt - ref_rts[i] if j >= 0 else np.nan,
                    "area": run.peaks[j].area if j >= 0 else np.nan,
                    "area_pct": run.peaks[j].area_pct if j >= 0 else np.nan,
                }
            )
    table = pd.DataFrame(rows)
    summ = []
    for i, g in table.groupby("ref_peak"):
        summ.append(
            {
                "ref_peak": i,
                "ref_rt": g["ref_rt"].iloc[0],
                "found_in": int(g["rt"].notna().sum()),
                "rt_mean": g["rt"].mean(),
                "rt_sd": g["rt"].std(ddof=1),
                "rt_rsd_pct": percent_rsd(g["rt"]),
                "rt_range": g["rt"].max() - g["rt"].min(),
                "area_mean": g["area"].mean(),
                "area_rsd_pct": percent_rsd(g["area"]),
            }
        )
    summary = pd.DataFrame(summ)
    per_run = table.groupby("run").agg(name=("name", "first"), median_shift=("delta_rt", "median")).reset_index()
    main_rows = table[table["ref_peak"] == ref_main].dropna(subset=["rt"])
    slope = float(np.polyfit(main_rows["run"], main_rows["rt"], 1)[0]) if len(main_rows) >= 2 else float("nan")
    return DriftResult(table, summary, per_run, slope, reference)
