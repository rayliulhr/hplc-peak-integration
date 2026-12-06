"""System suitability metrics (USP <621> / Ph. Eur. 2.2.46 style formulas).

All widths are measured on a baseline-corrected peak profile by linear
interpolation of the crossing points at a fraction of the apex height.

* plate count      N  = 5.54 (tR / W0.5)^2
* tailing factor   T  = W0.05 / (2 f), f = front half-width at 5 % height
* asymmetry        As = b / a at 10 % height
* resolution       Rs = 1.18 (t2 − t1) / (W0.5,1 + W0.5,2)
* retention factor k  = (tR − t0) / t0 (only when the void time t0 is given)

Acceptance limits are method-specific. The defaults in ``SSTCriteria`` are
common starting values, not regulatory requirements.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class SSTCriteria:
    min_plates: float = 2000.0
    max_tailing: float = 2.0
    min_resolution: float = 2.0
    max_rsd_area: float = 2.0  # % over replicate injections
    max_rsd_rt: float = 1.0  # %


def _apex(t: np.ndarray, y: np.ndarray) -> tuple[int, float, float]:
    a = int(np.argmax(y))
    if 0 < a < len(y) - 1:
        y0, y1, y2 = y[a - 1], y[a], y[a + 1]
        den = y0 - 2 * y1 + y2
        if den < 0:
            d = 0.5 * (y0 - y2) / den
            dt = t[a + 1] - t[a] if d > 0 else t[a] - t[a - 1]
            return a, float(t[a] + d * dt), float(y1 - 0.25 * (y0 - y2) * d)
    return a, float(t[a]), float(y[a])


def crossings(t: np.ndarray, y: np.ndarray, frac: float) -> tuple[float, float]:
    """Left and right times where the profile crosses ``frac`` × apex height."""
    t = np.asarray(t, float)
    y = np.asarray(y, float)
    a, _, h = _apex(t, y)
    level = frac * h
    i = a
    while i > 0 and y[i] > level:
        i -= 1
    if y[i] > level:
        left = np.nan
    else:
        left = t[i] + (level - y[i]) * (t[i + 1] - t[i]) / (y[i + 1] - y[i])
    j = a
    while j < len(y) - 1 and y[j] > level:
        j += 1
    if y[j] > level:
        right = np.nan
    else:
        right = t[j - 1] + (y[j - 1] - level) * (t[j] - t[j - 1]) / (y[j - 1] - y[j])
    return float(left), float(right)


def peak_shape(t: np.ndarray, y: np.ndarray, t0: float | None = None) -> dict:
    """Apex, widths, plates, tailing and asymmetry of one peak profile."""
    _, tr, h = _apex(np.asarray(t, float), np.asarray(y, float))
    l50, r50 = crossings(t, y, 0.5)
    l10, r10 = crossings(t, y, 0.10)
    l05, r05 = crossings(t, y, 0.05)
    w50 = r50 - l50
    w05 = r05 - l05
    out = {
        "rt": tr,
        "height": h,
        "w50": w50,
        "w05": w05,
        "plates": 5.54 * (tr / w50) ** 2 if np.isfinite(w50) and w50 > 0 else np.nan,
        "tailing": w05 / (2.0 * (tr - l05)) if np.isfinite(w05) and tr > l05 else np.nan,
        "asymmetry": (r10 - tr) / (tr - l10) if np.isfinite(r10 - l10) and tr > l10 else np.nan,
    }
    if t0:
        out["k"] = (tr - t0) / t0
    return out


def resolution(rt1: float, w50_1: float, rt2: float, w50_2: float) -> float:
    """Half-height resolution between two peaks."""
    den = w50_1 + w50_2
    if not np.isfinite(den) or den <= 0:
        return float("nan")
    return float(1.18 * abs(rt2 - rt1) / den)


def percent_rsd(x) -> float:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if x.size < 2 or np.mean(x) == 0:
        return float("nan")
    return float(100.0 * np.std(x, ddof=1) / abs(np.mean(x)))
