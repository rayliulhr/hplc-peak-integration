"""Peak detection, boundaries and trapezoid integration on a baseline-corrected trace."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.signal import find_peaks, savgol_filter


@dataclass
class Peak:
    apex_idx: int
    rt: float
    height: float
    start_idx: int
    end_idx: int
    start: float
    end: float
    area: float
    group: int
    method: str = "baseline"  # baseline | drop | fit-gaussian | fit-emg
    snr: float = np.nan
    area_pct: float = np.nan
    shape: dict = field(default_factory=dict)
    params: dict = field(default_factory=dict)

    def as_row(self) -> dict:
        row = {
            "rt": self.rt,
            "start": self.start,
            "end": self.end,
            "height": self.height,
            "area": self.area,
            "area_pct": self.area_pct,
            "snr": self.snr,
            "method": self.method,
            "group": self.group,
        }
        for k in ("w50", "plates", "tailing", "asymmetry", "resolution", "k"):
            if k in self.shape:
                row[k] = self.shape[k]
        return row


def smooth(y: np.ndarray, window: int = 7) -> np.ndarray:
    window = max(5, window | 1)
    if len(y) <= window:
        return np.asarray(y, float)
    return savgol_filter(y, window, 2)


def detect_peaks(
    t: np.ndarray,
    y: np.ndarray,
    noise: float,
    min_snr: float = 10.0,
    min_width_pts: int = 3,
    boundary_k: float = 3.0,
    smooth_window: int = 7,
) -> list[Peak]:
    """Find peaks and their integration limits.

    * Apexes: ``scipy.signal.find_peaks`` on a Savitzky-Golay smoothed copy, with
      prominence ≥ ``min_snr`` × noise SD (so S/N here is height over noise SD).
    * Limits: walk out from each apex until the smoothed signal falls below
      ``boundary_k`` × noise SD, but never past the valley shared with a
      neighbour. If the valley stays above that level the two peaks are not
      baseline-resolved: they share a ``group`` and are split by a
      perpendicular drop at the valley (and may later be deconvolved).
    """
    t = np.asarray(t, float)
    y = np.asarray(y, float)
    ys = smooth(y, smooth_window)
    floor = 1e-4 * float(np.max(np.abs(ys))) if ys.size else 0.0
    prom = max(min_snr * noise, floor)
    idx, _ = find_peaks(ys, prominence=prom, width=min_width_pts)
    if idx.size == 0:
        return []
    thr = boundary_k * noise
    n = len(ys)
    valleys = [int(a + np.argmin(ys[a : b + 1])) for a, b in zip(idx[:-1], idx[1:])]

    peaks: list[Peak] = []
    group = 0
    for i, a in enumerate(idx):
        lo = valleys[i - 1] if i > 0 else 0
        hi = valleys[i] if i < len(idx) - 1 else n - 1
        s = a
        while s > lo and ys[s] > thr:
            s -= 1
        e = a
        while e < hi and ys[e] > thr:
            e += 1
        fused_left = i > 0 and s == lo and ys[s] > thr
        # Resolved edges: continue past the threshold to where the smoothed
        # trace returns to the baseline (first sample ≤ 0). Stopping at
        # k × noise would cut off the tails of small peaks.
        if not fused_left:
            while s > lo and ys[s] > 0:
                s -= 1
        if not (i < len(idx) - 1 and e == hi and ys[e] > thr):
            while e < hi and ys[e] > 0:
                e += 1
        if i > 0 and not fused_left:
            group += 1
        # Apex by quadratic interpolation on the smoothed trace.
        rt, h = float(t[a]), float(ys[a])
        if 0 < a < n - 1:
            y0, y1, y2 = ys[a - 1], ys[a], ys[a + 1]
            den = y0 - 2 * y1 + y2
            if den < 0:
                d = 0.5 * (y0 - y2) / den
                rt = float(t[a] + d * (t[a + 1] - t[a]))
                h = float(y1 - 0.25 * (y0 - y2) * d)
        area = float(np.trapezoid(y[s : e + 1], t[s : e + 1]))
        peaks.append(
            Peak(
                apex_idx=int(a),
                rt=rt,
                height=h,
                start_idx=int(s),
                end_idx=int(e),
                start=float(t[s]),
                end=float(t[e]),
                area=area,
                group=group,
                snr=h / noise if noise > 0 else np.inf,
            )
        )
    # Members of multi-peak groups are split by perpendicular drop.
    for g in {p.group for p in peaks}:
        members = [p for p in peaks if p.group == g]
        if len(members) > 1:
            for p in members:
                p.method = "drop"
    return peaks


def add_shoulders(
    t: np.ndarray,
    y: np.ndarray,
    peaks: list[Peak],
    noise: float,
    min_snr: float = 10.0,
    k_curv: float = 6.0,
) -> list[Peak]:
    """Add shoulder peaks that have no local maximum of their own.

    A shoulder shows up as an extra local minimum of the second derivative
    (a region of downward curvature) inside a detected peak, away from its apex.
    Candidates must have a smoothed height ≥ ``min_snr`` × noise and a
    curvature dip deeper than ``k_curv`` × the second-derivative noise. The new
    peak joins its host's group; the split point is the maximum of the second
    derivative between the two (where a valley would form).
    """
    from scipy.signal import find_peaks as _fp

    t = np.asarray(t, float)
    y = np.asarray(y, float)
    if not peaks:
        return peaks
    dt = float(np.median(np.diff(t)))
    ys = smooth(y)
    out = list(peaks)
    for host in list(peaks):
        s, e, a = host.start_idx, host.end_idx, host.apex_idx
        half = ys[a] / 2
        l = a
        while l > s and ys[l] > half:
            l -= 1
        r = a
        while r < e and ys[r] > half:
            r += 1
        w50_pts = max(r - l, 5)
        win = int(max(7, (w50_pts // 2) | 1))
        if e - s < 3 * win:
            continue
        d2 = savgol_filter(y, win, 3, deriv=2, delta=dt)
        quiet = np.abs(ys) < 3 * noise
        if quiet.sum() < 20:
            continue
        d2_noise = 1.4826 * np.median(np.abs(d2[quiet] - np.median(d2[quiet])))
        seg = -d2[s : e + 1]
        cand, _ = _fp(seg, prominence=k_curv * d2_noise)
        taken = [p.apex_idx for p in out]
        for c in cand + s:
            if d2[c] >= 0 or ys[c] < min_snr * noise:
                continue
            if min(abs(c - x) for x in taken) < w50_pts:
                continue
            lo, hi = sorted((a, c))
            split = int(lo + np.argmax(d2[lo : hi + 1]))
            if c > a:
                sh = Peak(c, float(t[c]), float(ys[c]), split, host.end_idx, float(t[split]),
                          host.end, 0.0, host.group, "drop", ys[c] / noise)
                host.end_idx, host.end = split, float(t[split])
            else:
                sh = Peak(c, float(t[c]), float(ys[c]), host.start_idx, split, host.start,
                          float(t[split]), 0.0, host.group, "drop", ys[c] / noise)
                host.start_idx, host.start = split, float(t[split])
            sh.params["shoulder"] = True
            host.method = "drop"
            for p in (host, sh):
                p.area = float(np.trapezoid(y[p.start_idx : p.end_idx + 1], t[p.start_idx : p.end_idx + 1]))
            out.append(sh)
            taken.append(c)
            break  # at most one shoulder per host peak
    out.sort(key=lambda p: p.rt)
    return out


def groups(peaks: list[Peak]) -> dict[int, list[Peak]]:
    out: dict[int, list[Peak]] = {}
    for p in peaks:
        out.setdefault(p.group, []).append(p)
    return out
