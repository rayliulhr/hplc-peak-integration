"""End-to-end analysis of one chromatogram or a batch."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .baseline import correct_baseline, default_lambda, lambda_for_width, smoothing_width
from .deconv import GroupFit, deconvolve
from .drift import DriftResult, rt_drift
from .io import Chromatogram
from .peaks import Peak, add_shoulders, detect_peaks, groups
from .suitability import SSTCriteria, peak_shape, percent_rsd, resolution


@dataclass
class AnalysisConfig:
    lam: float | None = None  # AsLS smoothness; None = scaled to sampling rate
    baseline_width: float | None = None  # min; sets lam so the baseline ignores features narrower than this
    max_peak_to_baseline_width: float = 1.0  # warn if a major peak's w50 exceeds this x baseline width
    max_cluster_to_baseline_width: float = 10.0  # ... or a cluster of touching peaks spans more than this
    p: float = 0.001  # AsLS asymmetry
    min_snr: float = 10.0  # detection threshold, height / noise SD
    boundary_k: float = 3.0  # integration limit, × noise SD
    shoulders: bool = True
    deconvolve: bool = True
    model: str = "auto"  # gaussian | emg | auto
    max_fit_resid: float = 3.0  # reject a deconvolution if RMS residual > this × noise SD
    main_rt: float | None = None  # main peak; None = largest area
    reporting_threshold: float = 0.05  # area %, impurities below are not listed
    exclude: list[tuple[float, float]] = field(default_factory=list)  # RT windows (e.g. solvent front)
    t0: float | None = None  # void time, for retention factor k
    criteria: SSTCriteria = field(default_factory=SSTCriteria)


@dataclass
class RunResult:
    chrom: Chromatogram
    baseline: np.ndarray
    corrected: np.ndarray
    noise: float
    peaks: list[Peak]
    fits: dict[int, GroupFit]
    main_index: int
    config: AnalysisConfig
    warnings: list[str] = field(default_factory=list)

    @property
    def main(self) -> Peak:
        return self.peaks[self.main_index]

    @property
    def purity(self) -> float:
        """Main-peak area % (area normalisation)."""
        return self.main.area_pct if self.peaks else float("nan")

    def impurities(self) -> list[Peak]:
        thr = self.config.reporting_threshold
        return [p for i, p in enumerate(self.peaks) if i != self.main_index and p.area_pct >= thr]

    @property
    def total_impurities(self) -> float:
        return float(sum(p.area_pct for p in self.impurities()))

    def peak_table(self) -> pd.DataFrame:
        df = pd.DataFrame([p.as_row() for p in self.peaks])
        if not df.empty:
            df.insert(0, "peak", np.arange(1, len(df) + 1))
            df.insert(1, "role", ["main" if i == self.main_index else "" for i in range(len(df))])
        return df

    def sst(self) -> dict:
        c = self.config.criteria
        if not self.peaks:
            return {"plates": np.nan, "tailing": np.nan, "resolution_main": np.nan, "plates_pass": False,
                    "tailing_pass": False, "resolution_pass": False, "pass": False, "no_peaks": True}
        m = self.main.shape
        rs = [p.shape.get("resolution", np.nan) for p in self.peaks]
        # critical resolution: main peak to either neighbour
        i = self.main_index
        neigh = [rs[i]] + ([rs[i + 1]] if i + 1 < len(rs) else [])
        neigh = [x for x in neigh if np.isfinite(x)]
        rs_main = min(neigh) if neigh else np.nan
        out = {
            "plates": m.get("plates", np.nan),
            "tailing": m.get("tailing", np.nan),
            "resolution_main": rs_main,
        }
        out["plates_pass"] = bool(out["plates"] >= c.min_plates)
        out["tailing_pass"] = bool(out["tailing"] <= c.max_tailing)
        out["resolution_pass"] = bool(np.isnan(rs_main) or rs_main >= c.min_resolution)
        out["pass"] = out["plates_pass"] and out["tailing_pass"] and out["resolution_pass"]
        return out


def _excluded(rt: float, windows) -> bool:
    return any(lo <= rt <= hi for lo, hi in windows)


def analyze(chrom: Chromatogram, config: AnalysisConfig | None = None) -> RunResult:
    cfg = config or AnalysisConfig()
    t, y = chrom.time, chrom.signal
    lam = cfg.lam
    if lam is None and cfg.baseline_width is not None:
        lam = lambda_for_width(t, cfg.baseline_width)
    lam_used = default_lambda(t) if lam is None else lam
    base, noise = correct_baseline(t, y, lam=lam, p=cfg.p)
    yc = y - base
    peaks = detect_peaks(t, yc, noise, min_snr=cfg.min_snr, boundary_k=cfg.boundary_k)
    if cfg.shoulders:
        peaks = add_shoulders(t, yc, peaks, noise, min_snr=cfg.min_snr)
    peaks = [p for p in peaks if not _excluded(p.rt, cfg.exclude)]

    fits: dict[int, GroupFit] = {}
    if cfg.deconvolve:
        for g, members in groups(peaks).items():
            if len(members) > 1:
                fit = deconvolve(t, yc, members, model=cfg.model, noise=noise,
                                 max_resid_ratio=cfg.max_fit_resid)
                if not fit.rejected:
                    fits[g] = fit

    # Shape metrics: from the fitted component for deconvolved peaks, else from the trace.
    for p in peaks:
        if p.group in fits:
            fit = fits[p.group]
            i = [q for q in peaks if q.group == p.group].index(p)
            tt = np.linspace(fit.t[0] - 0.5, fit.t[-1] + 0.5, 6000)
            p.shape = peak_shape(tt, fit.component(i, tt), cfg.t0)
        else:
            pad = max(5, (p.end_idx - p.start_idx) // 4)
            s, e = max(0, p.start_idx - pad), min(len(t) - 1, p.end_idx + pad)
            seg = yc[s : e + 1].copy()
            if p.method == "drop":
                # mask the neighbour beyond the drop line so widths are not inflated
                seg[: p.start_idx - s] = 0.0
                seg[p.end_idx - s + 1 :] = 0.0
            p.shape = peak_shape(t[s : e + 1], seg, cfg.t0)
            p.shape["rt"] = p.rt
    for a, b in zip(peaks[:-1], peaks[1:]):
        b.shape["resolution"] = resolution(a.rt, a.shape.get("w50", np.nan), b.rt, b.shape.get("w50", np.nan))
    if peaks:
        peaks[0].shape.setdefault("resolution", np.nan)

    total = sum(p.area for p in peaks)
    for p in peaks:
        p.area_pct = 100.0 * p.area / total if total > 0 else np.nan
    if not peaks:
        main = -1
    elif cfg.main_rt is not None:
        main = int(np.argmin([abs(p.rt - cfg.main_rt) for p in peaks]))
    else:
        main = int(np.argmax([p.area for p in peaks]))
    warnings = []
    width = smoothing_width(t, lam_used)
    major = [p for p in peaks if (p.area_pct or 0) >= 1.0]
    w50 = max([p.shape.get("w50", 0.0) or 0.0 for p in major], default=0.0)
    span = 0.0
    for members in groups(peaks).values():
        span = max(span, t[max(q.end_idx for q in members)] - t[min(q.start_idx for q in members)])
    if w50 > cfg.max_peak_to_baseline_width * width or span > cfg.max_cluster_to_baseline_width * width:
        warnings.append(
            f"baseline too flexible for these peaks (widest w50 {w50:.2f} min, longest cluster "
            f"{span:.1f} min, baseline width {width:.2f} min): it can rise under the peaks and cut "
            f"areas. Re-run with baseline_width of about {max(2.5 * w50, span / 5):.1f} min "
            f"(CLI --baseline-width).")
    return RunResult(chrom, base, yc, noise, peaks, fits, main, cfg, warnings)


@dataclass
class BatchResult:
    runs: list[RunResult]
    drift: DriftResult | None

    def summary(self) -> pd.DataFrame:
        rows = []
        for r in self.runs:
            s = r.sst() if r.peaks else {}
            rows.append(
                {
                    "run": r.chrom.name,
                    "n_peaks": len(r.peaks),
                    "main_rt": r.main.rt if r.peaks else np.nan,
                    "main_area": r.main.area if r.peaks else np.nan,
                    "purity_pct": r.purity,
                    "total_impurities_pct": r.total_impurities,
                    "n_impurities_reported": len(r.impurities()),
                    "plates": s.get("plates"),
                    "tailing": s.get("tailing"),
                    "resolution_main": s.get("resolution_main"),
                    "sst_pass": s.get("pass"),
                    "noise_sd": r.noise,
                    "warnings": " | ".join(r.warnings),
                }
            )
        return pd.DataFrame(rows)

    def replicate_precision(self) -> dict:
        c = self.runs[0].config.criteria
        areas = [r.main.area for r in self.runs if r.peaks]
        rts = [r.main.rt for r in self.runs if r.peaks]
        out = {"n": len(areas), "rsd_area_pct": percent_rsd(areas), "rsd_rt_pct": percent_rsd(rts)}
        out["rsd_area_pass"] = bool(out["rsd_area_pct"] <= c.max_rsd_area)
        out["rsd_rt_pass"] = bool(out["rsd_rt_pct"] <= c.max_rsd_rt)
        return out


def analyze_batch(chroms: list[Chromatogram], config: AnalysisConfig | None = None, reference: int = 0,
                  tol: float = 0.15) -> BatchResult:
    runs = [analyze(c, config) for c in chroms]
    # Blank injections (no peaks) are reported but left out of drift tracking.
    with_peaks = [r for r in runs if r.peaks]
    ref = min(reference, len(with_peaks) - 1) if with_peaks else 0
    drift = rt_drift(with_peaks, reference=ref, tol=tol) if len(with_peaks) > 1 else None
    return BatchResult(runs, drift)
