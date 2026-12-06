"""Monte Carlo benchmark against known ground truth (simulated data only).

A. Small isolated impurity vs signal-to-noise: detection rate, false peaks per
   12-min run and area error, at detection thresholds S/N 3 and 10.
B. Minor peak (5 % of main area) after the main peak at half-height resolution
   1.0-2.0: perpendicular drop vs deconvolution, for four shapes:
     gaussian / emg tau=sigma  - the fit model family matches the simulation;
     emg unequal tau           - main τ = σ, minor τ = 0.4σ (breaks the shared-τ
                                 assumption);
     bi-gaussian tail          - right σ = 1.8 × left σ; neither fit model is
                                 exact (model-mismatch case).
C. Plate count and tailing factor vs tailing (τ/σ = 0-2) at two noise levels.

Writes results/benchmark_*.csv and prints summaries. About 1-2 minutes.
"""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from hplckit import AnalysisConfig, analyze
from hplckit.simulate import TruePeak, simulate

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
warnings.filterwarnings("ignore", "All-NaN slice")
NOISE = 0.05
REPS = 30


def nearest(run, rt, tol):
    if not run.peaks:
        return None
    j = int(np.argmin([abs(p.rt - rt) for p in run.peaks]))
    return run.peaks[j] if abs(run.peaks[j].rt - rt) <= tol else None


def bench_snr(rng):
    """Detection threshold min_snr = 3 (detection-limit style) vs 10 (default)."""
    rows = []
    for snr in (5, 10, 20, 50, 100):
        sigma = 0.05
        area = snr * NOISE * sigma * np.sqrt(2 * np.pi)  # height = snr × noise SD
        truth = TruePeak("imp", area, 4.0, sigma)
        main = TruePeak("main", 200.0, 7.0, 0.05, 0.03)
        for rep in range(REPS):
            c, _ = simulate([truth, main], t_end=12, noise_sd=NOISE, seed=int(rng.integers(1e9)))
            for thr in (3.0, 10.0):
                r = analyze(c, AnalysisConfig(min_snr=thr))
                p = nearest(r, truth.truth()["rt"], 0.1)
                m = nearest(r, main.truth()["rt"], 0.1)
                rows.append({"snr": snr, "min_snr": thr, "rep": rep, "detected": p is not None,
                             "false_peaks": len(r.peaks) - (p is not None) - (m is not None),
                             "area_err_pct": 100 * (p.area - area) / area if p else np.nan,
                             "rt_err_s": 60 * (p.rt - 4.0) if p else np.nan})
    return pd.DataFrame(rows)


def bench_overlap(rng):
    rows = []
    sigma = 0.05
    shapes = {
        "gaussian": ((sigma, 0.0, 0.0), (sigma, 0.0, 0.0)),
        "emg tau=sigma": ((sigma, sigma, 0.0), (sigma, sigma, 0.0)),
        "emg unequal tau": ((sigma, sigma, 0.0), (sigma, 0.4 * sigma, 0.0)),
        "bi-gaussian tail": ((sigma, 0.0, 1.8 * sigma), (sigma, 0.0, 1.8 * sigma)),
    }
    for shape, (pm, pn) in shapes.items():
        for rs in (1.0, 1.25, 1.5, 2.0):
            main = TruePeak("main", 100.0, 5.0, *pm)
            minor0 = TruePeak("minor", 5.0, 5.0, *pn)
            tm, tn = main.truth(), minor0.truth()
            # place the minor apex so that half-height Rs equals the target
            gap = rs * (tm["w50"] + tn["w50"]) / 1.18
            dt = gap
            minor = TruePeak("minor", 5.0, 5.0 + (tm["rt"] - 5.0) + gap - (tn["rt"] - 5.0), *pn)
            t_minor = minor.truth()["rt"]
            for rep in range(REPS):
                c, _ = simulate([main, minor], t_end=10, noise_sd=NOISE, seed=int(rng.integers(1e9)))
                for method, cfg in (("drop", AnalysisConfig(deconvolve=False)),
                                    ("deconvolution", AnalysisConfig(model="auto"))):
                    r = analyze(c, cfg)
                    p = nearest(r, t_minor, 0.4 * dt)
                    rows.append({"shape": shape, "rs": rs, "method": method, "rep": rep,
                                 "detected": p is not None,
                                 "minor_area_err_pct": 100 * (p.area - 5.0) / 5.0 if p else np.nan,
                                 "model": p.method if p else "",
                                 "fit_rejected": bool(p and "fit_rejected_resid_ratio" in p.params)})
    return pd.DataFrame(rows)


def bench_sst(rng):
    rows = []
    for ratio in (0.0, 0.5, 1.0, 2.0):
        sigma = 0.05
        tp = TruePeak("main", 50.0, 8.0, sigma, ratio * sigma)
        tr = tp.truth()
        for noise in (0.05, 0.5):
            for rep in range(REPS):
                c, _ = simulate([tp], t_end=14, noise_sd=noise, seed=int(rng.integers(1e9)))
                r = analyze(c)
                s = r.main.shape
                rows.append({"tau_over_sigma": ratio, "snr": round(tr["height"] / noise), "rep": rep,
                             "plates_err_pct": 100 * (s["plates"] - tr["plates"]) / tr["plates"],
                             "tailing_err": s["tailing"] - tr["tailing"], "true_tailing": tr["tailing"]})
    return pd.DataFrame(rows)


def plot_overlap(b):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    shapes = list(dict.fromkeys(b["shape"]))
    fig, axes = plt.subplots(1, len(shapes), figsize=(12, 3), sharey=True)
    for ax, shape in zip(axes, shapes):
        for method, mk in (("drop", "s"), ("deconvolution", "o")):
            g = b[(b["shape"] == shape) & (b["method"] == method)].groupby("rs")["minor_area_err_pct"]
            ax.plot(g.median().index, g.median().abs().clip(lower=0.01), marker=mk, label=method)
        ax.set_yscale("log")
        ax.set_title(shape, fontsize=9)
        ax.set_xlabel("resolution Rs")
    axes[0].set_ylabel("|median error|, minor-peak area (%)\n(floored at 0.01 %)")
    axes[0].legend(fontsize=8, frameon=False)
    fig.suptitle("Minor peak (5 % of main) after the main peak, 30 simulated runs per point", fontsize=10)
    fig.tight_layout()
    fig.savefig(ROOT / "docs" / "benchmark_overlap.png", dpi=110)
    plt.close(fig)


def q(s, p):
    return np.nanpercentile(np.abs(s), p)


def main():
    rng = np.random.default_rng(20261206)
    OUT.mkdir(exist_ok=True)
    a, b, c = bench_snr(rng), bench_overlap(rng), bench_sst(rng)
    a.to_csv(OUT / "benchmark_snr.csv", index=False, float_format="%.5g")
    b.to_csv(OUT / "benchmark_overlap.csv", index=False, float_format="%.5g")
    c.to_csv(OUT / "benchmark_sst.csv", index=False, float_format="%.5g")

    sa = a.groupby(["min_snr", "snr"]).agg(n=("rep", "size"), detected_pct=("detected", lambda s: 100 * s.mean()),
                              median_abs_area_err_pct=("area_err_pct", lambda s: q(s, 50)),
                              p95_abs_area_err_pct=("area_err_pct", lambda s: q(s, 95)),
                              false_peaks_per_run=("false_peaks", "mean"))
    sb = b.groupby(["shape", "rs", "method"]).agg(
        n=("rep", "size"), detected_pct=("detected", lambda s: 100 * s.mean()),
        median_abs_err_pct=("minor_area_err_pct", lambda s: q(s, 50)),
        median_signed_err_pct=("minor_area_err_pct", "median"),
        fit_rejected_pct=("fit_rejected", lambda s: 100 * s.mean()))
    sc = c.groupby(["tau_over_sigma", "snr"]).agg(
        n=("rep", "size"), true_tailing=("true_tailing", "first"),
        median_abs_plates_err_pct=("plates_err_pct", lambda s: q(s, 50)),
        median_abs_tailing_err=("tailing_err", lambda s: q(s, 50)))
    for name, df in (("A_snr", sa), ("B_overlap", sb), ("C_sst", sc)):
        df.round(3).to_csv(OUT / f"benchmark_summary_{name}.csv")
        print(f"\n== {name} ==\n{df.round(3).to_string()}")
    plot_overlap(b)
    print(f"\ntotal simulated chromatograms: {len(a) // 2 + len(b) // 2 + len(c)}")


if __name__ == "__main__":
    main()
