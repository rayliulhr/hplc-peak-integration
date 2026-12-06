"""Analyse the synthetic batch, write HTML/PDF reports and compare with ground truth.

    python examples/make_synthetic_data.py
    python examples/run_example.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

from hplckit import AnalysisConfig, analyze_batch, read_chromatogram
from hplckit.report import write_html, write_pdf

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "synthetic"
OUT = ROOT / "reports"


def main():
    files = sorted(DATA.glob("sample_inj*.csv"))
    if not files:
        raise SystemExit("run examples/make_synthetic_data.py first")
    chroms = [read_chromatogram(f) for f in files]
    batch = analyze_batch(chroms, AnalysisConfig(model="auto"))
    OUT.mkdir(exist_ok=True)
    write_html(batch, OUT / "example_report.html", "Synthetic example batch")
    write_pdf(batch, OUT / "example_report.pdf", "Synthetic example batch")
    print(batch.summary().round(3).to_string(index=False))

    truth = pd.read_csv(DATA / "ground_truth.csv")
    rows = []
    for k, run in enumerate(batch.runs):
        tk = truth[truth.injection == k + 1].reset_index(drop=True)
        for _, tp in tk.iterrows():
            j = int(np.argmin([abs(p.rt - tp.true_rt) for p in run.peaks]))
            p = run.peaks[j]
            rows.append({"injection": k + 1, "peak": tp.peak, "rt_err_s": 60 * (p.rt - tp.true_rt),
                         "area_err_pct": 100 * (p.area - tp.true_area) / tp.true_area,
                         "area_pct_err_abs": p.area_pct - tp.true_area_pct,
                         "plates_err_pct": 100 * (p.shape.get("plates", np.nan) - tp.true_plates) / tp.true_plates,
                         "tailing_err": p.shape.get("tailing", np.nan) - tp.true_tailing, "method": p.method})
    cmp = pd.DataFrame(rows)
    cmp.to_csv(ROOT / "results" / "example_vs_truth.csv", index=False, float_format="%.4g")
    print("\nError vs ground truth (median |error| over 6 injections):")
    print(cmp.groupby("peak")[["rt_err_s", "area_err_pct", "area_pct_err_abs", "plates_err_pct", "tailing_err"]]
          .agg(lambda s: np.median(np.abs(s))).round(3).to_string())
    rp = batch.replicate_precision()
    print(f"\nmain-peak area %RSD {rp['rsd_area_pct']:.2f}, RT %RSD {rp['rsd_rt_pct']:.3f}; "
          f"RT drift {batch.drift.slope_per_injection * 60:+.3f} s/injection (true +{0.004 * 60:.3f})")
    print(f"reports in {OUT}")


if __name__ == "__main__":
    main()
