"""Command line: ``python -m hplckit run1.csv run2.csv ... -o reports/``."""

from __future__ import annotations

import argparse
from pathlib import Path

from .io import read_chromatogram
from .pipeline import AnalysisConfig, analyze_batch
from .report import write_html, write_pdf


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="hplckit", description="Integrate HPLC CSV exports and write a batch report.")
    ap.add_argument("files", nargs="+", type=Path, help="CSV exports (time, signal)")
    ap.add_argument("-o", "--out", type=Path, default=Path("reports"))
    ap.add_argument("--title", default="HPLC batch report")
    ap.add_argument("--model", choices=["auto", "gaussian", "emg"], default="auto")
    ap.add_argument("--no-deconvolve", action="store_true")
    ap.add_argument("--min-snr", type=float, default=10.0)
    ap.add_argument("--baseline-width", type=float, default=None, metavar="MIN",
                    help="baseline ignores features narrower than this (min); use several min for broad SEC-type peaks")
    ap.add_argument("--main-rt", type=float, default=None)
    ap.add_argument("--time-unit", choices=["min", "s"], default=None)
    ap.add_argument("--channel", default=None,
                    help="channel of a multi-channel export (index or name part, e.g. 'Detector B')")
    ap.add_argument("--exclude", action="append", default=[], metavar="LO:HI",
                    help="RT window to ignore, e.g. 0:1.5 for the solvent front (repeatable)")
    ap.add_argument("--no-pdf", action="store_true")
    a = ap.parse_args(argv)

    cfg = AnalysisConfig(model=a.model, deconvolve=not a.no_deconvolve, min_snr=a.min_snr, main_rt=a.main_rt,
                         baseline_width=a.baseline_width,
                         exclude=[tuple(float(x) for x in w.split(":")) for w in a.exclude])
    ch = int(a.channel) if a.channel is not None and a.channel.isdigit() else a.channel
    chroms = [read_chromatogram(f, time_unit=a.time_unit, channel=ch) for f in sorted(a.files)]
    batch = analyze_batch(chroms, cfg)
    a.out.mkdir(parents=True, exist_ok=True)
    batch.summary().to_csv(a.out / "summary.csv", index=False)
    for r in batch.runs:
        r.peak_table().to_csv(a.out / f"peaks_{r.chrom.name}.csv", index=False)
    html_path = write_html(batch, a.out / "report.html", a.title)
    print(f"wrote {html_path}")
    if not a.no_pdf:
        print(f"wrote {write_pdf(batch, a.out / 'report.pdf', a.title)}")
    print(batch.summary().to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
