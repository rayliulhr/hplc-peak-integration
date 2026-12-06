"""Batch reports: a self-contained HTML file and a multi-page PDF (matplotlib only)."""

from __future__ import annotations

import base64
import datetime as _dt
import html
import io
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages

from . import __version__
from .pipeline import BatchResult, RunResult

COLORS = plt.rcParams["axes.prop_cycle"].by_key()["color"]


def plot_run(run: RunResult, ax=None, zoom: bool = True):
    """Raw trace with baseline (top) and corrected trace with integrated peaks (bottom)."""
    if ax is None:
        fig, ax = plt.subplots(2, 1, figsize=(9, 5.5), sharex=True, gridspec_kw={"height_ratios": [1, 1.6]})
    else:
        fig = ax[0].figure
    t, y = run.chrom.time, run.chrom.signal
    ax[0].plot(t, y, lw=0.7, color="0.3", label="raw")
    ax[0].plot(t, run.baseline, lw=1.2, color="C3", label="AsLS baseline")
    ax[0].set_ylabel("signal")
    ax[0].legend(loc="upper right", fontsize=8, frameon=False)
    yc = run.corrected
    ax[1].plot(t, yc, lw=0.7, color="0.2")
    for i, p in enumerate(run.peaks):
        c = COLORS[i % len(COLORS)]
        sl = slice(p.start_idx, p.end_idx + 1)
        if p.group not in run.fits:
            ax[1].fill_between(t[sl], 0, yc[sl], color=c, alpha=0.35, lw=0)
        ax[1].annotate(f"{i + 1}", (p.rt, p.height), textcoords="offset points", xytext=(0, 3),
                       ha="center", fontsize=7)
    for g, fit in run.fits.items():
        members = [p for p in run.peaks if p.group == g]
        for k, p in enumerate(members):
            c = COLORS[run.peaks.index(p) % len(COLORS)]
            comp = fit.component(k, fit.t)
            ax[1].fill_between(fit.t, 0, comp, color=c, alpha=0.35, lw=0)
        ax[1].plot(fit.t, fit.fitted, color="k", ls="--", lw=0.8)
    if zoom and run.peaks:
        h = sorted(p.height for p in run.peaks)
        top = h[-2] * 3 if len(h) > 1 else h[-1]
        top = min(max(top, 20 * run.noise), 1.1 * h[-1])
        ax[1].set_ylim(-5 * run.noise, top)
    ax[1].set_xlabel("time (min)")
    ax[1].set_ylabel("corrected (zoomed)" if zoom else "corrected")
    ax[0].set_title(run.chrom.name, fontsize=10)
    fig.tight_layout()
    return fig


def plot_overlay(batch: BatchResult, window: float = 0.6):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
    runs = [r for r in batch.runs if r.peaks]
    main_rt = runs[0].main.rt
    for k, r in enumerate(runs):
        sel = np.abs(r.chrom.time - main_rt) < window
        axes[0].plot(r.chrom.time[sel], r.corrected[sel], lw=0.8, label=r.chrom.name)
    axes[0].set_xlabel("time (min)")
    axes[0].set_title("main peak overlay", fontsize=10)
    axes[0].legend(fontsize=6, frameon=False)
    if batch.drift is not None:
        tb = batch.drift.table
        for i, g in tb.groupby("ref_peak"):
            axes[1].plot(g["run"] + 1, g["delta_rt"] * 60, marker="o", ms=3, lw=0.8, label=f"peak {i + 1}")
        axes[1].set_xlabel("injection")
        axes[1].set_ylabel("ΔRT vs reference (s)")
        axes[1].set_title("retention-time drift", fontsize=10)
        axes[1].legend(fontsize=6, frameon=False, ncol=2)
    fig.tight_layout()
    return fig


def _png(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110)
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def _fmt(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for c in out.columns:
        if out[c].dtype.kind == "f":
            col = c.lower()
            if col in ("rt", "start", "end", "w50", "ref_rt", "rt_mean", "main_rt", "delta_rt", "median_shift"):
                out[c] = out[c].map(lambda v: f"{v:.3f}" if pd.notna(v) else "")
            elif "pct" in col or col in ("tailing", "asymmetry", "resolution", "resolution_main", "k"):
                out[c] = out[c].map(lambda v: f"{v:.2f}" if pd.notna(v) else "")
            elif col in ("plates",):
                out[c] = out[c].map(lambda v: f"{v:,.0f}" if pd.notna(v) else "")
            else:
                out[c] = out[c].map(lambda v: f"{v:.4g}" if pd.notna(v) else "")
    return out


def _passfail(v) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return ""
    return '<span class="pass">PASS</span>' if v else '<span class="fail">FAIL</span>'


CSS = """
body{font-family:-apple-system,Segoe UI,Helvetica,Arial,sans-serif;max-width:1000px;margin:24px auto;color:#222;padding:0 12px}
h1{font-size:22px}h2{font-size:17px;border-bottom:1px solid #ddd;padding-bottom:4px;margin-top:32px}
table{border-collapse:collapse;font-size:12px;margin:8px 0}td,th{border:1px solid #ddd;padding:3px 7px;text-align:right}
th{background:#f4f4f4}.pass{color:#11772a;font-weight:600}.fail{color:#b3261e;font-weight:600}
.banner{background:#fff4ce;border:1px solid #e0c060;padding:8px 12px;border-radius:4px}
.small{color:#666;font-size:12px}img{max-width:100%}
"""


def write_html(batch: BatchResult, path: str | Path, title: str = "HPLC batch report") -> Path:
    path = Path(path)
    cfg = batch.runs[0].config
    parts = [(f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>{html.escape(title)}</title>"
              f"<style>{CSS}</style></head><body><h1>{html.escape(title)}</h1>")]
    parts.append(f"<p class='small'>Generated {_dt.datetime.now():%Y-%m-%d %H:%M} by hplckit {__version__}. "
                 f"{len(batch.runs)} run(s).</p>")
    if any(r.chrom.is_synthetic for r in batch.runs):
        parts.append("<p class='banner'><b>Synthetic data.</b> One or more input files are labelled as "
                     "simulated. Results demonstrate the software, not a real sample.</p>")

    summ = batch.summary()
    summ["sst_pass"] = summ["sst_pass"].map(_passfail)
    parts.append("<h2>Summary</h2>" + _fmt(summ).to_html(index=False, escape=False))

    if len(batch.runs) > 1:
        rp = batch.replicate_precision()
        c = cfg.criteria
        parts.append(
            "<h2>Replicate precision (main peak)</h2><table><tr><th>metric</th><th>value</th><th>limit</th><th></th></tr>"
            f"<tr><td>area %RSD (n={rp['n']})</td><td>{rp['rsd_area_pct']:.2f}</td><td>&le; {c.max_rsd_area}</td>"
            f"<td>{_passfail(rp['rsd_area_pass'])}</td></tr>"
            f"<tr><td>RT %RSD</td><td>{rp['rsd_rt_pct']:.3f}</td><td>&le; {c.max_rsd_rt}</td>"
            f"<td>{_passfail(rp['rsd_rt_pass'])}</td></tr></table>"
        )
    if batch.drift is not None:
        d = batch.drift
        parts.append("<h2>Retention-time drift</h2>")
        parts.append(f"<p>Main-peak trend: {d.slope_per_injection * 60:+.2f} s per injection "
                     f"(reference run {d.reference + 1}).</p>")
        parts.append(f"<img src='data:image/png;base64,{_png(plot_overlay(batch))}'>")
        parts.append(_fmt(d.summary).to_html(index=False))

    c = cfg.criteria
    parts.append("<h2>Criteria</h2><p class='small'>"
                 f"Plates &ge; {c.min_plates:.0f}; tailing &le; {c.max_tailing}; resolution (main to nearest) "
                 f"&ge; {c.min_resolution}; area %RSD &le; {c.max_rsd_area}; RT %RSD &le; {c.max_rsd_rt}. "
                 f"Reporting threshold {cfg.reporting_threshold}% area. Detection S/N &ge; {cfg.min_snr}. "
                 "These are configurable defaults; the governing method sets the real limits.</p>")

    for r in batch.runs:
        parts.append(f"<h2>{html.escape(r.chrom.name)}</h2>")
        s = r.sst()
        if not r.peaks:
            parts.append(f"<p>No peaks above S/N {cfg.min_snr} (blank?); noise SD {r.noise:.3g}.</p>")
            parts.append(f"<img src='data:image/png;base64,{_png(plot_run(r))}'>")
            continue
        parts.append(f"<p>Purity (main peak area %): <b>{r.purity:.2f}%</b>; reported impurities: "
                     f"{len(r.impurities())} (total {r.total_impurities:.2f}%); noise SD {r.noise:.3g}; "
                     f"system suitability {_passfail(s['pass'])}.</p>")
        parts.append(f"<img src='data:image/png;base64,{_png(plot_run(r))}'>")
        parts.append(_fmt(r.peak_table()).to_html(index=False))
        for g, fit in r.fits.items():
            parts.append(f"<p class='small'>Group {g}: {fit.model} deconvolution, R² = {fit.r2:.4f}, "
                         f"RMS residual / noise = {fit.resid_ratio:.2f}.</p>")
        rej = sorted({p.group for p in r.peaks if "fit_rejected_resid_ratio" in p.params})
        for g in rej:
            ratio = next(p.params["fit_rejected_resid_ratio"] for p in r.peaks if p.group == g)
            parts.append(f"<p class='small fail'>Group {g}: deconvolution rejected (RMS residual {ratio:.1f}× "
                         "noise); areas use perpendicular drop. Review this group manually.</p>")
    parts.append("<p class='small'>Areas are in signal × minutes. Peaks in unresolved groups are split by "
                 "model fitting (method fit-*) or perpendicular drop (method drop).</p></body></html>")
    path.write_text("\n".join(parts), encoding="utf-8")
    return path


def _table_page(pdf, df: pd.DataFrame, title: str, note: str = ""):
    fig, ax = plt.subplots(figsize=(11, 8.5))
    ax.axis("off")
    ax.set_title(title, loc="left", fontsize=12)
    if not df.empty:
        tb = ax.table(cellText=df.values, colLabels=list(df.columns), loc="upper left", cellLoc="right")
        tb.auto_set_font_size(False)
        tb.set_fontsize(7)
        tb.scale(1, 1.3)
    if note:
        fig.text(0.05, 0.04, note, fontsize=8, wrap=True)
    pdf.savefig(fig)
    plt.close(fig)


def write_pdf(batch: BatchResult, path: str | Path, title: str = "HPLC batch report") -> Path:
    path = Path(path)
    note = ("SYNTHETIC DATA: inputs are labelled as simulated." if any(r.chrom.is_synthetic for r in batch.runs)
            else "")
    with PdfPages(path) as pdf:
        summ = _fmt(batch.summary()).drop(columns=["noise_sd"])
        _table_page(pdf, summ, f"{title}: summary", note)
        if batch.drift is not None:
            fig = plot_overlay(batch)
            pdf.savefig(fig)
            plt.close(fig)
            _table_page(pdf, _fmt(batch.drift.summary), "Retention-time drift and replicate precision by peak")
        for r in batch.runs:
            fig = plot_run(r)
            pdf.savefig(fig)
            plt.close(fig)
            if not r.peaks:
                continue
            cols = ["peak", "role", "rt", "area", "area_pct", "snr", "method", "plates", "tailing", "resolution"]
            df = _fmt(r.peak_table())
            _table_page(pdf, df[[c for c in cols if c in df.columns]],
                        f"{r.chrom.name}: purity {r.purity:.2f}%")
        meta = pdf.infodict()
        meta["Title"] = title
        meta["Creator"] = f"hplckit {__version__}"
    return path
