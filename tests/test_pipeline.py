import numpy as np
import pytest

from hplckit.pipeline import AnalysisConfig, analyze


def test_purity_matches_ground_truth(demo):
    chrom, _, truth = demo
    r = analyze(chrom)
    true_purity = 100 * truth[2].area / sum(p.area for p in truth)
    assert r.main.params.get("area") is not None  # main peak was deconvolved
    assert r.purity == pytest.approx(true_purity, abs=0.05)
    assert len(r.impurities()) == 4


def test_system_suitability_matches_truth(demo):
    chrom, _, truth = demo
    r = analyze(chrom)
    t_main = truth[2].truth()
    s = r.sst()
    assert s["plates"] == pytest.approx(t_main["plates"], rel=0.02)
    assert s["tailing"] == pytest.approx(t_main["tailing"], abs=0.02)
    # main / imp-C pair is a deliberately tight critical pair (Rs < 2) -> SST fails on resolution
    assert 1.5 < s["resolution_main"] < 2.0
    assert s["plates_pass"] and s["tailing_pass"] and not s["resolution_pass"]


def test_exclusion_window_and_main_rt(demo):
    chrom, _, _ = demo
    r = analyze(chrom, AnalysisConfig(exclude=[(2.5, 3.5)], main_rt=6.4))
    assert all(not (2.5 <= p.rt <= 3.5) for p in r.peaks)
    assert r.main.rt == pytest.approx(6.43, abs=0.01)


def test_reporting_threshold_hides_small_peaks(demo):
    chrom, _, _ = demo
    r = analyze(chrom, AnalysisConfig(reporting_threshold=0.5))
    assert all(p.area_pct >= 0.5 for p in r.impurities())
    assert len(r.impurities()) < 4


def test_baseline_width_warning_and_fix():
    import re

    from hplckit.io import Chromatogram

    rng = np.random.default_rng(1)
    t = np.arange(0, 20, 1 / 120)
    # crowded SEC-like hump: 11 overlapping species from 4 to 19 min (total area 180)
    comps = [(40, 4.4, .3), (10, 5.8, .3), (8, 6.6, .25), (15, 8.2, .35), (35, 8.9, .5), (25, 10.3, .45),
             (28, 11.1, .6), (8, 13.7, .5), (6, 15.4, .6), (2, 17.6, .3), (3, 18.7, .5)]
    y = sum(a / (s * np.sqrt(2 * np.pi)) * np.exp(-0.5 * ((t - m) / s) ** 2) for a, m, s in comps)
    chrom = Chromatogram(t, y + 0.2 + rng.normal(0, 0.005, t.size), name="hump")
    total = sum(c[0] for c in comps)
    r = analyze(chrom)
    assert r.warnings and "baseline_width" in r.warnings[0]
    assert sum(p.area for p in r.peaks) < 0.96 * total  # default baseline rides up inside the hump
    bw = float(re.search(r"about ([\d.]+) min", r.warnings[0]).group(1))
    r2 = analyze(chrom, AnalysisConfig(baseline_width=bw))
    assert not r2.warnings
    assert sum(p.area for p in r2.peaks) == pytest.approx(total, rel=0.02)


def test_no_baseline_warning_on_sharp_peaks(demo):
    chrom, _, _ = demo
    assert analyze(chrom).warnings == []
