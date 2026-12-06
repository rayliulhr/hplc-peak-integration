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
