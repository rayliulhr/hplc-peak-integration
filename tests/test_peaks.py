import numpy as np
import pytest

from hplckit.baseline import correct_baseline
from hplckit.models import gaussian
from hplckit.peaks import add_shoulders, detect_peaks


def corrected(chrom):
    z, sd = correct_baseline(chrom.time, chrom.signal)
    return chrom.signal - z, sd


def test_finds_every_demo_peak(demo):
    chrom, _, truth = demo
    yc, sd = corrected(chrom)
    peaks = detect_peaks(chrom.time, yc, sd)
    true_rt = [p.truth()["rt"] for p in truth]
    assert len(peaks) == len(truth)
    for p, rt in zip(peaks, true_rt):
        assert p.rt == pytest.approx(rt, abs=0.005)


def test_isolated_peak_areas_within_two_percent(demo):
    chrom, _, truth = demo
    yc, sd = corrected(chrom)
    peaks = detect_peaks(chrom.time, yc, sd)
    for p, tp in zip(peaks, truth):
        if p.method == "baseline":
            assert p.area == pytest.approx(tp.area, rel=0.02), tp.name


def test_no_false_peaks_in_noise():
    rng = np.random.default_rng(3)
    t = np.arange(0, 20, 1 / 300)
    y = rng.normal(0, 0.05, t.size)
    assert detect_peaks(t, y, 0.05, min_snr=10) == []


def test_unresolved_pair_shares_group_and_drop_line():
    t = np.arange(0, 10, 1 / 300)
    y = gaussian(t, 1, 5.0, 0.05) + gaussian(t, 0.6, 5.2, 0.05)
    peaks = detect_peaks(t, y, 1e-4)
    assert len(peaks) == 2
    assert peaks[0].group == peaks[1].group
    assert peaks[0].end_idx == peaks[1].start_idx
    assert {p.method for p in peaks} == {"drop"}


def test_shoulder_without_valley_is_found():
    rng = np.random.default_rng(0)
    t = np.arange(0, 10, 1 / 300)
    # Minor peak 12 % of main, 2.7 σ later: no local maximum, only a shoulder.
    y = gaussian(t, 10, 5.0, 0.05) + gaussian(t, 1.2, 5.135, 0.05) + rng.normal(0, 0.01, t.size)
    peaks = detect_peaks(t, y, 0.01)
    assert len(peaks) == 1
    peaks = add_shoulders(t, y, peaks, 0.01)
    assert len(peaks) == 2
    assert peaks[1].params.get("shoulder")
    assert peaks[1].rt == pytest.approx(5.135, abs=0.03)
