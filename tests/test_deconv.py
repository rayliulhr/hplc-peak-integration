import numpy as np
import pytest

from hplckit.deconv import deconvolve
from hplckit.models import emg, gaussian
from hplckit.peaks import detect_peaks

T = np.arange(0, 12, 1 / 300)
RNG = np.random.default_rng(11)


def test_overlapping_gaussians_recover_areas():
    sigma = 0.05
    y = gaussian(T, 10, 6.0, sigma) + gaussian(T, 3, 6.0 + 4.4 * sigma, sigma) + RNG.normal(0, 0.01, T.size)
    peaks = detect_peaks(T, y, 0.01)
    assert len(peaks) == 2 and peaks[0].group == peaks[1].group
    fit = deconvolve(T, y, peaks, model="gaussian")
    assert fit.r2 > 0.999
    assert peaks[0].area == pytest.approx(10, rel=0.01)
    assert peaks[1].area == pytest.approx(3, rel=0.02)


def test_emg_pair_recovers_shared_tau_and_areas():
    sig, tau = 0.04, 0.05
    y = emg(T, 10, 6.0, sig, tau) + emg(T, 2, 6.3, sig, tau) + RNG.normal(0, 0.01, T.size)
    peaks = detect_peaks(T, y, 0.01)
    fit = deconvolve(T, y, peaks, model="emg")
    assert fit.params[0]["tau"] == pytest.approx(tau, rel=0.1)
    assert peaks[0].area == pytest.approx(10, rel=0.01)
    assert peaks[1].area == pytest.approx(2, rel=0.03)


def test_auto_model_selection():
    sig = 0.04
    tailing = emg(T, 10, 6.0, sig, 0.06) + emg(T, 2, 6.35, sig, 0.06) + RNG.normal(0, 0.01, T.size)
    sym = gaussian(T, 10, 6.0, sig) + gaussian(T, 2, 6.18, sig) + RNG.normal(0, 0.01, T.size)
    assert deconvolve(T, tailing, detect_peaks(T, tailing, 0.01), model="auto").model == "emg"
    assert deconvolve(T, sym, detect_peaks(T, sym, 0.01), model="auto").model == "gaussian"


def test_drop_line_bias_that_deconvolution_removes():
    """Perpendicular drop over-reports a small peak on a tailing main peak."""
    sig, tau = 0.04, 0.06
    y = emg(T, 20, 6.0, sig, tau) + emg(T, 1, 6.4, sig, tau) + RNG.normal(0, 0.005, T.size)
    peaks = detect_peaks(T, y, 0.005)
    drop_err = abs(peaks[1].area - 1) / 1
    deconvolve(T, y, peaks, model="emg")
    fit_err = abs(peaks[1].area - 1) / 1
    assert fit_err < drop_err / 3


def test_per_peak_tau_when_tailing_differs():
    sig = 0.04
    y = emg(T, 10, 6.0, sig, 0.06) + emg(T, 1.5, 6.32, sig, 0.015) + RNG.normal(0, 0.005, T.size)
    peaks = detect_peaks(T, y, 0.005)
    fit = deconvolve(T, y, peaks, model="auto", noise=0.005)
    assert fit.model == "emg" and not fit.rejected
    assert fit.params[0]["tau"] != fit.params[1]["tau"]
    assert peaks[1].area == pytest.approx(1.5, rel=0.03)


def test_fit_rejected_when_model_cannot_describe_shape():
    from hplckit.models import bigaussian

    y = bigaussian(T, 10, 6.0, 0.04, 0.08) + bigaussian(T, 1, 6.4, 0.04, 0.08) + RNG.normal(0, 0.005, T.size)
    peaks = detect_peaks(T, y, 0.005)
    drop_areas = [p.area for p in peaks]
    fit = deconvolve(T, y, peaks, model="auto", noise=0.005)
    assert fit.rejected and fit.resid_ratio > 3
    assert [p.area for p in peaks] == drop_areas  # nothing written back
    assert all("fit_rejected_resid_ratio" in p.params for p in peaks)
