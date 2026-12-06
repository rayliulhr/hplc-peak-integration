import numpy as np
import pytest

from hplckit.models import emg, gaussian
from hplckit.suitability import crossings, peak_shape, percent_rsd, resolution

T = np.linspace(0, 20, 200001)


def test_gaussian_matches_analytic_values():
    sigma, tr = 0.05, 8.0
    d = peak_shape(T, gaussian(T, 1, tr, sigma))
    assert d["rt"] == pytest.approx(tr, abs=1e-5)
    assert d["w50"] == pytest.approx(2 * np.sqrt(2 * np.log(2)) * sigma, rel=1e-4)
    # 5.54 ≈ 8 ln 2, so N ≈ (tR/σ)^2
    assert d["plates"] == pytest.approx((tr / sigma) ** 2, rel=2e-3)
    assert d["tailing"] == pytest.approx(1.0, abs=1e-3)
    assert d["asymmetry"] == pytest.approx(1.0, abs=1e-3)


def test_tailing_grows_with_emg_tau():
    vals = [peak_shape(T, emg(T, 1, 8, 0.05, tau))["tailing"] for tau in (0.01, 0.03, 0.06, 0.1)]
    assert all(b > a for a, b in zip(vals, vals[1:]))
    assert vals[0] > 1.0


def test_resolution_of_two_gaussians():
    sigma = 0.05
    w = 2 * np.sqrt(2 * np.log(2)) * sigma
    # Δt = 4σ is the textbook Rs = 1.0 (tangent definition); half-height gives ≈ 1.0 too
    assert resolution(5.0, w, 5.0 + 4 * sigma, w) == pytest.approx(1.0, abs=0.005)


def test_crossings_nan_when_not_reached():
    y = np.ones(50)
    y[25] = 2
    left, right = crossings(np.arange(50.0), y, 0.05)
    assert np.isnan(left) and np.isnan(right)


def test_percent_rsd():
    assert percent_rsd([10, 10, 10]) == 0
    assert percent_rsd([9, 10, 11]) == pytest.approx(10.0)
    assert np.isnan(percent_rsd([5]))
