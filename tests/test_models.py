import numpy as np
import pytest

from hplckit.models import emg, gaussian


@pytest.mark.parametrize("tau", [0.001, 0.02, 0.1, 0.5])
def test_emg_integrates_to_area_and_is_finite(tau):
    t = np.linspace(0, 20, 200001)
    y = emg(t, 3.0, 5.0, 0.05, tau)
    assert np.all(np.isfinite(y))
    assert np.trapezoid(y, t) == pytest.approx(3.0, rel=1e-4)


def test_emg_tends_to_gaussian_for_small_tau():
    t = np.linspace(4, 6, 2001)
    assert np.allclose(emg(t, 1, 5, 0.05, 1e-5), gaussian(t, 1, 5, 0.05), atol=1e-3)


def test_gaussian_area():
    t = np.linspace(0, 10, 10001)
    assert np.trapezoid(gaussian(t, 7.5, 5, 0.2), t) == pytest.approx(7.5, rel=1e-6)
