"""Peak shape functions, parameterised by area so the fit returns areas directly."""

from __future__ import annotations

import numpy as np
from scipy.special import erfc, erfcx

SQRT2 = np.sqrt(2.0)
SQRT2PI = np.sqrt(2.0 * np.pi)


def gaussian(t: np.ndarray, area: float, mu: float, sigma: float) -> np.ndarray:
    x = (np.asarray(t, float) - mu) / sigma
    return area / (sigma * SQRT2PI) * np.exp(-0.5 * x * x)


def emg(t: np.ndarray, area: float, mu: float, sigma: float, tau: float) -> np.ndarray:
    """Exponentially modified Gaussian (tailing peak), numerically stable form.

    f(t) = A/(2τ) exp(σ²/(2τ²) − (t−μ)/τ) erfc((σ/τ − (t−μ)/σ)/√2)

    For z = (σ/τ − (t−μ)/σ)/√2 ≥ 0 this equals A/(2τ) exp(−(t−μ)²/(2σ²)) erfcx(z),
    which does not overflow when τ is small.
    """
    t = np.asarray(t, float)
    x = t - mu
    z = (sigma / tau - x / sigma) / SQRT2
    out = np.empty_like(t)
    pos = z >= 0
    out[pos] = np.exp(-0.5 * (x[pos] / sigma) ** 2) * erfcx(z[pos])
    neg = ~pos
    out[neg] = np.exp(0.5 * (sigma / tau) ** 2 - x[neg] / tau) * erfc(z[neg])
    return area / (2.0 * tau) * out


def bigaussian(t: np.ndarray, area: float, mu: float, sigma_left: float, sigma_right: float) -> np.ndarray:
    """Bi-Gaussian (different widths on each side). Used only to simulate peak
    shapes that neither fit model (Gaussian, EMG) describes exactly."""
    t = np.asarray(t, float)
    x = t - mu
    s = np.where(x < 0, sigma_left, sigma_right)
    return area * 2.0 / (SQRT2PI * (sigma_left + sigma_right)) * np.exp(-0.5 * (x / s) ** 2)


def shape_widths(fun, params, lo: float, hi: float, n: int = 20001) -> dict:
    """Apex and widths of a model curve evaluated on a fine grid (for ground truth)."""
    from .suitability import peak_shape

    t = np.linspace(lo, hi, n)
    return peak_shape(t, fun(t, *params))
