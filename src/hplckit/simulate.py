"""Synthetic chromatograms with known ground truth.

Everything produced here is simulated. Files written by ``write_synthetic_set``
carry a ``# Data: SYNTHETIC`` line so reports flag them.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .io import Chromatogram
from .models import bigaussian, emg, gaussian
from .suitability import peak_shape


@dataclass
class TruePeak:
    name: str
    area: float  # signal × min
    mu: float  # min (Gaussian centre; EMG Gaussian component centre)
    sigma: float  # min
    tau: float = 0.0  # min; 0 = Gaussian
    sigma_right: float = 0.0  # min; > 0 = bi-Gaussian (tau ignored)

    def curve(self, t: np.ndarray) -> np.ndarray:
        if self.sigma_right > 0:
            return bigaussian(t, self.area, self.mu, self.sigma, self.sigma_right)
        if self.tau > 0:
            return emg(t, self.area, self.mu, self.sigma, self.tau)
        return gaussian(t, self.area, self.mu, self.sigma)

    def truth(self) -> dict:
        """Apex time and USP shape metrics of the noiseless peak."""
        span = 8 * max(self.sigma, self.sigma_right) + 12 * self.tau
        t = np.linspace(self.mu - 8 * self.sigma, self.mu + span, 40001)
        d = peak_shape(t, self.curve(t))
        d.update(name=self.name, area=self.area, mu=self.mu, sigma=self.sigma, tau=self.tau)
        return d


def baseline_curve(t: np.ndarray, offset=2.0, slope=0.15, curvature=0.004, wander=0.4, period=13.0):
    """Smooth drift: offset + linear + quadratic + slow sinusoid (signal units)."""
    return offset + slope * t + curvature * t**2 + wander * np.sin(2 * np.pi * t / period)


def simulate(
    peaks: list[TruePeak],
    t_end: float = 20.0,
    rate_hz: float = 5.0,
    noise_sd: float = 0.05,
    baseline: dict | None = None,
    seed: int | None = None,
    name: str = "synthetic",
) -> tuple[Chromatogram, np.ndarray]:
    """Return (chromatogram, true baseline)."""
    rng = np.random.default_rng(seed)
    t = np.arange(0, t_end, 1.0 / (60.0 * rate_hz))
    base = baseline_curve(t, **(baseline or {}))
    y = base.copy()
    for p in peaks:
        y += p.curve(t)
    y += rng.normal(0, noise_sd, t.size)
    meta = {"Data": "SYNTHETIC (simulated with hplckit.simulate; not instrument data)", "Sample Name": name}
    return Chromatogram(t, y, name=name, metadata=meta), base


def demo_sample(rt_shift: float = 0.0, area_scale: float = 1.0) -> list[TruePeak]:
    """A drug-substance-like profile: main peak, a tailing impurity, a shoulder
    on the main peak's tail, an early polar impurity and a late impurity."""
    s = rt_shift
    return [
        TruePeak("imp-A", 2.0 * area_scale, 3.10 + s, 0.035),
        TruePeak("imp-B", 3.5 * area_scale, 6.40 + s, 0.045, 0.040),
        TruePeak("main", 400.0 * area_scale, 9.00 + s, 0.055, 0.030),
        TruePeak("imp-C", 6.0 * area_scale, 9.42 + s, 0.055, 0.030),
        TruePeak("imp-D", 1.2 * area_scale, 14.20 + s, 0.070),
    ]
