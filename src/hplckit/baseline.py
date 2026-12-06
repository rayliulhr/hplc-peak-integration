"""Baseline estimation and noise.

``asls`` implements asymmetric least squares smoothing (Eilers & Boelens, 2005):
a smooth curve z minimises sum w_i (y_i - z_i)^2 + lam * sum (Δ²z)_i^2, with
weights w_i = p where y_i > z_i (peaks) and 1 - p elsewhere, iterated.
"""

from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve


def noise_sd(y: np.ndarray) -> float:
    """Robust white-noise SD from first differences (MAD / sqrt(2)).

    Peaks and slow drift contribute little to the median of |Δy|, so this is a
    usable noise estimate from a whole chromatogram.
    """
    d = np.diff(np.asarray(y, float))
    mad = np.median(np.abs(d - np.median(d)))
    return float(1.4826 * mad / np.sqrt(2.0))


def default_lambda(time: np.ndarray) -> float:
    """Smoothness that behaves the same at any sampling rate.

    The second-difference penalty scales with (points per minute)^4, so lam is
    scaled from a value tuned at 300 points/min (5 Hz).
    """
    ppm = 1.0 / float(np.median(np.diff(time)))
    return 1e8 * (ppm / 300.0) ** 4


def lambda_for_width(time: np.ndarray, width_min: float) -> float:
    """Smoothness whose characteristic length is ``width_min`` minutes.

    The Whittaker/AsLS smoother follows features longer than about lam**(1/4)
    points, so lam = (width in points)**4. The default (``default_lambda``)
    corresponds to about 0.33 min, suited to HPLC peaks a few seconds wide;
    broad features such as SEC humps need several minutes.
    """
    ppm = 1.0 / float(np.median(np.diff(time)))
    return float((width_min * ppm) ** 4)


def smoothing_width(time: np.ndarray, lam: float) -> float:
    """Inverse of ``lambda_for_width``: characteristic length of ``lam`` in minutes."""
    ppm = 1.0 / float(np.median(np.diff(time)))
    return float(lam ** 0.25 / ppm)


def asls(y: np.ndarray, lam: float = 1e8, p: float = 0.001, niter: int = 10) -> np.ndarray:
    """Asymmetric least squares baseline (Eilers & Boelens 2005)."""
    y = np.asarray(y, float)
    n = y.size
    D = sparse.diags_array([1.0, -2.0, 1.0], offsets=[0, -1, -2], shape=(n, n - 2))
    H = (lam * (D @ D.T)).tocsc()
    w = np.ones(n)
    z = y
    for _ in range(niter):
        W = sparse.diags_array(w, offsets=0, shape=(n, n))
        z = spsolve((W + H).tocsc(), w * y)
        w_new = np.where(y > z, p, 1.0 - p)
        if np.array_equal(w_new, w):
            break
        w = w_new
    return np.asarray(z)


def masked_whittaker(y: np.ndarray, mask: np.ndarray, lam: float) -> np.ndarray:
    """Whittaker smoother with zero weight on masked (peak) points.

    Under a masked region the solution is a smooth interpolation between the
    unmasked points on either side.
    """
    y = np.asarray(y, float)
    n = y.size
    D = sparse.diags_array([1.0, -2.0, 1.0], offsets=[0, -1, -2], shape=(n, n - 2))
    H = (lam * (D @ D.T)).tocsc()
    w = (~mask).astype(float)
    W = sparse.diags_array(w, offsets=0, shape=(n, n))
    return np.asarray(spsolve((W + H).tocsc(), w * y))


def correct_baseline(
    time: np.ndarray,
    y: np.ndarray,
    lam: float | None = None,
    p: float = 0.001,
    niter: int = 10,
    refine: bool = True,
    k: float = 3.0,
    pad_min: float = 0.05,
    max_refine: int = 6,
) -> tuple[np.ndarray, float]:
    """Return (baseline, noise_sd).

    1. AsLS gives a first baseline.
    2. With ``refine`` (default), points more than ``k`` noise SD above the
       current baseline, widened by ``pad_min`` minutes on each side, are
       treated as peak and given zero weight; the remaining points are fitted
       with a symmetric Whittaker smoother. This repeats until the peak mask
       stops changing.

    Plain AsLS lets very tall peaks pull the baseline up (the weight p is small
    but p × residual is not when a peak is 1000× the noise); step 2 removes
    that bias and centres the baseline in the noise band instead of on its
    lower edge.
    """
    from scipy.ndimage import binary_dilation

    time = np.asarray(time, float)
    y = np.asarray(y, float)
    lam = default_lambda(time) if lam is None else lam
    z = asls(y, lam=lam, p=p, niter=niter)
    sd = noise_sd(y)
    if not refine or sd <= 0:
        return z, sd
    dt = float(np.median(np.diff(time)))
    pad = max(1, round(pad_min / dt))
    mask = None
    for _ in range(max_refine):
        new = binary_dilation((y - z) > k * sd, iterations=pad)
        if new.mean() > 0.95:
            break
        if mask is not None and np.array_equal(new, mask):
            break
        mask = new
        z = masked_whittaker(y, mask, lam)
    return z, sd
