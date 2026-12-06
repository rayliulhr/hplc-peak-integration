"""Deconvolution of overlapping peaks by least-squares fitting of peak models.

A group of unresolved peaks is fitted with a sum of Gaussians or exponentially
modified Gaussians (EMG). For EMG the exponential time constant τ is shared by
the peaks in a group by default: neighbouring peaks see the same column and
extra-column broadening, and a shared τ keeps the fit identifiable.

``model="auto"`` tries, in order, Gaussian, EMG with shared τ and EMG with one
τ per peak, and moves to the more complex model only if it lowers AIC by more
than ``aic_margin`` (10).

Fit QC: when the noise SD is given, a fit whose RMS residual exceeds
``max_resid_ratio`` × noise is rejected and not written back to the peaks. A
benchmark with simulated bi-Gaussian peaks (a shape neither model describes)
showed that such fits can misallocate area by tens of percent, while correct
models leave residuals at the noise level (ratio ≈ 0.9).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from .models import emg, gaussian
from .peaks import Peak


@dataclass
class GroupFit:
    model: str
    params: list[dict]
    t: np.ndarray
    y: np.ndarray
    fitted: np.ndarray
    rss: float
    aic: float
    r2: float
    success: bool
    resid_ratio: float = float("nan")  # RMS residual / noise SD
    rejected: bool = False

    def component(self, i: int, t: np.ndarray) -> np.ndarray:
        p = self.params[i]
        if self.model == "gaussian":
            return gaussian(t, p["area"], p["mu"], p["sigma"])
        return emg(t, p["area"], p["mu"], p["sigma"], p["tau"])


def _sigma0(t, y, p: Peak) -> float:
    """Initial σ from the half-height half-width on the side away from neighbours."""
    a = p.apex_idx
    half = y[a] / 2
    r = a
    while r < len(y) - 1 and y[r] > half and r < p.end_idx:
        r += 1
    l = a
    while l > 0 and y[l] > half and l > p.start_idx:
        l -= 1
    hw = min(t[r] - t[a], t[a] - t[l])
    dt = t[1] - t[0]
    return max(hw / 1.1774, 2 * dt)


def fit_group(
    t: np.ndarray,
    y: np.ndarray,
    members: list[Peak],
    model: str = "gaussian",
    shared_tau: bool = True,
    pad_frac: float = 0.02,
) -> GroupFit:
    t = np.asarray(t, float)
    y = np.asarray(y, float)
    s = members[0].start_idx
    e = members[-1].end_idx
    pad = max(3, int(pad_frac * (e - s)))
    s, e = max(0, s - pad), min(len(t) - 1, e + pad)
    tw, yw = t[s : e + 1], y[s : e + 1]
    dt = float(np.median(np.diff(tw)))
    span = tw[-1] - tw[0]
    m = len(members)

    x0, lo, hi = [], [], []
    total = max(float(np.trapezoid(np.clip(yw, 0, None), tw)), 1e-12)
    sig0 = []
    for p in members:
        sg = _sigma0(t, y, p)
        sig0.append(sg)
        area0 = max(p.area, 1e-3 * total)
        mu0 = p.rt if model == "gaussian" else p.rt - 0.3 * sg
        x0 += [area0, mu0, sg]
        lo += [0.0, tw[0], 0.5 * dt]
        hi += [5 * total, tw[-1], span / 2]
    ntau = 0
    if model == "emg":
        ntau = 1 if shared_tau else m
        for k in range(ntau):
            x0.append(0.5 * (np.mean(sig0) if shared_tau else sig0[k]))
            lo.append(0.01 * dt)
            hi.append(span / 2)
    x0 = np.clip(np.array(x0), np.array(lo) + 1e-12, np.array(hi) - 1e-12)

    def unpack(x):
        out = []
        for i in range(m):
            d = {"area": x[3 * i], "mu": x[3 * i + 1], "sigma": x[3 * i + 2]}
            if model == "emg":
                d["tau"] = x[3 * m] if shared_tau else x[3 * m + i]
            out.append(d)
        return out

    def predict(x, tt):
        f = np.zeros_like(tt)
        for d in unpack(x):
            if model == "gaussian":
                f += gaussian(tt, d["area"], d["mu"], d["sigma"])
            else:
                f += emg(tt, d["area"], d["mu"], d["sigma"], d["tau"])
        return f

    scale = max(float(np.max(np.abs(yw))), 1e-12)
    res = least_squares(
        lambda x: (predict(x, tw) - yw) / scale,
        x0,
        bounds=(lo, hi),
        x_scale="jac",
        max_nfev=4000,
    )
    fitted = predict(res.x, tw)
    rss = float(np.sum((yw - fitted) ** 2))
    n = len(yw)
    k = len(res.x)
    aic = n * np.log(max(rss, 1e-300) / n) + 2 * k
    sst = float(np.sum((yw - yw.mean()) ** 2))
    return GroupFit(
        model=model,
        params=unpack(res.x),
        t=tw,
        y=yw,
        fitted=fitted,
        rss=rss,
        aic=float(aic),
        r2=1 - rss / sst if sst > 0 else np.nan,
        success=bool(res.success),
    )


def deconvolve(
    t: np.ndarray,
    y: np.ndarray,
    members: list[Peak],
    model: str = "auto",
    shared_tau: bool = True,
    aic_margin: float = 10.0,
    noise: float | None = None,
    max_resid_ratio: float = 3.0,
) -> GroupFit:
    """Fit a group and write fitted areas and apex times back to its peaks
    (unless the fit is rejected by the residual check)."""
    if model == "auto":
        fit = fit_group(t, y, members, "gaussian")
        options = [True, False] if len(members) <= 4 else [True]
        for shared in options:
            try:
                em = fit_group(t, y, members, "emg", shared_tau=shared)
            except (ValueError, FloatingPointError):
                continue
            if em.aic < fit.aic - aic_margin:
                fit = em
    else:
        fit = fit_group(t, y, members, model, shared_tau=shared_tau)

    if noise is not None and noise > 0:
        fit.resid_ratio = float(np.sqrt(fit.rss / len(fit.t)) / noise)
        if fit.resid_ratio > max_resid_ratio:
            fit.rejected = True
            for p in members:
                p.params["fit_rejected_resid_ratio"] = fit.resid_ratio
            return fit

    fine = np.linspace(fit.t[0], fit.t[-1], max(2000, 10 * len(fit.t)))
    for i, p in enumerate(members):
        comp = fit.component(i, fine)
        p.area = float(fit.params[i]["area"])
        p.rt = float(fine[int(np.argmax(comp))])
        p.height = float(np.max(comp))
        p.method = f"fit-{fit.model}"
        p.params.update({k: float(v) for k, v in fit.params[i].items()})
        p.params["fit_r2"] = fit.r2
    return fit
