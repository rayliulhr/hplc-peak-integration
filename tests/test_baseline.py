import numpy as np
import pytest

from hplckit.baseline import asls, correct_baseline, default_lambda, noise_sd


def test_noise_estimate_close_to_truth(demo):
    chrom, _, _ = demo
    assert abs(noise_sd(chrom.signal) / 0.05 - 1) < 0.15


def test_baseline_recovers_drift_under_tall_peaks(demo):
    chrom, base, _ = demo
    z, _ = correct_baseline(chrom.time, chrom.signal)
    rmse = np.sqrt(np.mean((z - base) ** 2))
    assert rmse < 0.2 * 0.05  # well below the noise SD
    assert np.max(np.abs(z - base)) < 0.05


def test_plain_asls_is_biased_by_a_tall_peak(demo):
    """Documents why the refinement step exists."""
    chrom, base, _ = demo
    z = asls(chrom.signal, lam=default_lambda(chrom.time), p=0.001)
    refined, _ = correct_baseline(chrom.time, chrom.signal)
    assert np.sqrt(np.mean((z - base) ** 2)) > 10 * np.sqrt(np.mean((refined - base) ** 2))


def test_default_lambda_scales_with_sampling_rate():
    t5 = np.arange(0, 10, 1 / 300)
    t10 = np.arange(0, 10, 1 / 600)
    assert default_lambda(t10) / default_lambda(t5) == pytest.approx(16.0, rel=1e-6)


def test_asls_matches_independent_implementation(demo):
    """Cross-check against pybaselines (optional test dependency)."""
    pb = pytest.importorskip("pybaselines.whittaker")
    chrom, _, _ = demo
    for lam, p in ((1e6, 0.01), (1e8, 0.001)):
        ours = asls(chrom.signal, lam=lam, p=p, niter=50)
        ref, _ = pb.asls(chrom.signal, lam=lam, p=p, max_iter=50, tol=1e-12)
        assert np.max(np.abs(ours - ref)) < 1e-4
