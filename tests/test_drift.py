import numpy as np
import pytest

from hplckit.drift import match
from hplckit.pipeline import analyze_batch
from hplckit.simulate import demo_sample, simulate


def test_match_is_one_to_one_with_shift():
    assert match(np.array([1.0, 2.0, 3.0]), np.array([1.52, 2.49, 3.6]), tol=0.05, shift=0.5) == [0, 1, -1]


def test_linear_drift_is_recovered():
    drift = 0.01  # min per injection
    chroms = [simulate(demo_sample(rt_shift=drift * k), seed=100 + k, name=f"inj{k + 1}")[0] for k in range(6)]
    b = analyze_batch(chroms)
    assert b.drift is not None
    assert b.drift.slope_per_injection == pytest.approx(drift, abs=0.001)
    assert (b.drift.summary["found_in"] == 6).all()
    rp = b.replicate_precision()
    assert rp["rsd_area_pct"] < 0.5 and rp["rsd_area_pass"]
