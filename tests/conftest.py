import pytest

from hplckit.simulate import demo_sample, simulate


@pytest.fixture(scope="session")
def demo():
    """Synthetic demo chromatogram, its true baseline and true peaks."""
    peaks = demo_sample()
    chrom, base = simulate(peaks, seed=7)
    return chrom, base, peaks
