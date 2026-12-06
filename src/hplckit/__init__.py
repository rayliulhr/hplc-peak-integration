"""hplckit: HPLC peak integration and purity reporting."""

__version__ = "0.1.0"

from .baseline import asls, correct_baseline, noise_sd
from .deconv import deconvolve, fit_group
from .drift import rt_drift
from .io import Chromatogram, read_chromatogram, write_chromatogram
from .models import emg, gaussian
from .peaks import Peak, add_shoulders, detect_peaks
from .pipeline import AnalysisConfig, BatchResult, RunResult, analyze, analyze_batch
from .suitability import SSTCriteria, peak_shape, percent_rsd, resolution

__all__ = [
    "AnalysisConfig",
    "BatchResult",
    "Chromatogram",
    "Peak",
    "RunResult",
    "SSTCriteria",
    "add_shoulders",
    "analyze",
    "analyze_batch",
    "asls",
    "correct_baseline",
    "deconvolve",
    "detect_peaks",
    "emg",
    "fit_group",
    "gaussian",
    "noise_sd",
    "peak_shape",
    "percent_rsd",
    "read_chromatogram",
    "resolution",
    "rt_drift",
    "write_chromatogram",
]
