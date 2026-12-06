"""Write the synthetic example batch to data/synthetic/ (deterministic).

Six replicate injections of a drug-substance-like sample with a slow upward
retention-time drift (+0.004 min per injection), ±0.3 % injection-volume
scatter, a drifting baseline and white noise. Every file is labelled
SYNTHETIC; ground truth is written to data/synthetic/ground_truth.csv.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from hplckit.io import write_chromatogram
from hplckit.simulate import demo_sample, simulate

OUT = Path(__file__).resolve().parents[1] / "data" / "synthetic"
DRIFT = 0.004  # min / injection


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(2026)
    rows = []
    for k in range(6):
        scale = 1 + rng.normal(0, 0.003)
        peaks = demo_sample(rt_shift=DRIFT * k, area_scale=scale)
        chrom, _ = simulate(peaks, seed=500 + k, name=f"sample_inj{k + 1:02d}",
                            baseline={"offset": 2.0 + 0.1 * k})
        chrom.metadata.update({"Injection": k + 1, "Detector": "UV 254 nm (simulated)", "Units": "mAU"})
        write_chromatogram(chrom, OUT / f"sample_inj{k + 1:02d}.csv")
        total = sum(p.area for p in peaks)
        for p in peaks:
            d = p.truth()
            rows.append({"injection": k + 1, "peak": p.name, "true_rt": d["rt"], "true_area": p.area,
                         "true_area_pct": 100 * p.area / total, "true_plates": d["plates"],
                         "true_tailing": d["tailing"]})
    pd.DataFrame(rows).to_csv(OUT / "ground_truth.csv", index=False, float_format="%.6g")
    print(f"wrote 6 runs and ground_truth.csv to {OUT}")


if __name__ == "__main__":
    main()
