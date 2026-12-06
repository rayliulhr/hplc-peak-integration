from hplckit.__main__ import main
from hplckit.io import write_chromatogram
from hplckit.pipeline import analyze_batch
from hplckit.report import write_html, write_pdf
from hplckit.simulate import demo_sample, simulate


def _batch(n=3):
    return [simulate(demo_sample(rt_shift=0.005 * k), seed=k, name=f"inj{k + 1}")[0] for k in range(n)]


def test_html_and_pdf(tmp_path):
    b = analyze_batch(_batch())
    h = write_html(b, tmp_path / "r.html").read_text()
    assert "Synthetic data" in h and "Retention-time drift" in h and "inj3" in h
    assert h.count("data:image/png;base64") == 4
    pdf = write_pdf(b, tmp_path / "r.pdf")
    assert pdf.read_bytes()[:4] == b"%PDF" and pdf.stat().st_size > 10_000


def test_cli(tmp_path, capsys):
    files = []
    for c in _batch(2):
        f = tmp_path / f"{c.name}.csv"
        write_chromatogram(c, f)
        files.append(str(f))
    assert main(files + ["-o", str(tmp_path / "out"), "--no-pdf"]) == 0
    assert (tmp_path / "out" / "report.html").exists()
    assert (tmp_path / "out" / "summary.csv").exists()
    assert "purity_pct" in capsys.readouterr().out


def test_blank_injection_in_batch(tmp_path):
    import numpy as np

    from hplckit.io import Chromatogram

    rng = np.random.default_rng(0)
    t = np.arange(0, 20, 1 / 300)
    blank = Chromatogram(t, 2 + 0.1 * t + rng.normal(0, 0.05, t.size), name="blank")
    b = analyze_batch([blank] + _batch(3))
    assert b.runs[0].peaks == [] and b.runs[0].sst()["no_peaks"]
    assert b.drift is not None and b.drift.table["run"].nunique() == 3
    assert b.replicate_precision()["n"] == 3
    assert "blank?" in write_html(b, tmp_path / "r.html").read_text()
    assert write_pdf(b, tmp_path / "r.pdf").exists()
