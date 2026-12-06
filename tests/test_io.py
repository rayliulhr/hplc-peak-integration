import numpy as np
import pytest

from hplckit.io import Chromatogram, read_chromatogram, write_chromatogram


def test_round_trip_keeps_data_and_metadata(tmp_path, demo):
    chrom, _, _ = demo
    f = tmp_path / "run.csv"
    write_chromatogram(chrom, f)
    back = read_chromatogram(f)
    assert np.allclose(back.time, chrom.time, atol=1e-5)
    assert np.allclose(back.signal, chrom.signal, atol=1e-5)
    assert back.is_synthetic
    assert back.name == chrom.name


def test_metadata_block_and_seconds(tmp_path):
    t = np.arange(0, 600, 0.5)
    f = tmp_path / "export.csv"
    lines = ["Sample Name,Lot 7", "Injection,3", "Wavelength,254 nm", "", "Time (s),Absorbance (mAU)"]
    lines += [f"{a},{np.sin(a / 50):.4f}" for a in t]
    f.write_text("\n".join(lines))
    c = read_chromatogram(f)
    assert c.name == "Lot 7"
    assert c.metadata["Wavelength"] == "254 nm"
    assert c.time[-1] == pytest.approx(599.5 / 60)
    assert c.metadata["signal_column"] == "Absorbance (mAU)"


def test_semicolon_decimal_comma_and_column_choice(tmp_path):
    f = tmp_path / "eu.txt"
    rows = ["Zeit;Kanal A;Kanal B"] + [f"{i * 0.01:.2f}".replace(".", ",") + f";{i};{2 * i}" for i in range(50)]
    f.write_text("\n".join(rows))
    c = read_chromatogram(f, signal_col="Kanal B")
    assert c.time[1] == pytest.approx(0.01)
    assert c.signal[3] == 6


def test_headerless_tab_file(tmp_path):
    f = tmp_path / "raw.tsv"
    f.write_text("\n".join(f"{i / 10}\t{i % 7}" for i in range(30)))
    c = read_chromatogram(f)
    assert len(c.time) == 30 and c.signal[8] == 1


def test_rejects_files_without_data(tmp_path):
    f = tmp_path / "bad.csv"
    f.write_text("just,text\nno,numbers\n")
    with pytest.raises(ValueError):
        read_chromatogram(f)


def test_chromatogram_validates_time():
    with pytest.raises(ValueError):
        Chromatogram(np.r_[np.arange(10), 5.0], np.zeros(11))
