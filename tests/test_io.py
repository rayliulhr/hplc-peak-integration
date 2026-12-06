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


# --- vendor text layouts (hand-written copies of the structure of public example
# --- exports in github.com/PlethoraChutney/Appia test-files; values invented)

def _trace(n=600, dt=1 / 120):
    t = np.arange(n) * dt
    y = 1000 + 40000 * np.exp(-0.5 * ((t - 2.5) / 0.05) ** 2)
    return t, y


def test_utf16_csv(tmp_path):
    t, y = _trace()
    f = tmp_path / "u16.csv"
    f.write_bytes(("Time (min),Signal (mAU)\n" + "".join(f"{a:.5f},{b:.2f}\n" for a, b in zip(t, y))).encode("utf-16"))
    c = read_chromatogram(f)
    assert len(c.time) == len(t) and c.signal.max() == pytest.approx(y.max(), rel=1e-6)


def test_shimadzu_labsolutions_ascii(tmp_path):
    t, y = _trace()
    sec = lambda name, scale: (  # noqa: E731
        f"[LC Chromatogram({name})]\nInterval(msec)\t500\n# of Points\t{len(t)}\nStart Time(min)\t0.000\n"
        "Intensity Units\tmV\nIntensity Multiplier\t0.001\nR.Time (min)\tIntensity\n"
        + "".join(f"{a:.5f}\t{int(b * scale)}\n" for a, b in zip(t, y)) + "\n")
    text = ("[Header]\nApplication Name\tLabSolutions\n\n[Sample Information]\nSample Name\tStd-1\n\n"
            "[Peak Table(Detector A)]\n# of Peaks\t2\nPeak#\tR.Time\tI.Time\tF.Time\tArea\tHeight\n"
            "1\t2.500\t2.300\t2.700\t123456\t40000\n2\t1.000\t0.900\t1.100\t999\t10\n\n"
            + sec("Detector A-Ch1", 1) + sec("Detector B-Ch1", 2))
    f = tmp_path / "shim.txt"
    f.write_text(text.replace("\n", "\r\n"), encoding="latin-1")
    a = read_chromatogram(f)
    assert a.metadata["channel"] == "Detector A-Ch1" and a.name == "Std-1"
    assert len(a.time) == len(t) and a.time[-1] == pytest.approx(t[-1], abs=1e-4)
    assert a.signal.max() == pytest.approx(41.0, rel=1e-3)  # x Intensity Multiplier
    assert "Peak#" not in a.metadata  # peak table not mistaken for metadata or data
    b = read_chromatogram(f, channel="Detector B")
    assert b.signal.max() == pytest.approx(82.0, rel=1e-3)
    assert read_chromatogram(f, channel=1).metadata["channel"] == "Detector B-Ch1"
    with pytest.raises(ValueError):
        read_chromatogram(f, channel="Detector C")


def test_empower_arw_minutes_not_seconds(tmp_path):
    # the sample name contains "SEC"; it must not be taken as a column header in seconds
    t, y = _trace()
    text = ('"SampleName"\t"Channel"\t"Sample Set Name"\n"SEC_08"\t"2475ChA ex280/em350"\t"Set1"\n'
            + "".join(f"{a:.7g}\t{b:.4f}\n" for a, b in zip(t, y)))
    f = tmp_path / "run.arw"
    f.write_text(text.replace("\n", "\r"))  # Empower writes CR-only line ends
    c = read_chromatogram(f)
    assert c.time[-1] == pytest.approx(t[-1])
    assert c.name == "SEC_08"
    assert c.metadata["Channel"] == "2475ChA ex280/em350"
    assert c.metadata["format"] == "Waters Empower ARW"


def test_refuses_non_increasing_time_column(tmp_path):
    f = tmp_path / "table.txt"
    rows = ["Peak#\tR.Time\tArea"] + [f"{i}\t{(7 * i) % 13 / 2}\t{100 * i}" for i in range(1, 40)]
    f.write_text("\n".join(rows))
    with pytest.raises(ValueError, match="not increasing"):
        read_chromatogram(f, time_col="R.Time", signal_col="Area")
