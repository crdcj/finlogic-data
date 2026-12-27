"""Fields of the fixed-width B3 file (SeriesHistoricas_Layout.pdf)."""

import zipfile

from src import p3_b3 as p3


def test_price_and_volume_are_read_in_reais(tmp_path):
    fields = {
        0: "01",
        2: "20261223",
        10: "02",
        12: "PETR4",
        24: "010",
        39: "PN",
        108: f"{3050:013d}",  # R$ 30.50
        170: f"{246_230_000_012:018d}",  # R$ 2,462,300,000.12
        210: f"{1:07d}",
    }
    line = [" "] * 245
    for start, text in fields.items():
        line[start : start + len(text)] = text
    path = tmp_path / "prices.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("prices.txt", "\n".join(["00HEADER", "".join(line), "99END"]))

    df = p3.process_df(p3.read_raw_file(path))

    assert df.select("most_traded_stock", "close_price", "volume").rows() == [
        ("PETR4", 30.5, 2_462_300_000.12)
    ]
