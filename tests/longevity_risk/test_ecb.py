"""Yield curve of the ECB, from a text in the format of its Data Portal."""

import pytest

from longevity_risk.data import SVENSSON_COLUMNS, cache, ecb

PARAMETERS = dict(zip(SVENSSON_COLUMNS, [2.0, 1.0, -1.0, 2.0, 1.5, 10.0]))
ROWS = [
    f"YC.B.U2.EUR.4F.G_N_A.SV_C_YM.{name},2024-12-31,{value}"
    for name, value in reversed(PARAMETERS.items())
]


def test_parameters_from_the_cached_file(tmp_path, monkeypatch):
    monkeypatch.setenv("LONGEVITY_RISK_DATA_DIR", str(tmp_path))
    path = cache.cache_dir("ecb") / "yc_svensson_2024-12-01_2024-12-31.csv"
    path.write_text("\n".join(["KEY,TIME_PERIOD,OBS_VALUE", *ROWS]), encoding="utf-8")
    table = ecb.svensson_parameters("2024-12-01", "2024-12-31")
    assert list(table) == SVENSSON_COLUMNS
    assert table.loc["2024-12-31"].to_dict() == PARAMETERS
    assert "European Central Bank" in table.attrs["source"]


def test_a_missing_parameter_is_an_error():
    with pytest.raises(ValueError, match="missing parameters.*BETA0"):
        ecb.parse_yield_curve_csv("\n".join(["KEY,TIME_PERIOD,OBS_VALUE", *ROWS[:-1]]))
