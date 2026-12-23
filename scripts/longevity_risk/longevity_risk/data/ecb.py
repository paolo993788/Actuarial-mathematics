"""European Central Bank: yield curve of the euro area.

Daily parameters of the Svensson model for the AAA-rated central government bonds (ECB Data Portal,
dataset YC, series YC.B.U2.EUR.4F.G_N_A.SV_C_YM.{BETA0,BETA1,BETA2,BETA3,TAU1,TAU2}).
"""

from __future__ import annotations

import io

import pandas as pd

from .cache import cache_dir, download

YIELD_CURVE_URL = (
    "https://data-api.ecb.europa.eu/service/data/YC/"
    "B.U2.EUR.4F.G_N_A.SV_C_YM.BETA0+BETA1+BETA2+BETA3+TAU1+TAU2"
    "?format=csvdata&startPeriod={start}&endPeriod={end}"
)
SVENSSON_COLUMNS = ["BETA0", "BETA1", "BETA2", "BETA3", "TAU1", "TAU2"]


def parse_yield_curve_csv(text: str) -> pd.DataFrame:
    """Svensson parameters by day from the `csvdata` format of the ECB Data Portal."""
    raw = pd.read_csv(io.StringIO(text))
    parameter = raw["KEY"].str.split(".").str[-1] if "KEY" in raw else raw["DATA_TYPE_FM"]
    long = raw.assign(parameter=parameter, date=pd.to_datetime(raw["TIME_PERIOD"]))
    table = long.pivot_table(index="date", columns="parameter", values="OBS_VALUE", aggfunc="last")
    missing = [c for c in SVENSSON_COLUMNS if c not in table.columns]
    if missing:
        raise ValueError(f"unexpected ECB response, missing parameters: {missing}")
    return table[SVENSSON_COLUMNS].sort_index().astype(float)


def svensson_parameters(start: str, end: str, refresh=False) -> pd.DataFrame:
    """Daily parameters of the AAA yield curve, one column for each of `SVENSSON_COLUMNS`."""
    path = cache_dir("ecb") / f"yc_svensson_{start}_{end}.csv"
    if refresh or not path.exists():
        download(YIELD_CURVE_URL.format(start=start, end=end), path)
    table = parse_yield_curve_csv(path.read_text(encoding="utf-8"))
    table.attrs["source"] = (
        "European Central Bank, euro area yield curves (AAA), Svensson parameters"
    )
    return table
