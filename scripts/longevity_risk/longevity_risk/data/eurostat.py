"""Eurostat: deaths and exposures to risk by age and sex.

Two datasets of the dissemination API, in JSON-stat format
(https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/<dataset>):

- `demo_magec`: deaths by age and sex, persons;
- `demo_pjan`: population on 1 January by age and sex, persons.

The central exposure of a year is approximated by the average of the populations on 1 January of the
year and of the next one, the approach of Eurostat for its death rates by age.
"""

from __future__ import annotations

import json
import re
import urllib.parse

import numpy as np
import pandas as pd

from .cache import cache_dir, download

EUROSTAT_URL = (
    "https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/{dataset}?{query}"
)
# Countries with deaths and population by single age up to 89 since 1998, besides Italy.
PEERS = ("FR", "DE", "ES", "NL", "BE", "AT", "SE", "DK", "PT", "CH", "FI", "NO")

# --------------------------------------------------------------------------- downloads


def parse_jsonstat(document: dict) -> pd.DataFrame:
    """Convert a JSON-stat 2.0 dataset into a long table (one column per dimension + value)."""
    dims, sizes = document["id"], document["size"]
    codes = []
    for dim in dims:
        index = document["dimension"][dim]["category"]["index"]
        codes.append(index if isinstance(index, list) else sorted(index, key=index.get))
    values = document["value"]  # a list, or the positions and values of the known observations
    items = values.items() if isinstance(values, dict) else enumerate(values)
    known = {int(position): value for position, value in items if value is not None}
    flat = np.array(list(known), dtype=np.int64)
    strides = np.cumprod([1] + sizes[::-1])[:-1][::-1]
    table = {
        dim: np.asarray(labels, dtype=object)[(flat // stride) % size]
        for dim, stride, size, labels in zip(dims, strides, sizes, codes)
    }
    table["value"] = np.array(list(known.values()), dtype=float)
    return pd.DataFrame(table)


def read_dataset(name: str, refresh=False, **filters) -> pd.DataFrame:
    """A dataset filtered by codes of its dimensions, from the cache or from Eurostat."""
    tag = "_".join(f"{key}-{code}" for key, code in sorted(filters.items()))
    path = cache_dir("eurostat") / f"{name}_{tag}.json"
    if refresh or not path.exists():
        query = urllib.parse.urlencode({"format": "JSON", "lang": "EN", **filters})
        download(EUROSTAT_URL.format(dataset=name, query=query), path)
    return parse_jsonstat(json.loads(path.read_text(encoding="utf-8")))


# --------------------------------------------------------------------------- deaths and exposures


def age_to_int(code: str) -> int | None:
    """Age of a code: 0 for "Y_LT1", 42 for "Y42", None for totals and open groups."""
    if code == "Y_LT1":
        return 0
    match = re.fullmatch(r"Y(\d+)", code)
    return int(match.group(1)) if match else None


def _by_age_and_year(frame: pd.DataFrame) -> pd.DataFrame:
    """Values of a dataset by single age and year."""
    long = frame.assign(age=frame["age"].map(age_to_int), year=frame["time"].astype(int))
    cells = {"index": "age", "columns": "year", "values": "value", "aggfunc": "sum"}
    return long.dropna(subset=["age"]).pivot_table(**cells).rename(index=int)


def exposure_tables(deaths: pd.DataFrame, population: pd.DataFrame, ages) -> tuple:
    """Deaths and central exposures E(x, t) = (P(x, t) + P(x, t + 1)) / 2, by age and year.

    A year is kept if the deaths and the two populations are known at every age.
    """
    D, P = (_by_age_and_year(frame).reindex(list(ages)) for frame in (deaths, population))
    E = 0.5 * (P + P.rename(columns=lambda year: year - 1))  # the population a year later
    years = D.columns.intersection(E.columns)
    complete = D[years].notna().all() & (E[years] > 0).all()
    return D[years].loc[:, complete], E[years].loc[:, complete]


def deaths_and_exposures(
    geo="IT", sex="M", ages=range(50, 100), first_year=None, last_year=None, refresh=False
) -> tuple:
    """Deaths and central exposures by age and year, for a country and a sex ("M" or "F")."""
    datasets = (
        read_dataset(name, refresh, geo=geo, sex=sex, unit="NR")
        for name in ("demo_magec", "demo_pjan")
    )
    D, E = (table.loc[:, first_year:last_year] for table in exposure_tables(*datasets, ages))
    D.attrs["source"] = E.attrs["source"] = (
        f"Eurostat demo_magec and demo_pjan, geo={geo}, sex={sex}"
    )
    return D, E


def panel(
    countries, sex="M", ages=range(50, 90), first_year=None, last_year=None, refresh=False
) -> tuple:
    """Deaths and exposures of several countries in the years known for all: two dictionaries."""
    tables = {
        geo: deaths_and_exposures(geo, sex, ages, first_year, last_year, refresh)
        for geo in countries
    }
    years = sorted(set.intersection(*(set(D.columns) for D, _ in tables.values())))
    return tuple({geo: pair[k][years] for geo, pair in tables.items()} for k in (0, 1))
