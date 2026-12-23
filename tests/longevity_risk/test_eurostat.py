"""Deaths and exposures of Eurostat, from documents in the format of the API."""

import json

import numpy as np
import pytest

from longevity_risk.data import cache, eurostat

DIMENSIONS = {
    "freq": ["A"],
    "unit": ["NR"],
    "sex": ["M"],
    "age": ["TOTAL", "Y_LT1", "Y65", "Y_OPEN"],
    "geo": ["IT"],
    "time": ["2021", "2022", "2023"],
}


def document(values: dict) -> dict:
    """JSON-stat dataset in the sparse layout of Eurostat, from the positions of its values."""
    codes = {
        name: {"category": {"index": {code: i for i, code in enumerate(labels)}}}
        for name, labels in DIMENSIONS.items()
    }
    sizes = [len(labels) for labels in DIMENSIONS.values()]
    shape = {"version": "2.0", "class": "dataset", "id": list(DIMENSIONS), "size": sizes}
    return {**shape, "dimension": codes, "value": {str(k): v for k, v in values.items()}}


DEATHS = document({0: 300_000, 3: 1000, 4: 1100, 5: 1200, 6: 5000, 8: 5200, 9: 800})
POPULATION = document({
    3: 200_000,
    4: 198_000,
    5: 196_000,
    6: 300_000,
    7: 302_000,
    8: 304_000,
})


def test_long_table_of_a_sparse_and_of_a_dense_document():
    frame = eurostat.parse_jsonstat(DEATHS)
    assert list(frame) == ["freq", "unit", "sex", "age", "geo", "time", "value"]
    observed = frame.set_index(["age", "time"])["value"]
    assert observed["Y65", "2023"] == 5200 and observed["TOTAL", "2021"] == 300_000
    assert ("Y65", "2022") not in observed.index  # missing
    dense = {**DEATHS, "value": [DEATHS["value"].get(str(k)) for k in range(12)]}
    assert eurostat.parse_jsonstat(dense).equals(frame)


def test_codes_are_read_in_the_order_of_their_positions():
    shuffled = json.loads(json.dumps(DEATHS))
    index = shuffled["dimension"]["age"]["category"]["index"]
    shuffled["dimension"]["age"]["category"]["index"] = dict(reversed(index.items()))
    assert eurostat.parse_jsonstat(shuffled).equals(eurostat.parse_jsonstat(DEATHS))


def test_age_codes():
    codes = ("Y_LT1", "Y1", "Y99", "Y_OPEN", "TOTAL", "UNK")
    assert [eurostat.age_to_int(code) for code in codes] == [0, 1, 99, None, None, None]


def test_exposure_is_the_average_of_two_january_populations():
    frames = (eurostat.parse_jsonstat(document) for document in (DEATHS, POPULATION))
    D, E = eurostat.exposure_tables(*frames, ages=[0, 65])
    # 2023 has no population a year later, and 2022 no deaths at 65.
    assert list(D) == list(E) == [2021]
    assert E[2021].to_dict() == {0: (200_000 + 198_000) / 2, 65: (300_000 + 302_000) / 2}
    assert D[2021].to_dict() == {0: 1000, 65: 5000}


def test_a_gap_in_the_population_leaves_out_two_years():
    ages = document({k: 100.0 for k in range(3, 9)})
    deaths, population = eurostat.parse_jsonstat(ages), eurostat.parse_jsonstat(ages)
    D, _ = eurostat.exposure_tables(deaths, population[population["time"] != "2022"], [0, 65])
    assert D.empty  # neither 2021 nor 2022 has both populations


@pytest.fixture
def cached(tmp_path, monkeypatch):
    """Cache with two countries, the second without deaths in 2022."""
    monkeypatch.setenv("LONGEVITY_RISK_DATA_DIR", str(tmp_path))
    everything = {k: 1000.0 + k for k in range(3, 9)}
    for geo, deaths in (("AA", everything), ("BB", {**everything, 7: None})):
        for name, values in (("demo_magec", deaths), ("demo_pjan", everything)):
            path = cache.cache_dir("eurostat") / f"{name}_geo-{geo}_sex-F_unit-NR.json"
            path.write_text(json.dumps(document(values)), encoding="utf-8")


def test_tables_from_the_cache(cached):
    D, E = eurostat.deaths_and_exposures("AA", "F", [0, 65])
    assert list(D) == [2021, 2022] and D.index.name == "age" and D.columns.name == "year"
    np.testing.assert_allclose(E[2022], [1004.5, 1007.5])
    assert D.attrs["source"].endswith("geo=AA, sex=F")
    D, _ = eurostat.deaths_and_exposures("AA", "F", [0, 65], first_year=2022)
    assert list(D) == [2022]


def test_a_panel_has_the_years_of_every_country(cached):
    D, E = eurostat.panel(["AA", "BB"], "F", [0, 65])
    assert list(D) == list(E) == ["AA", "BB"]
    assert all(list(table) == [2021] for table in (*D.values(), *E.values()))
