"""The synthetic data can replace the official ones: same functions, same arguments."""

import inspect

import numpy as np
import pytest

from longevity_risk import data

LOADERS = [name for name in data.__all__ if hasattr(data.synthetic, name) and name.islower()]


def test_every_loader_of_the_notebooks_has_a_stand_in():
    official = {name for name in data.__all__ if callable(getattr(data, name))}
    assert official - set(LOADERS) == {"cache_dir", "repository_root"}


@pytest.mark.parametrize("name", LOADERS)
def test_a_stand_in_takes_the_same_arguments(name):
    official, synthetic = (
        inspect.signature(getattr(module, name)).parameters for module in (data, data.synthetic)
    )
    shared = {k: p.default for k, p in official.items() if k != "refresh"}
    assert shared == {k: p.default for k, p in list(synthetic.items())[: len(shared)]}
    assert all(p.default is not p.empty for p in list(synthetic.values())[len(shared) :])


def test_deaths_come_from_the_known_parameters():
    ages = range(60, 80)
    D, E, true = data.synthetic.lee_carter_population(ages, range(2000, 2010), population=1e9)
    assert true["bx"].sum() == pytest.approx(1.0) and true["kt"].sum() == pytest.approx(0.0)
    log_rates = true["ax"][:, None] + true["bx"][:, None] * true["kt"]
    # Millions of deaths in every cell: their relative noise is below one per thousand.
    np.testing.assert_allclose(np.log(D / E), log_rates, atol=5e-3)
    again, _, _ = data.synthetic.lee_carter_population(ages, range(2000, 2010), population=1e9)
    assert again.equals(D)


def test_populations_by_sex_and_by_country():
    men, women = (data.synthetic.deaths_and_exposures("IT", sex)[0] for sex in "MF")
    assert men.shape == (50, 49) and women.to_numpy().sum() < 0.8 * men.to_numpy().sum()
    D, E = data.synthetic.panel(["AA", "BB"], first_year=2000, last_year=2010)
    assert list(D["AA"]) == list(range(2000, 2011)) and D["AA"].index.equals(E["BB"].index)
    assert not D["AA"].equals(D["BB"])


def test_members_of_the_pension_fund():
    members = data.synthetic.pensioners(n=5000)
    assert members["age"].between(60, 95).all() and (members["pension"] > 0).all()
    medians = members.groupby("sex")["pension"].median()
    assert medians["M"] == pytest.approx(18_000, rel=0.05)
    assert medians["F"] == pytest.approx(14_000, rel=0.05)
    assert (members["sex"] == "M").mean() == pytest.approx(0.6, abs=0.03)
