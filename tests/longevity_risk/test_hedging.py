"""Index hedge: exact deterministic limits, rates of the index and bounds of the effectiveness."""

from dataclasses import replace

import numpy as np
import pytest

from longevity_risk import hedging, li_lee
from longevity_risk.data import synthetic
from longevity_risk.life_table import annuity_due, q_from_m

COUNTRIES = ("AA", "BB", "CC")
DISCOUNT = 1.03 ** -np.arange(47.0)


@pytest.fixture(scope="module")
def hedge():
    D, E = synthetic.panel(COUNTRIES, ages=range(50, 90), first_year=1980, last_year=2024)
    fit = li_lee.fit_li_lee(D, E, COUNTRIES)
    return hedging.IndexHedge(fit, li_lee.fit_dynamics(fit), "AA", DISCOUNT)


@pytest.fixture(scope="module")
def certain(hedge):
    """The hedge without uncertainty on mortality."""
    dynamics = replace(hedge.dynamics, drift_se=0.0, cov=0.0 * hedge.dynamics.cov)
    return replace(hedge, dynamics=dynamics)


def test_liability_on_the_central_path_is_the_annuity(certain):
    ages, a, B, b = certain.fit.extended("AA")
    K, k = certain.dynamics.central_path("AA", 46)
    ages = 65 - ages[0] + np.arange(46)
    q = q_from_m(np.exp(a[ages] + B[ages] * K + b[ages] * k))
    q[-1] = 1.0
    states = certain.dynamics.simulate(["AA"], 46, 3, seed=2)
    for horizon in (1, 10, 25):  # the split does not matter without uncertainty
        value = replace(certain, horizon=horizon).liability(states)
        np.testing.assert_allclose(value, annuity_due(q, DISCOUNT), rtol=1e-12)


def test_deaths_of_a_finite_fund_have_the_binomial_mean(certain):
    states = certain.dynamics.simulate(["AA"], 46, 4000, seed=2)
    large, small = certain.liability(states), certain.liability(states, n_lives=100, seed=3)
    assert large.std() < 1e-12
    assert small.mean() == pytest.approx(large.mean(), abs=4 * small.std() / 4000**0.5)
    fewer = certain.liability(states, n_lives=25, seed=3)
    assert fewer.std() == pytest.approx(2 * small.std(), rel=0.06)


def test_rates_of_the_index_are_those_of_the_last_year_of_the_hedge(hedge):
    states, fit = hedge.dynamics.simulate(["AA", "BB"], 12, 50, seed=3), hedge.fit
    rates = hedge.index_rates("BB", states, [70, 80])
    for column, i in enumerate((20, 30)):
        own = fit.b["BB"][i] * states["BB"][:, 9]
        expected = q_from_m(np.exp(fit.a["BB"][i] + fit.B[i] * states["K"][:, 9] + own))
        np.testing.assert_allclose(rates[:, column], expected, rtol=1e-12)


def test_effectiveness_of_a_perfect_and_of_a_useless_hedge():
    rng = np.random.default_rng(4)
    payoffs = rng.standard_normal((2, 5000, 2))
    exact = hedging.effectiveness(3 - payoffs @ [2, 1], payoffs)
    assert exact["variance reduction"] == pytest.approx(1.0)
    np.testing.assert_allclose(exact["notionals"], [-2, -1])
    useless = hedging.effectiveness(rng.standard_normal((2, 5000)), payoffs)
    assert abs(useless["variance reduction"]) < 0.01 and abs(useless["VaR reduction"]) < 0.05


def test_measures_of_a_known_hedge():
    # The instrument explains 0.8 of the liability and leaves independent noise of size 0.6.
    rng = np.random.default_rng(5)
    payoff, noise = rng.standard_normal((2, 2, 200_000))
    result = hedging.effectiveness(5 + 0.8 * payoff + 0.6 * noise, payoff[:, :, None])
    assert result["notionals"][0] == pytest.approx(0.8, abs=0.01)
    assert result["variance reduction"] == pytest.approx(0.64, abs=0.01)
    assert result["sd reduction"] == pytest.approx(0.40, abs=0.01)
    assert result["VaR reduction"] == pytest.approx(0.40, abs=0.02)
    assert result["unhedged VaR"] == pytest.approx(2.576, rel=0.02)  # normal quantile at 99.5%
    assert result["hedged sd"] == pytest.approx(0.6, rel=0.01)


def test_the_hedge_is_evaluated_on_other_scenarios():
    rng = np.random.default_rng(6)
    liability, payoffs = rng.standard_normal((2, 60)), rng.standard_normal((2, 60, 20))
    result = hedging.effectiveness(liability, payoffs)
    assert result["variance reduction"] < 0  # twenty useless instruments fitted to sixty points


def test_table_by_fund_index_and_instruments(hedge):
    forwards = {"one": [75], "four": [70, 75, 80, 85]}
    table = hedge.compare(["AA", "BB"], forwards, 3000, seeds=(5, 6), fund_sizes=(0, 500))
    assert table.index.names == ["fund size", "index", "q-forwards"] and len(table) == 8
    share = table["variance reduction"].astype(float)
    assert share["infinite", "AA", "four"] > 0.9 > share["500 lives", "AA", "four"]
    assert share["infinite", "AA", "one"] > share["infinite", "BB", "one"]
    samples = [hedge.dynamics.simulate(["AA", "BB"], 46, 3000, seed) for seed in (5, 6)]
    values = [hedge.liability(states, 500, seed) for seed, states in enumerate(samples, 1)]
    rates = [hedge.index_rates("BB", states, [75]) for states in samples]
    expected = hedging.effectiveness(values, rates)
    assert table.loc[("500 lives", "BB", "one"), "hedged VaR"] == expected["hedged VaR"]
