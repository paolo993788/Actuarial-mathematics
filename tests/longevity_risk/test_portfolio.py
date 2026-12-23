"""Portfolio of pensioners: cash flows, moments of the simulation and exact quantiles."""

import numpy as np
import pandas as pd
import pytest

from longevity_risk import life_table, portfolio, simulation
from longevity_risk.data import synthetic
from longevity_risk.lee_carter import fit_poisson
from longevity_risk.projection import ProjectionModel


@pytest.fixture(scope="module")
def model():
    D, E, _ = synthetic.lee_carter_population(seed=31)
    return ProjectionModel.from_fit(fit_poisson(D, E))


@pytest.fixture(scope="module")
def discount():
    return 1.03 ** -np.arange(0, 100.0)


def group(ages, pensions) -> pd.DataFrame:
    """Men with these ages and pensions."""
    return pd.DataFrame({"sex": "M", "age": ages, "pension": pensions})


def test_indexation_raises_the_factors():
    np.testing.assert_allclose(portfolio.indexed_discount([1.0, 0.9], 0.02), [1.0, 0.918])


def test_single_member_reproduces_the_annuity(model, discount):
    single = simulation.simulate_annuity(model, 70, discount, n_scenarios=500, seed=4)
    options = {"n_scenarios": 500, "idiosyncratic": False, "seed": 4}
    fund = portfolio.simulate({"M": model}, group([70], [12_000.0]), discount, **options)
    np.testing.assert_allclose(fund["systematic"], 12_000 * single["pv_systematic"], rtol=1e-13)
    assert list(fund) == ["M systematic", "systematic"]


def test_one_year_value_is_the_weighted_sum_of_the_members(model, discount):
    ages, pensions = [65, 72, 72, 88], [10_000.0, 5_000.0, 7_000.0, 20_000.0]
    best, values = portfolio.one_year_values({"M": model}, group(ages, pensions), discount, 300, 9)
    expected, central = np.zeros(300), 0.0
    for age, pension in zip(ages, pensions):
        run = simulation.one_year_recalibration(model, age, discount, 300, seed=9)
        expected += pension * run["value"]
        central += pension * model.best_estimate(age, discount)
    np.testing.assert_allclose(values, expected, rtol=1e-12)
    assert best == pytest.approx(central, rel=1e-12)


def test_exact_quantile_with_two_sexes(model, discount):
    # The two models have the same calibration period and share the scenarios of the simulation.
    D, E, _ = synthetic.lee_carter_population(seed=32, drift=-1.0, level=-0.4)
    models = {"M": model, "F": ProjectionModel.from_fit(fit_poisson(D, E))}
    members = synthetic.pensioners(n=200, seed=6)
    level, n = 0.995, 100_000
    best, values = portfolio.one_year_values(models, members, discount, n, 7, indexation=0.01)
    flows = portfolio.expected_cash_flows(models, members, 62, indexation=0.01)
    assert best == pytest.approx(flows["total"] @ discount[:62])
    np.testing.assert_allclose(flows["total"], flows["M"] + flows["F"])
    exact = portfolio.one_year_quantile(models, members, discount, level, indexation=0.01)
    assert abs((values <= exact).mean() - level) < 4 * np.sqrt(level * (1 - level) / n)
    single = members.iloc[:1]
    sex, age, pension = single[["sex", "age", "pension"]].iloc[0]
    quantile = simulation.one_year_quantile(models[sex], age, discount)
    fund = portfolio.one_year_quantile(models, single, discount)
    assert fund == pytest.approx(pension * quantile, rel=1e-13)


def test_cash_flows_reproduce_the_best_estimates(model, discount):
    ages, pensions = [60, 75, 75], [10_000.0, 8_000.0, 4_000.0]
    flows = portfolio.expected_cash_flows({"M": model}, group(ages, pensions), horizon=70)
    best = sum(p * model.best_estimate(age, discount) for age, p in zip(ages, pensions))
    assert float(flows["total"] @ discount[:70]) == pytest.approx(best, rel=1e-12)


def test_cash_flows_with_indexation_and_lower_mortality(model):
    options = {"horizon": 5, "indexation": 0.02, "q_multiplier": 0.8}
    flows = portfolio.expected_cash_flows({"M": model}, group([70], [100.0]), **options)
    q = model.central_q(70)
    alive = np.cumprod(np.r_[1.0, 1 - 0.8 * q[:4]])
    np.testing.assert_allclose(flows["total"], 100 * alive * 1.02 ** np.arange(5))
    last = portfolio.expected_cash_flows({"M": model}, group([120], [100.0]), 3, 0.0, 0.8)
    assert last["total"].tolist() == [100.0, 0.0, 0.0]  # nobody survives the closing age


def test_moments_of_the_simulated_lifetimes(model, discount):
    certain = model.with_trend(sigma=0.0, drift_se=0.0)
    members = synthetic.pensioners(n=300, seed=2).assign(sex="M")
    out = portfolio.simulate({"M": certain}, members, discount, n_scenarios=20_000, seed=3)
    variance = sum(
        pension**2 * life_table.annuity_due_variance(certain.central_q(age), discount)
        for age, pension in zip(members["age"], members["pension"])
    )
    assert out["systematic"].std() == pytest.approx(0.0, abs=1e-6 * out["systematic"].mean())
    error = np.sqrt(variance / len(out))
    assert abs(out["realised"].mean() - out["systematic"].mean()) < 4 * error
    assert out["realised"].var() == pytest.approx(variance, rel=0.05)
