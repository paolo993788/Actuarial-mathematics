"""Monte Carlo of the annuity: deterministic values, exact moments and NumPy references."""

from dataclasses import replace

import numpy as np
import pytest

from longevity_risk import life_table, require_cpp, simulation
from longevity_risk.data import synthetic
from longevity_risk.lee_carter import fit_poisson
from longevity_risk.projection import ProjectionModel

core = require_cpp()


@pytest.fixture(scope="module")
def model():
    D, E, _ = synthetic.lee_carter_population(seed=21)
    return ProjectionModel.from_fit(fit_poisson(D, E))


@pytest.fixture(scope="module")
def discount():
    return 1.025 ** -np.arange(0, 100.0)


def deterministic(model):
    """The model on its median path."""
    return model.with_trend(sigma=0.0, drift_se=0.0)


def test_deterministic_scenarios_equal_best_estimate(model, discount):
    det = deterministic(model)
    for age in (55, 65, 85, 119):
        out = simulation.simulate_annuity(det, age, discount, n_scenarios=5)
        be = det.best_estimate(age, discount)
        np.testing.assert_allclose(out["pv_systematic"], be, rtol=1e-13)
        assert out["life_expectancy"][0] == pytest.approx(
            life_table.curtate_life_expectancy(det.central_q(age)), rel=1e-13
        )


def test_idiosyncratic_risk_has_exact_mean_and_variance(model, discount):
    det = deterministic(model)
    q = det.central_q(65)
    n_lives, n_scen = 200, 20_000
    out = simulation.simulate_annuity(
        det, 65, discount, n_scenarios=n_scen, n_lives=n_lives, seed=4
    )
    mean, var = life_table.annuity_due(q, discount), life_table.annuity_due_variance(q, discount)
    sample = out["pv_portfolio"]
    se = np.sqrt(var / n_lives / n_scen)
    assert abs(sample.mean() - mean) < 4 * se
    # Variance of an average of n_lives independent lives; the sample variance of
    # 20,000 scenarios has a relative standard error of about 1%.
    assert sample.var(ddof=1) == pytest.approx(var / n_lives, rel=0.05)


def test_cpp_matches_numpy_reference_in_distribution(model, discount):
    cpp = simulation.simulate_annuity(model, 65, discount, n_scenarios=40_000, seed=8)[
        "pv_systematic"
    ]
    ref = simulation.simulate_annuity_numpy(model, 65, discount, n_scenarios=40_000, seed=9)[
        "pv_systematic"
    ]
    se = np.sqrt(cpp.var() / cpp.size + ref.var() / ref.size)
    assert abs(cpp.mean() - ref.mean()) < 4 * se
    assert cpp.std() == pytest.approx(ref.std(), rel=0.03)
    for level in (0.05, 0.5, 0.95):
        assert np.quantile(cpp, level) == pytest.approx(np.quantile(ref, level), rel=2e-3)


def test_parameter_uncertainty_widens_distribution(model, discount):
    with_pu = simulation.simulate_annuity(
        model, 65, discount, 20_000, seed=1, parameter_uncertainty=True
    )["pv_systematic"]
    without = simulation.simulate_annuity(
        model, 65, discount, 20_000, seed=1, parameter_uncertainty=False
    )["pv_systematic"]
    assert with_pu.std() > without.std()


def test_reproducible_across_thread_counts(model, discount):
    a = simulation.simulate_annuity(model, 65, discount, 500, n_lives=50, seed=3, n_threads=1)
    b = simulation.simulate_annuity(model, 65, discount, 500, n_lives=50, seed=3, n_threads=4)
    np.testing.assert_array_equal(a["pv_systematic"], b["pv_systematic"])
    np.testing.assert_array_equal(a["pv_portfolio"], b["pv_portfolio"])


def test_one_year_recalibration_without_risk_returns_best_estimate(model, discount):
    det = deterministic(model)
    out = simulation.one_year_recalibration(det, 65, discount, n_scenarios=10)
    assert out["best_estimate"] == pytest.approx(det.best_estimate(65, discount), rel=1e-13)
    np.testing.assert_allclose(out["value"], out["best_estimate"], rtol=1e-12)
    np.testing.assert_allclose(out["drift_next"], det.rw.drift, rtol=1e-12)


def test_one_year_recalibration_matches_numpy(model, discount):
    cpp = simulation.one_year_recalibration(model, 65, discount, 100_000, seed=5)
    ref = simulation.one_year_recalibration_numpy(model, 65, discount, 100_000, seed=6)
    assert cpp["best_estimate"] == pytest.approx(ref["best_estimate"], rel=1e-13)
    for level in (0.005, 0.5, 0.995):
        assert np.quantile(cpp["value"], level) == pytest.approx(
            np.quantile(ref["value"], level), rel=1e-3
        )


def test_one_year_value_matches_numpy_for_every_outcome(model, discount):
    k_next = model.rw.k_last + np.linspace(-15.0, 15.0, 61)
    for age in (55, 65, 85, 119):
        cpp = core.one_year_value(
            model.age_min,
            model.ax,
            model.bx,
            model.rw.k_first,
            model.rw.n_increments,
            np.array([age], np.int32),
            np.ones(1),
            discount,
            k_next,
        )
        np.testing.assert_allclose(
            cpp, simulation.one_year_value_numpy(model, age, discount, k_next), rtol=1e-13
        )
        assert np.all(np.diff(cpp) < 0)  # lower mortality, higher value


@pytest.mark.parametrize("parameter_uncertainty", [True, False])
def test_exact_one_year_quantiles_against_the_simulation(model, discount, parameter_uncertainty):
    n, levels = 200_000, np.array([0.005, 0.5, 0.95, 0.995])
    simulated = simulation.one_year_recalibration(
        model, 65, discount, n, seed=12, parameter_uncertainty=parameter_uncertainty
    )["value"]
    exact = simulation.one_year_quantile(
        model, 65, discount, levels, parameter_uncertainty=parameter_uncertainty
    )
    # The number of simulated values below an exact quantile is binomial.
    below = (simulated[:, None] <= exact).mean(axis=0)
    assert np.all(np.abs(below - levels) < 4 * np.sqrt(levels * (1 - levels) / n))
    assert (
        simulation.one_year_quantile(
            model, 65, discount, 0.995, parameter_uncertainty=parameter_uncertainty
        )
        == exact[-1]
    )


def test_one_year_quantile_limiting_cases(model, discount):
    det = deterministic(model)
    np.testing.assert_allclose(
        simulation.one_year_quantile(det, 65, discount, [0.01, 0.99]),
        det.best_estimate(65, discount),
        rtol=1e-12,
    )
    # Slightly negative b_x at the highest ages, as in the fit for Italian men, leave the value
    # decreasing in k ...
    bx, n, level = model.bx.copy(), 50_000, 0.995
    bx[98 - model.age_min : 100 - model.age_min] = -0.002
    signs = replace(model, bx=bx)
    simulated = simulation.one_year_recalibration(signs, 85, discount, n, seed=3)["value"]
    below = (simulated <= simulation.one_year_quantile(signs, 85, discount, level)).mean()
    assert abs(below - level) < 4 * np.sqrt(level * (1 - level) / n)
    # ... while a value that rises with k is refused.
    with pytest.raises(ValueError, match="negative b_x"):
        simulation.one_year_quantile(replace(model, bx=-model.bx), 65, discount)


def test_interval_by_year_of_known_samples(model):
    values = np.arange(1001.0)[:, None] * [1.0, 2.0]
    table = simulation.interval_by_year(model, values)
    assert list(table.index) == [model.valuation_year + 1, model.valuation_year + 2]
    assert table.iloc[1].to_dict() == {"low": 50.0, "median": 1000.0, "high": 1950.0}


def test_forecast_of_the_life_expectancy(model):
    table = simulation.life_expectancy_forecast(model, 65, 30, n_scenarios=4000, seed=1)
    central = model.period_life_expectancy(65, model.rw.central_path(30))
    np.testing.assert_allclose(table["median"], central, rtol=0.01)
    assert ((table["low"] < central) & (central < table["high"])).all()
    width = table["high"] - table["low"]
    assert width.iloc[-1] > 3 * width.iloc[0]
