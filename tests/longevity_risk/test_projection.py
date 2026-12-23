"""Projection model: closing of the table, mortality of a cohort and its variants."""

import numpy as np
import pytest

from longevity_risk import life_table, projection, require_cpp
from longevity_risk.data import synthetic
from longevity_risk.lee_carter import fit_poisson


@pytest.fixture(scope="module")
def fit():
    D, E, _ = synthetic.lee_carter_population(seed=21)
    return fit_poisson(D, E)


@pytest.fixture(scope="module")
def model(fit):
    return projection.ProjectionModel.from_fit(fit)


def test_extension_continues_a_line_and_a_constant():
    ages = np.arange(50, 90)
    level, flat = -10 + 0.1 * ages, np.full(40, 0.02)
    extended, a, b, c = projection.extend_to_closing_age(ages, level, flat, 2 * flat, omega=110)
    assert list(extended) == list(range(50, 111))
    np.testing.assert_allclose(a, -10 + 0.1 * extended, atol=1e-12)
    np.testing.assert_allclose(b, 0.02)
    np.testing.assert_allclose(c, 0.04)
    b[-1] = 0.0
    same = projection.extend_to_closing_age(ages, level, flat, omega=89)
    assert all(np.array_equal(x, y) for x, y in zip(same, (ages, level, flat)))


def test_extension_uses_the_last_ages(fit, model):
    assert (model.age_min, model.omega, model.horizon(65)) == (50, 120, 56)
    slope, intercept = np.polyfit(np.arange(85, 100), fit.ax[-15:], 1)
    assert model.ax[-1] == pytest.approx(intercept + slope * 120)
    np.testing.assert_allclose(model.bx[50:], fit.bx[-10:].mean())


def test_cohort_ages_along_the_path(model):
    path = model.rw.central_path(model.horizon(70))
    q = model.cohort_q(70, path)
    k = model.rw.k_last + 3 * model.rw.drift  # third year: age 72
    assert q[2] == pytest.approx(1 - np.exp(-np.exp(model.ax[22] + model.bx[22] * k)))
    assert q.size == 51 and q[-1] == 1.0
    np.testing.assert_array_equal(q, model.central_q(70))
    np.testing.assert_array_equal(model.cohort_q(70, np.array([path, path]))[1], q)
    S = require_cpp().cohort_survival(model.age_min, model.ax, model.bx, 70, path)
    np.testing.assert_allclose(S, life_table.survival_from_q(q), rtol=1e-13, atol=1e-300)


def test_period_life_expectancy_of_many_indices(model):
    k = np.array([[-10.0, 0.0], [5.0, 20.0]])
    values = model.period_life_expectancy(65, k)
    rates = np.exp(model.ax[15:50] + model.bx[15:50] * k[1, 0])  # ages 65-99
    assert values.shape == k.shape
    assert values[1, 0] == pytest.approx(life_table.period_life_expectancy(rates))


def test_variants_of_a_model(model):
    np.testing.assert_allclose(np.exp(model.scaled(0.9).ax), 0.9 * np.exp(model.ax))
    assert model.scaled(0.9).rw == model.rw
    faster = model.with_trend(drift=2 * model.rw.drift)
    assert faster.rw.central_path(1)[0] == model.rw.k_last + 2 * model.rw.drift
    still = model.without_trend()
    np.testing.assert_allclose(still.rw.central_path(9), model.rw.k_last)
    assert (still.rw.sigma, still.rw.drift_se, still.valuation_year) == (0, 0, model.valuation_year)


def test_next_index_adds_the_uncertainty_of_the_drift(model):
    rw = model.rw
    mean, up = model.next_index(np.array([0.0, 1.0]))
    assert mean == rw.k_last + rw.drift
    assert up - mean == pytest.approx(np.hypot(rw.sigma, rw.drift_se))
    assert model.next_index(1.0, parameter_uncertainty=False) == pytest.approx(mean + rw.sigma)
    assert model.engine_arguments(False)[-1] == 0.0 and model.engine_arguments()[-1] == rw.drift_se
