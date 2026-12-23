"""Life-table functions against closed-form results."""

import numpy as np
import pandas as pd
import pytest

from longevity_risk import life_table


def test_probability_and_survival():
    assert life_table.q_from_m(np.log(2)) == pytest.approx(0.5)
    np.testing.assert_allclose(life_table.survival_from_q([0.5, 0.5, 1.0]), [1, 0.5, 0.25, 0])


def test_constant_force_life_expectancy():
    # Constant force mu at every age (open group closed with the same mu): e = 1 / mu.
    assert life_table.period_life_expectancy(np.full(60, 0.04)) == pytest.approx(25.0, rel=1e-12)


def test_annuity_due_geometric_closed_form():
    q, i, H = 0.03, 0.02, 60
    qs = np.full(H, q)
    qs[-1] = 1.0
    v = (1 + i) ** -np.arange(H)
    x = (1 - q) / (1 + i)
    assert life_table.annuity_due(qs, v) == pytest.approx((1 - x**H) / (1 - x), rel=1e-13)


def test_annuity_variance_by_enumeration():
    rng = np.random.default_rng(0)
    q = np.concatenate([rng.uniform(0.01, 0.3, 30), [1.0]])
    v = 1.03 ** -np.arange(q.size)
    S = life_table.survival_from_q(q)
    prob = S[:-1] * q
    assert prob.sum() == pytest.approx(1.0, abs=1e-14)
    pv = np.cumsum(v)
    mean = np.sum(prob * pv)
    assert mean == pytest.approx(life_table.annuity_due(q, v), rel=1e-13)
    assert life_table.annuity_due_variance(q, v) == pytest.approx(
        np.sum(prob * (pv - mean) ** 2), rel=1e-10
    )


def test_curtate_life_expectancy():
    q = np.array([0.5, 0.5, 1.0])
    # S = 1, 0.5, 0.25, 0 -> e = 0.75
    assert life_table.curtate_life_expectancy(q) == pytest.approx(0.75)


def test_period_life_expectancy_is_vectorised():
    rng = np.random.default_rng(1)
    m = rng.uniform(0.01, 0.4, size=(5, 40))
    np.testing.assert_allclose(
        life_table.period_life_expectancy(m),
        [life_table.period_life_expectancy(row) for row in m],
        rtol=1e-14,
    )


def test_temporary_life_expectancy():
    assert life_table.temporary_life_expectancy(np.full(25, 1e-12)) == pytest.approx(25.0, rel=1e-9)
    # With a constant force mu the expected years over n are (1 - exp(-mu n)) / mu.
    expected = (1 - np.exp(-0.05 * 25)) / 0.05
    assert life_table.temporary_life_expectancy(np.full(25, 0.05)) == pytest.approx(expected)


def test_life_expectancy_by_year():
    ages = range(60, 91)
    rates = pd.DataFrame({2000: np.full(31, 0.10), 2001: np.full(31, 0.05)}, index=ages)
    rates.loc[60:64] = 9.0  # ages below the first one do not count
    series = life_table.by_year(rates, 65, 90)
    assert series.to_dict() == pytest.approx({2000: 10.0, 2001: 20.0})
    temporary = life_table.by_year(rates, 65, 89, life_table.temporary_life_expectancy)
    assert temporary[2001] == pytest.approx((1 - np.exp(-0.05 * 25)) / 0.05)


def test_annuity_needs_every_discount_factor():
    with pytest.raises(ValueError, match="whole horizon"):
        life_table.annuity_due([0.1, 0.2, 1.0], [1.0, 0.9])
