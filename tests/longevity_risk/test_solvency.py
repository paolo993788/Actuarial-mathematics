"""Solvency II: shocks, aggregation and risk margin against closed forms."""

import numpy as np
import pytest

from longevity_risk import simulation, solvency
from longevity_risk.data import synthetic
from longevity_risk.lee_carter import fit_poisson
from longevity_risk.projection import ProjectionModel


def test_longevity_shock_closed_form():
    q, i, H = 0.02, 0.03, 80
    qs = np.full(H, q)
    qs[-1] = 1.0
    v = (1 + i) ** -np.arange(H)

    def geometric(qq):
        x = (1 - qq) / (1 + i)
        return (1 - x**H) / (1 - x)

    out = solvency.longevity_scr(qs, v)
    assert out["best_estimate"] == pytest.approx(geometric(q), rel=1e-12)
    assert out["shocked_best_estimate"] == pytest.approx(geometric(0.8 * q), rel=1e-12)
    assert out["scr"] > 0


def test_closing_age_is_not_shocked():
    qs = np.array([0.1, 0.2, 1.0])
    out = solvency.longevity_scr(qs, np.ones(3))
    # S = 1, 0.92, 0.92 * 0.84 -> annuity-due of 1 with v = 1
    assert out["shocked_best_estimate"] == pytest.approx(1 + 0.92 + 0.92 * 0.84)


def test_three_measures_of_the_longevity_capital():
    D, E, _ = synthetic.lee_carter_population(seed=31)
    model, discount = ProjectionModel.from_fit(fit_poisson(D, E)), 1.03 ** -np.arange(72.0)
    table = solvency.longevity_capital(model, (65, 80), discount, n_scenarios=2000, seed=4)
    best = model.best_estimate(80, discount)
    shock = solvency.longevity_scr(model.central_q(80), discount)
    exact = simulation.one_year_quantile(model, 80, discount, 0.995)
    runoff = simulation.simulate_annuity(model, 80, discount, 2000, seed=4)["pv_systematic"]
    expected = {
        "best estimate": best,
        "standard formula (%)": 100 * shock["scr"] / best,
        "one-year VaR 99.5% (%)": 100 * (exact / best - 1),
        "run-off VaR 99.5% (%)": 100 * (np.quantile(runoff, 0.995) / best - 1),
    }
    assert table.loc[80].to_dict() == pytest.approx(expected)


def test_interest_rate_shock_table():
    assert solvency.relative_shock(10, solvency.IR_UP) == pytest.approx(0.42)
    assert solvency.relative_shock(55, solvency.IR_UP) == pytest.approx(0.26 - 0.06 * 35 / 70)
    assert solvency.relative_shock(120, solvency.IR_DOWN) == pytest.approx(0.20)
    up = solvency.shocked_zero_rates([1, 10, 30], [0.005, 0.03, -0.01], "up")
    np.testing.assert_allclose(up, [0.015, 0.03 * 1.42, 0.0])  # one point more, or the shock
    down = solvency.shocked_zero_rates([1, 10, 30], [0.02, 0.03, -0.01], "down")
    np.testing.assert_allclose(
        down, [0.02 * 0.25, 0.03 * 0.69, -0.01]
    )  # negative rates are not shocked


def test_interest_rate_scr_single_cash_flow():
    out = solvency.interest_rate_scr([0.0] * 10 + [100.0], np.arange(11), np.full(11, 0.03))
    assert out["base"] == pytest.approx(100 * 1.03**-10)
    assert out["scr"] == pytest.approx(out["down"] - out["base"])
    assert out["down"] == pytest.approx(100 * (1 + 0.03 * 0.69) ** -10)


def test_aggregation_and_cost_of_the_capital():
    v = 1.02 ** -np.arange(0, 12.0)
    be = np.full(10, 50.0)
    # A constant best estimate means a constant capital, held for ten years.
    assert solvency.capital_annuity(be, v) == pytest.approx(np.sum(v[1:11]))
    assert solvency.capital_annuity([4.0, 1.0], v) == pytest.approx(v[1] + 0.25 * v[2])
    assert solvency.aggregate(3.0, 4.0, 0.25) == pytest.approx(np.sqrt(9 + 16 + 2 * 0.25 * 12))
    assert solvency.operational_scr(10.0, 1000.0) == pytest.approx(3.0)  # capped at 30% of the BSCR
    assert solvency.operational_scr(100.0, 1000.0) == pytest.approx(
        4.5
    )  # 0.45% of technical provisions
    np.testing.assert_allclose(
        solvency.best_estimate_runoff([1.0, 1.0, 1.0], [1.0, 0.5, 0.25]), [1.75, 1.5, 1.0]
    )


def test_interest_rate_scr_of_the_larger_shock():
    out = solvency.interest_rate_scr([-100.0], [10], np.array([0.03]))  # an amount to receive
    assert out["scr"] == out["up"] - out["base"] > 0 > out["down"] - out["base"]


def test_interest_rate_scr_is_never_negative():
    # At rates of zero both shocks leave the value of the liabilities or lower it.
    out = solvency.interest_rate_scr([1.0, 1.0], [1, 2], np.zeros(2))
    assert out["base"] == out["down"] == 2.0 and out["up"] < 2.0 and out["scr"] == 0.0
    with pytest.raises(ValueError, match="direction"):
        solvency.shocked_zero_rates([1], [0.01], "sideways")
