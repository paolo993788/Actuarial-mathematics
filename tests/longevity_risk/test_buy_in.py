"""Price of the buy-in: its parts against direct calculations, and the effect of the terms."""

from dataclasses import replace

import numpy as np
import pytest

from longevity_risk import portfolio, solvency
from longevity_risk.buy_in import BuyIn
from longevity_risk.curves import SmithWilson, SvenssonCurve
from longevity_risk.data import synthetic
from longevity_risk.lee_carter import fit_poisson
from longevity_risk.projection import ProjectionModel


@pytest.fixture(scope="module")
def contract():
    population = {}
    for sex in ("M", "F"):
        population[sex] = ProjectionModel.from_fit(
            fit_poisson(*synthetic.deaths_and_exposures("IT", sex))
        )
    curve = SmithWilson.from_svensson(SvenssonCurve(*synthetic.SVENSSON.values()))
    members = synthetic.pensioners(n=100)
    return BuyIn(members, population, curve, 0.90, 0.01, 40.0, 0.02, 0.10)


def test_basis_scales_mortality_and_its_trend(contract):
    model, basis = contract.population["F"], replace(contract, improvements=0.5).basis["F"]
    np.testing.assert_allclose(basis.ax, model.ax + np.log(0.9))
    assert basis.rw.drift == 0.5 * model.rw.drift and basis.rw.sigma == model.rw.sigma


def test_cash_flows_cover_every_life(contract):
    youngest = contract.members["age"].min()
    assert contract.times[-1] == 121 - youngest and contract.cash_flows[-1] == 0.0
    assert contract.cash_flows[-2] > 0.0
    assert contract.cash_flows[0] == pytest.approx(contract.members["pension"].sum() + 100 * 40)
    np.testing.assert_allclose((1 + contract.zero_rates) ** -contract.times, contract.discount)


def test_expenses_follow_the_survivors(contract):
    lives = contract.members.assign(pension=1.0)
    alive = portfolio.expected_cash_flows(contract.basis, lives, len(contract.times))["total"]
    np.testing.assert_allclose(contract.expenses(), 40 * alive * 1.02**contract.times)
    np.testing.assert_allclose(
        contract.expenses(level=1.1, inflation=0.01), 44 * alive * 1.03**contract.times
    )


def test_best_estimate_and_duration(contract):
    v, best = contract.discount, contract.best_estimates
    benefits = sum(
        member.pension
        * contract.basis[member.sex].best_estimate(member.age, v * 1.01**contract.times)
        for member in contract.members.itertuples()
    )
    assert best["benefits"] == pytest.approx(benefits)
    assert contract.best_estimate == best["benefits"] + best["expenses"]
    shorter = contract.cash_flows @ (v * 1.0001**-contract.times)
    assert contract.duration == pytest.approx(
        1e4 * (1 - shorter / contract.best_estimate), rel=2e-3
    )


def test_capital_of_the_standard_formula(contract):
    v, best, capital = contract.discount, contract.best_estimates, contract.capital
    shocked = contract.pensions(0.8)["total"] @ v
    assert capital["longevity, benefits only"] == pytest.approx(shocked - best["benefits"])
    longer = contract.expenses(0.8) @ v - best["expenses"]
    assert capital["longevity"] == pytest.approx(shocked - best["benefits"] + longer)
    dearer = contract.expenses(level=1.1, inflation=0.01) @ v - best["expenses"]
    assert capital["expense"] == pytest.approx(dearer) and dearer > 0.1 * best["expenses"]
    longevity = capital["longevity"]
    assert capital["life"] == pytest.approx(
        np.sqrt(longevity**2 + dearer**2 + 0.5 * longevity * dearer)
    )


def test_operational_risk_and_risk_margin_are_consistent(contract):
    provisions = contract.best_estimate + contract.risk_margin
    assert contract.operational_scr == pytest.approx(0.0045 * provisions, rel=1e-12)
    assert contract.scr == contract.capital["life"] + contract.operational_scr
    runoff = solvency.best_estimate_runoff(contract.cash_flows, contract.discount)
    share = runoff / runoff[0]
    annuity = np.sum(share[:-1] * contract.discount[1:])
    assert contract.risk_margin == pytest.approx(0.06 * contract.scr * annuity)
    assert contract.profit_loading == pytest.approx(0.04 * contract.scr * annuity)
    total = provisions + contract.profit_loading
    assert contract.premium == pytest.approx(total)


def test_book_value_ignores_future_improvements(contract):
    still = {sex: model.without_trend() for sex, model in contract.population.items()}
    period = replace(contract, population=still)
    assert contract.book_value == pytest.approx(period.best_estimates["benefits"])
    assert contract.book_value < contract.best_estimates["benefits"]


def test_premium_moves_with_the_terms(contract):
    dearer = {
        "basis_adjustment": 0.8,
        "improvements": 1.5,
        "indexation": 0.02,
        "expense": 80.0,
        "expense_inflation": 0.04,
        "hurdle_rate": 0.12,
    }
    for name, value in dearer.items():
        assert replace(contract, **{name: value}).premium > contract.premium, name
