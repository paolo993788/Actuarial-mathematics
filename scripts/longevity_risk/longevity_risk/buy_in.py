"""Case study: price of a pension buy-in, by which an insurer pays the pensions of a fund.

The premium is the best estimate of pensions and expenses, plus the risk margin of Solvency II, plus
a loading that brings the return on the capital of the insurer to its hurdle rate. The capital is
that of the standard formula for longevity, expense and operational risk: the assets are assumed to
match the cash flows, so that there is no market risk. Amounts are in EUR.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import numpy as np
import pandas as pd

from . import solvency
from .curves import SmithWilson
from .portfolio import expected_cash_flows
from .projection import CLOSING_AGE


@dataclass(frozen=True)
class BuyIn:
    """Terms of the contract and assumptions of its price; `dataclasses.replace` changes them."""

    members: pd.DataFrame  # sex, age and annual pension
    population: dict  # projection model of the general population, by sex
    curve: SmithWilson
    basis_adjustment: float  # mortality of pensioners as a share of that of the population
    indexation: float  # of the pensions, a year
    expense: float  # for each member, a year
    expense_inflation: float
    hurdle_rate: float  # return on capital wanted by the shareholders
    improvements: float = 1.0  # share of the projected fall in mortality
    cost_of_capital: float = solvency.COST_OF_CAPITAL

    # ----------------------------------------------------------------------- basis

    @cached_property
    def basis(self) -> dict:
        """Projection model of the pensioners, by sex."""
        return {
            sex: model.scaled(self.basis_adjustment).with_trend(
                drift=self.improvements * model.rw.drift
            )
            for sex, model in self.population.items()
        }

    @cached_property
    def times(self) -> np.ndarray:
        """Years of the cash flows, until the youngest member is past the closing age."""
        return np.arange(CLOSING_AGE - int(self.members["age"].min()) + 2)

    @cached_property
    def zero_rates(self) -> np.ndarray:
        """Zero rates at `times`, with annual compounding."""
        return np.r_[0.0, self.curve.zero_rate(self.times[1:])]

    @cached_property
    def discount(self) -> np.ndarray:
        """Discount factors at `times`."""
        return solvency.discount_factors(self.zero_rates, self.times)

    # ----------------------------------------------------------------------- cash flows

    def pensions(self, q_multiplier=1.0) -> pd.DataFrame:
        """Expected pensions by year and sex, with the death probabilities scaled."""
        terms = (len(self.times), self.indexation, q_multiplier)
        return expected_cash_flows(self.basis, self.members, *terms)

    def expenses(self, q_multiplier=1.0, level=1.0, inflation=0.0) -> np.ndarray:
        """Expected expenses by year, with their level scaled and additional inflation."""
        lives = self.members.assign(pension=1.0)
        alive = expected_cash_flows(self.basis, lives, len(self.times), 0.0, q_multiplier)["total"]
        growth = (1 + self.expense_inflation + inflation) ** self.times
        return level * self.expense * alive.to_numpy() * growth

    @cached_property
    def cash_flows(self) -> np.ndarray:
        """Expected pensions and expenses by year."""
        return self.pensions()["total"].to_numpy() + self.expenses()

    @cached_property
    def best_estimates(self) -> dict:
        """Present value of the expected `benefits` and `expenses`."""
        flows = {"benefits": self.pensions()["total"].to_numpy(), "expenses": self.expenses()}
        return {name: float(flow @ self.discount) for name, flow in flows.items()}

    @property
    def best_estimate(self) -> float:
        """Present value of all the expected payments."""
        return sum(self.best_estimates.values())

    @property
    def duration(self) -> float:
        """Average time of the payments, weighted with their present values, in years."""
        return float((self.times * self.cash_flows) @ self.discount / self.best_estimate)

    @property
    def book_value(self) -> float:
        """Value of the pensions without future improvements in mortality."""
        period = {sex: model.without_trend() for sex, model in self.basis.items()}
        terms = (self.members, len(self.times), self.indexation)
        return float(expected_cash_flows(period, *terms)["total"] @ self.discount)

    # ----------------------------------------------------------------------- capital

    @cached_property
    def capital(self) -> dict:
        """Requirement of the standard formula by risk, before the operational one.

        The longevity shock lowers mortality for good, and the members who live longer also cost
        more; the expense shock raises expenses by 10% and their inflation by one point.
        """
        v, best = self.discount, self.best_estimates
        shocked = 1 - solvency.LONGEVITY_SHOCK
        benefits = float(self.pensions(shocked)["total"] @ v) - best["benefits"]
        longevity = benefits + float(self.expenses(shocked) @ v) - best["expenses"]
        expense = float(self.expenses(level=1.1, inflation=0.01) @ v) - best["expenses"]
        life = solvency.aggregate(longevity, expense, solvency.LIFE_CORRELATION)
        return {
            "longevity, benefits only": benefits,
            "longevity": longevity,
            "expense": expense,
            "life": life,
        }

    @cached_property
    def capital_annuity(self) -> float:
        """Present value of holding a capital of 1 that falls with the best estimate."""
        runoff = solvency.best_estimate_runoff(self.cash_flows, self.discount)
        return solvency.capital_annuity(runoff, self.discount)

    @cached_property
    def operational_scr(self) -> float:
        """Requirement for operational risk.

        It depends on the technical provisions, which include the risk margin on this same capital:
        the two are found together by iteration.
        """
        scr, life = 0.0, self.capital["life"]
        for _ in range(20):
            margin = self.cost_of_capital * (life + scr) * self.capital_annuity
            scr = solvency.operational_scr(life, self.best_estimate + margin)
        return scr

    @property
    def scr(self) -> float:
        """Total capital requirement."""
        return self.capital["life"] + self.operational_scr

    # ----------------------------------------------------------------------- premium

    @property
    def risk_margin(self) -> float:
        """Cost of holding the capital until the last payment, at the regulatory rate."""
        return self.cost_of_capital * self.scr * self.capital_annuity

    @property
    def profit_loading(self) -> float:
        """Further return on the capital, up to the hurdle rate."""
        return (self.hurdle_rate - self.cost_of_capital) * self.scr * self.capital_annuity

    @property
    def premium(self) -> float:
        """Single premium of the contract."""
        return self.best_estimate + self.risk_margin + self.profit_loading
