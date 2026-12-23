"""Hedge of a longevity liability with q-forwards on the mortality of an index population.

The liability is a life annuity to a cohort of one population of a Li-Lee model. A q-forward pays in
proportion to the realised death probability of the index at an age in a future year. Liability and
payoffs are simulated jointly; the notionals of the hedge are estimated by least squares on one set
of scenarios and evaluated on another (Coughlan et al., 2011; Li and Hardy, 2011).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .li_lee import CLOSING_AGE, LiLeeDynamics, LiLeeFit
from .life_table import q_from_m


@dataclass(frozen=True)
class IndexHedge:
    """An annuity-due of 1 a year to a cohort, valued at the horizon of its hedge.

    The value is that of the payments until the horizon to the simulated survivors, plus the best
    estimate of the rest on the state of mortality at that date.
    """

    fit: LiLeeFit
    dynamics: LiLeeDynamics
    population: str
    discount: np.ndarray  # factors for 0, 1, ... years, until the closing age
    age: int = 65
    horizon: int = 10  # years
    omega: int = CLOSING_AGE

    def liability(self, states: dict, n_lives: int = 0, seed: int = 7) -> np.ndarray:
        """Present value for one initial life in every scenario.

        With `n_lives` the deaths before the horizon are binomial, those of a fund of that size;
        without it the fund is infinitely large.
        """
        ages, a, B, b = self.fit.extended(self.population, self.omega)
        now, later = self.age - ages[0], self.age - ages[0] + self.horizon
        K, k = (states[name][:, : self.horizon] for name in ("K", self.population))
        early = slice(now, later)
        q = q_from_m(np.exp(a[early] + B[early] * K + b[early] * k))
        alive = _simulated_survival(q, n_lives, seed) if n_lives else _survival(q)
        v = np.asarray(self.discount, dtype=float)
        paid = alive[:, :-1] @ v[: self.horizon]
        # Best estimate at the horizon for the survivors, now `horizon` years older.
        years = ages.size - later
        K, k = self.dynamics.central_path(self.population, years, K[:, -1], k[:, -1])
        q = q_from_m(np.exp(a[later:] + B[later:] * K + b[later:] * k))
        future = _survival(q)[:, :-1] @ v[self.horizon : self.horizon + years]
        return paid + alive[:, -1] * future

    def index_rates(self, index: str, states: dict, ages) -> np.ndarray:
        """Death probabilities of the index at some ages in the year of the horizon, by scenario."""
        rows = np.searchsorted(self.fit.ages, ages)
        K, k = (states[name][:, self.horizon - 1, None] for name in ("K", index))
        fit = self.fit
        return q_from_m(np.exp(fit.a[index][rows] + fit.B[rows] * K + fit.b[index][rows] * k))

    def compare(
        self, indices, instruments: dict, n_scenarios: int, seeds=(1, 2), fund_sizes=(0,)
    ) -> pd.DataFrame:
        """`effectiveness` of the hedge for every size of the fund, index and set of ages.

        `instruments` maps a name to the ages of the q-forwards; size 0 is an infinitely large fund.
        The two `seeds` are those of the scenarios on which the hedge is estimated and evaluated.
        """
        years = self.omega - self.age + 1
        samples = [self.dynamics.simulate(indices, years, n_scenarios, seed) for seed in seeds]
        rows = {}
        for size in fund_sizes:
            fund = f"{size:,} lives" if size else "infinite"
            values = [self.liability(states, size, seed) for seed, states in enumerate(samples, 1)]
            for index in indices:
                for name, ages in instruments.items():
                    rates = [self.index_rates(index, states, ages) for states in samples]
                    rows[fund, index, name] = effectiveness(values, rates)
        return pd.DataFrame(rows).T.rename_axis(["fund size", "index", "q-forwards"])


def _survival(q: np.ndarray) -> np.ndarray:
    """Survival by row, from 1 to the end of the last year."""
    return np.concatenate([np.ones((len(q), 1)), np.cumprod(1 - q, axis=1)], axis=1)


def _simulated_survival(q: np.ndarray, n_lives: int, seed: int) -> np.ndarray:
    """Share of `n_lives` still alive at the start and after each year, with binomial deaths."""
    rng = np.random.default_rng(seed)
    alive = np.full((len(q), q.shape[1] + 1), n_lives)
    for h in range(q.shape[1]):
        alive[:, h + 1] = alive[:, h] - rng.binomial(alive[:, h], q[:, h])
    return alive / n_lives


def value_at_risk(liability, level=0.995) -> float:
    """Quantile of a liability less its mean: high values are losses."""
    return float(np.quantile(liability, level) - np.mean(liability))


def effectiveness(liability, payoffs, level=0.995) -> dict:
    """Least-squares hedge of a liability with instruments of linear payoff, and its effect.

    `liability` and `payoffs`, with one column for each instrument, are pairs of samples: the hedge
    is estimated on the first and evaluated on the second. Returns the `notionals`, in units of the
    instruments to sell, the measures of risk with and without the hedge and their reductions.
    """
    estimation, evaluation = liability
    known, other = payoffs
    regressors = np.column_stack([np.ones(len(estimation)), known])
    notionals = np.linalg.lstsq(regressors, estimation, rcond=None)[0][1:]
    hedged = evaluation - (other - known.mean(axis=0)) @ notionals
    sd = float(np.std(evaluation)), float(np.std(hedged))
    var = value_at_risk(evaluation, level), value_at_risk(hedged, level)
    return {
        "notionals": notionals,
        "variance reduction": 1 - (sd[1] / sd[0]) ** 2,
        "sd reduction": 1 - sd[1] / sd[0],
        "VaR reduction": 1 - var[1] / var[0],
        "unhedged sd": sd[0],
        "hedged sd": sd[1],
        "unhedged VaR": var[0],
        "hedged VaR": var[1],
    }
