"""Li-Lee model: the mortality of several populations around a common trend.

Augmented common factor model of Li and Lee (2005), estimated by Poisson maximum likelihood in two
stages (as in Li, 2013, and Enchev, Kleinow and Cairns, 2017):

1. a Lee-Carter model of the aggregate of the group, ln m(x, t) = A_x + B_x K_t;
2. for each population i, with B_x K_t as an offset,
   ln m_i(x, t) = a_{x,i} + B_x K_t + b_{x,i} k_{t,i}, with sum_x b_{x,i} = 1 and sum_t k_{t,i} = 0.

K_t is a random walk with drift and each k_{t,i} an AR(1) with mean zero: the deviations of the
populations revert and long-term projections are coherent, without countries that diverge for ever.
The innovations are jointly normal, with a covariance estimated on consecutive fitted years.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .lee_carter import RandomWalkDrift, fit_poisson, level_deviance
from .life_table import by_year, period_life_expectancy, temporary_life_expectancy
from .projection import ProjectionModel, extend_to_closing_age

CLOSING_AGE = 110  # of the national life tables in the comparisons

# --------------------------------------------------------------------------- estimation


def aggregate(D: dict, E: dict, members) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Deaths and exposures of the member populations together."""
    return sum(D[name] for name in members), sum(E[name] for name in members)


@dataclass
class LiLeeFit:
    """Common parameters A, B and K, and a, b and k of each population.

    The period indices are missing in the years left out of the fit, where `mask` is false.
    """

    ages: np.ndarray
    years: np.ndarray
    mask: np.ndarray
    A: np.ndarray
    B: np.ndarray
    K: np.ndarray
    a: dict = field(default_factory=dict)
    b: dict = field(default_factory=dict)
    k: dict = field(default_factory=dict)
    deviance: pd.DataFrame | None = None

    @property
    def names(self) -> list[str]:
        """Populations of the fit."""
        return list(self.a)

    def log_rates(self, name: str, K=None, k=None, own: bool = True) -> np.ndarray:
        """ln m(x, t) of a population by age and year, in the fitted years or for other indices.

        With `own=False` the factor of the population is left out.
        """
        K, k = (self.K, self.k[name]) if K is None else (K, k)
        common = self.a[name][:, None] + self.B[:, None] * K
        return common + self.b[name][:, None] * k if own else common

    def own_effects(self) -> pd.DataFrame:
        """Years of life between 65 and 90 due to the factor of each population, by year."""

        def expectancy(name: str, own: bool) -> pd.Series:
            rates = pd.DataFrame(np.exp(self.log_rates(name, own=own)), self.ages, self.years)
            return by_year(rates, 65, 89, temporary_life_expectancy)

        return pd.DataFrame({
            name: expectancy(name, True) - expectancy(name, False) for name in self.names
        })

    def extended(self, name: str, omega: int = CLOSING_AGE) -> tuple:
        """Ages, a, B and b of a population up to the closing age (`extend_to_closing_age`)."""
        parameters = (self.ages, self.a[name], self.B, self.b[name])
        return extend_to_closing_age(*parameters, omega=omega)

    def period_life_expectancy(self, name: str, K, k, age=65, omega: int = CLOSING_AGE):
        """Period life expectancy at `age` for indices K and k of the same shape."""
        ages, a, B, b = self.extended(name, omega)
        first = age - ages[0]
        K, k = (np.asarray(index, dtype=float)[..., None] for index in (K, k))
        return period_life_expectancy(np.exp(a[first:] + B[first:] * K + b[first:] * k))


def fit_li_lee(D: dict, E: dict, members, fit_years=None) -> LiLeeFit:
    """Two-stage fit, with the common factor estimated on the aggregate of `members`.

    Every population in `D`, member or not, gets its own parameters. The table `deviance` compares
    for each of them a static model by age, the common factor alone, the Li-Lee model and a separate
    Lee-Carter fit. Its ratios R are the analogue for the Poisson deviance of those of Li and Lee
    (2005): the share of the deviance of the static model removed by the common factor alone and by
    the full model.
    """
    common = fit_poisson(*aggregate(D, E, members), fit_years)
    mask = np.isfinite(common.kt)
    offset = common.bx[:, None] * common.kt
    fit = LiLeeFit(common.ages, common.years, mask, common.ax, common.bx, common.kt)
    rows = {}
    for name in D:
        own = fit_poisson(D[name], E[name], fit_years, offset)
        fit.a[name], fit.b[name], fit.k[name] = own.ax, own.bx, own.kt
        deaths, exposures = D[name].to_numpy()[:, mask], E[name].to_numpy()[:, mask]
        rows[name] = {
            "static (age only)": level_deviance(deaths, exposures),
            "common factor only": level_deviance(deaths, exposures, offset[:, mask]),
            "Li-Lee": own.deviance,
            "independent Lee-Carter": fit_poisson(D[name], E[name], fit_years).deviance,
        }
    fit.deviance = pd.DataFrame(rows).T
    static = fit.deviance["static (age only)"]
    fit.deviance["R common"] = 1 - fit.deviance["common factor only"] / static
    fit.deviance["R Li-Lee"] = 1 - fit.deviance["Li-Lee"] / static
    return fit


# --------------------------------------------------------------------------- dynamics


@dataclass
class LiLeeDynamics:
    """Random walk of K and AR(1) of each k_i, with the covariance of their innovations.

    `cov` has the labels "K" and the names of the populations; `phi` are the coefficients in use and
    `phi_unrestricted` their least-squares estimates.
    """

    drift: float
    drift_se: float
    phi: dict
    cov: pd.DataFrame
    K_last: float
    k_last: dict
    last_year: int
    n_pairs: int
    phi_unrestricted: dict

    @property
    def corr(self) -> pd.DataFrame:
        """Correlations of the innovations."""
        size = np.sqrt(np.diag(self.cov))
        return self.cov / np.outer(size, size)

    def central_path(self, name: str, horizon: int, K0=None, k0=None) -> tuple:
        """Median paths K_{T+h} = K0 + h d and k_{T+h} = phi^h k0 for h = 1, ..., `horizon`.

        They start from the last estimates or from the values of many scenarios.
        """
        h = np.arange(1, horizon + 1)
        K0 = np.asarray(self.K_last if K0 is None else K0, dtype=float)[..., None]
        k0 = np.asarray(self.k_last[name] if k0 is None else k0, dtype=float)[..., None]
        return K0 + self.drift * h, k0 * self.phi[name] ** h

    def simulate(
        self, names, horizon: int, n_scenarios: int, seed: int, parameter_uncertainty=True
    ) -> dict:
        """Joint paths of K and of the k_i, one row for each scenario and one column a year."""
        rng = np.random.default_rng(seed)
        keys = ["K", *names]
        values, vectors = np.linalg.eigh(self.cov.loc[keys, keys].to_numpy())
        root = vectors * np.sqrt(np.clip(values, 0.0, None))  # also of a nearly singular matrix
        shocks = rng.standard_normal((n_scenarios, horizon, len(keys))) @ root.T
        drift_se = self.drift_se if parameter_uncertainty else 0.0
        drift = self.drift + drift_se * rng.standard_normal(n_scenarios)
        out = {"K": self.K_last + np.cumsum(drift[:, None] + shocks[:, :, 0], axis=1)}
        for j, name in enumerate(names, start=1):
            out[name] = np.empty((n_scenarios, horizon))
            latest = np.full(n_scenarios, self.k_last[name])
            for h in range(horizon):
                latest = self.phi[name] * latest + shocks[:, h, j]
                out[name][:, h] = latest
        return out


def fit_dynamics(fit: LiLeeFit, phi_max=0.98, random_walk_deviations=False) -> LiLeeDynamics:
    """Random walk with drift for K, AR(1) for each k_i and joint covariance of the innovations.

    Only pairs of consecutive fitted years count: the gap left by excluded years is skipped. The
    least-squares coefficient of an AR(1) is capped at `phi_max`: an estimate of one or more means
    that the population kept diverging from the group in the sample, which a coherent projection
    does not extrapolate for ever. With `random_walk_deviations` every k_i is instead a random walk
    without drift: the alternative in which the deviations are permanent.
    """
    rw = RandomWalkDrift.from_kt(fit.years, fit.K)
    after = np.flatnonzero(fit.mask[1:] & fit.mask[:-1] & (np.diff(fit.years) == 1)) + 1
    innovations = {"K": fit.K[after] - fit.K[after - 1] - rw.drift}
    phi, unrestricted = {}, {}
    for name, k in fit.k.items():
        before, now = k[after - 1], k[after]
        unrestricted[name] = float(before @ now / (before @ before))
        phi[name] = 1.0 if random_walk_deviations else min(unrestricted[name], phi_max)
        innovations[name] = now - phi[name] * before
    X = pd.DataFrame(innovations)
    last = np.flatnonzero(fit.mask)[-1]
    k_last = {name: float(k[last]) for name, k in fit.k.items()}
    ends = (float(fit.K[last]), k_last, int(fit.years[last]))
    cov = X.T @ X / (len(X) - 1)
    return LiLeeDynamics(rw.drift, rw.drift_se, phi, cov, *ends, len(X), unrestricted)


# --------------------------------------------------------------------------- comparisons


def _last_expectancy(log_rates: pd.DataFrame) -> float:
    """Life expectancy between 65 and 90 in the last year of a table of log-rates."""
    return by_year(np.exp(log_rates), 65, 89, temporary_life_expectancy).iloc[-1]


def backtest(D: dict, E: dict, members, fit_years, test_years, phi_max=0.98) -> pd.DataFrame:
    """Accuracy of the central projections against separate Lee-Carter models, by population.

    The models are fitted on `fit_years`. The table has the root mean squared errors of the
    log-rates over the `test_years`, which follow, and the errors of the life expectancy between 65
    and 90 in the last of them.
    """
    fit_years, test_years = list(fit_years), list(test_years)
    past = [{name: table[fit_years] for name, table in tables.items()} for tables in (D, E)]
    fit = fit_li_lee(*past, members)
    dynamics = fit_dynamics(fit, phi_max)
    rows = {}
    for name in D:
        alone = fit_poisson(past[0][name], past[1][name])
        trend = RandomWalkDrift.from_kt(alone.years, alone.kt).central_path(len(test_years))
        projections = {
            "Li-Lee": fit.log_rates(name, *dynamics.central_path(name, len(test_years))),
            "independent": alone.ax[:, None] + alone.bx[:, None] * trend,
        }
        actual = np.log(D[name][test_years] / E[name][test_years])
        last = _last_expectancy(actual)
        row = {f"e(65:25) {test_years[-1]} actual": last}
        for model, log_rates in projections.items():
            projected = pd.DataFrame(log_rates, actual.index, test_years)
            row[f"RMSE {model}"] = np.sqrt(((actual - projected) ** 2).mean(axis=None))
            row[f"error {model}"] = _last_expectancy(projected) - last
        rows[name] = row
    columns = ["RMSE Li-Lee", "RMSE independent", f"e(65:25) {test_years[-1]} actual"]
    table = pd.DataFrame(rows).T[[*columns, "error Li-Lee", "error independent"]]
    return table.assign(**{"Li-Lee better": table["RMSE Li-Lee"] < table["RMSE independent"]})


def projected_life_expectancy(
    D: dict, E: dict, fit: LiLeeFit, dynamics: LiLeeDynamics, year: int
) -> pd.DataFrame:
    """Period life expectancy at 65, by population: fitted, projected to a year, and by itself.

    The last column comes from a separate Lee-Carter model with a random walk, fitted on the same
    years.
    """
    horizon, fit_years = year - dynamics.last_year, fit.years[fit.mask]
    rows = {}
    for name in fit.names:
        K, k = dynamics.central_path(name, horizon)
        alone = ProjectionModel.from_fit(fit_poisson(D[name], E[name], fit_years), CLOSING_AGE)
        today = (dynamics.K_last, dynamics.k_last[name])
        rows[name] = {
            f"e65 {dynamics.last_year} (model)": fit.period_life_expectancy(name, *today),
            f"e65 {year} Li-Lee": fit.period_life_expectancy(name, K[-1], k[-1]),
            f"e65 {year} independent": alone.period_life_expectancy(
                65, alone.rw.central_path(horizon)[-1], CLOSING_AGE
            ),
        }
    return pd.DataFrame(rows).T
