"""Lee-Carter model of mortality and random walk of its period index.

The central death rate m(x, t) at age x in the calendar year t follows

    ln m(x, t) = a_x + b_x k_t,   with sum_x b_x = 1 and sum_t k_t = 0.

There are two estimators:

- `fit_svd`: least squares on the log-rates, by singular value decomposition (Lee and Carter, 1992);
- `fit_poisson`: maximum likelihood with D(x, t) ~ Poisson(E(x, t) m(x, t)), which weights every
  cell by its deaths (Brouhns, Denuit and Vermunt, 2002).

The period index is projected with a random walk with drift, `RandomWalkDrift`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.special import xlogy

# --------------------------------------------------------------------------- estimation


@dataclass
class LeeCarterFit:
    """Parameters by age and by calendar year; `kt` is missing in the years left out of the fit."""

    ages: np.ndarray
    years: np.ndarray
    ax: np.ndarray
    bx: np.ndarray
    kt: np.ndarray
    deviance: float = np.nan  # of the Poisson fit
    iterations: int = 0

    @property
    def degrees_of_freedom(self) -> int:
        """Fitted cells less the free parameters: a_x, b_x and k_t under two constraints."""
        ages, years = self.ages.size, np.isfinite(self.kt).sum()
        return int(ages * years - (2 * ages + years - 2))

    def log_rates(self) -> pd.DataFrame:
        """Fitted ln m(x, t) by age and year."""
        values = self.ax[:, None] + self.bx[:, None] * self.kt
        return pd.DataFrame(values, index=self.ages, columns=self.years)


def fit_svd(log_m: pd.DataFrame) -> LeeCarterFit:
    """Least-squares fit of the log death rates, a table by age and year."""
    values = log_m.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("log death rates must be finite (no zero or missing rates)")
    ax = values.mean(axis=1)  # the index of the centred log-rates has sum zero
    u, s, vt = np.linalg.svd(values - ax[:, None], full_matrices=False)
    scale = u[:, 0].sum()
    bx, kt = u[:, 0] / scale, scale * s[0] * vt[0]
    return LeeCarterFit(log_m.index.to_numpy(), log_m.columns.to_numpy(), ax, bx, kt)


def fit_poisson(
    deaths: pd.DataFrame,
    exposures: pd.DataFrame,
    fit_years=None,
    offset=None,
    tol=1e-10,
    max_iter=2000,
) -> LeeCarterFit:
    """Poisson maximum-likelihood fit, from tables by age and year.

    a_x, k_t and b_x take turns in Newton steps until no fitted log-rate changes by more than `tol`
    in an iteration. Without `fit_years` every year counts; the years left out, for example those of
    a pandemic, have a missing k_t. An `offset`, by age and year, is added to the log-rate: the
    parameters then describe the deviation from it, as in the second stage of the Li-Lee model.
    """
    if not (deaths.index.equals(exposures.index) and deaths.columns.equals(exposures.columns)):
        raise ValueError("deaths and exposures must have the same ages and years")
    years = deaths.columns.to_numpy()
    fitted = np.isin(years, years if fit_years is None else list(fit_years))
    if fitted.sum() < 3:
        raise ValueError("at least three calendar years are needed")
    D, E = (table.to_numpy(dtype=float)[:, fitted] for table in (deaths, exposures))
    if not (np.isfinite(D).all() and np.isfinite(E).all() and (E > 0).all()):
        raise ValueError("deaths and exposures must be finite, with positive exposures")
    if offset is not None:
        E = E * np.exp(np.asarray(offset, dtype=float)[:, fitted])
    start = fit_svd(pd.DataFrame(np.log((D + 0.5) / E), deaths.index, years[fitted]))
    ax, bx, kt = start.ax, start.bx, start.kt

    def log_rates():
        return ax[:, None] + bx[:, None] * kt

    latest = log_rates()
    for iterations in range(1, max_iter + 1):
        expected = E * np.exp(latest)
        ax = ax + (D - expected).sum(axis=1) / expected.sum(axis=1)
        expected = E * np.exp(log_rates())
        kt = kt + bx @ (D - expected) / (bx**2 @ expected)
        ax, kt = ax + bx * kt.mean(), kt - kt.mean()
        expected = E * np.exp(log_rates())
        bx = bx + (D - expected) @ kt / (expected @ kt**2)
        previous, latest = latest, log_rates()
        if np.abs(latest - previous).max() < tol:
            break
    index = np.full(years.size, np.nan)
    index[fitted] = kt * bx.sum()
    deviance = _deviance_terms(D, E * np.exp(latest)).sum()
    parameters = (ax, bx / bx.sum(), index)
    return LeeCarterFit(deaths.index.to_numpy(), years, *parameters, float(deviance), iterations)


# --------------------------------------------------------------------------- goodness of fit


def _deviance_terms(deaths, expected) -> np.ndarray:
    """Contribution of every cell to the Poisson deviance."""
    return 2.0 * np.maximum(xlogy(deaths, deaths / expected) - (deaths - expected), 0.0)


def level_deviance(deaths, exposures, offset=0.0) -> float:
    """Deviance of the model ln m = a_x + offset, whose best a_x has a closed form."""
    D = np.asarray(deaths, dtype=float)
    E = np.asarray(exposures, dtype=float) * np.exp(offset)
    expected = E * (D.sum(axis=1) / E.sum(axis=1))[:, None]
    return float(_deviance_terms(D, expected).sum())


def deviance_residuals(
    deaths: pd.DataFrame, exposures: pd.DataFrame, fit: LeeCarterFit
) -> pd.DataFrame:
    """Square roots of the terms of the deviance, positive with more deaths than expected.

    They are about standard normal if the model is correct, and missing in the years left out of the
    fit.
    """
    expected = exposures * np.exp(fit.log_rates().to_numpy())
    return np.sign(deaths - expected) * np.sqrt(_deviance_terms(deaths, expected))


# --------------------------------------------------------------------------- period index


@dataclass(frozen=True)
class RandomWalkDrift:
    """Random walk with drift k_t = k_{t-1} + d + sigma e_t, with standard normal e_t.

    Between consecutive years d is the mean of the increments and sigma their standard deviation. An
    increment over a gap of g years, left by years without an estimate, counts as N(g d, g sigma^2).
    """

    drift: float
    sigma: float
    drift_se: float
    k_first: float
    k_last: float
    first_year: int
    last_year: int

    @property
    def n_increments(self) -> int:
        """Years between the first and the last value of the index."""
        return self.last_year - self.first_year

    @classmethod
    def from_kt(cls, years, kt) -> RandomWalkDrift:
        """Estimate on the years in which the index is known."""
        kt = np.asarray(kt, dtype=float)
        known = np.isfinite(kt)
        years, kt = np.asarray(years, dtype=int)[known], kt[known]
        gaps, increments = np.diff(years), np.diff(kt)
        total = years[-1] - years[0]
        drift = (kt[-1] - kt[0]) / total
        variance = np.sum((increments - gaps * drift) ** 2 / gaps) / (increments.size - 1)
        sigma = float(np.sqrt(variance))
        ends = float(kt[0]), float(kt[-1]), int(years[0]), int(years[-1])
        return cls(float(drift), sigma, float(sigma / np.sqrt(total)), *ends)

    def central_path(self, horizon: int) -> np.ndarray:
        """Median projection k_T + h d for h = 1, ..., `horizon`."""
        return self.k_last + self.drift * np.arange(1, horizon + 1)
