"""Projection of a Lee-Carter model: closing of the life table and mortality of a cohort.

The valuation is at the end of the last calibration year T. A life aged x0 at the valuation
experiences in the year T + h the rate of the age x0 + h - 1.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from .lee_carter import LeeCarterFit, RandomWalkDrift
from .life_table import annuity_due, period_life_expectancy, q_from_m

CLOSING_AGE = 120  # no life survives the year at this age


def extend_to_closing_age(
    ages, level, *sensitivities, omega=CLOSING_AGE, slope_ages=15, flat_ages=10
) -> tuple:
    """Ages and parameters of a model of the log-rates up to the closing age `omega`.

    Beyond the last fitted age the level a_x is extrapolated linearly in age (Gompertz law), by
    least squares on the last `slope_ages` ages, and every vector of sensitivities to a period index
    is held at the average of its last `flat_ages` ages.
    """
    ages = np.asarray(ages, dtype=int)
    beyond = np.arange(ages[-1] + 1, omega + 1)
    slope, intercept = np.polyfit(ages[-slope_ages:], level[-slope_ages:], 1)
    extended = [np.r_[b, np.full(beyond.size, b[-flat_ages:].mean())] for b in sensitivities]
    return np.r_[ages, beyond], np.r_[level, intercept + slope * beyond], *extended


@dataclass(frozen=True)
class ProjectionModel:
    """Log-rates a_x + b_x k_t from `age_min` to the closing age, with the random walk of k_t."""

    age_min: int
    ax: np.ndarray
    bx: np.ndarray
    rw: RandomWalkDrift

    @classmethod
    def from_fit(cls, fit: LeeCarterFit, omega: int = CLOSING_AGE) -> ProjectionModel:
        """Model with the parameters of a fit, extended to the closing age."""
        ages, ax, bx = extend_to_closing_age(fit.ages, fit.ax, fit.bx, omega=omega)
        return cls(int(ages[0]), ax, bx, RandomWalkDrift.from_kt(fit.years, fit.kt))

    # ----------------------------------------------------------------------- variants

    def scaled(self, factor: float) -> ProjectionModel:
        """Model with every death rate multiplied by a factor."""
        return replace(self, ax=self.ax + np.log(factor))

    def with_trend(self, **changes) -> ProjectionModel:
        """Model with other parameters of the random walk, for example `drift` or `sigma`."""
        return replace(self, rw=replace(self.rw, **changes))

    def without_trend(self) -> ProjectionModel:
        """Model in which mortality stays for certain that of the last calibration year."""
        return self.with_trend(drift=0.0, sigma=0.0, drift_se=0.0)

    # ----------------------------------------------------------------------- mortality

    @property
    def omega(self) -> int:
        """Closing age."""
        return self.age_min + self.ax.size - 1

    @property
    def valuation_year(self) -> int:
        """Last calibration year T: the valuation is on its 31 December."""
        return self.rw.last_year

    def horizon(self, age: int) -> int:
        """Years until the closing age is over for a life of this age."""
        return self.omega - age + 1

    def cohort_q(self, age: int, k_path) -> np.ndarray:
        """Death probabilities of a cohort when k_{T+h} is `k_path[..., h - 1]`, 1 at the end.

        The years are along the last axis: a matrix of paths gives one row for each.
        """
        first, horizon = age - self.age_min, self.horizon(age)
        k = np.asarray(k_path, dtype=float)[..., :horizon]
        q = q_from_m(np.exp(self.ax[first:] + self.bx[first:] * k))
        q[..., -1] = 1.0
        return q

    def central_q(self, age: int) -> np.ndarray:
        """Death probabilities of a cohort on the median path of the period index."""
        return self.cohort_q(age, self.rw.central_path(self.horizon(age)))

    def period_life_expectancy(self, age: int, k, last_age: int = 99):
        """Period life expectancy for period indices of any shape, with an open group at the end."""
        ages = slice(age - self.age_min, last_age - self.age_min + 1)
        k = np.asarray(k, dtype=float)[..., None]
        return period_life_expectancy(np.exp(self.ax[ages] + self.bx[ages] * k))

    def best_estimate(self, age: int, discount) -> float:
        """Value of a life annuity-due of 1 a year on the median path."""
        return annuity_due(self.central_q(age), discount)

    # ----------------------------------------------------------------------- simulation

    def next_index(self, z, parameter_uncertainty=True):
        """k_{T+1} for standard normal values z: k_T + d + s z, with s^2 = sigma^2 + s.e.(d)^2."""
        drift_se = self.rw.drift_se if parameter_uncertainty else 0.0
        return self.rw.k_last + self.rw.drift + np.hypot(self.rw.sigma, drift_se) * z

    def engine_arguments(self, parameter_uncertainty=True) -> tuple:
        """Parameters in the order of the C++ functions."""
        drift_se = self.rw.drift_se if parameter_uncertainty else 0.0
        trend = (self.rw.k_last, self.rw.drift, self.rw.sigma, drift_se)
        return self.age_min, self.ax, self.bx, *trend
