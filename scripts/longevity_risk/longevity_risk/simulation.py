"""Monte Carlo of a life annuity under stochastic mortality.

The C++ engine simulates the period index and values the annuity over the whole run-off
(`simulate_annuity`) or after one year (`one_year_recalibration`). The functions ending in `_numpy`
are reference implementations with other random numbers, used to validate it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import ndtri

from . import require_cpp
from .life_table import annuity_due
from .projection import ProjectionModel

# --------------------------------------------------------------------------- run-off


def simulate_annuity(
    model: ProjectionModel,
    age: int,
    discount,
    n_scenarios=10_000,
    n_lives=0,
    seed=12345,
    parameter_uncertainty=True,
    n_threads=0,
    keep_paths=False,
) -> dict:
    """Value of an annuity-due of 1 a year in every scenario, until the closing age.

    `pv_systematic` is the value for a portfolio so large that only the trend is random,
    `pv_portfolio` that for `n_lives` simulated lifetimes, `life_expectancy` the curtate one of the
    cohort. With `keep_paths` the simulated period indices are in `k_paths`.
    """
    arguments = (*model.engine_arguments(parameter_uncertainty), age, np.asarray(discount, float))
    return require_cpp().simulate_annuity(
        *arguments, n_scenarios, n_lives, seed, n_threads, keep_paths
    )


def interval_by_year(model: ProjectionModel, values) -> pd.DataFrame:
    """Median and 95% interval, `low` and `high`, of simulated values by projection year.

    `values` has one row for each scenario and one column for each year after the valuation.
    """
    low, median, high = np.percentile(values, [2.5, 50, 97.5], axis=0)
    first = model.valuation_year + 1
    index = pd.RangeIndex(first, first + len(median), name="year")
    return pd.DataFrame({"low": low, "median": median, "high": high}, index=index)


def life_expectancy_forecast(
    model: ProjectionModel, age: int, years: int, n_scenarios=10_000, seed=12345
) -> pd.DataFrame:
    """`interval_by_year` of the period life expectancy at an age in the next years."""
    payments = np.ones(model.horizon(age))
    run = simulate_annuity(model, age, payments, n_scenarios, seed=seed, keep_paths=True)
    values = model.period_life_expectancy(age, run["k_paths"][:, :years])
    return interval_by_year(model, values)


# --------------------------------------------------------------------------- one-year view


def one_year_recalibration(
    model: ProjectionModel,
    age: int,
    discount,
    n_scenarios=100_000,
    seed=12345,
    parameter_uncertainty=True,
    n_threads=0,
) -> dict:
    """Value of the annuity after one simulated year and a new estimate of the drift.

    Method of Richards, Currie and Ritchie (2014): `value` in every scenario, with the period index
    `k_next` and the drift `drift_next`, and the `best_estimate` of today.
    """
    trend = (model.rw.k_first, model.rw.n_increments, age, np.asarray(discount, dtype=float))
    return require_cpp().one_year_recalibration(
        *model.engine_arguments(parameter_uncertainty), *trend, n_scenarios, seed, n_threads
    )


def one_year_quantile(
    model: ProjectionModel, ages, discount, level=0.995, amounts=None, parameter_uncertainty=True
):
    """Exact quantile of the value simulated by `one_year_recalibration`.

    After one year the annuity is worth a known function X of the next period index k_{T+1}, which
    is normal, and X falls when mortality rises: its quantile at `level` (a number or an array) is
    therefore X at the quantile of k_{T+1} at 1 - `level`, one valuation without sampling error.
    `ages` is one age or the ages of the members of a portfolio, who receive `amounts` per year (1
    by default) and share the period index.

    X is certain to fall with k_{T+1} when no b_x is negative. Fitted b_x can be slightly negative
    at the highest ages, so the function checks that X falls over eight standard deviations on each
    side of the mean, and raises ValueError if it does not.
    """
    ages = np.atleast_1d(np.asarray(ages, dtype=np.int32))
    amounts = np.ones(ages.size) if amounts is None else np.asarray(amounts, dtype=float)
    checked = np.linspace(-8.0, 8.0, 65)
    z = np.concatenate([-ndtri(np.atleast_1d(np.asarray(level, dtype=float))), checked])
    contract = (ages, amounts, np.asarray(discount, dtype=float))
    values = require_cpp().one_year_value(
        *(model.age_min, model.ax, model.bx, model.rw.k_first, model.rw.n_increments),
        *contract,
        model.next_index(z, parameter_uncertainty),
    )
    quantile, profile = np.split(values, [z.size - checked.size])
    if np.any(np.diff(profile) > 1e-12 * profile[0]):
        raise ValueError(
            "the value does not fall as k rises (negative b_x): use one_year_recalibration"
        )
    return float(quantile[0]) if np.ndim(level) == 0 else quantile


# --------------------------------------------------------------------------- NumPy references


def _survival(q: np.ndarray) -> np.ndarray:
    """Survival by row, from 1 to the end of the last year."""
    return np.concatenate([np.ones((len(q), 1)), np.cumprod(1.0 - q, axis=1)], axis=1)


def _drifts(model: ProjectionModel, rng, n: int, parameter_uncertainty: bool) -> np.ndarray:
    """Drift of every scenario, random with the uncertainty of its estimate."""
    drift_se = model.rw.drift_se if parameter_uncertainty else 0.0
    return model.rw.drift + drift_se * rng.standard_normal(n)


def simulate_annuity_numpy(
    model: ProjectionModel,
    age: int,
    discount,
    n_scenarios=10_000,
    n_lives=0,
    seed=12345,
    parameter_uncertainty=True,
) -> dict:
    """Reference of `simulate_annuity`."""
    rng = np.random.default_rng(seed)
    horizon = model.horizon(age)
    drift = _drifts(model, rng, n_scenarios, parameter_uncertainty)
    noise = model.rw.sigma * rng.standard_normal((n_scenarios, horizon))
    k_paths = model.rw.k_last + np.cumsum(drift[:, None] + noise, axis=1)
    alive = _survival(model.cohort_q(age, k_paths))
    v = np.asarray(discount, dtype=float)[:horizon]
    out = {"pv_systematic": alive[:, :-1] @ v, "life_expectancy": alive[:, 1:].sum(axis=1)}
    if n_lives > 0:
        u = rng.random((n_scenarios, n_lives, 1))
        lifetimes = (alive[:, None, 1:] > u).sum(axis=2)  # complete years, from their distribution
        out["pv_portfolio"] = np.cumsum(v)[lifetimes].mean(axis=1)
    return out


def one_year_value_numpy(model: ProjectionModel, age: int, discount, k_next) -> np.ndarray:
    """Value of the annuity once k_{T+1} is known and the drift has been estimated again with it."""
    rw, horizon, k_next = model.rw, model.horizon(age), np.asarray(k_next, dtype=float)
    v = np.asarray(discount, dtype=float)[:horizon]
    drift = (k_next - rw.k_first) / (rw.n_increments + 1)
    first = age - model.age_min
    survives = np.exp(-np.exp(model.ax[first] + model.bx[first] * k_next))
    future = k_next[:, None] + drift[:, None] * np.arange(1, horizon)
    alive = _survival(model.cohort_q(age + 1, future))[:, : horizon - 1]
    return v[0] + survives * (alive @ v[1:])


def one_year_recalibration_numpy(
    model: ProjectionModel,
    age: int,
    discount,
    n_scenarios=100_000,
    seed=12345,
    parameter_uncertainty=True,
) -> dict:
    """Reference of `one_year_recalibration`."""
    rng = np.random.default_rng(seed)
    drift = _drifts(model, rng, n_scenarios, parameter_uncertainty)
    k_next = model.rw.k_last + drift + model.rw.sigma * rng.standard_normal(n_scenarios)
    return {
        "best_estimate": annuity_due(model.central_q(age), discount),
        "value": one_year_value_numpy(model, age, discount, k_next),
        "k_next": k_next,
        "drift_next": (k_next - model.rw.k_first) / (model.rw.n_increments + 1),
    }
