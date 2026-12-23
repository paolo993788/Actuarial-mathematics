"""Life table: death probabilities, life expectancies and values of life annuities.

Ages and durations are in years; m is the central death rate, in deaths per person-year of exposure,
and q the one-year death probability. The force of mortality is constant within each year of age:
q = 1 - exp(-m), and a life lives on average q / m years of it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def q_from_m(m):
    """One-year death probability from the central death rate."""
    return 1.0 - np.exp(-np.asarray(m, dtype=float))


def survival_from_q(q) -> np.ndarray:
    """S(0), ..., S(H) = 1, (1 - q_0), (1 - q_0)(1 - q_1), ... from H one-year probabilities."""
    return np.concatenate([[1.0], np.cumprod(1.0 - np.asarray(q, dtype=float))])


# --------------------------------------------------------------------------- life expectancy


def period_life_expectancy(m):
    """Complete period life expectancy at the first of the consecutive ages of the rates `m`.

    The ages are along the last axis: a table gives one value for each row. The last age is an open
    group with constant force m, where the expected remaining lifetime is 1 / m.
    """
    m = np.asarray(m, dtype=float)
    q = q_from_m(m[..., :-1])
    alive = np.concatenate([np.ones(m.shape[:-1] + (1,)), np.cumprod(1.0 - q, axis=-1)], axis=-1)
    lived = (alive[..., :-1] * q / m[..., :-1]).sum(axis=-1)
    e = lived + alive[..., -1] / m[..., -1]
    return float(e) if e.ndim == 0 else e


def temporary_life_expectancy(m):
    """Years lived on average between the first age of `m` and the end of the last one.

    The ages are along the last axis: rates at 65-89 give the life expectancy between 65 and 90.
    """
    m = np.asarray(m, dtype=float)
    q = -np.expm1(-m)  # accurate for small rates
    alive = np.concatenate([np.ones(m.shape[:-1] + (1,)), np.cumprod(1.0 - q, axis=-1)], axis=-1)
    return (alive[..., :-1] * q / m).sum(axis=-1)


def by_year(rates: pd.DataFrame, first: int, last: int, expectancy=period_life_expectancy):
    """Life expectancy at age `first` in every year, from a table of rates by age and year.

    `expectancy` is `period_life_expectancy`, with an open group at age `last`, or
    `temporary_life_expectancy`, up to the end of that age.
    """
    values = expectancy(rates.loc[first:last].to_numpy().T)
    return pd.Series(values, index=rates.columns, name=f"life expectancy at {first}")


def curtate_life_expectancy(q) -> float:
    """Expected number of complete years, sum of S(t) for t >= 1, along the q of a cohort."""
    return float(survival_from_q(q)[1:].sum())


# --------------------------------------------------------------------------- annuities


def annuity_due(q, discount) -> float:
    """Present value of 1 a year in advance for life: the sum of S(t) v(t) from t = 0.

    `q[h]` is the death probability in the year h + 1 of the contract and `discount[t]` the factor
    for time t, normally with `discount[0]` = 1.
    """
    alive = survival_from_q(q)[:-1]
    v = np.asarray(discount, dtype=float)[: alive.size]
    if v.size < alive.size:
        raise ValueError("discount factors must cover the whole horizon")
    return float(np.sum(alive * v))


def annuity_due_variance(q, discount) -> float:
    """Variance of the present value of the annuity of one life.

    The curtate lifetime K has P(K = k) = S(k) q_k, and the present value is the sum of v(0), ...,
    v(K).
    """
    q = np.asarray(q, dtype=float)
    probability = survival_from_q(q)[:-1] * q
    value = np.cumsum(np.asarray(discount, dtype=float)[: q.size])
    mean = np.sum(probability * value)
    return float(np.sum(probability * value**2) - mean**2)
