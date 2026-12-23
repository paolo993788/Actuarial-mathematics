"""Synthetic stand-ins for the official data, with the same functions and the same tables.

The tests use them, and the notebooks in offline mode (LONGEVITY_RISK_DATA_MODE=synthetic). Deaths
are drawn from known Lee-Carter models: they are not official statistics. The members of the pension
fund are synthetic in both modes.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

SVENSSON = {"BETA0": 2.6, "BETA1": -0.6, "BETA2": -1.2, "BETA3": 1.5, "TAU1": 1.8, "TAU2": 12.0}
POPULATIONS = {  # by sex: drift of the period index, shift of the log-rates and random seed
    "M": {"drift": -1.2, "level": 0.0, "seed": 7},
    "F": {"drift": -1.0, "level": -0.4, "seed": 8},
}

# --------------------------------------------------------------------------- mortality


def lee_carter_parameters(ages) -> tuple:
    """Level a_x of a Gompertz law and sensitivities b_x that fall with age, with sum 1."""
    ages = np.asarray(ages, dtype=float)
    return -10.3 + 0.095 * ages, (110.0 - ages) / np.sum(110.0 - ages)


def _poisson_tables(rng, ages, years, population: float, log_rates) -> tuple:
    """Deaths drawn for exposures that fall with age and are the same in every year."""
    index, columns = pd.Index(ages, name="age"), pd.Index(years, name="year")
    exposures = population * np.exp(-0.07 * (ages - ages[0]))[:, None] * np.ones((1, len(years)))
    deaths = rng.poisson(exposures * np.exp(log_rates)).astype(float)
    return tuple(pd.DataFrame(values, index, columns) for values in (deaths, exposures))


def lee_carter_population(
    ages=range(50, 100),
    years=range(1980, 2024),
    drift=-1.2,
    sigma=1.0,
    level=0.0,
    population=400_000.0,
    seed=7,
) -> tuple:
    """Deaths, exposures and true parameters of a population with a random walk as period index.

    The parameters `ax`, `bx` and `kt` have sum(bx) = 1 and sum(kt) = 0; `level` shifts the
    log-rates.
    """
    rng = np.random.default_rng(seed)
    ages, years = np.asarray(ages), np.asarray(years)
    ax, bx = lee_carter_parameters(ages)
    kt = np.r_[0.0, np.cumsum(drift + sigma * rng.standard_normal(years.size - 1))]
    ax, kt = ax + level + bx * kt.mean(), kt - kt.mean()
    D, E = _poisson_tables(rng, ages, years, population, ax[:, None] + bx[:, None] * kt)
    D.attrs["source"] = E.attrs["source"] = (
        f"synthetic Lee-Carter population (seed {seed}), not official data"
    )
    return D, E, {"ax": ax, "bx": bx, "kt": kt}


def deaths_and_exposures(
    geo="IT", sex="M", ages=range(50, 100), first_year=None, last_year=None
) -> tuple:
    """Deaths and exposures by age and year, the same for every country."""
    D, E, _ = lee_carter_population(ages, range(1975, 2024), **POPULATIONS[sex])
    return D.loc[:, first_year:last_year], E.loc[:, first_year:last_year]


def panel(
    countries, sex="M", ages=range(50, 90), first_year=None, last_year=None, seed=31
) -> tuple:
    """Deaths and exposures of countries that share a random walk and revert to it.

    The index of each country is an AR(1) with coefficient 0.8.
    """
    rng = np.random.default_rng(seed)
    ages, years = np.asarray(ages), np.arange(first_year or 1998, (last_year or 2024) + 1)
    ax, bx = lee_carter_parameters(ages)
    common = np.r_[0.0, np.cumsum(-1.2 + 0.8 * rng.standard_normal(years.size - 1))]
    common -= common.mean()
    D, E = {}, {}
    for geo in countries:
        level = 0.25 * rng.standard_normal()
        own_bx = bx * (1 + 0.03 * rng.standard_normal(ages.size))
        own = np.zeros(years.size)
        for t in range(1, years.size):
            own[t] = 0.8 * own[t - 1] + rng.standard_normal()
        log_rates = (
            ax[:, None] + level + bx[:, None] * common + own_bx[:, None] / own_bx.sum() * own
        )
        population = 50_000 * (1 + 3 * rng.random())
        D[geo], E[geo] = _poisson_tables(rng, ages, years, population, log_rates)
        D[geo].attrs["source"] = E[geo].attrs["source"] = (
            f"synthetic multi-population data (seed {seed}), not official"
        )
    return D, E


# --------------------------------------------------------------------------- rates and pensioners


def svensson_parameters(start: str, end: str) -> pd.DataFrame:
    """Illustrative parameters of the yield curve on the last day of a period."""
    frame = pd.DataFrame([SVENSSON], index=pd.DatetimeIndex([end], name="date"))
    frame.attrs["source"] = "synthetic (illustrative parameters, not official data)"
    return frame


def pensioners(n=1500, share_male=0.6, seed=11) -> pd.DataFrame:
    """Members of a pension fund in payment, with sex, age and annual pension in EUR.

    The ages are between 60 and 95, most often around 70. The pensions are lognormal, with a median
    of 18,000 for men and of 14,000 for women and a heavy right tail.
    """
    rng = np.random.default_rng(seed)
    sex = np.where(rng.random(n) < share_male, "M", "F")
    age = np.clip(np.round(60 + rng.gamma(shape=3.0, scale=4.0, size=n)), 60, 95).astype(int)
    median = np.where(sex == "M", 18_000.0, 14_000.0)
    pension = np.round(median * np.exp(0.45 * rng.standard_normal(n)), -1)
    frame = pd.DataFrame({
        "member": np.arange(1, n + 1),
        "sex": sex,
        "age": age,
        "pension": pension,
    })
    frame.attrs["source"] = f"synthetic pension fund membership (seed {seed}), not real data"
    return frame
