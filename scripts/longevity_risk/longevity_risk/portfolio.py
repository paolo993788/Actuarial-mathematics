"""Portfolio of pensioners: expected cash flows and Monte Carlo of its value.

A member has a sex, an exact age at the valuation and an annual pension, paid in advance while alive
and possibly indexed at a constant rate. Each sex has its own `ProjectionModel`; the two share the
random scenarios, so that their trends are perfectly correlated, a prudent simplification.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import require_cpp, simulation
from .life_table import survival_from_q


def indexed_discount(discount, indexation=0.0) -> np.ndarray:
    """Discount factors for payments that grow at a constant rate."""
    v = np.asarray(discount, dtype=float)
    return v * (1.0 + indexation) ** np.arange(v.size)


def expected_cash_flows(
    models: dict, members: pd.DataFrame, horizon: int, indexation=0.0, q_multiplier=1.0
) -> pd.DataFrame:
    """Pensions expected at 0, 1, ... years on the central projection, by sex and in total.

    `q_multiplier` scales the death probabilities: 0.8 is the longevity shock of Solvency II. That
    of the closing age plays no part. With pensions of 1 the result is the expected survivors.
    """
    flows = pd.DataFrame(0.0, pd.RangeIndex(horizon, name="year"), sorted(members["sex"].unique()))
    growth = (1.0 + indexation) ** np.arange(horizon)
    for (sex, age), group in members.groupby(["sex", "age"]):
        q = q_multiplier * models[sex].central_q(int(age))
        alive = survival_from_q(q)[:-1][:horizon]
        paid = group["pension"].sum() * alive * growth[: alive.size]
        flows.loc[: alive.size - 1, sex] += paid
    return flows.assign(total=flows.sum(axis=1))


def _by_sex(models: dict, members: pd.DataFrame):
    """Sex, model, ages and pensions of the two groups of a portfolio."""
    for sex, group in members.groupby("sex"):
        yield sex, models[sex], group["age"].to_numpy(np.int32), group["pension"].to_numpy(float)


def simulate(
    models: dict,
    members: pd.DataFrame,
    discount,
    n_scenarios=20_000,
    idiosyncratic=True,
    seed=12345,
    indexation=0.0,
    parameter_uncertainty=True,
    n_threads=0,
) -> pd.DataFrame:
    """Present value of the portfolio over its run-off in every scenario, by sex and in total.

    The value is `systematic`, with only the trend random, and with `idiosyncratic` also `realised`,
    with the lifetime of every member.
    """
    v = indexed_discount(discount, indexation)
    kinds = ("systematic", "realised") if idiosyncratic else ("systematic",)
    values = {}
    for sex, model, ages, pensions in _by_sex(models, members):
        arguments = (*model.engine_arguments(parameter_uncertainty), ages, pensions, v)
        run = require_cpp().simulate_portfolio(
            *arguments, n_scenarios, idiosyncratic, seed, n_threads
        )
        for kind in kinds:
            values[f"{sex} {kind}"] = run[f"pv_{kind}"]
    frame = pd.DataFrame(values)
    totals = {kind: frame.filter(like=kind).sum(axis=1) for kind in kinds}
    return frame.assign(**totals)


def one_year_values(
    models: dict,
    members: pd.DataFrame,
    discount,
    n_scenarios=100_000,
    seed=12345,
    indexation=0.0,
    parameter_uncertainty=True,
    n_threads=0,
) -> tuple:
    """Best estimate, and value after one simulated year with a new estimate of the trend."""
    v = indexed_discount(discount, indexation)
    values, best_estimate = np.zeros(n_scenarios), 0.0
    for _, model, ages, pensions in _by_sex(models, members):
        run = require_cpp().portfolio_one_year(
            *model.engine_arguments(parameter_uncertainty),
            *(model.rw.k_first, model.rw.n_increments, ages, pensions, v),
            *(n_scenarios, seed, n_threads),
        )
        values += run["value"]
        best_estimate += run["best_estimate"]
    return best_estimate, values


def one_year_quantile(
    models: dict,
    members: pd.DataFrame,
    discount,
    level=0.995,
    indexation=0.0,
    parameter_uncertainty=True,
) -> float:
    """Exact quantile of the value simulated by `one_year_values`.

    See `simulation.one_year_quantile`. One standard normal variable drives the next period index of
    both sexes, so the values of the two groups are comonotone and their quantiles add up (Dhaene et
    al., 2002).
    """
    v = indexed_discount(discount, indexation)
    return sum(
        simulation.one_year_quantile(model, ages, v, level, pensions, parameter_uncertainty)
        for _, model, ages, pensions in _by_sex(models, members)
    )
