"""Solvency II: capital requirement of the standard formula, risk margin and values at risk.

The articles are those of the Commission Delegated Regulation (EU) 2015/35.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .life_table import annuity_due
from .projection import ProjectionModel
from .simulation import one_year_quantile, simulate_annuity

LONGEVITY_SHOCK = 0.20  # permanent fall in the death probabilities, Article 138
LIFE_CORRELATION = 0.25  # between longevity and expenses, Annex IV of Directive 2009/138/EC
MARKET_LIFE_CORRELATION = 0.25  # Annex IV of Directive 2009/138/EC
OPERATIONAL_LIFE_FACTOR = 0.0045  # of the technical provisions, Article 204 (life obligations)
COST_OF_CAPITAL = 0.06  # a year, Article 39
CONFIDENCE = 0.995  # of the values at risk, Article 101 of Directive 2009/138/EC

# Relative shocks to the risk-free rates by maturity in years, Articles 166 and 167. Between 20 and
# 90 years they are interpolated, beyond they are 20%.
SHOCK_MATURITIES = [*range(1, 21), 90]
IR_UP = [0.70, 0.70, 0.64, 0.59, 0.55, 0.52, 0.49, 0.47, 0.44, 0.42]
IR_UP += [0.39, 0.37, 0.35, 0.34, 0.33, 0.31, 0.30, 0.29, 0.27, 0.26, 0.20]
IR_DOWN = [0.75, 0.65, 0.56, 0.50, 0.46, 0.42, 0.39, 0.36, 0.33, 0.31]
IR_DOWN += [0.30, 0.29, 0.28, 0.28, 0.27, 0.28, 0.28, 0.28, 0.29, 0.29, 0.20]

# --------------------------------------------------------------------------- longevity risk


def longevity_scr(q, discount, shock=LONGEVITY_SHOCK) -> dict:
    """Best estimate of a life annuity-due of 1, before and after the shock, and its SCR.

    The requirement of Article 138 is the loss of own funds after a permanent fall in the death
    probabilities `q`. For annuities in payment it is the rise in the best estimate, BE(0.8 q) -
    BE(q). The last probability, 1, closes the table and plays no part.
    """
    q = np.asarray(q, dtype=float)
    best_estimate = annuity_due(q, discount)
    shocked = annuity_due(q * (1.0 - shock), discount)
    return {
        "best_estimate": best_estimate,
        "shocked_best_estimate": shocked,
        "scr": shocked - best_estimate,
        "scr_ratio": shocked / best_estimate - 1.0,
    }


def longevity_capital(
    model: ProjectionModel, ages, discount, n_scenarios=100_000, seed=12345
) -> pd.DataFrame:
    """Capital for a life annuity by age, % of its best estimate, under three measures.

    They are the shock of the standard formula and the value at risk of the model over one year
    (exact) and over the whole run-off (simulated).
    """
    rows = {}
    for age in ages:
        best_estimate = model.best_estimate(age, discount)
        runoff = simulate_annuity(model, age, discount, n_scenarios, seed=seed)["pv_systematic"]
        one_year = one_year_quantile(model, age, discount, CONFIDENCE)
        shock = longevity_scr(model.central_q(age), discount)
        rows[age] = {
            "best estimate": best_estimate,
            "standard formula (%)": 100 * shock["scr_ratio"],
            "one-year VaR 99.5% (%)": 100 * (one_year / best_estimate - 1),
            "run-off VaR 99.5% (%)": 100 * (np.quantile(runoff, CONFIDENCE) / best_estimate - 1),
        }
    return pd.DataFrame(rows).T.rename_axis("age")


# --------------------------------------------------------------------------- interest-rate risk


def relative_shock(maturity, shocks) -> np.ndarray:
    """Relative shock at a maturity in years; that of one year applies to shorter ones."""
    maturity = np.clip(np.asarray(maturity, dtype=float), 1.0, 90.0)
    return np.interp(maturity, SHOCK_MATURITIES, shocks)


def shocked_zero_rates(maturities, zero_rates, direction: str) -> np.ndarray:
    """Zero rates, annual compounding, after the shock "up" or "down" of the standard formula.

    A rise is of at least one percentage point. Negative rates do not fall.
    """
    r = np.asarray(zero_rates, dtype=float)
    positive = np.maximum(r, 0.0)
    if direction == "up":
        return r + np.maximum(relative_shock(maturities, IR_UP) * positive, 0.01)
    if direction == "down":
        return r - relative_shock(maturities, IR_DOWN) * positive
    raise ValueError("direction must be 'up' or 'down'")


def discount_factors(zero_rates, times) -> np.ndarray:
    """Discount factors from zero rates with annual compounding."""
    times = np.asarray(times, dtype=float)
    return (1.0 + np.asarray(zero_rates, dtype=float)) ** (-times)


def interest_rate_scr(cash_flows, times, zero_rates) -> dict:
    """Largest rise in the value of the liabilities, assets left out, under the two shocks."""
    cash_flows = np.asarray(cash_flows, dtype=float)
    curves = {"base": zero_rates}
    curves |= {name: shocked_zero_rates(times, zero_rates, name) for name in ("up", "down")}
    values = {name: float(cash_flows @ discount_factors(r, times)) for name, r in curves.items()}
    return values | {"scr": max(max(values.values()) - values["base"], 0.0)}


# --------------------------------------------------------------------------- aggregation


def aggregate(first: float, second: float, correlation: float) -> float:
    """Requirement for two risks together, by the square-root formula."""
    return float(np.sqrt(first**2 + second**2 + 2.0 * correlation * first * second))


def operational_scr(basic_scr, technical_provisions, factor=OPERATIONAL_LIFE_FACTOR) -> float:
    """Operational risk of life obligations that are not unit-linked, at most 30% of the BSCR."""
    return float(min(0.3 * basic_scr, factor * technical_provisions))


# --------------------------------------------------------------------------- risk margin


def best_estimate_runoff(cash_flows, discount) -> np.ndarray:
    """Best estimate at 0, 1, ... years of the payments still to be made, at the start of each."""
    cash_flows = np.asarray(cash_flows, dtype=float)
    v = np.asarray(discount, dtype=float)[: cash_flows.size]
    return np.cumsum((cash_flows * v)[::-1])[::-1] / v


def capital_annuity(runoff, discount) -> float:
    """Present value of a capital of 1 that falls in proportion to the best estimate.

    It is the sum of SCR(t) v(t + 1) / SCR(0), with SCR(t) in proportion to the best estimate
    `runoff`: a simplification allowed by the guidelines of EIOPA on technical provisions. Times the
    initial requirement and the cost of capital, it gives the risk margin.
    """
    share, v = np.asarray(runoff, dtype=float) / runoff[0], np.asarray(discount, dtype=float)
    n = min(share.size, v.size - 1)
    return float(np.sum(share[:n] * v[1 : n + 1]))
