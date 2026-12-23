"""Figures of the case study on the pension buy-in."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..buy_in import BuyIn
from .elements import COLORS, SEXES
from .style import (
    NOTEBOOK,
    SERIES,
    figure_headline,
    fill_key,
    headline,
    note,
    number_axis,
    percent_axis,
    row_axis,
    signed,
)

SEX_KEY = [fill_key(SEXES[sex], color) for sex, color in COLORS.items()]


def membership(members: pd.DataFrame, description: str):
    """Number of members by age and by annual pension, with the two sexes stacked."""
    ages, pensions = members["age"], members["pension"] / 1e3
    single_ages = np.arange(ages.min(), ages.max() + 2) - 0.5
    classes = np.arange(0, pensions.max() + 2.5, 2.5)
    panels = {
        "Members by age": (ages, single_ages),
        "Members by annual pension, EUR thousand": (pensions, classes),
    }
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, (title, (values, bins)) in zip(axes, panels.items()):
        groups = [values[members["sex"] == sex] for sex in COLORS]
        ax.hist(groups, bins=bins, stacked=True, color=list(COLORS.values()))
        ax.set_title(title)
        ax.margins(x=0.01)
        ax.grid(axis="x", visible=False)
    figure_headline(
        fig,
        f"{description} of {len(members):,} pensioners, average age {ages.mean():.0f}, paid EUR "
        f"{pensions.sum() / 1e3:.1f} million a year",
        "Number of members",
        key=SEX_KEY,
    )
    return fig


def cash_flows(contract: BuyIn, years: int = 45):
    """Expected pensions by sex and expected expenses, one scale each, over the first years."""
    shown = slice(0, years + 1)
    pensions, times = contract.pensions().iloc[shown] / 1e6, contract.times[shown]
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.4), width_ratios=[2, 1])
    left.bar(times, pensions["M"], color=COLORS["M"], width=1.0)
    left.bar(times, pensions["F"], bottom=pensions["M"], color=COLORS["F"], width=1.0)
    left.set_title("Expected pensions, EUR million a year")
    left.grid(axis="x", visible=False)
    right.plot(times, contract.expenses()[shown] / 1e3, color=SERIES[2])
    right.set(ylim=(0, None), title="Expected expenses, EUR thousand a year")
    for ax in (left, right):
        ax.set_xlabel("years from the valuation")
        ax.margins(x=0)
    figure_headline(
        fig,
        "The fund expects to pay pensions worth EUR "
        f"{contract.best_estimates['benefits'] / 1e6:.0f} million today, with a duration of "
        f"{contract.duration:.1f} years",
        "Central mortality projection on the pricing basis; present value on the Smith-Wilson "
        "curve",
        key=SEX_KEY,
    )
    return fig


def premium_bridge(contract: BuyIn):
    """Steps from the book value of the fund on a period table to the premium, EUR million.

    The steps are small against the level, so the chart shows only the increments.
    """
    best, book = contract.best_estimates, contract.book_value
    steps = {
        "mortality improvements\n(cohort vs period table)": best["benefits"] - book,
        "expenses": best["expenses"],
        "risk margin": contract.risk_margin,
        "profit loading": contract.profit_loading,
    }
    steps = pd.Series(steps) / 1e6
    total, starts = steps.sum(), np.r_[0.0, steps.cumsum()]
    fig, ax = plt.subplots(figsize=(10, 4.4))
    ax.bar(range(len(steps)), steps, bottom=starts[:-1], width=0.62, color=SERIES[0])
    ax.bar(len(steps), total, width=0.62, color=NOTEBOOK["ink2"])
    labels = {"fontsize": 9.5, "color": NOTEBOOK["ink"], "va": "baseline"}
    for i, (step, start) in enumerate(zip(steps, starts)):
        note(ax, signed(step), (i, max(start, start + step)), dy=3, **labels)
        link = [i + 0.31, i + 0.69], [start + step] * 2  # to the next step
        ax.plot(*link, color=NOTEBOOK["axis"], lw=0.8)
    note(ax, f"{total:.1f}", (len(steps), total), dy=3, **labels)
    ax.set_xticks(range(len(steps) + 1), [*steps.index, "premium minus\nbook value"])
    ax.grid(axis="x", visible=False)
    number_axis(ax)
    share = (steps.iloc[0] + steps["risk margin"]) / total
    headline(
        ax,
        f"The premium is {100 * (contract.premium / book - 1):.0f}% above book value; improvements "
        f"and risk margin make {share:.0%} of the gap",
        f"From the book value on a period table (EUR {book / 1e6:,.1f} million) to the premium "
        f"(EUR {contract.premium / 1e6:,.1f} million), EUR million",
    )
    return fig


def sensitivities(changes: pd.Series, contract: BuyIn):
    """Change in the premium, %, under each alternative assumption, from the highest."""
    changes = changes.sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(10, 4.4))
    rows = row_axis(ax, changes.index)
    ax.barh(rows, changes, color=SERIES[0], height=0.62)
    for row, value in zip(rows, changes):
        style = {"va": "center", "fontsize": 9.5, "color": NOTEBOOK["ink"]}
        note(ax, f"{signed(value)}%", (value, row), dx=4 if value >= 0 else -4, **style)
    ax.axvline(0, color=NOTEBOOK["axis"], lw=1.0)
    pad = 0.12 * np.ptp(changes)
    ax.set_xlim(min(changes.min(), 0) - pad, max(changes.max(), 0) + pad)
    percent_axis(ax, "x")
    indexed = changes.index.str.startswith("indexation")
    headline(
        ax,
        f"1% indexation adds {changes['indexation 1%']:.1f}% to the premium; no other assumption "
        f"moves it by over {changes[~indexed].abs().max():.1f}%",
        "Change in the premium under each alternative assumption (base case: adjustment "
        f"{contract.basis_adjustment:.2f}, no indexation, UFR {contract.curve.ufr:.2%}, hurdle "
        f"rate {contract.hurdle_rate:.0%})",
    )
    return fig
