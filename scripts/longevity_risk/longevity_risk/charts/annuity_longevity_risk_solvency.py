"""Figures of the notebook on the longevity risk of a life annuity."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .elements import density, density_key
from .style import (
    DASHED,
    DOTTED,
    NOTEBOOK,
    SERIES,
    fill_key,
    headline,
    label_ends,
    line_key,
    note,
    percent_axis,
)


def discount_curve(rates: pd.DataFrame, last_liquid_point: int, ufr: float, year: int):
    """Zero and forward rates, %, by maturity: the fit of the ECB and its extrapolation.

    The columns are the zero rate of the ECB, the zero rate and the forward rate of Smith-Wilson.
    """
    styles = zip(rates, (SERIES[1], SERIES[0], SERIES[2]), ("-", "-", DASHED))
    fig, ax = plt.subplots(figsize=(10, 4.4))
    colors = {}
    for name, color, style in styles:
        ax.plot(rates[name], color=color, ls=style)
        colors[name] = color
    ax.axhline(100 * ufr, color=NOTEBOOK["axis"], lw=1, ls=DOTTED)
    ax.axvline(last_liquid_point, color=NOTEBOOK["axis"], lw=0.8)
    ax.set(xlabel="maturity (years)", xlim=(0, rates.index[-1]), ylim=(1.5, 3.6))
    ax.yaxis.set_major_locator(plt.MultipleLocator(0.5))
    percent_axis(ax)
    note(ax, "last liquid point", (last_liquid_point, 1.5), 5, 5)
    note(ax, f"ultimate forward rate {100 * ufr:.2f}%", (0, 100 * ufr), 5, 4)
    headline(
        ax,
        f"Beyond {last_liquid_point} years the curve rests on the {100 * ufr:.2f}% ultimate rate; "
        f"the ECB fit alone falls to {rates.iloc[-1, 0]:.2f}%",
        f"Discount curve at 31 December {year}, annual compounding",
    )
    label_ends(ax, dict(rates.items()), colors, fmt=lambda v: f"{v:.2f}%")
    return fig


def runoff_distribution(samples: dict, best_estimate: float, age: int, limits=None):
    """Value of an annuity over its run-off, with the risk of the trend alone and of the drift too.

    `samples` has the two samples in this order; `limits` are those of the axis.
    """
    fig, ax = plt.subplots(figsize=(9, 4.2))
    edges = np.histogram_bin_edges(np.concatenate(list(samples.values())), bins=120)
    capital = []
    for sample, color in zip(samples.values(), SERIES):
        tail = np.quantile(sample, 0.995)
        capital.append(100 * (tail / best_estimate - 1))
        density(ax, sample, edges, color)
        ax.axvline(tail, ymax=0.3, color=color, lw=1.6)
    ax.axvline(best_estimate, color=NOTEBOOK["ink"], lw=1)
    ax.set(yticks=[], xlim=limits)
    headline(
        ax,
        f"Parameter uncertainty raises the 99.5% run-off capital from {capital[0]:.1f}% to "
        f"{capital[1]:.1f}%",
        f"Present value of an annuity at {age}, whole run-off, {len(sample):,} scenarios; the "
        "coloured marks are the 99.5% quantiles",
        key=[
            *(density_key(label, color) for label, color in zip(samples, SERIES)),
            line_key("best estimate", NOTEBOOK["ink"], 1),
        ],
    )
    return fig


def capital_by_age(table: pd.DataFrame, year: int):
    """Longevity capital, % of the best estimate, by age and measure."""
    measures = {
        "standard formula (%)": "standard formula",
        "run-off VaR 99.5% (%)": "run-off value at risk, 99.5%",
        "one-year VaR 99.5% (%)": "one-year value at risk, 99.5%",
    }
    fig, ax = plt.subplots(figsize=(9, 4.4))
    width, x = 0.27, np.arange(len(table))
    for i, (column, color) in enumerate(zip(measures, SERIES)):
        place = x + (i - 1) * width
        ax.bar(place, table[column], width, color=color)
        for left, value in zip(place, table[column]):
            note(ax, f"{value:.1f}%", (left, value), dy=3, va="baseline")
    ax.set_xticks(x, [f"age {age}" for age in table.index])
    ax.grid(axis="x", visible=False)
    percent_axis(ax)
    ratio = table["standard formula (%)"] / table["one-year VaR 99.5% (%)"]
    headline(
        ax,
        f"The standard formula asks for {ratio.iloc[0]:.1f} times the one-year capital at "
        f"{ratio.index[0]} and {ratio.iloc[-1]:.1f} times at {ratio.index[-1]}",
        "Longevity capital for a life annuity to a man, % of the best estimate, valuation at 31 "
        f"December {year}",
        key=[fill_key(label, color) for label, color in zip(measures.values(), SERIES)],
    )
    return fig
