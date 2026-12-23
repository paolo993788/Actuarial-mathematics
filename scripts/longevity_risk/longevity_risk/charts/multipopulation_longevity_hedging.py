"""Figures of the case study on longevity hedges with the index of another population.

Italy and the aggregate of its European peers are the populations "IT" and "EU peers"; the other
columns of the tables are the single countries, drawn in the background.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..li_lee import LiLeeFit
from .elements import density, density_key
from .style import (
    DASH,
    NOTEBOOK,
    SERIES,
    dot_key,
    figure_headline,
    headline,
    label_ends,
    line_key,
    number,
    number_axis,
    percent_axis,
)

COLORS = {"IT": SERIES[0], "EU peers": SERIES[1], "common": SERIES[2]}
CONTEXT = {"color": NOTEBOOK["residual"], "lw": 0.8, "alpha": 0.6}  # the single peers
NAMES = {"IT": "Italy", "DE": "Germany", "FR": "France", "ES": "Spain", "NL": "Netherlands"}
VIEWS = {  # of the deviations of a country from the common trend
    "coherent": "national deviations fade over time (coherent)",
    "permanent deviations": "national deviations are permanent",
}


def _countries(ax, table: pd.DataFrame, lw: float) -> None:
    """Italy in front of the aggregate of its peers, and both in front of the single countries."""
    for name in table.columns.difference(["IT", "EU peers"], sort=False):
        ax.plot(table[name], **CONTEXT)
    for name in ("EU peers", "IT"):
        ax.plot(table[name], color=COLORS[name], lw=lw)


def life_expectancy(table: pd.DataFrame):
    """Life expectancy between 65 and 90 by country, years."""
    first, last = table.index[0], table.index[-1]
    fig, ax = plt.subplots(figsize=(10, 4.6))
    _countries(ax, table, 2.2)
    ax.margins(x=0)
    number_axis(ax)
    gain = table.iloc[-1] - table.iloc[0]
    headline(
        ax,
        f"Italian men gained {gain['IT']:.1f} years of life expectancy between 65 and 90, against "
        f"{gain['EU peers']:.1f} for EU peers",
        f"Men: temporary life expectancy between 65 and 90, years, {first}{DASH}{last}",
        key=[
            line_key("Italy", COLORS["IT"], 2.2),
            line_key("EU peers, aggregate of 12 countries", COLORS["EU peers"], 2.2),
            line_key("each peer country", **CONTEXT),
        ],
    )
    lines = {"Italy": table["IT"], "EU peers": table["EU peers"]}
    colors = {"Italy": COLORS["IT"], "EU peers": COLORS["EU peers"]}
    label_ends(ax, lines, colors, fmt=lambda v: f"{v:.1f}")
    return fig


def parameters(fit: LiLeeFit, effects: pd.DataFrame, n_countries: int):
    """Age sensitivities, common period index and effect of the own factors, by country.

    The indices of the countries have different scales: `effects` are the years of life expectancy
    between 65 and 90 that each own factor adds.
    """
    fig, (ages, common, own) = plt.subplots(1, 3, figsize=(11, 4.2))
    ages.plot(fit.ages, fit.B, color=COLORS["common"])
    for name in ("IT", "EU peers"):
        ages.plot(fit.ages, fit.b[name], color=COLORS[name])
    ages.set(title="Age sensitivities $B_x$ and $b_{x,i}$", xlabel="age")
    common.plot(fit.years, fit.K, color=COLORS["common"], marker="o", ms=3)
    common.set(title="Common period index $K_t$", xlabel="year")
    _countries(own, effects, 2)
    own.set(title="Effect of $b_{x,i}\\,k_{t,i}$ on e(65:25), years", xlabel="year")
    for ax in (ages, common, own):
        ax.axhline(0, color=NOTEBOOK["axis"], lw=0.8)
        number_axis(ax)
    missing = fit.years[~fit.mask]
    figure_headline(
        fig,
        f"A common factor explains {100 * fit.deviance.loc['IT', 'R common']:.0f}% of Italy's "
        f"deviance; its own factor is worth {effects['IT'].abs().max():.1f} years at most",
        f"Li-Lee model fitted to {n_countries} countries; the years {missing[0]}{DASH}"
        f"{missing[-1]} are left out of the fit",
        key=[
            line_key("common factor", COLORS["common"], 1.5),
            line_key("Italy", COLORS["IT"], 2),
            line_key("EU peers, aggregate", COLORS["EU peers"], 2),
            line_key("each peer country", **CONTEXT),
        ],
    )
    return fig


def projected_gap(gaps: dict, year: int):
    """Gap in the life expectancy at 65 between Italy and its peers, years, by scenario.

    `gaps` has the samples of the two views of the deviations, the coherent one first.
    """
    fig, ax = plt.subplots(figsize=(10, 4.4))
    edges = np.histogram_bin_edges(np.concatenate(list(gaps.values())), bins=120)
    for sample, color in zip(gaps.values(), SERIES):
        density(ax, sample, edges, color)
    ax.axvline(0, color=NOTEBOOK["axis"], lw=0.8)
    ax.set_yticks([])
    ax.set_xlim(*np.quantile(sample, [0.0005, 0.9995]))
    number_axis(ax, "x", sign=True)
    ranges = [
        " to ".join(number(limit, 1) for limit in np.quantile(values, [0.05, 0.95]))
        for values in gaps.values()
    ]
    headline(
        ax,
        f"Italy's lead in {year}: {ranges[0]} years if deviations fade, {ranges[1]} if permanent",
        "Gap in period life expectancy at 65 between Italian men and EU peers, years: "
        f"{len(sample):,} scenarios (title: 90% ranges)",
        key=[density_key(label, color) for label, color in zip(VIEWS.values(), SERIES)],
    )
    return fig


def hedge_effectiveness(table: pd.DataFrame, horizon: int):
    """Reduction of the value at risk, %, by size of the fund, index and view of the deviations."""
    funds = {
        "infinite": "A very large fund",
        "10,000 lives": "A fund of 10,000 lives",
        "1,000 lives": "A fund of 1,000 lives",
    }
    order = table.xs("infinite")["coherent"].sort_values().index
    rows = range(len(order))
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.4), sharey=True)
    for ax, (fund, title) in zip(axes, funds.items()):
        values = table.xs(fund).loc[order]
        ax.hlines(rows, values.min(axis=1), values.max(axis=1), color=NOTEBOOK["grid"], lw=6)
        for view, color in zip(VIEWS, SERIES):
            mark = {"ms": 8, "mec": NOTEBOOK["surface"], "mew": 1.2, "zorder": 3}
            ax.plot(values[view], rows, "o", color=color, **mark)
        ax.set(title=title, xlim=(0, 100), xticks=[0, 25, 50, 75], ylim=(-0.6, len(order) - 0.4))
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", visible=True)
        ax.spines["bottom"].set_visible(False)
        percent_axis(ax, "x")
    axes[0].set_yticks(rows, [NAMES.get(name, name) for name in order])
    large, small = (
        table.loc[(fund, "EU peers"), "coherent"] for fund in ("infinite", "1,000 lives")
    )
    figure_headline(
        fig,
        f"A European hedge removes {large:.0f}% of the value at risk of a very large fund, "
        f"{small:.0f}% for 1,000 lives",
        f"Reduction of the 99.5% value at risk by a {horizon}-year q-forward at age 75, by index "
        "population",
        key=[dot_key(label, color) for label, color in zip(VIEWS.values(), SERIES)],
    )
    return fig
