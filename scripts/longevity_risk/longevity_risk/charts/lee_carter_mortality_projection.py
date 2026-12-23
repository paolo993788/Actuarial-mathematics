"""Figures of the notebook on the Lee-Carter projections of mortality.

The arguments are dictionaries by sex, "M" and "F".
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .elements import COLORS, SEXES, color_bar, density, heat_map
from .style import (
    DASH,
    NOTEBOOK,
    SERIES,
    blend,
    figure_headline,
    fill_key,
    label_ends,
    line_key,
    number_axis,
    ordinal_colors,
)


def death_rates(rates: dict):
    """Change in the death rates of men by age and year, and rates at three ages for both sexes."""
    men = rates["M"]
    ages, first, last = men.index, men.columns[0], men.columns[-1]
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.6), width_ratios=[1.15, 1])
    image = heat_map(left, 100 * (men.div(men[first], axis=0) - 1), limit=60)
    color_bar(image, left, unit="%", ticks=[-60, -30, 0, 30, 60])
    left.set_title(f"Men aged {ages[0]}{DASH}{ages[-1]}: change in the death rate since {first}")
    lines, shades = {}, {}
    for age, color in zip((65, 75, 85), ordinal_colors(4)[1:]):
        for sex, style in zip(SEXES, ("-", "--")):
            name = f"{SEXES[sex]} {age}"
            lines[name], shades[name] = 100 * rates[sex].loc[age], color
            right.semilogy(lines[name], color=color, ls=style)
    right.set_title("Death rate at three ages, % a year (log scale)")
    right.margins(x=0)
    right.set_yticks([0.5, 1, 2, 5, 10], ["0.5%", "1%", "2%", "5%", "10%"])
    right.minorticks_off()
    fall = {
        sex: 100 * (1 - table.loc[65, last] / table.loc[65, first]) for sex, table in rates.items()
    }
    figure_headline(
        fig,
        f"Death rates at 65 fell by {fall['M']:.0f}% for men and {fall['F']:.0f}% for women from "
        f"{first} to {last}",
    )
    label_ends(right, lines, shades)
    return fig


def parameters(fits: dict, least_squares: dict):
    """Parameters of the Poisson fits, thin lines, and of the least-squares ones, thick lines."""
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.2))
    names = {
        "ax": ("$a_x$: average log death rate", "age"),
        "bx": ("$b_x$: sensitivity to $k_t$", "age"),
        "kt": ("$k_t$: period index", "year"),
    }
    for ax, (name, (title, axis)) in zip(axes, names.items()):
        for sex, color in COLORS.items():
            poisson, svd = fits[sex], least_squares[sex]
            x, known = (poisson.ages, svd.ages) if axis == "age" else (poisson.years, svd.years)
            other = pd.Series(getattr(svd, name), index=known).reindex(x)  # gaps in missing years
            ax.plot(x, other, color=color, lw=5, alpha=0.3, solid_capstyle="butt")
            ax.plot(x, getattr(poisson, name), color=color)
        ax.set(title=title, xlabel=axis)
        ax.margins(x=0)
        number_axis(ax)
    peak = {sex: fit.ages[np.argmax(fit.bx)] for sex, fit in fits.items()}
    missing = fits["M"].years[np.isnan(fits["M"].kt)]
    ink = NOTEBOOK["ink2"]
    figure_headline(
        fig,
        f"Mortality improves fastest around age {peak['M']} for men and {peak['F']} for women, "
        "with either method",
        f"Lee-Carter parameters by sex; the years {missing[0]}{DASH}{missing[-1]} are left out of "
        "the fit",
        key=[
            *(fill_key(SEXES[sex], color) for sex, color in COLORS.items()),
            line_key("Poisson likelihood", ink, 1.5),
            line_key("Least squares on log rates (SVD)", ink, 5, alpha=0.3),
        ],
    )
    return fig


def residuals(tables: dict):
    """Deviance residuals by age and year; the years left out of the fit stay blank."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    spread = {sex: np.nanstd(table) for sex, table in tables.items()}
    for ax, (sex, table) in zip(axes, tables.items()):
        image = heat_map(ax, table, limit=4)
        ax.set_title(f"{SEXES[sex]}: standard deviation {spread[sex]:.1f}")
    color_bar(image, axes)
    if max(spread.values()) > 1.5:
        title = "Diagonal bands in the residuals reveal cohort effects that the Lee-Carter model "
        title += "does not capture"
    else:
        title = "The residuals look like standard normal noise, as expected for data simulated "
        title += "from the model"
    figure_headline(
        fig,
        title,
        "Deviance residuals by age and calendar year (orange: more deaths than fitted, blue: "
        "fewer); about standard normal under a correct model",
    )
    return fig


def backtest(forecasts: dict, observed: dict, coverage: pd.DataFrame):
    """Life expectancy at 65: observed, and forecast for ten years with its 95% interval.

    `coverage` has by sex the number of test years and that of the years inside the interval.
    """
    first = forecasts["M"].index[0]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for ax, (sex, table) in zip(axes, forecasts.items()):
        ax.fill_between(table.index, table["low"], table["high"], color=SERIES[0], alpha=0.2, lw=0)
        ax.plot(table["median"], color=SERIES[0])
        ax.plot(observed[sex], marker="o", ms=3, lw=1.2, color=NOTEBOOK["ink"])
        ax.axvline(first - 0.5, color=NOTEBOOK["axis"], lw=0.8)
        inside, tested = coverage.loc[sex, ["inside 95% interval", "test years"]]
        ax.set_title(f"{SEXES[sex]}: {inside:.0f} of {tested:.0f} years inside the interval")
        ax.margins(x=0.01)
        number_axis(ax)
    inside, tested = coverage[["inside 95% interval", "test years"]].sum()
    figure_headline(
        fig,
        f"Out of sample, {inside:.0f} of {tested:.0f} observed life expectancies fell inside the "
        f"95% interval forecast in {first - 1}",
        f"Period life expectancy at 65, years; the ten years {first}{DASH}{first + 9} are compared "
        "with the forecast",
        key=[
            line_key("observed", NOTEBOOK["ink"], 1.2, marker="o", ms=3),
            line_key("median forecast", SERIES[0], 1.5),
            fill_key("95% interval", blend(SERIES[0], NOTEBOOK["surface"], 0.2)),
        ],
    )
    return fig


def projections(fits: dict, paths: dict, cohorts: dict):
    """Period index, estimated and projected, and simulated life expectancy of today's cohorts.

    `paths` have the median and the 95% interval of the index by year, `cohorts` the samples of the
    life expectancy at 65.
    """
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.4))
    medians, tails = {}, {}
    for sex, color in COLORS.items():
        path = paths[sex]
        left.plot(fits[sex].years, fits[sex].kt, color=color)
        left.plot(path["median"], color=color, ls="--")
        left.fill_between(path.index, path["low"], path["high"], color=color, alpha=0.15, lw=0)
        medians[sex], tails[sex] = np.percentile(cohorts[sex], [50, 99.5])
        density(right, cohorts[sex], 60, color)
        right.axvline(tails[sex], ymax=0.12, color=color, lw=1.6)
    left.set_title(f"Period index $k_t$: history and projection to {path.index[-1]}")
    left.margins(x=0)
    number_axis(left)
    right.set_title(
        f"Cohort life expectancy at 65, years (99.5% quantiles: {tails['M']:.1f} and "
        f"{tails['F']:.1f})"
    )
    right.set_yticks([])
    ink = NOTEBOOK["ink2"]
    figure_headline(
        fig,
        f"A man aged 65 can expect to live {medians['M']:.1f} more years and a woman "
        f"{medians['F']:.1f}, with future improvements",
        f"{len(cohorts['M']):,} simulated scenarios with parameter uncertainty; valuation at 31 "
        f"December {path.index[0] - 1}",
        key=[
            *(fill_key(SEXES[sex], color) for sex, color in COLORS.items()),
            line_key("fitted", ink, 1.5),
            line_key("median projection", ink, 1.5, ls="--"),
            fill_key("95% interval", blend(ink, NOTEBOOK["surface"], 0.15)),
        ],
    )
    return fig
