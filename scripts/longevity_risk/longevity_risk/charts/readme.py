"""Charts of the README, from the same data, models and seeds as the notebooks.

    python -m longevity_risk.charts.readme                  # all of them, in docs/figures/
    python -m longevity_risk.charts.readme --only index_hedge --out outputs/figures
    python -m longevity_risk.charts.readme --synthetic      # offline check on simulated mortality

Each figure is saved in a light and a dark variant; the README selects one with <picture>.
"""

from __future__ import annotations

import argparse
from functools import cached_property
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .. import data, li_lee
from ..curves import SmithWilson, SvenssonCurve
from ..hedging import IndexHedge
from ..lee_carter import fit_poisson
from ..life_table import by_year
from ..projection import ProjectionModel
from ..simulation import life_expectancy_forecast
from ..solvency import longevity_capital as capital_by_age
from .elements import SEXES
from .style import (
    DASH,
    DASHED,
    axis_titles,
    blend,
    canvas,
    compose,
    direct_labels,
    dot_key,
    fill_key,
    gutter,
    line_key,
    note,
    number_axis,
    panel_title,
    percent_axis,
    render,
)

# Settings of the notebooks.
AGES, FIRST_YEAR = range(50, 100), 1975
PANDEMIC_YEARS = (2020, 2021, 2022)  # left out of the fits
SEED = 20240101
PROJECTION_END = 2050
PANEL_AGES, PANEL_FIRST_YEAR = range(50, 90), 1998
INDICES = ["IT", "EU peers", "DE", "FR", "ES", "NL"]
BAND = 5  # width of the age groups in the first chart
NATIONAL = "Source: Eurostat demo_magec and demo_pjan (Italy)"
PANEL = (
    f"Source: Eurostat demo_magec and demo_pjan (13 countries, men aged 50{DASH}89, 1998{DASH}"
    "2024); ECB AAA curve"
)
SIMULATED = "Simulated mortality from a known Lee-Carter model, not official statistics"


class Inputs:
    """Data and models that the figures need, computed once and only if a figure asks for them.

    `n_scenarios` are those of the projections; the run-off of an annuity has ten times as many and
    the hedge twice as many.
    """

    def __init__(self, official: bool = True, n_scenarios: int = 10_000):
        self.official, self.n_scenarios = official, n_scenarios
        self.data = data if official else data.synthetic

    def source(self, text: str) -> str:
        """The source of a figure, or a warning if the mortality is simulated."""
        return text if self.official else SIMULATED

    @cached_property
    def tables(self) -> dict:
        """Deaths and exposures of Italy, by sex."""
        return {sex: self.data.deaths_and_exposures("IT", sex, AGES, FIRST_YEAR) for sex in SEXES}

    @cached_property
    def models(self) -> dict:
        """Lee-Carter projection of Italy, by sex."""
        return {
            sex: ProjectionModel.from_fit(
                fit_poisson(D, E, [year for year in D.columns if year not in PANDEMIC_YEARS])
            )
            for sex, (D, E) in self.tables.items()
        }

    @property
    def valuation_year(self) -> int:
        """Last year of the data."""
        return self.models["M"].valuation_year

    @cached_property
    def discount(self) -> np.ndarray:
        """Discount factors for 0, 1, ... years at the end of the valuation year."""
        month = f"{self.valuation_year}-12"
        parameters = self.data.svensson_parameters(f"{month}-01", f"{month}-31").iloc[-1]
        curve = SmithWilson.from_svensson(SvenssonCurve.from_series(parameters))
        return curve.discount(np.arange(self.models["M"].omega - min(AGES) + 2))


# --------------------------------------------------------------------------- mortality


def mortality_rates(t: dict, d: Inputs):
    """Change in the death rates by age group and sex, from the first year of the data."""
    changes = {}
    for sex, (D, E) in d.tables.items():
        groups = D.index - D.index % BAND
        rates = D.groupby(groups).sum() / E.groupby(groups).sum()
        years = rates.columns
        picks = [years[k * (len(years) - 1) // 4] for k in range(1, 5)]
        changes[sex] = 100 * (rates[picks].div(rates[years[0]], axis=0) - 1)
    first, last, colors = years[0], years[-1], t["ordinal"][1:]
    fig, axes = canvas(5.0, 2)
    for ax, (sex, table) in zip(axes, changes.items()):
        for color, year in zip(colors, picks):
            mark = {"marker": "o", "ms": 5.5, "mec": t["surface"], "mew": 1.2}
            ax.plot(table[year], color=color, lw=2.2, zorder=3, **mark)
        ax.axhline(0, color=t["axis"], lw=0.9, zorder=2)
        labels = {age: f"{age}{DASH}{age + BAND - 1}" for age in table.index}
        ax.set_xticks(table.index, labels.values(), fontsize=8.5)
        ax.margins(x=0.03)
        ax.spines["bottom"].set_visible(False)
        number_axis(ax, unit="%", sign=True)
        fall = -table[last]
        text = f"Largest fall by {last}: {fall.max():.0f}% at ages {labels[fall.idxmax()]}"
        panel_title(ax, t, SEXES[sex], text)
    values = pd.concat(changes)
    low, high = values.min(axis=None), values.max(axis=None)
    for ax in axes:
        ax.set_ylim(1.08 * low, max(0.04 * -low, 1.1 * high))
    axes[1].tick_params(labelleft=False)
    men, women = (-table[last].min() for table in changes.values())
    compose(
        fig,
        axes,
        t,
        f"Since {first} death rates have fallen by up to {men:.0f}% for men and {women:.0f}% for "
        "women",
        "Change in the central death rate by five-year age group in Italy, % of the rate of "
        f"{first}",
        d.source(NATIONAL),
        key=[line_key(str(y), c, 2.2, marker="o", ms=5.5) for c, y in zip(colors, picks)],
        wspace=0.35,
    )
    return fig


def life_expectancy_65(t: dict, d: Inputs):
    """Period life expectancy at 65 by sex, observed and projected with its 95% interval."""
    last, opacity = d.valuation_year, t["band"][0] + 0.04
    fig, ax = canvas(5.0)
    ends, gains = [], []
    for color, (sex, model) in zip(t["series"], d.models.items()):
        D, E = d.tables[sex]
        observed = by_year(D / E, 65, 99)
        years = PROJECTION_END - last
        forecast = life_expectancy_forecast(model, 65, years, d.n_scenarios, SEED)
        today = pd.DataFrame(observed.iloc[-1], [last], forecast.columns)
        path = pd.concat([today, forecast])  # the projection starts from the last observation
        area = {"color": color, "alpha": opacity, "lw": 0, "zorder": 2}
        ax.fill_between(path.index, path["low"], path["high"], **area)
        ax.plot(observed, color=color, lw=2.2, zorder=4)
        ax.plot(path["median"], color=color, lw=2.0, ls=DASHED, zorder=4)
        point = (last, observed.iloc[-1])
        note(ax, f"{point[1]:.1f} in {last}", point, dx=-6, dy=6, t=t, fontsize=9.5)
        end = path["median"].iloc[-1]
        ends.append((PROJECTION_END, end, f"{SEXES[sex]} {end:.1f}", color))
        gains.append(end - observed.iloc[-1])
    ax.axvline(last, color=t["axis"], lw=0.9, zorder=1)
    ax.margins(x=0)
    ax.set_xticks([y for y in range(1950, PROJECTION_END + 1, 10) if y > observed.index[0]])
    number_axis(ax)
    band = blend(t["ink2"], t["surface"], opacity)
    compose(
        fig,
        ax,
        t,
        f"Life expectancy at 65 is projected to gain {min(gains):.1f} to {max(gains):.1f} years by "
        f"{PROJECTION_END}",
        "Period life expectancy at age 65 in Italy, years; the Lee-Carter projection leaves out "
        f"the pandemic years {PANDEMIC_YEARS[0]}{DASH}{PANDEMIC_YEARS[-1]}",
        d.source(NATIONAL) + "; 10,000 simulated paths, random seed 20240101",
        key=[
            line_key("Observed", t["ink2"], 2.2),
            line_key("Projection, median", t["ink2"], 2.0, ls=DASHED),
            fill_key("95% interval", band, edgecolor="none"),
        ],
        gutter=gutter(fig, [label for _, _, label, _ in ends]),
    )
    direct_labels(ax, t, ends)
    return fig


# --------------------------------------------------------------------------- annuities


def longevity_capital(t: dict, d: Inputs):
    """Longevity capital for a life annuity to a man by age, under three measures."""
    table = capital_by_age(d.models["M"], range(55, 91), d.discount, 10 * d.n_scenarios, SEED)
    names = {
        "Standard formula": "standard formula (%)",
        "Run-off VaR": "run-off VaR 99.5% (%)",
        "One-year VaR": "one-year VaR 99.5% (%)",
    }
    fig, ax = canvas(5.0)
    ends = []
    for color, (name, column) in zip(t["series"], names.items()):
        ax.plot(table[column], color=color, lw=2.4, zorder=3)
        value = table[column].iloc[-1]
        ends.append((table.index[-1], value, f"{name} {value:.1f}%", color))
    ax.set_xlim(table.index[0], table.index[-1])
    ax.set_ylim(0, 1.06 * table[list(names.values())].max(axis=None))
    ax.yaxis.set_major_locator(plt.MultipleLocator(5))
    percent_axis(ax)
    axis_titles(ax, t, "Age of the annuitant", "Capital, % of the best estimate")
    ratio = table["standard formula (%)"] / table["one-year VaR 99.5% (%)"]
    compose(
        fig,
        ax,
        t,
        f"The standard formula requires {ratio[65]:.0f} times the one-year capital at 65, "
        f"{ratio[85]:.0f} at 85",
        "Longevity capital for a life annuity to a man, by age: a permanent 20% fall in death "
        "rates (standard formula) and the\n"
        "99.5% value at risk of a Lee-Carter model, over the whole run-off and over one year; "
        f"valuation at 31 December {d.valuation_year}",
        f"{d.source(NATIONAL)}; ECB AAA curve with Smith-Wilson extrapolation; 100,000 scenarios "
        "for the run-off",
        gutter=gutter(fig, [label for _, _, label, _ in ends]),
    )
    direct_labels(ax, t, ends)
    return fig


def index_hedge(t: dict, d: Inputs):
    """Share of the value at risk removed by a q-forward, by index and view of the deviations."""
    countries = ("IT", *data.PEERS)
    D, E = d.data.panel(countries, "M", PANEL_AGES, PANEL_FIRST_YEAR)
    D["EU peers"], E["EU peers"] = li_lee.aggregate(D, E, data.PEERS)
    years = [year for year in D["IT"].columns if year not in PANDEMIC_YEARS]
    fit = li_lee.fit_li_lee(D, E, countries, years)
    views = {
        "National deviations fade over time (Li-Lee)": li_lee.fit_dynamics(fit),
        "National deviations are permanent": li_lee.fit_dynamics(fit, random_walk_deviations=True),
    }
    reductions = {}
    for view, dynamics in views.items():
        hedge = IndexHedge(fit, dynamics, "IT", d.discount)
        table = hedge.compare(INDICES, {"age 75": [75]}, 2 * d.n_scenarios, (SEED, SEED + 1))
        reductions[view] = 100 * table["VaR reduction"].droplevel([0, 2]).astype(float)
    names = {
        "IT": "Italy",
        "EU peers": "12 European peers",
        "FR": "France",
        "DE": "Germany",
        "NL": "Netherlands",
    }
    table = pd.DataFrame(reductions).loc[list(names)].sort_values(list(views)[0])
    fade, permanent = (table[view] for view in views)
    fig, ax = canvas(4.8)
    rows = np.arange(len(table))
    ax.hlines(rows, permanent, fade, color=t["grid"], lw=7, zorder=2)
    for color, values, side in zip(t["series"], (fade, permanent), (1, -1)):
        ax.plot(values, rows, "o", ms=11, color=color, mec=t["surface"], mew=1.8, zorder=4)
        for row, value in zip(rows, values):
            style = {"fontsize": 10, "color": t["ink"]}
            note(ax, f"{value:.0f}%", (value, row), dx=10 * side, t=t, **style)
    ax.set_yticks(rows, [f"{names[index]} index" for index in table.index])
    ax.set_ylim(-0.6, len(table) - 0.4)
    ax.set_xlim(0, 100)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    ax.spines["bottom"].set_visible(False)
    percent_axis(ax, "x")
    compose(
        fig,
        ax,
        t,
        "Index hedges protect less when national mortality deviations are permanent"
        if (permanent < fade).all()
        else "Longevity hedges on national and European mortality indices",
        "Share of the 99.5% value at risk removed by a 10-year q-forward at age 75 on each "
        "population index, for a large fund\n"
        "that pays annuities to Italian men aged 65",
        d.source(PANEL),
        key=[dot_key(view, color, 9) for view, color in zip(views, t["series"])],
        gutter=0.2,
    )
    return fig


FIGURES = {
    figure.__name__: figure
    for figure in (mortality_rates, life_expectancy_65, longevity_capital, index_hedge)
}


def main(argv=None) -> None:
    folder = data.repository_root() / "docs" / "figures"
    parser = argparse.ArgumentParser(
        description="Draw the README figures (light and dark variants)."
    )
    parser.add_argument("--out", type=Path, default=folder)
    parser.add_argument("--only", nargs="*", choices=list(FIGURES), help="draw only these figures")
    parser.add_argument("--synthetic", action="store_true", help="use random data, offline")
    args = parser.parse_args(argv)
    plt.switch_backend("Agg")
    inputs = Inputs(official=not args.synthetic)
    for name in args.only or FIGURES:
        for path in render(FIGURES[name], name, args.out, inputs):
            print(path)


if __name__ == "__main__":
    main()
