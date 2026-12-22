"""Figures shown in the README, computed with the same data, model and seeds as the notebooks.

Run from the repository root (official data are downloaded and cached on first use):

    python -m longevity_risk.readme_figures              # writes docs/figures/*-light.png and *-dark.png
    python -m longevity_risk.readme_figures --synthetic  # offline check on simulated mortality

Each figure is saved in a light and a dark variant; the README selects one with <picture>.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from . import curves, data, lee_carter as lc, life_table as lt, multipopulation as mp, simulation as sim, solvency, synthetic
from .figstyle import (DASH, DASHED, axis_titles, blend, canvas, compose, direct_labels, gutter, number_axis, panel_title,
                       percent_axis, render)

# Settings shared with the notebooks.
COUNTRY, AGES, FIRST_YEAR, PANDEMIC_YEARS = "IT", range(50, 100), 1975, (2020, 2021, 2022)
UFR, LLP, SEED, N_SCENARIOS, PROJECTION_END = 0.033, 20, 20240101, 10_000, 2050
CAPITAL_AGES, BAND_WIDTH = range(55, 91), 5
NAMES = {"M": "Men", "F": "Women"}
# Settings shared with the multi-population notebook.
MP_AGES, MP_FIRST_YEAR, MP_INDICES = range(50, 90), 1998, ["IT", "EU peers", "DE", "FR", "ES", "NL"]
MP_SHOWN = ["IT", "EU peers", "FR", "DE", "NL"]
MP_AGE0, MP_HORIZON, MP_OMEGA, MP_SCENARIOS, MP_SEEDS = 65, 10, 110, 20_000, (20240101, 20240102)


def load(official=True, n_scenarios=N_SCENARIOS) -> dict:
    D, E = {}, {}
    for sex in ("M", "F"):
        if official:
            D[sex], E[sex] = data.load_deaths_exposures(COUNTRY, sex, AGES)
        else:
            D[sex], E[sex], _ = synthetic.deaths_and_exposures(AGES, range(1975, 2024), seed=7 if sex == "M" else 8,
                                                               drift=-1.2 if sex == "M" else -1.0,
                                                               log_level=0.0 if sex == "M" else -0.4)
        keep = [y for y in D[sex].columns if y >= FIRST_YEAR]
        D[sex], E[sex] = D[sex].loc[:, keep], E[sex].loc[:, keep]
    bands = pd.Index([a - a % BAND_WIDTH for a in AGES], name="age")
    out = {"band_rates": {s: D[s].groupby(bands).sum() / E[s].groupby(bands).sum() for s in D},
           "source": ("Source: Eurostat demo_magec and demo_pjan (Italy)" if official
                      else "Simulated mortality from a known Lee-Carter model, not official statistics")}

    i65 = 65 - min(AGES)
    models, e65 = {}, {}
    for sex in ("M", "F"):
        years = list(D[sex].columns)
        fit = lc.fit_poisson(D[sex], E[sex], fit_years=[y for y in years if y not in PANDEMIC_YEARS])
        model = sim.ProjectionModel.from_fit(fit, omega=120)
        models[sex] = model
        rates = D[sex] / E[sex]
        observed = pd.Series({y: lt.period_life_expectancy(rates.loc[65:99, y].to_numpy()) for y in years})
        H = model.horizon(65)
        k = sim.simulate_annuity(model, 65, np.ones(H), n_scenarios, seed=SEED, keep_paths=True)["k_paths"]
        T = model.valuation_year
        steps = PROJECTION_END - T
        ax65, bx65 = model.ax[i65:i65 + 35], model.bx[i65:i65 + 35]
        sims = np.array([lt.period_life_expectancy(np.exp(ax65[None, :] + bx65[None, :] * k[:, h - 1][:, None]))
                         for h in range(1, steps + 1)])
        lo, med, hi = np.percentile(sims, [2.5, 50, 97.5], axis=1)
        e65[sex] = {"observed": observed,
                    "projection": pd.DataFrame({"lo": lo, "median": med, "hi": hi}, index=np.arange(T + 1, PROJECTION_END + 1))}
    out["e65"] = e65

    model = models["M"]
    T = model.valuation_year
    if official:
        svensson = data.load_ecb_svensson_parameters(f"{T}-12-01", f"{T}-12-31")
    else:
        svensson = synthetic.svensson_parameters(f"{T}-12-31")
    sw = curves.smith_wilson_from_svensson(curves.SvenssonCurve.from_series(svensson.iloc[-1]), UFR, LLP)
    discount = sw.discount(np.arange(0, model.omega - min(AGES) + 2))
    discount[0] = 1.0
    rows = {}
    for age in CAPITAL_AGES:
        be = model.best_estimate(age, discount)
        sf = solvency.longevity_scr(model.central_q(age), discount)
        runoff = sim.simulate_annuity(model, age, discount, n_scenarios * 10, seed=SEED)["pv_systematic"]
        rows[age] = {"Standard formula": 100 * sf["scr_ratio"],
                     "Run-off VaR": 100 * (np.quantile(runoff, 0.995) / be - 1),
                     "One-year VaR": 100 * (sim.one_year_quantile(model, age, discount, 0.995) / be - 1)}
    out["capital"] = pd.DataFrame(rows).T
    out["valuation_year"] = T
    return out


def mortality_curves(t, d):
    fig, axes = canvas(5.0, 2)
    years = list(d["band_rates"]["M"].columns)
    first, last = years[0], years[-1]
    picks = [years[k * (len(years) - 1) // 4] for k in range(1, 5)]
    change = {sex: 100 * (m[picks].div(m[first], axis=0) - 1) for sex, m in d["band_rates"].items()}
    colors = t["ordinal"][1:]
    for ax, (sex, table) in zip(axes, change.items()):
        for color, year in zip(colors, picks):
            ax.plot(table.index, table[year], color=color, lw=2.2, marker="o", ms=5.5, mec=t["surface"], mew=1.2, zorder=3)
        ax.axhline(0, color=t["axis"], lw=0.9, zorder=2)
        ax.set_xticks(table.index, [f"{a}{DASH}{a + BAND_WIDTH - 1}" for a in table.index], fontsize=8.5)
        ax.margins(x=0.03)
        ax.spines["bottom"].set_visible(False)
        number_axis(ax, unit="%", sign=True)
        fall = table[last]
        panel_title(ax, t, NAMES[sex], f"Largest fall by {last}: {-fall.min():.0f}% at ages {fall.idxmin()}{DASH}"
                                       f"{fall.idxmin() + BAND_WIDTH - 1}")
    lo = min(table.to_numpy().min() for table in change.values())
    for ax in axes:
        ax.set_ylim(1.08 * lo, max(0.04 * -lo, 1.1 * max(table.to_numpy().max() for table in change.values())))
    axes[1].tick_params(labelleft=False)
    men, women = (-table[last].min() for table in change.values())
    compose(fig, axes, t, f"Since {first} death rates have fallen by up to {men:.0f}% for men and {women:.0f}% for women",
            f"Change in the central death rate by five-year age group in Italy, % of the rate of {first}",
            d["source"], key=[Line2D([], [], color=c, lw=2.2, marker="o", ms=5.5, label=str(y)) for c, y in zip(colors, picks)],
            wspace=0.35)
    return fig


def life_expectancy(t, d):
    fig, ax = canvas(5.0)
    ends, last = [], d["valuation_year"]
    for color, sex in zip(t["series"], ("M", "F")):
        observed, projection = d["e65"][sex]["observed"], d["e65"][sex]["projection"]
        x = np.r_[last, projection.index]
        lo, median, hi = (np.r_[observed.iloc[-1], projection[c]] for c in ("lo", "median", "hi"))
        ax.fill_between(x, lo, hi, color=color, alpha=t["band"][0] + 0.04, lw=0, zorder=2)
        ax.plot(observed.index, observed, color=color, lw=2.2, zorder=4)
        ax.plot(x, median, color=color, lw=2.0, ls=DASHED, zorder=4)
        ax.annotate(f"{observed.iloc[-1]:.1f} in {last}", (last, observed.iloc[-1]), xytext=(-6, 6), textcoords="offset points",
                    ha="right", va="bottom", fontsize=9.5, color=t["ink2"])
        ends.append((x[-1], median[-1], f"{NAMES[sex]} {median[-1]:.1f}", color))
    ax.axvline(last, color=t["axis"], lw=0.9, zorder=1)
    ax.margins(x=0)
    ax.set_xticks([y for y in range(1950, PROJECTION_END + 1, 10) if y > min(d["e65"]["M"]["observed"].index)])
    number_axis(ax)
    gains = [d["e65"][s]["projection"]["median"].iloc[-1] - d["e65"][s]["observed"].iloc[-1] for s in ("M", "F")]
    key = [Line2D([], [], color=t["ink2"], lw=2.2, label="Observed"),
           Line2D([], [], color=t["ink2"], lw=2.0, ls=DASHED, label="Projection, median"),
           Patch(facecolor=blend(t["ink2"], t["surface"], t["band"][0] + 0.04), edgecolor="none", label="95% interval")]
    compose(fig, ax, t, f"Life expectancy at 65 is projected to gain {min(gains):.1f} to {max(gains):.1f} years by {PROJECTION_END}",
            "Period life expectancy at age 65 in Italy, years; the Lee-Carter projection leaves out the pandemic years "
            f"{PANDEMIC_YEARS[0]}{DASH}{PANDEMIC_YEARS[-1]}", d["source"] + "; 10,000 simulated paths, random seed 20240101", key=key,
            gutter=gutter(fig, [e[2] for e in ends]))
    direct_labels(ax, t, ends)
    return fig


def longevity_capital(t, d):
    cap = d["capital"]
    fig, ax = canvas(5.0)
    for color, (name, values) in zip(t["series"], cap.items()):
        ax.plot(values.index, values, color=color, lw=2.4, zorder=3)
    ax.set_xlim(cap.index[0], cap.index[-1])
    ax.set_ylim(0, 1.06 * cap.to_numpy().max())
    ax.yaxis.set_major_locator(plt.MultipleLocator(5))
    percent_axis(ax)
    labels = [f"{name} {values.iloc[-1]:.1f}%" for name, values in cap.items()]
    axis_titles(ax, t, "Age of the annuitant", "Capital, % of the best estimate")
    ratio = (cap["Standard formula"] / cap["One-year VaR"]).loc[[65, 85]]
    compose(fig, ax, t, f"The standard formula requires {ratio[65]:.0f} times the one-year capital at 65, {ratio[85]:.0f} at 85",
            "Longevity capital for a life annuity to a man, by age: a permanent 20% fall in death rates (standard formula) and the\n"
            f"99.5% value at risk of a Lee-Carter model, over the whole run-off and over one year; valuation at 31 December {d['valuation_year']}",
            d["source"] + "; ECB AAA curve with Smith-Wilson extrapolation; 100,000 scenarios for the run-off",
            gutter=gutter(fig, labels))
    direct_labels(ax, t, [(cap.index[-1], values.iloc[-1], label, color)
                          for color, label, (_, values) in zip(t["series"], labels, cap.items())])
    return fig


def load_multipopulation(official=True) -> dict:
    countries = ("IT",) + mp.PEERS
    D, E = mp.load_panel(countries, "M", MP_AGES, MP_FIRST_YEAR, official=official)
    D["EU peers"], E["EU peers"] = mp.aggregate(D, E, mp.PEERS)
    fit = mp.fit_li_lee(D, E, countries, [y for y in D["IT"].columns if y not in PANDEMIC_YEARS])
    sv = (data.load_ecb_svensson_parameters("2024-12-01", "2024-12-31") if official else synthetic.svensson_parameters())
    v = curves.smith_wilson_from_svensson(curves.SvenssonCurve.from_series(sv.iloc[-1]), UFR, LLP).discount(
        np.arange(0, MP_OMEGA - MP_AGE0 + 2.0))
    table = {}
    for label, dyn in (("National deviations fade over time (Li-Lee)", mp.fit_dynamics(fit)),
                       ("National deviations are permanent", mp.fit_dynamics(fit, random_walk_deviations=True))):
        cal, test = (mp.simulate_states(dyn, MP_INDICES, MP_OMEGA - MP_AGE0 + 1, MP_SCENARIOS, seed=s) for s in MP_SEEDS)
        Lc = mp.liability_values(fit, dyn, "IT", cal, MP_AGE0, MP_HORIZON, v)
        Lt = mp.liability_values(fit, dyn, "IT", test, MP_AGE0, MP_HORIZON, v)
        table[label] = {idx: 100 * mp.hedge_effectiveness(Lc, mp.index_death_rates(fit, idx, cal, [75], MP_HORIZON), Lt,
                                                          mp.index_death_rates(fit, idx, test, [75], MP_HORIZON))["VaR reduction"]
                        for idx in MP_INDICES}
    names = {"IT": "Italy", "EU peers": "12 European peers", "FR": "France", "DE": "Germany", "NL": "Netherlands"}
    frame = pd.DataFrame(table).loc[MP_SHOWN].rename(index=names)
    source = (f"Source: Eurostat demo_magec and demo_pjan (13 countries, men aged 50{DASH}89, 1998{DASH}2024); ECB AAA curve"
              if official else "Simulated mortality, not official statistics")
    return {"var_reduction": frame, "source": source}


def index_hedge(t, d):
    table = d["var_reduction"].sort_values(d["var_reduction"].columns[0])
    fade, permanent = (table[c] for c in table)
    fig, ax = canvas(4.8)
    rows = np.arange(len(table))
    ax.hlines(rows, permanent, fade, color=t["grid"], lw=7, zorder=2)
    for color, values, side in ((t["series"][0], fade, 1), (t["series"][1], permanent, -1)):
        ax.plot(values, rows, "o", ms=11, color=color, mec=t["surface"], mew=1.8, zorder=4)
        for y, v in zip(rows, values):
            ax.annotate(f"{v:.0f}%", (v, y), xytext=(10 * side, 0), textcoords="offset points", va="center",
                        ha="left" if side > 0 else "right", fontsize=10, color=t["ink"])
    ax.set_yticks(rows, [f"{name} index" for name in table.index])
    ax.set_ylim(-0.6, len(table) - 0.4)
    ax.set_xlim(0, 100)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    ax.spines["bottom"].set_visible(False)
    percent_axis(ax, "x")
    compose(fig, ax, t, "Index hedges protect less when national mortality deviations are permanent"
            if (permanent < fade).all() else "Longevity hedges on national and European mortality indices",
            "Share of the 99.5% value at risk removed by a 10-year q-forward at age 75 on each population index, for a large fund\n"
            "that pays annuities to Italian men aged 65", d["source"],
            key=[Line2D([], [], color=c, marker="o", ms=9, lw=0, label=name) for c, name in zip(t["series"], d["var_reduction"])],
            gutter=0.2)
    return fig


FIGURES = {"mortality_rates": (mortality_curves, "national"), "life_expectancy_65": (life_expectancy, "national"),
           "longevity_capital": (longevity_capital, "national"), "index_hedge": (index_hedge, "multipopulation")}
LOADERS = {"national": load, "multipopulation": load_multipopulation}


def main(argv=None):
    parser = argparse.ArgumentParser(description="Draw the README figures (light and dark variants).")
    parser.add_argument("--out", default=str(data.repository_root() / "docs" / "figures"))
    parser.add_argument("--synthetic", action="store_true", help="use simulated mortality and an illustrative curve (offline)")
    parser.add_argument("--only", nargs="*", choices=list(FIGURES), help="draw only these figures")
    args = parser.parse_args(argv)
    plt.switch_backend("Agg")
    names = args.only or list(FIGURES)
    inputs = {key: LOADERS[key](official=not args.synthetic) for key in {FIGURES[n][1] for n in names}}
    for name in names:
        builder, key = FIGURES[name]
        for path in render(builder, name, Path(args.out), inputs[key]):
            print(path)


if __name__ == "__main__":
    main()
