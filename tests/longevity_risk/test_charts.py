"""Charts at the values of the data, and README figures: inside the canvas and all shown."""

import re
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from longevity_risk import data
from longevity_risk.charts import lee_carter_mortality_projection as lee_carter
from longevity_risk.charts import multipopulation_longevity_hedging as hedging
from longevity_risk.charts import pension_buy_in_pricing as buy_in
from longevity_risk.charts import readme
from longevity_risk.charts.elements import COLORS, color_bar, density, heat_map
from longevity_risk.charts.style import SERIES, THEMES, notebook_style, render

# --------------------------------------------------------------------------- notebooks


def title(fig) -> str:
    """Headline of a figure in one line."""
    return fig.texts[0].get_text().replace("\n", " ")


def test_heat_map_places_ages_and_years():
    notebook_style()
    table = pd.DataFrame([[-9.0, 0.0], [2.0, 9.0]], index=[60, 61], columns=[2000, 2001])
    _, ax = plt.subplots()
    image = heat_map(ax, table, limit=5)
    assert image.get_extent() == [1999.5, 2001.5, 59.5, 61.5] and image.get_clim() == (-5, 5)
    np.testing.assert_array_equal(image.get_array(), table)
    color_bar(image, ax, unit="%", ticks=[-5, 0, 5])
    labels = [label.get_text() for label in ax.figure.axes[1].get_yticklabels()]
    assert labels == ["\u22125%", "0%", "+5%"]


def test_density_has_an_area_of_one():
    _, ax = plt.subplots()
    density(ax, np.random.default_rng(0).normal(size=500), np.linspace(-5, 5, 41), SERIES[0])
    x, y = ax.patches[0].get_xy().T
    area = 0.5 * abs(np.sum(x * np.roll(y, 1) - y * np.roll(x, 1)))  # of a polygon
    assert area == pytest.approx(1.0)


def test_title_of_the_residuals_depends_on_their_spread():
    notebook_style()
    rng = np.random.default_rng(0)
    noise = {
        sex: pd.DataFrame(rng.normal(size=(20, 10)), range(50, 70), range(2000, 2010))
        for sex in ("M", "F")
    }
    assert title(lee_carter.residuals(noise)).startswith("The residuals look like")
    bands = {sex: 3 * table for sex, table in noise.items()}
    assert title(lee_carter.residuals(bands)).startswith("Diagonal bands")


def test_bars_of_the_bridge_add_up_to_the_premium():
    class Contract:
        """The amounts of a price, in EUR."""

        best_estimates = {"benefits": 100e6, "expenses": 1e6}
        book_value, risk_margin, profit_loading, premium = 90e6, 4e6, 3e6, 108e6

    notebook_style()
    ax = buy_in.premium_bridge(Contract).axes[0]
    ends = [(bar.get_y(), bar.get_y() + bar.get_height()) for bar in ax.patches]
    np.testing.assert_allclose(ends, [(0, 10), (10, 11), (11, 15), (15, 18), (0, 18)])
    assert title(ax.figure).startswith("The premium is 20% above book value")


def test_italy_is_drawn_in_front_of_the_other_countries():
    notebook_style()
    table = pd.DataFrame({"IT": [1.0, 3.0], "FR": [1.0, 2.0], "EU peers": [1.0, 2.5]}, [2000, 2001])
    ax = hedging.life_expectancy(table).axes[0]
    drawn = [line.get_color() for line in ax.lines[:3]]
    assert drawn[1:] == [hedging.COLORS["EU peers"], hedging.COLORS["IT"]]
    assert title(ax.figure).startswith("Italian men gained 2.0 years")
    assert COLORS["M"] == hedging.COLORS["IT"]


# --------------------------------------------------------------------------- README figures


@pytest.fixture(scope="module")
def inputs():
    return readme.Inputs(official=False, n_scenarios=500)


@pytest.mark.parametrize("name", list(readme.FIGURES))
def test_readme_figures_fit_the_canvas_in_both_modes(name, inputs, tmp_path, monkeypatch):
    monkeypatch.setenv("RESEARCH_CHART_WIDTH_PX", "800")
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        paths = render(readme.FIGURES[name], name, tmp_path, inputs)
    assert [p.name for p in paths] == [f"{name}-{mode}.png" for mode in THEMES]


def test_the_readme_shows_every_figure_with_a_description():
    root = data.repository_root()
    text = (root / "README.md").read_text(encoding="utf-8")
    picture = (
        r'srcset="docs/figures/(\w+)-dark\.png">\s*'
        r'<img alt="[^"]{80,}" src="docs/figures/(\w+)-light\.png">'
    )
    shown = [dark for dark, light in re.findall(picture, text) if dark == light]
    assert sorted(shown) == sorted(readme.FIGURES)
    files = (root / "docs" / "figures").glob("*.png")
    assert {f.stem.rsplit("-", 1)[0] for f in files} == set(readme.FIGURES)
