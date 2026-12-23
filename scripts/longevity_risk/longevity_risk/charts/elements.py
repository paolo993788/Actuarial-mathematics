"""Chart elements shared by several figures."""

from __future__ import annotations

import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.patches import Patch

from .style import NOTEBOOK, SERIES, number_axis

SEXES = {"M": "Men", "F": "Women"}
COLORS = dict(zip(SEXES, SERIES))
DIVERGING = LinearSegmentedColormap.from_list(
    "diverging", [SERIES[0], NOTEBOOK["neutral"], SERIES[1]]
)


def heat_map(ax, table: pd.DataFrame, limit: float):
    """Table by age and year, blue below zero and orange above, with full colour at `limit`."""
    ages, years = table.index, table.columns
    edges = [years[0] - 0.5, years[-1] + 0.5, ages[0] - 0.5, ages[-1] + 0.5]
    colors = {"cmap": DIVERGING, "vmin": -limit, "vmax": limit}
    image = ax.imshow(table.to_numpy(), aspect="auto", origin="lower", extent=edges, **colors)
    ax.grid(False)
    return image


def color_bar(image, axes, unit: str = "", **style) -> None:
    """Scale of a `heat_map`, to the right of one or more plots."""
    bar = image.figure.colorbar(image, ax=axes, pad=0.02, aspect=30, extend="both", **style)
    bar.outline.set_visible(False)
    number_axis(bar.ax, unit=unit, sign=True)


def _outline(color) -> dict:
    """Light fill with a line of the same colour around it."""
    return {"fc": (*to_rgb(color), 0.15), "ec": color, "lw": 1.6}


def density(ax, sample, bins, color) -> None:
    """Histogram of a sample as an area with its outline, so that two of them can overlap."""
    ax.hist(sample, bins=bins, density=True, histtype="stepfilled", **_outline(color))


def density_key(label: str, color) -> Patch:
    """Entry of a colour key for a `density`."""
    return Patch(label=label, **_outline(color))
