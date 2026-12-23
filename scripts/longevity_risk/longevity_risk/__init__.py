"""Stochastic mortality and longevity risk of life annuities, with an engine in C++.

In reading order:

- `data`: official loaders by source, and synthetic stand-ins with the same functions;
- `life_table`: death probabilities, life expectancies and values of annuities;
- `lee_carter`: Lee-Carter model, by least squares and by Poisson likelihood, and its random walk;
- `projection`: closing of the life table and mortality of a cohort;
- `simulation`: Monte Carlo of an annuity over its run-off and over one year;
- `li_lee` and `hedging`: several populations with a common trend, and hedges on an index;
- `curves`: Svensson curve of the ECB and Smith-Wilson extrapolation;
- `portfolio`, `solvency` and `buy_in`: pensioners, Solvency II and the price of a buy-in;
- `charts`: style, shared elements and one module with the figures of each notebook;
- `notebook`: what every notebook does at the start, after a chart and after a table.

The compiled extension `longevity_risk._core` simulates the scenarios of mortality and values
annuities and portfolios; NumPy reference implementations validate it.
"""

__version__ = "0.1.0"

try:
    from . import _core  # noqa: F401
except ImportError as exc:  # pragma: no cover - depends on the local build
    _core = None
    _IMPORT_ERROR = exc
else:
    _IMPORT_ERROR = None


def require_cpp():
    """Return the compiled extension or raise an informative error."""
    if _core is None:
        raise ImportError(
            "The C++ extension longevity_risk._core is not built. From the repository root run "
            "`python -m pip install -e scripts/longevity_risk` (a C++17 compiler is required)."
        ) from _IMPORT_ERROR
    return _core
