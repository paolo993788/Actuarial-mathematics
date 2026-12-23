"""Official mortality data and interest rates, by source.

- `eurostat`: deaths and exposures by age and sex, for one country or for a panel;
- `ecb`: parameters of the yield curve of the euro area;
- `synthetic`: random stand-ins with the same functions, for the tests and the offline mode, and the
  members of a pension fund;
- `cache`: folders of the downloaded files.

Eurostat and the European Central Bank allow the reuse of their statistics with acknowledgement of
the source: https://ec.europa.eu/eurostat/about-us/policies/copyright and
https://www.ecb.europa.eu/services/using-our-site/disclaimer/html/index.en.html.
"""

from . import synthetic
from .cache import cache_dir, repository_root
from .ecb import SVENSSON_COLUMNS, svensson_parameters
from .eurostat import PEERS, deaths_and_exposures, panel

__all__ = [
    "PEERS",
    "SVENSSON_COLUMNS",
    "cache_dir",
    "deaths_and_exposures",
    "panel",
    "repository_root",
    "svensson_parameters",
    "synthetic",
]
