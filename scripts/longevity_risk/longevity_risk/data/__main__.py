"""Download the official data used by the notebooks.

python -m longevity_risk.data --year 2024
"""

from __future__ import annotations

import argparse

from . import ecb, eurostat
from .cache import cache_dir


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Download the official data of the notebooks.")
    parser.add_argument("--year", default=2024, type=int, help="valuation year of the yield curve")
    args = parser.parse_args(argv)
    populations = [("IT", "F"), *((geo, "M") for geo in ("IT", *eurostat.PEERS))]
    for geo, sex in populations:
        D, _ = eurostat.deaths_and_exposures(geo, sex, range(50, 90), refresh=True)
        years = f"{D.columns.min()} to {D.columns.max()}"
        print(f"{geo} {sex}: deaths and exposures from {years}")
    month = f"{args.year}-12"
    curve = ecb.svensson_parameters(f"{month}-01", f"{month}-31", refresh=True)
    print(f"Svensson parameters: {len(curve)} days of {month}")
    print(f"cached in {cache_dir('ecb').parent}")


if __name__ == "__main__":
    main()
