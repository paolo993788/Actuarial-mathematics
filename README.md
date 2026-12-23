# Actuarial Mathematics

[![CI](https://github.com/paolo993788/Actuarial-mathematics/actions/workflows/ci.yml/badge.svg)](https://github.com/paolo993788/Actuarial-mathematics/actions/workflows/ci.yml)

<div align="justify">

**Life insurance and pension mathematics with stochastic mortality: Lee-Carter and multi-population projections on official Eurostat data, a C++ Monte Carlo engine for annuity portfolios, Solvency II valuation and capital, and index-based longevity hedging.**

The repository covers the work of a life or pension actuary from data to decision: building a projected mortality basis, valuing annuities with a market-consistent discount curve, measuring longevity risk with an internal-model view and with the Solvency II standard formula, pricing a bulk annuity (buy-in) for a pension fund, and deciding whether longevity risk can be hedged with a European mortality index. Simulation-heavy parts run in C++; estimation, valuation and reporting are in Python.

## Highlights

Results on official data: Eurostat deaths and population for Italy, 1992-2024 (and for 12 other European countries, 1998-2024), and the ECB AAA yield curve at the end of December 2024.

| Study | Main result |
| :--- | :--- |
| [Pension buy-in pricing](notebooks/case_studies/pension_buy_in_pricing.ipynb) | The quote for a fund with 1,500 pensioners (illustrative membership) is EUR 410 million: 106.9% of the best estimate and 1.12 times the book value on a period table, the gap being mostly future mortality improvements. The SCR is 7.0% and the risk margin 4.2% of the best estimate. Indexing pensions by 2% a year would add 23.5% to the premium. |
| [Longevity hedging with a European index](notebooks/longevity_risk/multipopulation_longevity_hedging.ipynb) | The European common factor explains 93% of the variation of Italian mortality, and the coherent model forecasts Italy better than a national one (RMSE of log death rates 0.047 against 0.068). A q-forward on a 12-country index removes 85% of the 99.5% value at risk, against 87% for an Italian index, but only 68% if national deviations are permanent. With 1,000 pensioners no hedge removes more than 58%. |
| [Lee-Carter mortality projection](notebooks/mortality_projection/lee_carter_mortality_projection.ipynb) | Death rates at 65 fall by about 2.6% a year for men and 1.6% for women. Life expectancy at 65 was 19.9 and 22.7 years in 2024; for the cohort aged 65 in that year, which benefits from future improvements, it is 21.4 and 24.4. The 95% forecast intervals contain all ten out-of-sample years. Including 2020-2022 would raise the trend volatility of men by 76%. |
| [Longevity risk and Solvency II](notebooks/longevity_risk/annuity_longevity_risk_solvency.ipynb) | For an annuity to a man aged 65 the standard-formula shock costs 5.5% of the best estimate, against 4.4% for the run-off 99.5% value at risk and 1.8% for the one-year measure. At 85 it costs 13.4% against 2.4% and 1.6%. At 55 the run-off measure is the larger one (3.9% against 3.5%). |
| [Engines and tests](scripts/longevity_risk/README.md) | Exact one-year value at risk, without simulation. 20,000 scenarios of a fund with 1,500 individually simulated pensioners take about 0.2 seconds on four cores, with results that do not depend on the number of threads. Python tests compare the engine with closed forms, exact moments and NumPy references; 129 C++ checks run with warnings as errors and under AddressSanitizer, UndefinedBehaviorSanitizer and ThreadSanitizer. CI also executes every Python notebook offline. |

## Charts

Mortality observations come from Eurostat. Future life expectancy, annuity capital and hedge effectiveness are model estimates conditional on the mortality, discounting and portfolio assumptions.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/mortality_rates-dark.png">
  <img alt="Change in the death rate since 1992 by five-year age group from 50 to 99, in 2000, 2008, 2016 and 2024, for men and women in Italy: by 2024 rates are about half those of 1992 between 50 and 79 for men, with the largest fall of 56% at ages 60-64, and 40 to 48% lower between 50 and 84 for women, with the largest fall of 48% at ages 75-79; the improvement fades above 90." src="docs/figures/mortality_rates-light.png">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/life_expectancy_65-dark.png">
  <img alt="Period life expectancy at 65 in Italy, observed 1992-2024 and projected to 2050 with a 95% interval: men rise from 15.4 to 19.9 years and are projected at 22.7 years in 2050 (21.0 to 24.1); women rise from 19.2 to 22.7 and are projected at 25.3 (22.3 to 27.9); the fall in the pandemic years 2020-2022 is visible." src="docs/figures/life_expectancy_65-light.png">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/longevity_capital-dark.png">
  <img alt="Longevity capital of an annuity to an Italian man by age, % of the best estimate: the standard formula rises from 3.5% at 55 to 5.5% at 65 and 16.3% at 90; the run-off 99.5% value at risk is 3.9% at 55, 4.4% at 65 and 1.3% at 90; the one-year value at risk stays between 1.0% and 2.0%." src="docs/figures/longevity_capital-light.png">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/index_hedge-dark.png">
  <img alt="Share of the 99.5% value at risk of an annuity to Italian men aged 65 removed by a 10-year q-forward at age 75 on five population indices. If national deviations fade over time: Italy 87%, France 86%, 12 European peers 85%, Germany 71%, Netherlands 57%. If national deviations are permanent: Italy 51%, France 68%, 12 European peers 68%, Germany 52%, Netherlands 31%." src="docs/figures/index_hedge-light.png">
</picture>

The charts are drawn by `python -m longevity_risk.charts.readme` with the same data, model and seeds as the notebooks (light and dark variants in `docs/figures/`).

[Figure generation and provenance](docs/figure-style.md#reproducing-the-figures)

## Catalogue

| Item | Question answered | Data |
| :--- | :--- | :--- |
| [`scripts/longevity_risk`](scripts/longevity_risk/README.md) (library) | Reusable Lee-Carter estimation, C++ simulation of annuities and portfolios, Smith-Wilson curve, Solvency II standard formula and risk margin | Eurostat, ECB loaders |
| [Pension buy-in pricing](notebooks/case_studies/pension_buy_in_pricing.ipynb) | What premium should an insurer quote to take over a pension fund's liabilities, and how much capital does it need? | Eurostat, ECB; illustrative membership |
| [Longevity hedging with a European mortality index](notebooks/longevity_risk/multipopulation_longevity_hedging.ipynb) | How much of Italian mortality improvement is European, do coherent forecasts beat national ones, and how much longevity risk can index q-forwards remove? | Eurostat `demo_magec`, `demo_pjan` for 13 countries; ECB |
| [Lee-Carter mortality projection](notebooks/mortality_projection/lee_carter_mortality_projection.ipynb) | How fast is Italian mortality improving, how reliable are the forecasts, and what is the cohort life expectancy at 65? | Eurostat `demo_magec`, `demo_pjan` |
| [Longevity risk and Solvency II](notebooks/longevity_risk/annuity_longevity_risk_solvency.ipynb) | Is the standard-formula longevity shock prudent compared with stochastic value-at-risk measures? | Eurostat, ECB |
| [Lee-Carter in R](notebooks/r_crosschecks/lee_carter_gnm_r.ipynb) (R) | Does an independent R fit (gnm) reproduce the mortality basis, and how much does the choice of the trend model matter? | Eurostat `demo_magec`, `demo_pjan` |

Each notebook states its assumptions and conventions, fixes its random seeds, reports Monte Carlo errors and ends with conclusions and limitations. Figures and tables are written to `outputs/`.

## Architecture

Research notebooks call the Python package. Computationally intensive methods are implemented in C++17 and exposed through pybind11.

```mermaid
flowchart TD
    N[Research notebooks] --> P[Python package]
    P --> C[C++17 numerical core]
    P --> R[Research outputs]
    T[Tests] -.-> P
    T -.-> C
```

| Component | Source | Responsibility |
| :--- | :--- | :--- |
| Data | [`data/`](scripts/longevity_risk/longevity_risk/data) | One loader for each source (Eurostat, ECB) and synthetic stand-ins with the same functions. |
| Mortality | [`life_table.py`](scripts/longevity_risk/longevity_risk/life_table.py), [`lee_carter.py`](scripts/longevity_risk/longevity_risk/lee_carter.py), [`projection.py`](scripts/longevity_risk/longevity_risk/projection.py), [`li_lee.py`](scripts/longevity_risk/longevity_risk/li_lee.py) | Life tables, Lee-Carter and Li-Lee models, projection of cohorts. |
| Valuation | [`curves.py`](scripts/longevity_risk/longevity_risk/curves.py), [`simulation.py`](scripts/longevity_risk/longevity_risk/simulation.py), [`portfolio.py`](scripts/longevity_risk/longevity_risk/portfolio.py) | Discounting, Monte Carlo of annuities and of a fund of pensioners. |
| Capital and transfer | [`solvency.py`](scripts/longevity_risk/longevity_risk/solvency.py), [`hedging.py`](scripts/longevity_risk/longevity_risk/hedging.py), [`buy_in.py`](scripts/longevity_risk/longevity_risk/buy_in.py) | Solvency II, hedges with index q-forwards, price of a pension buy-in. |
| Numerical core | [C++ source](scripts/longevity_risk/cpp/) | Numerical kernels and native bindings. |
| Figures | [`charts/`](scripts/longevity_risk/longevity_risk/charts) | Style, shared elements, one module with the figures of each notebook, and the figures of this page. |
| Validation suite | [Python tests](tests/longevity_risk/), [C++ tests](scripts/longevity_risk/cpp/tests/), [benchmarks](scripts/longevity_risk/cpp/bench/) | Numerical and implementation checks, timings. |

Implementation and installation details: [package documentation](scripts/longevity_risk/README.md).

## Getting started

Requirements: Python 3.10 or later and a C++17 compiler (Visual Studio Build Tools on Windows, Xcode Command Line Tools on macOS, GCC or Clang on Linux). From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate            # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r scripts/longevity_risk/requirements.txt
python -m pip install -e scripts/longevity_risk
python -m pytest tests/longevity_risk
```

For the exact versions used by CI, install `scripts/longevity_risk/requirements-lock.txt` instead of `requirements.txt`. The standalone C++ tests and sanitizer builds are described in the [library README](scripts/longevity_risk/README.md#c-unit-tests-and-sanitizers), with the [timings of the engine](scripts/longevity_risk/README.md#performance).

Open a notebook in Visual Studio Code (extensions *Python*, *Jupyter* and *C/C++*) and select the `.venv` environment as kernel. Official data are downloaded and cached on first use; set `LONGEVITY_RISK_DATA_MODE=synthetic` to work offline. The [project README](scripts/longevity_risk/README.md) documents methods, conventions and the validation table.

The notebooks are stored with the outputs of a full run on official data (December 2026), so tables and charts can be read directly on GitHub. The R notebooks in [`notebooks/r_crosschecks/`](notebooks/r_crosschecks/README.md) recompute the main results with independent R packages; they need R 4.2 or later: run `Rscript notebooks/r_crosschecks/install_packages.R` once and select the **R** kernel.

## Repository layout

```text
.
├── notebooks/                     mortality_projection/, longevity_risk/, case_studies/, checks in R
├── scripts/longevity_risk/        package, C++ engine (cpp/), dependency files and documentation
│   └── longevity_risk/
│       ├── data/                  one loader for each source, synthetic data
│       ├── life_table.py ...      one module for each topic: mortality, valuation, capital
│       ├── charts/                style, one module with the figures of each notebook, README figures
│       └── notebook.py            start of a notebook, timings
├── tests/longevity_risk/          one test file for each module
├── docs/                          figure guide, project README template, publishing workflow
├── data/                          download cache (ignored by Git) and small examples
└── outputs/                       generated figures and tables (ignored by Git)
```

## Scope and roadmap

Implemented: survival models and life tables, financial mathematics of annuities, single- and multi-population stochastic mortality, Solvency II valuation and capital for annuities, index-based longevity hedging. Planned: premiums and reserves for term and endowment insurance with Thiele's differential equation, Cairns-Blake-Dowd and Renshaw-Haberman models, socio-economic basis risk between pensioners and the national population, unit-linked guarantees with market-consistent valuation, IFRS 17 contractual service margin for annuity business.

## Conventions

- Each project documents its purpose, inputs, outputs and exact run command, following the [project README template](docs/script-template.md).
- Notebooks tell, modules compute: a cell takes one step, the calculations are in the module of the topic and the figures in the module of `charts/` with the name of the notebook.
- Formulas, assumptions, units of measure, interest-rate conventions and sources are stated explicitly.
- Every new or modified calculation is checked against at least one known result and the relevant edge cases, with justified numerical tolerances.
- Stochastic examples use a fixed, documented random seed.
- Paths are relative to the repository root, and no credentials or confidential data (such as real membership files) are ever committed.

## Development workflow

Changes follow the [publishing workflow](docs/publishing.md). Every pull request runs the [CI workflow](.github/workflows/ci.yml): layout and lint of the code (`ruff.toml`), the Python tests on Python 3.10-3.12, the C++ tests with GCC and Clang and under sanitizers, and every Python notebook offline on synthetic data. The [`CLAUDE.md`](CLAUDE.md) file provides project instructions for [Claude Code](https://claude.com/claude-code), so that AI-assisted contributions meet the same standards.

## Disclaimer

Research and educational code. Figures are indicative and depend on the stated assumptions; they are not an actuarial opinion or a price quote.

## License

Released under the [MIT License](LICENSE).

</div>
