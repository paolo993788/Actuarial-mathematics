# Longevity risk: Lee-Carter projections and C++ Monte Carlo valuation of life annuities

<div align="justify">

Python package with a C++17 engine (pybind11) to project mortality with the Lee-Carter model, value life annuities and portfolios of pensioners under stochastic mortality, and compute Solvency II quantities: standard-formula SCR (longevity, expense, interest rate, operational), cost-of-capital risk margin and internal-model measures of longevity risk: the run-off value at risk by simulation and the one-year value at risk exactly. It downloads official Eurostat mortality data and the ECB euro area yield curve, which is extrapolated with the Smith-Wilson method used by EIOPA.

## Map

| Module | Content | Notebook |
| :--- | :--- | :--- |
| [`data`](longevity_risk/data) | `eurostat` and `ecb`: official loaders; `synthetic`: random data with the same functions, members of a pension fund; `cache`: downloaded files | all |
| [`life_table`](longevity_risk/life_table.py) | Death probabilities, life expectancies, values of annuities | all |
| [`lee_carter`](longevity_risk/lee_carter.py) | Least-squares and Poisson fits, residuals, random walk with drift | all |
| [`projection`](longevity_risk/projection.py) | Closing of the life table, mortality of a cohort, variants of a model | [Lee-Carter](../../notebooks/mortality_projection/lee_carter_mortality_projection.ipynb), [annuity](../../notebooks/longevity_risk/annuity_longevity_risk_solvency.ipynb), [buy-in](../../notebooks/case_studies/pension_buy_in_pricing.ipynb) |
| [`simulation`](longevity_risk/simulation.py) | Monte Carlo of an annuity over its run-off and over one year, exact one-year quantile | [Lee-Carter](../../notebooks/mortality_projection/lee_carter_mortality_projection.ipynb), [annuity](../../notebooks/longevity_risk/annuity_longevity_risk_solvency.ipynb) |
| [`li_lee`](longevity_risk/li_lee.py) | Several populations with a common trend: fit, dynamics, backtest and projections | [hedging](../../notebooks/longevity_risk/multipopulation_longevity_hedging.ipynb) |
| [`hedging`](longevity_risk/hedging.py) | Hedge of an annuity with q-forwards on the index of a population | [hedging](../../notebooks/longevity_risk/multipopulation_longevity_hedging.ipynb) |
| [`curves`](longevity_risk/curves.py) | Svensson curve of the ECB and Smith-Wilson extrapolation | [annuity](../../notebooks/longevity_risk/annuity_longevity_risk_solvency.ipynb), [hedging](../../notebooks/longevity_risk/multipopulation_longevity_hedging.ipynb), [buy-in](../../notebooks/case_studies/pension_buy_in_pricing.ipynb) |
| [`portfolio`](longevity_risk/portfolio.py) | Fund of pensioners: expected cash flows, simulation, exact one-year quantile | [buy-in](../../notebooks/case_studies/pension_buy_in_pricing.ipynb) |
| [`solvency`](longevity_risk/solvency.py) | Longevity, interest-rate and operational risk, aggregation, risk margin | [annuity](../../notebooks/longevity_risk/annuity_longevity_risk_solvency.ipynb), [buy-in](../../notebooks/case_studies/pension_buy_in_pricing.ipynb) |
| [`buy_in`](longevity_risk/buy_in.py) | Price of a pension buy-in and its parts | [buy-in](../../notebooks/case_studies/pension_buy_in_pricing.ipynb) |
| [`charts`](longevity_risk/charts) | `style`, `elements`, one module with the figures of each notebook, `readme` | all |
| [`notebook`](longevity_risk/notebook.py) | Style, output folder and source of the data, set at the start of a notebook; timing of a call | all |

## Requirements

- Python 3.10 or later (developed and tested with Python 3.11).
- A C++17 compiler:
  - Windows: Visual Studio 2019 or later, or the free *Build Tools for Visual Studio* with the "Desktop development with C++" workload;
  - macOS: Xcode Command Line Tools (`xcode-select --install`);
  - Linux: GCC 9 or later, or Clang 10 or later.
- Python dependencies: [`requirements.txt`](requirements.txt) (NumPy, SciPy, pandas, Matplotlib, pybind11, pytest, ipykernel).
- Development tools: [`requirements-dev.txt`](requirements-dev.txt) (ruff, nbconvert).
- Exact versions: [`requirements-lock.txt`](requirements-lock.txt) pins the two files above to versions that pass the test suite and execute every notebook (Python 3.11, Linux). CI installs it on Python 3.11 and the unpinned files on 3.10 and 3.12.
- For the standalone C++ tests and benchmarks: CMake 3.16 or later (Ninja optional).

## Usage

### Set-up (from the repository root)

```bash
python -m venv .venv
source .venv/bin/activate            # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r scripts/longevity_risk/requirements.txt
python -m pip install -e scripts/longevity_risk
```

For the exact environment used by CI, install `requirements-lock.txt` instead of `requirements.txt`. The last command compiles `cpp/bindings.cpp` into `longevity_risk._core`. Run it again after editing any C++ file.

### Visual Studio Code

1. Install the *Python*, *Jupyter* and *C/C++* extensions.
2. Open the repository folder and select the `.venv` interpreter (*Python: Select Interpreter*).
3. Open a notebook and choose the same environment as kernel (*Select Kernel*).
4. For C++ IntelliSense, add the include folders printed by `python -m pybind11 --includes` to the C/C++ configuration.

### Tests and data

```bash
python -m pytest tests/longevity_risk                                  # validation suite
ruff check . && ruff format --check .                                 # lint and layout (ruff.toml)
python -m longevity_risk.data                                         # optional: pre-download the official data
python -m longevity_risk.charts.readme                                # charts of the README

# Standalone C++ tests (strict warnings; add -DLR_SANITIZE=address,undefined or =thread) and benchmarks
cmake -S scripts/longevity_risk/cpp -B build/cpp -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo
cmake --build build/cpp && ctest --test-dir build/cpp --output-on-failure
cmake -S scripts/longevity_risk/cpp -B build/cpp-release -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/cpp-release && build/cpp-release/core_bench
```

### Notebooks

| Notebook | Content |
| :--- | :--- |
| [`notebooks/mortality_projection/lee_carter_mortality_projection.ipynb`](../../notebooks/mortality_projection/lee_carter_mortality_projection.ipynb) | Poisson and SVD Lee-Carter fits on Eurostat data for men and women, residual diagnostics, random walk with drift with and without the pandemic years, out-of-sample backtest, period versus cohort life expectancy. |
| [`notebooks/longevity_risk/annuity_longevity_risk_solvency.ipynb`](../../notebooks/longevity_risk/annuity_longevity_risk_solvency.ipynb) | Smith-Wilson curve from the ECB curve, best estimates of life annuities, run-off and one-year value at risk, idiosyncratic risk and pooling, comparison with the Solvency II longevity shock and interest-rate sensitivity. |
| [`notebooks/longevity_risk/multipopulation_longevity_hedging.ipynb`](../../notebooks/longevity_risk/multipopulation_longevity_hedging.ipynb) | Case study: Li-Lee model for Italy and 12 European countries, explanation ratios, mean-reverting national deviations, out-of-sample backtest against independent Lee-Carter models, coherent projections, and q-forward hedges of an Italian annuity on six indices by fund size and dynamics. |
| [`notebooks/case_studies/pension_buy_in_pricing.ipynb`](../../notebooks/case_studies/pension_buy_in_pricing.ipynb) | Case study: buy-in quote for a pension fund (cash flows, best estimate, standard-formula SCR, risk margin, premium with hurdle rate, internal-model cross-check, sensitivities, board summary). An optional real membership file is read from `BUYIN_MEMBERSHIP_CSV` and must never be committed. |

The country (default Italy, `COUNTRY = "IT"`), sex, age range and other parameters are set in the first code cell of each notebook. Official data are downloaded by default; set `LONGEVITY_RISK_DATA_MODE=synthetic` before starting Jupyter to run offline on simulated data.

## Inputs

| Name | Format | Description |
| :--- | :--- | :--- |
| Eurostat `demo_magec` | JSON-stat from the Eurostat dissemination API | Deaths by single age (last birthday), sex, country and calendar year (persons). |
| Eurostat `demo_pjan` | JSON-stat from the Eurostat dissemination API | Population on 1 January by single age, sex and country (persons). |
| ECB euro area yield curve (AAA) | CSV from the ECB Data Portal, series `YC.B.U2.EUR.4F.G_N_A.SV_C_YM.{BETA0..BETA3,TAU1,TAU2}` | Daily Svensson parameters (betas in percent, taus in years). |

Downloads are cached in `data/raw/eurostat/` and `data/raw/ecb/`, which Git ignores; `LONGEVITY_RISK_DATA_DIR` changes the cache folder. Eurostat and the ECB allow reuse of their statistics with acknowledgement of the source; the data are downloaded rather than committed so that their source and vintage remain explicit.

## Outputs

| File | Description |
| :--- | :--- |
| `outputs/lee_carter/*.png` | Crude rates, Lee-Carter parameters, residuals, backtest and projections. |
| `outputs/longevity_scr/*.png`, `scr_comparison.csv` | Discount curve, run-off distribution and capital requirements by age. |
| `outputs/multipopulation/*.png` | Life expectancy by country, Li-Lee parameters and national effects, projected gap between Italy and the European index, hedge effectiveness by index and fund size. |
| `outputs/buy_in_pricing/*.png`, `board_summary.txt` | Membership, cash flows, premium waterfall, sensitivities and the board summary of the case study. |
| `docs/figures/*-light.png`, `*-dark.png` | README charts drawn by `python -m longevity_risk.charts.readme` (official data; `--synthetic` offline); the only generated files committed. |

## Method

**Units and conventions.** Ages are ages last birthday (integer), time in years. $m_{x,t}$ is the central death rate (deaths per person-year), $E_{x,t} = \tfrac12(P_{x,t} + P_{x,t+1})$ the central exposure from the populations on 1 January, and $q = 1 - e^{-m}$ the one-year death probability (constant force within each year of age). The valuation date is 31 December of the last calibration year $T$; a life aged $x_0$ at valuation experiences in year $T+h$ the rate of age $x_0 + h - 1$ (cohort rates). Annuities-due pay 1 at $t = 0, 1, \dots$ while the annuitant is alive. The ECB Svensson rates are continuously compounded; the Smith-Wilson curve and the UFR use annual compounding.

**Lee-Carter** (`lee_carter`): $\ln m_{x,t} = a_x + b_x k_t$ with $\sum_x b_x = 1$, $\sum_t k_t = 0$. Poisson maximum likelihood (Brouhns, Denuit and Vermunt, 2002) with Newton updates of $a_x$, $k_t$ and $b_x$ until no fitted log-rate changes by more than $10^{-10}$, starting from the SVD solution (Lee and Carter, 1992). Selected years can be left out: the notebooks leave out 2020-2022. $k_t$ follows a random walk with drift, $d = (k_T - k_{t_0})/(T - t_0)$, $\sigma^2$ from the increments (increments over gaps count as several annual steps), $\text{s.e.}(d) = \sigma/\sqrt{T - t_0}$.

**Closing the table** (`projection`): above the highest fitted age, $a_x$ is extrapolated linearly (Gompertz law, least squares on the last 15 ages) and $b_x$ is held at the average of the last 10 ages; $q_{120} = 1$.

**C++ engine** (`cpp/mortality.hpp`): each scenario draws the drift from $N(d, \text{s.e.}(d)^2)$ (parameter uncertainty, optional) and simulates $k_{T+1}, k_{T+2}, \dots$; it returns the expected present value of the annuity (systematic risk), the curtate cohort life expectancy and, for a portfolio of $N$ lives, the average present value over individually simulated lifetimes. A curtate lifetime $K$ is drawn by inversion of the survival function ($P(K \ge t) = {} _ tp_{x_0}$): a guide table of 64 cells (Chen and Asau, 1974) gives the starting point of the search, so that a draw needs about one comparison instead of the six of a binary search.

**One-year view** (Richards, Currie and Ritchie, 2014): after one year the index $k_{T+1}$ is observed, the drift is re-estimated as $d' = (k_{T+1} - k_{t_0})/(T + 1 - t_0)$ and the liability is revalued: $X = v(0) + p_{x_0}(k_{T+1}) \sum_{j \ge 0} {} _ jp' _ {x_0+1}\thinspace v(1 + j)$. $X$ is therefore a known function of $k_{T+1}$, which is normal with mean $k_T + d$ and variance $\sigma^2 + \text{s.e.}(d)^2$. Because $X$ falls when $k_{T+1}$ rises, its quantile at level $\alpha$ is $X$ at the quantile of $k_{T+1}$ at level $1 - \alpha$: one valuation, without sampling error (`one_year_quantile`). The function is certain to be decreasing when no $b_x$ is negative; since fitted values can be slightly negative at the highest ages, `one_year_quantile` checks it over eight standard deviations on each side of the mean and raises an error otherwise. `one_year_recalibration` simulates the whole distribution.

**Discount curve** (`curves`): Smith-Wilson extrapolation of the ECB Svensson zero-coupon prices at 1-20 years (last liquid point 20 years for the euro), $\omega = \ln(1 + \text{UFR})$, $\alpha$ = smallest value $\ge 0.05$ such that the one-year forward rate at the convergence point $\max(\text{LLP} + 40, 60)$ is within 1 basis point of the UFR (bisection to $10^{-6}$). EIOPA applies the method to swap rates with a credit risk adjustment; here it is applied to the ECB AAA government curve for illustration. The default is UFR = 3.30%.

**Solvency II** (`solvency`): standard-formula longevity SCR = $\text{BE}(0.8\thinspace q) - \text{BE}(q)$ (Delegated Regulation (EU) 2015/35, Article 138); interest-rate SCR with the relative up and down shocks of Articles 166-167 (linear interpolation between 20 and 90 years, up shock of at least one percentage point, no down shock for negative rates); aggregation with the market-life correlation of 0.25 (Directive, Annex IV); operational risk $\min(0.30 \times \text{BSCR}, 0.0045 \times \text{TP})$ (Article 204); risk margin with a 6% cost of capital (Article 39) and SCR projected in proportion to the best-estimate run-off.

**Portfolios** (`portfolio`, `cpp/mortality.hpp`): members with sex, age and annual pension; expected cash flows under the central projection (optionally with shocked mortality or indexation); C++ simulation of the whole portfolio in which every member shares the scenario of the period index and, optionally, has an individually simulated lifetime; one-year trend risk of the portfolio. The two sexes use the same random scenarios (perfectly correlated trends, a prudent simplification), so that their values are comonotone and the exact one-year quantiles of the two groups add up (Dhaene et al., 2002).

**Multi-population model and index hedging** (`li_lee`, `hedging`): Li-Lee augmented common factor model (Li and Lee, 2005), $\ln m_{x,t,i} = a_{x,i} + B_x K_t + b_{x,i} k_{t,i}$, fitted by Poisson maximum likelihood in two stages: a Lee-Carter model for the aggregate of the group, then for each population a Lee-Carter fit with $B_x K_t$ as an offset (the `offset` argument of `fit_poisson`). The explanation ratios are the Poisson-deviance analogue of Li and Lee's $R$ ratios. $K_t$ is a random walk with drift and each $k_{t,i}$ a zero-mean AR(1) estimated by least squares on consecutive fitted years, capped at 0.98 (or a driftless random walk for the non-coherent alternative); the innovations are jointly Gaussian with their sample covariance (simulated with a symmetric square root, which is robust when the covariance is near-singular). The hedged liability is an annuity-due split at the hedge horizon: payments on the simulated survivors up to the horizon plus the best-estimate annuity re-projected from the simulated state at the horizon, with binomial deaths for a finite fund. q-forwards pay the difference between a fixed rate and the realised index death probability at the horizon. Hedge ratios are least-squares coefficients on calibration scenarios, evaluated on independent test scenarios (variance, standard deviation and 99.5% VaR reduction; Coughlan et al., 2011; Li and Hardy, 2011).

**Price of the buy-in** (`buy_in`): best estimate of pensions and expenses, plus the risk margin, plus a loading that brings the return on the capital from the regulatory 6% to the hurdle rate. The capital is that of the standard formula for longevity, expense and operational risk; the assets are assumed to match the cash flows. The operational requirement depends on the technical provisions, which include the risk margin on this same capital: the two are found together by iteration. The sensitivities price the contract again with other terms.

**Random numbers and parallelism**: xoshiro256** with SplitMix64 seeding and Box-Muller normals (portable across compilers); scenario $s$ uses its own random stream derived from `(seed, s)`, so results do not depend on the number of threads. Threads take blocks of 128 scenarios and reuse their work arrays within a block. The notebooks fix `SEED = 20240101` and report Monte Carlo standard errors.

## Verification

Run `python -m pytest tests/longevity_risk` from the repository root (a few seconds). Main checks:

| Check | Tolerance and justification |
| :--- | :--- |
| Poisson Lee-Carter on noise-free expected deaths recovers the true parameters | $10^{-8}$ for $a_x, b_x$, $10^{-6}$ for $k_t$ (convergence tolerance $10^{-10}$ on log-rates) |
| SVD fit on exactly rank-one log-rates | $10^{-10}$ |
| Identifiability constraints $\sum b_x = 1$, $\sum k_t = 0$ | $10^{-12}$ and $10^{-9}$ |
| Deviance under the true model vs degrees of freedom | within 4 standard deviations of the $\chi^2$ distribution |
| Random walk estimators (drift, $\sigma$, s.e., gaps) | exact formulas |
| Years left out of the fit: same parameters and deviance as a fit on the other years; residuals add up to the deviance | $10^{-10}$; relative $10^{-6}$ |
| Extension of the table to the closing age on a line and a constant; cohort rates along the diagonal; variants of a model | $10^{-12}$; exact formulas |
| Life expectancy with constant force $\mu$ equals $1/\mu$; annuity-due with constant $q$ and $i$ equals the geometric sum; variance of the annuity by enumeration | relative $10^{-10}$ to $10^{-13}$ |
| C++ scenarios without risk equal the Python best estimate; cohort survival C++ vs Python | relative $10^{-13}$ |
| Idiosyncratic simulation: mean and variance vs exact moments of the curtate lifetime | mean within 4 standard errors, variance within 5% (sampling error about 1%) |
| C++ vs NumPy reference in distribution (mean, standard deviation, quantiles) | 4 standard errors, 3%, 0.2% |
| One-year recalibration without risk returns the best estimate; C++ vs NumPy quantiles | relative $10^{-12}$; 0.1% |
| One-year value as a function of $k_{T+1}$: C++ vs NumPy for 61 outcomes at four ages; decreasing | relative $10^{-13}$; exact |
| Exact one-year quantiles (0.5%, 50%, 95% and 99.5%; with and without parameter uncertainty) vs the share of 200,000 simulated values below them | 4 standard errors of a binomial share |
| Exact quantile without risk; slightly negative $b_x$ at ages 98-99; refusal when the value rises with $k_{T+1}$ | relative $10^{-12}$; 4 standard errors; exact |
| Exact quantile of a portfolio with both sexes vs 100,000 simulated values; single member vs the annuity | 4 standard errors; relative $10^{-13}$ |
| Reproducibility with 1 and 4 threads | bitwise equality |
| Smith-Wilson discount factors: same slope on the two sides of every liquid maturity | $10^{-5}$ with steps of $10^{-4}$ years |
| Smith-Wilson fits the input prices; convergence gap at 60 years; minimality of $\alpha$; flat UFR input gives $\zeta = 0$ | relative $10^{-12}$; 1 bp; $\alpha - 10^{-4}$ fails; $10^{-10}$ |
| Standard-formula shock with constant $q$ | closed form, relative $10^{-12}$ |
| Eurostat JSON-stat and ECB CSV parsers | exact on sample documents |
| Single-member portfolio equals the single-annuity engine; portfolio one-year value equals the weighted sum of members | relative $10^{-13}$ and $10^{-12}$ (same random streams) |
| Portfolio cash flows reproduce the best estimates of the members | relative $10^{-12}$ |
| Idiosyncratic risk of a heterogeneous portfolio: mean and variance against the exact sum of individual variances | 4 standard errors; 5% |
| Interest-rate shock table, interpolation, minimum up shock and negative rates; SCR of a single cash flow | exact values |
| Risk margin with constant SCR and flat curve; BSCR aggregation; operational risk cap; best-estimate run-off | closed forms |
| Poisson fit with a constant offset shifts $a_x$ by exactly the offset and leaves $b_x$, $k_t$ and the deviance unchanged | $10^{-8}$ ($10^{-6}$ for $k_t$) |
| Li-Lee constraints ($\sum B = \sum b_i = 1$, $\sum K = \sum k_i = 0$, excluded years), deviance ordering and ratios in $[0, 1]$ | $10^{-8}$; exact inequalities |
| AR(1) recovery on a simulated panel with $\phi = 0.8$; cap and random-walk option; number of consecutive pairs | between 0.5 and 1.05 (42 increments); exact |
| Simulation without noise equals the central projection; split liability without noise equals the annuity on the central path | $10^{-12}$ |
| Index death rates vs the formula; hedge effectiveness 1 for an exactly linear liability and about 0 for independent noise | $10^{-12}$; 1% |
| Innovations simulated from the Li-Lee dynamics: covariance, and variance over 40 years with and without the uncertainty of the drift | 2%; 3% |
| Backtest and projections by population vs direct calculations; changing the test years leaves the forecasts unchanged | relative $10^{-6}$ |
| Price of the buy-in: best estimate vs the sum over the members, duration vs a shift of the rates, standard-formula capital, consistency of operational risk and risk margin, premium that rises with worse terms | relative $10^{-6}$ to $10^{-12}$; 0.2%; exact inequalities |
| Temporary life expectancy with constant force; sampling risk lowers hedge effectiveness | relative $10^{-9}$ to $10^{-12}$; ordering |

## C++ unit tests and sanitizers

**Tests.** The engine is header-only, so [`cpp/CMakeLists.txt`](cpp/CMakeLists.txt) also compiles it without Python. It uses `-Wall -Wextra -Wpedantic -Wshadow -Wold-style-cast -Wnull-dereference -Wdouble-promotion -Werror` (`/W4 /WX` with MSVC) and bounds-checked standard containers outside Release builds. [`cpp/tests/test_core.cpp`](cpp/tests/test_core.cpp) runs 129 checks without any test framework. The Python suite compares the engine with a NumPy reference implementation; these tests add closed forms, exact identities, thread invariance and argument validation on the C++ code alone:

| Check | Tolerance |
| :--- | :--- |
| SplitMix64 and xoshiro256** against the published reference outputs; uniform and normal moments | exact; 4 standard errors |
| `parallel_for`: same result for 1, 3 and 8 threads; an exception in a task is rethrown | exact |
| Lee-Carter death probability $q = 1 - e^{-m}$, closure at the highest age, horizon, validation of the parameters | $10^{-15}$; exact |
| Constant force of mortality: annuity-due $(1 - (pv)^H)/(1 - pv)$ and curtate life expectancy $p(1 - p^{H-1})/(1 - p)$ in every scenario | $10^{-12}$ |
| Deterministic projection vs a hand computation along $k_{T+h} = k_T + hd$; a faster fall in $k$ raises the annuity and the life expectancy | $10^{-12}$; ordering |
| Stochastic projection: mean and variance of $k_{T+1}$ and $k_{T+H}$ ($h\sigma^2 + h^2\sigma_d^2$ with parameter uncertainty); 1 vs 5 threads | 4 standard errors; bitwise |
| Blocks of scenarios: every scenario visited once for 1, 127, 128, 129 and 1,000 scenarios | exact |
| Lifetime sampler vs a plain count on five survival curves (flat stretches, sudden drops, underflow to zero), at more than 2,000 uniforms including the borders of the guide cells and the neighbouring floating-point numbers | exact |
| Individual lifetimes: average present value of 200,000 lives, and of a portfolio with different ages and amounts, vs the exact mean and variance of $\sum_{t \le K} v(t)$ | 4 standard errors; 4% for the variance |
| One-year recalibration: with a consistent drift and no noise the revalued annuity equals the best estimate; $d' = (k_{T+1} - k_{\text{first}})/(n+1)$; thread invariance | $10^{-12}$; bitwise |
| Exact one-year quantiles at 5%, 50% and 99.5% vs 200,000 simulated values; value decreasing in $k_{T+1}$; closed form one year before the closing age | 4 standard errors; exact; $10^{-15}$ |
| Portfolios: grouping by age; a one-member portfolio reproduces the single-life simulation stream for stream; values add up across ages; one-year portfolio value equals the amount-weighted sum of the members' values | exact; $10^{-9}$ to $10^{-12}$ |

**Mutation check.** Deliberate bugs were injected one at a time, 14 in the engine and 122 in the Python package, and each makes the tests fail:

- **Projection:** the table not closed at the highest age; the uncertainty of the drift ignored in the run-off or in the one-year view.
- **Lifetimes:** a guide table that starts one cell too high; a tie between the survival function and the uniform counted on the wrong side; a search that never advances; the life expectancy with one year too many.
- **Valuation:** no payment to a life that ends in the first year; the amounts of the members ignored; every member simulated with the survival of the youngest age.
- **One-year view:** the drift re-estimated with $n$ instead of $n + 1$ increments; the future index, or the age of the cohort, one year ahead.
- **Parallel loop:** the last incomplete block of scenarios skipped.
- **Mortality models (Python):** a life table without an open group, years left out that enter the fit, an offset of the opposite sign, increments over a gap counted as one year, a table that does not close, a backtest that sees the test years.
- **Hedge and curve (Python):** a cohort one year older, a best estimate that is not discounted, a hedge evaluated on its own sample, a Smith-Wilson kernel without its second part.
- **Portfolio and capital (Python):** pensions that are not indexed, an increase in rates below one point, a requirement for a gain, risks that are added up, a risk margin paid at once, a price without the loading or with expenses that follow the pensions.
- **Data and notebooks (Python):** the population of a single year as exposure, years that are not known for every country, a synthetic chart without its warning.

**Sanitizers.** The same tests pass under two sanitizer builds:

- AddressSanitizer with UndefinedBehaviorSanitizer (`-DLR_SANITIZE=address,undefined`): out-of-bounds access, use after free, signed overflow and similar;
- ThreadSanitizer (`-DLR_SANITIZE=thread`): data races in the parallel scenario loops.

CI runs both, plus GCC and Clang builds with warnings as errors.

## Performance

`core_bench` times the kernels on fixed inputs and prints a checksum of each result. Median times in milliseconds of the `Release` build (GCC 13, December 2026, 4 virtual cores), with one and four threads:

| Kernel | Problem | 1 thread | 4 threads |
| :--- | :--- | ---: | ---: |
| `simulate_annuity` | 100,000 scenarios | 146 | 41 |
| `simulate_annuity` | 20,000 scenarios x 1,000 lives | 169 | 45 |
| `simulate_portfolio` | 20,000 scenarios x 1,500 members | 320 | 81 |
| `portfolio_one_year` | 20,000 scenarios x 1,500 members | 84 | 22 |
| `one_year_value`, exact quantile | 1,500 members | 0.004 | |

In December 2026 the guide table replaced a binary search, the scenarios of a block started to share their work arrays, and the one-year view began to draw each scenario once for all ages. On the same machine, through the Python interface and with four threads:

| Task | Before (ms) | After (ms) | Ratio |
| :--- | ---: | ---: | ---: |
| 20,000 scenarios x 1,000 individual lives | 144 | 45 | 3.2 |
| 20,000 scenarios of a fund with 1,500 members, individual lives | 320 | 174 | 1.8 |
| One-year values of that fund, 20,000 scenarios | 152 | 92 | 1.7 |
| One-year values of an annuity, 100,000 scenarios | 25.5 | 18.2 | 1.4 |
| One-year 99.5% quantile of that fund | 152 (simulated) | 1.5 (exact) | 99 |

Results for a given seed agree with those of the previous engine to $2\times10^{-15}$ in relative terms. CI runs the benchmark with small inputs (`--quick`) as a smoke test, without checking times.

## Continuous integration

[`.github/workflows/ci.yml`](../../.github/workflows/ci.yml) runs on every pull request and on pushes to `main`. It needs no credentials, downloads no data and never reads a real membership file. Its jobs:

1. **Layout and lint:** `ruff check` and `ruff format` with the settings of [`ruff.toml`](../../ruff.toml).
2. **Python:** the test suite, on Python 3.11 with the locked versions and on 3.10 and 3.12 with the newest allowed versions.
3. **C++:** the standalone tests and the benchmark smoke test with GCC and Clang (warnings as errors), and with GCC under ASan/UBSan and under TSan.
4. **Notebooks:** every Python notebook executed offline on synthetic data. The job checks that the data cache stays empty, i.e. that synthetic mode does not touch the network.

## References

- Börger, M. (2010). Deterministic shock vs. stochastic value-at-risk: an analysis of the Solvency II standard model approach to longevity risk. *Blätter der DGVFM*, 31(2), 225-259.
- Blackman, D. and Vigna, S. (2021). Scrambled linear pseudorandom number generators. *ACM Transactions on Mathematical Software*, 47(4). Public-domain reference code: https://prng.di.unimi.it/
- Brouhns, N., Denuit, M. and Vermunt, J. K. (2002). A Poisson log-bilinear regression approach to the construction of projected lifetables. *Insurance: Mathematics and Economics*, 31(3), 373-393.
- Chen, H.-C. and Asau, Y. (1974). On generating random variates from an empirical distribution. *AIIE Transactions*, 6(2), 163-166.
- Coughlan, G. D., Khalaf-Allah, M., Ye, Y., Kumar, S., Cairns, A. J. G., Blake, D. and Dowd, K. (2011). Longevity hedging 101: a framework for longevity basis risk analysis and hedge effectiveness. *North American Actuarial Journal*, 15(2), 150-176.
- Commission Delegated Regulation (EU) 2015/35 of 10 October 2014 supplementing Directive 2009/138/EC (Solvency II), Articles 39, 138, 140, 166, 167 and 204; Directive 2009/138/EC, Annex IV.
- Dhaene, J., Denuit, M., Goovaerts, M. J., Kaas, R. and Vyncke, D. (2002). The concept of comonotonicity in actuarial science and finance: theory. *Insurance: Mathematics and Economics*, 31(1), 3-33.
- EIOPA. Technical documentation of the methodology to derive EIOPA's risk-free interest rate term structures. https://www.eiopa.europa.eu/tools-and-data/risk-free-interest-rate-term-structures_en
- Enchev, V., Kleinow, T. and Cairns, A. J. G. (2017). Multi-population mortality models: fitting, forecasting and comparisons. *Scandinavian Actuarial Journal*, 2017(4), 319-342.
- Lee, R. D. and Carter, L. R. (1992). Modeling and forecasting U.S. mortality. *Journal of the American Statistical Association*, 87(419), 659-671.
- Li, J. S.-H. and Hardy, M. R. (2011). Measuring basis risk in longevity hedges. *North American Actuarial Journal*, 15(2), 177-200.
- Li, N. and Lee, R. (2005). Coherent mortality forecasts for a group of populations: an extension of the Lee-Carter method. *Demography*, 42(3), 575-594.
- Richards, S. J., Currie, I. D. and Ritchie, G. P. (2014). A value-at-risk framework for longevity trend risk. *British Actuarial Journal*, 19(1), 116-139.
- Smith, A. and Wilson, T. (2001). Fitting yield curves with long term constraints. Research notes, Bacon and Woodrow.
- Svensson, L. E. O. (1994). Estimating and interpreting forward interest rates: Sweden 1992-1994. NBER Working Paper 4871.
- Eurostat, population and mortality statistics: https://ec.europa.eu/eurostat/data/database. European Central Bank, euro area yield curves: https://www.ecb.europa.eu/stats/

</div>
