"""Li-Lee model: constraints, goodness of fit, dynamics and projections."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from longevity_risk import li_lee, life_table
from longevity_risk.data import synthetic
from longevity_risk.lee_carter import fit_poisson
from longevity_risk.projection import ProjectionModel

COUNTRIES = ("AA", "BB", "CC", "DD")


@pytest.fixture(scope="module")
def panel():
    D, E = synthetic.panel(COUNTRIES, ages=range(50, 90), first_year=1980, last_year=2024)
    D["BB+CC+DD"], E["BB+CC+DD"] = li_lee.aggregate(D, E, COUNTRIES[1:])
    return D, E


@pytest.fixture(scope="module")
def fitted(panel):
    D, E = panel
    fit = li_lee.fit_li_lee(D, E, COUNTRIES, D["AA"].columns.difference([2020, 2021]))
    return fit, li_lee.fit_dynamics(fit)


def quiet(dynamics):
    """The same dynamics without any uncertainty."""
    return replace(dynamics, drift_se=0.0, cov=0.0 * dynamics.cov)


def test_aggregate_adds_the_members(panel):
    D, E = panel
    assert D["BB+CC+DD"].equals(D["BB"] + D["CC"] + D["DD"])
    assert E["BB+CC+DD"].equals(E["BB"] + E["CC"] + E["DD"])


def test_constraints_and_order_of_the_deviances(panel, fitted):
    D, E = panel
    fit, _ = fitted
    assert fit.B.sum() == pytest.approx(1.0) and np.nansum(fit.K) == pytest.approx(0.0, abs=1e-8)
    assert list(fit.years[~fit.mask]) == [2020, 2021] and np.isnan(fit.K[~fit.mask]).all()
    for name in D:
        assert fit.b[name].sum() == pytest.approx(1.0)
        assert np.nansum(fit.k[name]) == pytest.approx(0.0, abs=1e-8)
    table = fit.deviance
    assert (table["Li-Lee"] <= table["common factor only"] + 1e-6).all()
    assert ((table["R common"] > 0) & (table["R common"] < 1)).all()
    assert table["R Li-Lee"].between(table["R common"], 1).all()
    alone = fit_poisson(D["CC"], E["CC"], fit.years[fit.mask])
    assert table.loc["CC", "independent Lee-Carter"] == pytest.approx(alone.deviance)


def test_log_rates_reproduce_the_crude_rates_closely(panel, fitted):
    D, E = panel
    fit, _ = fitted
    common = fit.a["AA"][:, None] + fit.B[:, None] * fit.K
    np.testing.assert_array_equal(fit.log_rates("AA", own=False), common)
    residuals = (np.log(D["AA"] / E["AA"]) - fit.log_rates("AA")).to_numpy()[:, fit.mask]
    # Poisson noise on about 1,000 deaths in each cell.
    assert abs(residuals.mean()) < 0.01 and residuals.std() < 0.1


def test_own_effects_are_differences_of_life_expectancy(fitted):
    fit, _ = fitted
    effects = fit.own_effects()
    assert list(effects) == fit.names and effects.loc[[2020, 2021]].isna().all(axis=None)
    rates = [np.exp(fit.log_rates("BB", own=own))[15:40, 0] for own in (True, False)]  # 65-89
    full, common = (life_table.temporary_life_expectancy(m) for m in rates)
    assert effects.loc[1980, "BB"] == pytest.approx(full - common)


def test_dynamics_recover_mean_reversion_and_cap_phi(fitted):
    fit, dynamics = fitted
    phis = np.array([dynamics.phi_unrestricted[c] for c in COUNTRIES])
    assert np.all((phis > 0.5) & (phis < 1.05))  # simulated with phi = 0.8, 41 increments
    assert all(phi <= 0.98 for phi in dynamics.phi.values())
    assert dynamics.n_pairs == len(fit.years) - 1 - 3  # without 2019-20, 2020-21 and 2021-22
    capped = li_lee.fit_dynamics(fit, phi_max=0.1)
    assert (
        set(capped.phi.values()) == {0.1} and capped.phi_unrestricted == dynamics.phi_unrestricted
    )
    walk = li_lee.fit_dynamics(fit, random_walk_deviations=True)
    assert set(walk.phi.values()) == {1.0}
    np.testing.assert_allclose(np.diag(dynamics.corr), 1.0)


def test_innovations_of_a_known_path(fitted):
    fit, dynamics = fitted
    known = np.flatnonzero(fit.mask[1:] & fit.mask[:-1]) + 1
    k = fit.k["AA"]
    innovations = k[known] - dynamics.phi["AA"] * k[known - 1]
    variance = innovations @ innovations / (len(known) - 1)
    assert dynamics.cov.loc["AA", "AA"] == pytest.approx(variance)
    drift = (fit.K[-1] - fit.K[0]) / (fit.years[-1] - fit.years[0])
    common = np.diff(fit.K)[known - 1] - drift
    assert dynamics.cov.loc["K", "AA"] == pytest.approx(common @ innovations / (len(known) - 1))


def test_simulation_without_noise_equals_the_central_path(fitted):
    _, dynamics = fitted
    certain = quiet(dynamics)
    states = certain.simulate(["AA"], 30, 5, seed=1)
    K, k = certain.central_path("AA", 30)
    np.testing.assert_allclose(states["K"], np.broadcast_to(K, (5, 30)), atol=1e-12)
    np.testing.assert_allclose(states["AA"], np.broadcast_to(k, (5, 30)), atol=1e-12)
    many, _ = certain.central_path("AA", 2, K0=[1.0, 2.0], k0=[0.0, 0.0])
    np.testing.assert_allclose(many, [[1, 1], [2, 2]] + certain.drift * np.array([1, 2]))


def test_simulated_innovations_have_the_covariance_of_the_estimates(fitted):
    _, dynamics = fitted
    states = dynamics.simulate(["AA", "BB"], 1, 100_000, seed=4, parameter_uncertainty=False)
    first = pd.DataFrame({name: values[:, 0] for name, values in states.items()})
    expected = dynamics.cov.loc[first.columns, first.columns]
    np.testing.assert_allclose(first.cov(), expected, atol=0.02 * np.diag(expected).max())
    assert first["K"].mean() == pytest.approx(dynamics.K_last + dynamics.drift, abs=0.02)
    wider = dynamics.simulate(["AA"], 40, 20_000, seed=4)["K"][:, -1].std()
    narrow = dynamics.simulate(["AA"], 40, 20_000, seed=4, parameter_uncertainty=False)["K"]
    sigma = np.sqrt(dynamics.cov.loc["K", "K"])
    assert narrow[:, -1].std() == pytest.approx(sigma * 40**0.5, rel=0.03)
    expected = np.hypot(sigma * 40**0.5, 40 * dynamics.drift_se)
    assert wider == pytest.approx(expected, rel=0.03)


def test_projected_life_expectancy(panel, fitted):
    fit, dynamics = fitted
    table = li_lee.projected_life_expectancy(*panel, fit, dynamics, 2050)
    assert list(table) == ["e65 2024 (model)", "e65 2050 Li-Lee", "e65 2050 independent"]
    ages, a, B, b = fit.extended("AA")
    assert ages[-1] == 110
    m = np.exp(a[15:] + B[15:] * dynamics.K_last + b[15:] * dynamics.k_last["AA"])
    assert table.iloc[0, 0] == pytest.approx(life_table.period_life_expectancy(m))
    K, k = dynamics.central_path("AA", 26)
    m = np.exp(a[15:] + B[15:] * K[-1] + b[15:] * k[-1])
    assert table.iloc[0, 1] == pytest.approx(life_table.period_life_expectancy(m))
    D, E = (tables["AA"] for tables in panel)
    alone = ProjectionModel.from_fit(fit_poisson(D, E, fit.years[fit.mask]), omega=110)
    last = alone.rw.central_path(26)[-1]
    assert table.iloc[0, 2] == pytest.approx(alone.period_life_expectancy(65, last, 110))


def test_backtest_compares_the_two_models_on_the_following_years(panel):
    D, E = panel
    past, test = range(1980, 2010), range(2010, 2015)
    table = li_lee.backtest(D, E, COUNTRIES, past, test)
    columns = ["RMSE Li-Lee", "RMSE independent", "e(65:25) 2014 actual"]
    assert list(table) == [*columns, "error Li-Lee", "error independent", "Li-Lee better"]
    actual = D["CC"] / E["CC"]
    alone = fit_poisson(D["CC"][list(past)], E["CC"][list(past)])
    drift = (alone.kt[-1] - alone.kt[0]) / 29
    forecast = alone.ax[:, None] + alone.bx[:, None] * (alone.kt[-1] + drift * np.arange(1, 6))
    errors = np.log(actual[list(test)].to_numpy()) - forecast
    assert table.loc["CC", "RMSE independent"] == pytest.approx(np.sqrt(np.mean(errors**2)))
    temporary = life_table.temporary_life_expectancy
    observed = temporary(actual.loc[65:89, 2014].to_numpy())
    assert table.loc["CC", "e(65:25) 2014 actual"] == pytest.approx(observed)
    error = temporary(np.exp(forecast[15:40, -1])) - observed
    assert table.loc["CC", "error independent"] == pytest.approx(error)
    # Changing the test years must not change the forecasts, only their errors.
    other = {name: table.copy() for name, table in D.items()}
    for deaths in other.values():
        deaths[2014] *= 1.1
    again = li_lee.backtest(other, E, COUNTRIES, past, test)
    first, second = (t["error Li-Lee"] + t["e(65:25) 2014 actual"] for t in (table, again))
    np.testing.assert_allclose(first.astype(float), second.astype(float))
