"""Lee-Carter fits: exact recovery, constraints, goodness of fit and random walk with drift."""

import numpy as np
import pandas as pd
import pytest

from longevity_risk import lee_carter
from longevity_risk.data import synthetic


def noise_free():
    D, E, true = synthetic.lee_carter_population(seed=3)
    rates = np.exp(true["ax"][:, None] + true["bx"][:, None] * true["kt"][None, :])
    return pd.DataFrame(E.to_numpy() * rates, index=D.index, columns=D.columns), E, true


def test_poisson_fit_recovers_noise_free_parameters():
    D, E, true = noise_free()
    fit = lee_carter.fit_poisson(D, E)
    # Expected deaths equal to the model: the MLE reproduces the parameters
    # up to the convergence tolerance on the log-rates (1e-10).
    np.testing.assert_allclose(fit.ax, true["ax"], atol=1e-8)
    np.testing.assert_allclose(fit.bx, true["bx"], atol=1e-8)
    np.testing.assert_allclose(fit.kt, true["kt"], atol=1e-6)


def test_svd_fit_is_exact_on_rank_one_log_rates():
    D, E, true = noise_free()
    fit = lee_carter.fit_svd(np.log(D / E))
    np.testing.assert_allclose(fit.ax, true["ax"], atol=1e-10)
    np.testing.assert_allclose(fit.bx, true["bx"], atol=1e-10)
    np.testing.assert_allclose(fit.kt, true["kt"], atol=1e-8)


def test_identifiability_constraints():
    D, E, _ = synthetic.lee_carter_population(seed=5)
    for fit in (lee_carter.fit_poisson(D, E), lee_carter.fit_svd(np.log(D / E))):
        assert fit.bx.sum() == pytest.approx(1.0, abs=1e-12)
        assert fit.kt.sum() == pytest.approx(0.0, abs=1e-9)


def test_deviance_matches_degrees_of_freedom_under_true_model():
    D, E, _ = synthetic.lee_carter_population(seed=11)
    fit = lee_carter.fit_poisson(D, E)
    dof = fit.degrees_of_freedom
    assert dof == 50 * 44 - (50 + 49 + 43)  # a, b with a constraint and k with another
    # Deviance ~ chi-square(dof): mean dof, standard deviation sqrt(2 dof) ~ 60 here.
    assert abs(fit.deviance - dof) < 4 * np.sqrt(2 * dof)
    residuals = lee_carter.deviance_residuals(D, E, fit)
    assert np.nansum(residuals**2) == pytest.approx(fit.deviance, rel=1e-10)
    more = D > E * np.exp(fit.log_rates().to_numpy())
    assert (residuals > 0).equals(more)


def test_excluded_years_do_not_count():
    D, E, _ = synthetic.lee_carter_population(seed=13)
    kept = D.columns.difference([2020, 2021])
    fit = lee_carter.fit_poisson(D, E, kept)
    assert list(fit.years[np.isnan(fit.kt)]) == [2020, 2021]
    assert np.nansum(fit.kt) == pytest.approx(0.0, abs=1e-9)
    alone = lee_carter.fit_poisson(D[kept], E[kept])
    np.testing.assert_allclose(fit.bx, alone.bx, atol=1e-10)
    assert fit.deviance == pytest.approx(alone.deviance)
    assert fit.degrees_of_freedom == alone.degrees_of_freedom
    residuals = lee_carter.deviance_residuals(D, E, fit)
    assert residuals[[2020, 2021]].isna().all(axis=None) and residuals[kept].notna().all(axis=None)


def test_offset_shifts_the_level_exactly():
    D, E, _ = synthetic.lee_carter_population(seed=5)
    plain = lee_carter.fit_poisson(D, E)
    shifted = lee_carter.fit_poisson(D, E, offset=np.full(D.shape, 0.3))
    np.testing.assert_allclose(shifted.ax, plain.ax - 0.3, atol=1e-8)
    np.testing.assert_allclose(shifted.bx, plain.bx, atol=1e-8)
    np.testing.assert_allclose(shifted.kt, plain.kt, atol=1e-6)
    assert shifted.deviance == pytest.approx(plain.deviance, rel=1e-8)


def test_deviance_of_a_model_with_only_levels():
    D = np.array([[10.0, 0.0], [30.0, 50.0]])
    E = np.array([[100.0, 100.0], [100.0, 300.0]])
    # The rates are 10 / 200 and 80 / 400: the expected deaths are 5, 5, 20 and 60.
    terms = [10 * np.log(2) - 5, 5, 30 * np.log(1.5) - 10, 50 * np.log(50 / 60) + 10]
    assert lee_carter.level_deviance(D, E) == pytest.approx(2 * sum(terms))
    assert lee_carter.level_deviance(D, 2 * E, -np.log(2)) == pytest.approx(2 * sum(terms))


def test_unusable_data_are_refused():
    D, E, _ = synthetic.lee_carter_population(seed=5)
    with pytest.raises(ValueError, match="three calendar years"):
        lee_carter.fit_poisson(D, E, [2000, 2001])
    with pytest.raises(ValueError, match="same ages and years"):
        lee_carter.fit_poisson(D, E.iloc[1:])
    with pytest.raises(ValueError, match="positive exposures"):
        lee_carter.fit_poisson(D, 0 * E)
    with pytest.raises(ValueError, match="must be finite"):
        lee_carter.fit_svd(np.log(D / E).reindex(range(49, 100)))  # no deaths at 49


def test_random_walk_estimates():
    years = np.arange(1950, 2024)
    rng = np.random.default_rng(2)
    k = np.concatenate([[10.0], 10.0 + np.cumsum(-1.3 + 0.9 * rng.standard_normal(years.size - 1))])
    rw = lee_carter.RandomWalkDrift.from_kt(years, k)
    assert rw.drift == pytest.approx((k[-1] - k[0]) / (years.size - 1))
    assert rw.sigma == pytest.approx(np.std(np.diff(k), ddof=1), rel=1e-12)
    assert rw.drift_se == pytest.approx(rw.sigma / np.sqrt(years.size - 1))
    assert abs(rw.drift + 1.3) < 4 * rw.drift_se
    np.testing.assert_allclose(rw.central_path(3), k[-1] + rw.drift * np.array([1, 2, 3]))


def test_random_walk_with_gap_uses_endpoints():
    years = np.arange(2000, 2011)
    k = -1.0 * (years - 2000.0) + np.array([0, 0.3, -0.2, 0.1, 0, 0, 0, 0.2, -0.1, 0.4, 0])
    k_gap = k.copy()
    k_gap[[4, 5]] = np.nan
    rw = lee_carter.RandomWalkDrift.from_kt(years, k_gap)
    assert rw.drift == pytest.approx((k[-1] - k[0]) / 10)
    assert rw.n_increments == 10
    increments = np.diff(k_gap[~np.isnan(k_gap)])  # the fourth one covers three years
    gaps = np.array([1, 1, 1, 3, 1, 1, 1, 1])
    variance = np.sum((increments - gaps * rw.drift) ** 2 / gaps) / 7
    assert rw.sigma == pytest.approx(np.sqrt(variance))
    assert rw.drift_se == pytest.approx(rw.sigma / np.sqrt(10))
