"""Results of the Python package that lee_carter_gnm_r.ipynb compares with R, as JSON."""

import json

from longevity_risk import data
from longevity_risk.lee_carter import RandomWalkDrift, fit_poisson
from longevity_risk.life_table import by_year

D, E = data.deaths_and_exposures("IT", "M", range(50, 100), 1975)
fit_years = D.columns.difference([2020, 2021, 2022])
fit = fit_poisson(D, E, fit_years)
walk = RandomWalkDrift.from_kt(fit.years, fit.kt)

print(
    json.dumps({
        "years": D.columns.tolist(),
        "D": D.to_numpy().tolist(),
        "E": E.to_numpy().tolist(),
        "ax": fit.ax.tolist(),
        "bx": fit.bx.tolist(),
        "kt": fit.kt[D.columns.isin(fit_years)].tolist(),
        "deviance": fit.deviance,
        "drift": walk.drift,
        "sigma": walk.sigma,
        "e65": by_year(D / E, 65, 99).iloc[-1],
    })
)
