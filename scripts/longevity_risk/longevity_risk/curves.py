"""Discount curves: the Svensson curve of the ECB and its Smith-Wilson extrapolation.

EIOPA derives the risk-free curve of the euro from swap rates with an adjustment for credit risk.
Here the same extrapolation is applied, for illustration, to the AAA government curve of the ECB.
Maturities are in years.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .data import SVENSSON_COLUMNS

UFR = 0.033  # ultimate forward rate, annual compounding
LAST_LIQUID_POINT = 20  # last maturity with a liquid market in euro, years


@dataclass(frozen=True)
class SvenssonCurve:
    """The curve of one day; the betas are in percent, the taus in years."""

    beta0: float
    beta1: float
    beta2: float
    beta3: float
    tau1: float
    tau2: float

    @classmethod
    def from_series(cls, row) -> SvenssonCurve:
        """Curve of a row of `data.svensson_parameters`."""
        return cls(*(float(row[name]) for name in SVENSSON_COLUMNS))

    def zero_rate(self, maturity):
        """Continuously compounded spot rate (decimal)."""
        m = np.maximum(np.asarray(maturity, dtype=float), 1e-10)
        x1, x2 = m / self.tau1, m / self.tau2
        f1 = (1.0 - np.exp(-x1)) / x1
        f2 = f1 - np.exp(-x1)
        f3 = (1.0 - np.exp(-x2)) / x2 - np.exp(-x2)
        return (self.beta0 + self.beta1 * f1 + self.beta2 * f2 + self.beta3 * f3) / 100.0

    def discount(self, maturity):
        """Discount factor."""
        m = np.asarray(maturity, dtype=float)
        return np.exp(-self.zero_rate(m) * m)


def _wilson(t, u, alpha: float, omega: float) -> np.ndarray:
    """Wilson kernel W(t, u), one row for each t and one column for each u."""
    t, u = np.asarray(t, dtype=float)[:, None], np.asarray(u, dtype=float)[None, :]
    lo, hi = np.minimum(t, u), np.maximum(t, u)
    growth = np.exp(alpha * lo) - np.exp(-alpha * lo)
    return np.exp(-omega * (t + u)) * (alpha * lo - 0.5 * np.exp(-alpha * hi) * growth)


@dataclass
class SmithWilson:
    """Curve through the prices of zero-coupon bonds, extrapolated to the ultimate forward rate.

    It is the method of EIOPA for the risk-free rates of Solvency II: beyond the last maturity the
    forward rates converge to the `ufr`, with a speed that rises with `alpha`.
    """

    maturities: np.ndarray
    prices: np.ndarray
    ufr: float  # annual compounding
    alpha: float
    zeta: np.ndarray = field(init=False)

    def __post_init__(self):
        self.maturities = np.asarray(self.maturities, dtype=float)
        self.prices = np.asarray(self.prices, dtype=float)
        W = _wilson(self.maturities, self.maturities, self.alpha, self.omega)
        self.zeta = np.linalg.solve(W, self.prices - np.exp(-self.omega * self.maturities))

    @classmethod
    def calibrate(cls, maturities, prices, ufr, alpha_min=0.05, tolerance=1e-4) -> SmithWilson:
        """Curve with the smallest alpha, at least `alpha_min`, that converges in time.

        The forward rate at the convergence point must be within `tolerance`, one basis point, of
        the ultimate one; alpha is found by bisection to 1e-6.
        """

        def converges(alpha: float) -> bool:
            return cls(maturities, prices, ufr, alpha).convergence_gap() <= tolerance

        if converges(alpha_min):
            return cls(maturities, prices, ufr, alpha_min)
        low, high = alpha_min, 1.0
        while not converges(high):
            high *= 2.0
            if high > 100:
                raise RuntimeError("no alpha satisfies the convergence criterion")
        while high - low > 1e-6:
            middle = 0.5 * (low + high)
            low, high = (low, middle) if converges(middle) else (middle, high)
        return cls(maturities, prices, ufr, high)

    @classmethod
    def from_svensson(
        cls, curve: SvenssonCurve, ufr: float = UFR, last_liquid_point: int = LAST_LIQUID_POINT
    ) -> SmithWilson:
        """Calibrated curve through the prices of a Svensson curve at 1, 2, ... years."""
        maturities = np.arange(1, last_liquid_point + 1, dtype=float)
        return cls.calibrate(maturities, curve.discount(maturities), ufr)

    @property
    def omega(self) -> float:
        """Ultimate forward rate with continuous compounding."""
        return float(np.log1p(self.ufr))

    @property
    def convergence_point(self) -> float:
        """Maturity at which the forward rate must be close to the ultimate one."""
        return max(self.maturities.max() + 40.0, 60.0)

    def convergence_gap(self) -> float:
        """Distance of the forward rate from the ultimate one at the convergence point."""
        return float(abs(self.forward_rate(self.convergence_point)[0] - self.ufr))

    def discount(self, t) -> np.ndarray:
        """Discount factors."""
        t = np.atleast_1d(np.asarray(t, dtype=float))
        kernel = _wilson(t, self.maturities, self.alpha, self.omega)
        return np.exp(-self.omega * t) + kernel @ self.zeta

    def zero_rate(self, t) -> np.ndarray:
        """Spot rates (decimal) with annual compounding."""
        t = np.atleast_1d(np.asarray(t, dtype=float))
        return self.discount(t) ** (-1.0 / t) - 1.0

    def forward_rate(self, t) -> np.ndarray:
        """One-year forward rates between t - 1 and t, with annual compounding."""
        t = np.atleast_1d(np.asarray(t, dtype=float))
        return self.discount(t - 1.0) / self.discount(t) - 1.0
