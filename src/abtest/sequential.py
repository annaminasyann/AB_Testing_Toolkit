"""Why peeking breaks a fixed-horizon test, and a simple group sequential fix.

If you check the p-value every day and stop the first time it drops below
0.05, the real false positive rate is much higher than 5%. This module
measures that by simulating A/A tests (no true effect), and gives
O'Brien-Fleming style boundaries that keep the overall error at alpha even
with several planned looks.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import norm


def _z_paths(n_sims: int, n_looks: int, rng: np.random.Generator) -> np.ndarray:
    """Z statistic at each look for A/A tests with equally spaced looks.

    Under the null, the cumulative sum of independent standard normal
    increments, scaled by sqrt(k), has exactly the joint distribution of the
    z statistics at looks 1..K. No need to simulate individual users.
    """
    increments = rng.standard_normal((n_sims, n_looks))
    k = np.arange(1, n_looks + 1)
    return np.cumsum(increments, axis=1) / np.sqrt(k)


def peeking_false_positive_rate(
    n_looks: int, alpha: float = 0.05, n_sims: int = 50_000, seed: int = 0
) -> float:
    """Share of A/A tests that 'win' if we stop at the first look with p < alpha."""
    rng = np.random.default_rng(seed)
    z = _z_paths(n_sims, n_looks, rng)
    crit = norm.ppf(1 - alpha / 2)
    return float((np.abs(z) > crit).any(axis=1).mean())


@dataclass(frozen=True)
class Boundaries:
    """Critical |z| per look. Stop for efficacy at look k if |z_k| > z_crit[k]."""

    z_crit: np.ndarray
    constant: float

    @property
    def nominal_alpha(self) -> np.ndarray:
        """Two-sided p-value threshold at each look."""
        return 2 * norm.sf(self.z_crit)


def obrien_fleming_boundaries(
    n_looks: int, alpha: float = 0.05, n_sims: int = 200_000, seed: int = 1
) -> Boundaries:
    """O'Brien-Fleming shape z_k = C * sqrt(K / k), with C calibrated by simulation.

    Early looks need very strong evidence, the last look is close to the
    usual 1.96. C is found by bisection so the overall type I error equals alpha.
    """
    rng = np.random.default_rng(seed)
    z = np.abs(_z_paths(n_sims, n_looks, rng))
    shape = np.sqrt(n_looks / np.arange(1, n_looks + 1))
    lo, hi = 1.0, 5.0
    for _ in range(60):
        mid = (lo + hi) / 2
        rate = (z > mid * shape).any(axis=1).mean()
        if rate > alpha:
            lo = mid
        else:
            hi = mid
    return Boundaries(z_crit=hi * shape, constant=hi)


def sequential_false_positive_rate(
    boundaries: Boundaries, n_sims: int = 50_000, seed: int = 2
) -> float:
    """Type I error of the boundaries on fresh A/A simulations (independent check)."""
    rng = np.random.default_rng(seed)
    z = np.abs(_z_paths(n_sims, len(boundaries.z_crit), rng))
    return float((z > boundaries.z_crit).any(axis=1).mean())
