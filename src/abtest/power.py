"""Sample size and power for two-arm tests (normal approximation)."""

from __future__ import annotations

import math

from scipy.stats import norm


def _z(alpha: float, two_sided: bool) -> float:
    return norm.ppf(1 - alpha / 2) if two_sided else norm.ppf(1 - alpha)


def sample_size_proportions(
    baseline: float,
    mde_relative: float,
    alpha: float = 0.05,
    power: float = 0.8,
    two_sided: bool = True,
) -> int:
    """Users needed per arm to detect a relative lift in a conversion rate.

    Uses the unpooled variance formula:
        n = (z_a + z_b)^2 * (p1(1-p1) + p2(1-p2)) / (p2 - p1)^2
    """
    if not 0 < baseline < 1:
        raise ValueError("baseline must be between 0 and 1")
    p1 = baseline
    p2 = baseline * (1 + mde_relative)
    if not 0 < p2 < 1:
        raise ValueError("baseline * (1 + mde_relative) must be between 0 and 1")
    z = _z(alpha, two_sided) + norm.ppf(power)
    n = z**2 * (p1 * (1 - p1) + p2 * (1 - p2)) / (p2 - p1) ** 2
    return math.ceil(n)


def sample_size_means(
    std: float, mde_absolute: float, alpha: float = 0.05, power: float = 0.8, two_sided: bool = True
) -> int:
    """Users needed per arm to detect an absolute difference in a mean (equal variances)."""
    if std <= 0 or mde_absolute == 0:
        raise ValueError("std must be > 0 and mde_absolute must not be 0")
    z = _z(alpha, two_sided) + norm.ppf(power)
    return math.ceil(2 * (z * std / mde_absolute) ** 2)


def power_proportions(
    baseline: float, mde_relative: float, n_per_arm: int, alpha: float = 0.05
) -> float:
    """Power of a two-sided two-proportion z-test with n users per arm."""
    p1 = baseline
    p2 = baseline * (1 + mde_relative)
    se = math.sqrt(p1 * (1 - p1) / n_per_arm + p2 * (1 - p2) / n_per_arm)
    z_alpha = norm.ppf(1 - alpha / 2)
    shift = abs(p2 - p1) / se
    return float(norm.cdf(shift - z_alpha) + norm.cdf(-shift - z_alpha))


def mde_for_sample_size(
    baseline: float, n_per_arm: int, alpha: float = 0.05, power: float = 0.8
) -> float:
    """Smallest relative lift detectable with the given users per arm (bisection)."""
    lo, hi = 1e-4, 5.0
    for _ in range(100):
        mid = (lo + hi) / 2
        if baseline * (1 + mid) >= 1 or power_proportions(baseline, mid, n_per_arm, alpha) >= power:
            hi = mid
        else:
            lo = mid
    return hi


def variance_reduction_factor(rho: float) -> float:
    """Share of variance left after CUPED with a covariate of correlation rho (1 - rho^2).

    Required sample size shrinks by the same factor.
    """
    return 1 - rho**2
