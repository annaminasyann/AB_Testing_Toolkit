"""CUPED: variance reduction with a pre-experiment covariate.

Idea (Deng et al., 2013): if a metric Y is correlated with something we
measured before the test started (X, e.g. revenue in the previous 30 days),
we can remove the part of Y that X predicts:

    Y_cuped = Y - theta * (X - mean(X)),   theta = cov(X, Y) / var(X)

Because X was measured before assignment, it is independent of the variant,
so the treatment effect estimate stays unbiased. Its variance drops by a
factor of (1 - rho^2), where rho is corr(X, Y).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from abtest.inference import TestResult, welch_ttest


def cuped_theta(y: np.ndarray, x: np.ndarray) -> float:
    """theta estimated on the pooled data of both arms."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    return float(np.cov(x, y, ddof=1)[0, 1] / np.var(x, ddof=1))


def cuped_adjust(y: np.ndarray, x: np.ndarray, theta: float | None = None) -> np.ndarray:
    """Return the CUPED adjusted metric."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    theta = cuped_theta(y, x) if theta is None else theta
    return y - theta * (x - x.mean())


@dataclass(frozen=True)
class CupedComparison:
    raw: TestResult
    adjusted: TestResult
    theta: float
    correlation: float

    @property
    def variance_reduction(self) -> float:
        """1 - (adjusted CI width / raw CI width)^2, the share of variance removed."""
        raw_w = self.raw.ci_high - self.raw.ci_low
        adj_w = self.adjusted.ci_high - self.adjusted.ci_low
        return 1 - (adj_w / raw_w) ** 2


def compare_with_cuped(
    y: np.ndarray, x: np.ndarray, is_treatment: np.ndarray, metric: str = "metric"
) -> CupedComparison:
    """Run the plain Welch test and the CUPED version side by side."""
    y = np.asarray(y, dtype=float)
    x = np.asarray(x, dtype=float)
    is_treatment = np.asarray(is_treatment, dtype=bool)
    theta = cuped_theta(y, x)
    y_adj = cuped_adjust(y, x, theta)
    raw = welch_ttest(y[~is_treatment], y[is_treatment], metric=metric)
    adjusted = welch_ttest(y_adj[~is_treatment], y_adj[is_treatment], metric=f"{metric} (CUPED)")
    rho = float(np.corrcoef(x, y)[0, 1])
    return CupedComparison(raw, adjusted, theta, rho)
