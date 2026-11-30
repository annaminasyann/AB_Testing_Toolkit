"""Hypothesis tests and intervals for experiment metrics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats


@dataclass(frozen=True)
class TestResult:
    """Difference treatment minus control, with a confidence interval."""

    metric: str
    control: float
    treatment: float
    diff: float
    ci_low: float
    ci_high: float
    p_value: float

    @property
    def lift(self) -> float:
        """Relative lift, treatment over control."""
        return self.diff / self.control if self.control else float("nan")

    @property
    def lift_ci(self) -> tuple[float, float]:
        """CI of the relative lift, treating the control mean as fixed (fine for large n)."""
        return self.ci_low / self.control, self.ci_high / self.control

    def significant(self, alpha: float = 0.05) -> bool:
        return self.p_value < alpha


def two_proportion_ztest(
    conv_c: int, n_c: int, conv_t: int, n_t: int, alpha: float = 0.05, metric: str = "conversion"
) -> TestResult:
    """Two-sided z-test for a difference in proportions.

    The p-value uses the pooled standard error (null hypothesis: equal rates),
    the confidence interval uses the unpooled one.
    """
    p_c, p_t = conv_c / n_c, conv_t / n_t
    diff = p_t - p_c
    pooled = (conv_c + conv_t) / (n_c + n_t)
    se_pooled = np.sqrt(pooled * (1 - pooled) * (1 / n_c + 1 / n_t))
    se = np.sqrt(p_c * (1 - p_c) / n_c + p_t * (1 - p_t) / n_t)
    z = diff / se_pooled if se_pooled > 0 else 0.0
    p_value = 2 * stats.norm.sf(abs(z))
    half = stats.norm.ppf(1 - alpha / 2) * se
    return TestResult(metric, p_c, p_t, diff, diff - half, diff + half, float(p_value))


def welch_ttest(
    control: np.ndarray, treatment: np.ndarray, alpha: float = 0.05, metric: str = "mean"
) -> TestResult:
    """Welch's t-test for a difference in means, with a Welch-Satterthwaite CI."""
    c = np.asarray(control, dtype=float)
    t = np.asarray(treatment, dtype=float)
    var_c, var_t = c.var(ddof=1) / len(c), t.var(ddof=1) / len(t)
    se = np.sqrt(var_c + var_t)
    dof = (var_c + var_t) ** 2 / (var_c**2 / (len(c) - 1) + var_t**2 / (len(t) - 1))
    diff = t.mean() - c.mean()
    p_value = 2 * stats.t.sf(abs(diff / se), dof)
    half = stats.t.ppf(1 - alpha / 2, dof) * se
    return TestResult(metric, c.mean(), t.mean(), diff, diff - half, diff + half, float(p_value))


def bootstrap_diff_ci(
    control: np.ndarray,
    treatment: np.ndarray,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float]:
    """Percentile bootstrap CI for the difference in means.

    Useful as a sanity check on skewed metrics like revenue, where the
    t-test's normal approximation is less obvious.
    """
    rng = np.random.default_rng(seed)
    c = np.asarray(control, dtype=float)
    t = np.asarray(treatment, dtype=float)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        diffs[i] = rng.choice(t, len(t)).mean() - rng.choice(c, len(c)).mean()
    return float(np.quantile(diffs, alpha / 2)), float(np.quantile(diffs, 1 - alpha / 2))


@dataclass(frozen=True)
class SrmResult:
    n_control: int
    n_treatment: int
    expected_share: float
    observed_share: float
    p_value: float

    @property
    def has_mismatch(self) -> bool:
        """SRM is usually flagged at a strict threshold, because a false alarm is cheap."""
        return self.p_value < 0.001


def srm_check(n_control: int, n_treatment: int, expected_share: float = 0.5) -> SrmResult:
    """Sample ratio mismatch: chi-square test of the split against the planned one."""
    total = n_control + n_treatment
    expected = [total * (1 - expected_share), total * expected_share]
    _, p_value = stats.chisquare([n_control, n_treatment], f_exp=expected)
    return SrmResult(n_control, n_treatment, expected_share, n_treatment / total, float(p_value))
