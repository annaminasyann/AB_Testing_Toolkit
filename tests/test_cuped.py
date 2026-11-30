import numpy as np
import pytest

from abtest.cuped import compare_with_cuped, cuped_adjust, cuped_theta


def make_data(n: int = 20_000, effect: float = 0.5, rho_noise: float = 1.0, seed: int = 0):
    rng = np.random.default_rng(seed)
    x = rng.normal(10, 3, n)
    treat = rng.random(n) < 0.5
    y = 2 + 0.8 * x + rng.normal(0, 3 * rho_noise, n) + effect * treat
    return x, y, treat


def test_theta_is_regression_slope():
    x, y, _ = make_data()
    assert cuped_theta(y, x) == pytest.approx(0.8, abs=0.03)


def test_adjusted_metric_keeps_the_mean():
    x, y, _ = make_data()
    assert cuped_adjust(y, x).mean() == pytest.approx(y.mean())


def test_variance_reduction_is_about_rho_squared():
    x, y, treat = make_data()
    cmp = compare_with_cuped(y, x, treat)
    assert cmp.variance_reduction == pytest.approx(cmp.correlation**2, abs=0.03)
    assert cmp.adjusted.ci_high - cmp.adjusted.ci_low < cmp.raw.ci_high - cmp.raw.ci_low


def test_cuped_is_unbiased_over_many_experiments():
    estimates = []
    for seed in range(200):
        x, y, treat = make_data(n=2000, effect=0.5, seed=seed)
        estimates.append(compare_with_cuped(y, x, treat).adjusted.diff)
    assert np.mean(estimates) == pytest.approx(0.5, abs=0.03)
