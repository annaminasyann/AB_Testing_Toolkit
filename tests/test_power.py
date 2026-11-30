import math

import pytest
from statsmodels.stats.power import NormalIndPower
from statsmodels.stats.proportion import proportion_effectsize

from abtest.power import (
    mde_for_sample_size,
    power_proportions,
    sample_size_means,
    sample_size_proportions,
    variance_reduction_factor,
)


def test_sample_size_matches_textbook_value():
    # 4% baseline, 10% relative lift: about 39.5k per arm with the unpooled formula.
    assert sample_size_proportions(0.04, 0.10) == 39_473


def test_sample_size_close_to_statsmodels():
    # statsmodels uses Cohen's h (arcsine transform), so allow 2% difference.
    h = proportion_effectsize(0.044, 0.04)
    sm = NormalIndPower().solve_power(effect_size=h, alpha=0.05, power=0.8, ratio=1.0)
    ours = sample_size_proportions(0.04, 0.10)
    assert ours == pytest.approx(sm, rel=0.02)


def test_power_at_planned_sample_is_80_percent():
    n = sample_size_proportions(0.04, 0.10)
    assert power_proportions(0.04, 0.10, n) == pytest.approx(0.80, abs=0.005)


def test_mde_is_inverse_of_sample_size():
    n = sample_size_proportions(0.05, 0.08)
    assert mde_for_sample_size(0.05, n) == pytest.approx(0.08, abs=0.002)


def test_sample_size_means():
    # Classic example: sd 10, detect 2 points -> 2 * (2.8016 * 10 / 2)^2 = 393.
    assert sample_size_means(10, 2) == math.ceil(2 * ((1.959964 + 0.841621) * 10 / 2) ** 2)


def test_invalid_inputs():
    with pytest.raises(ValueError):
        sample_size_proportions(1.2, 0.1)
    with pytest.raises(ValueError):
        sample_size_means(0, 1)


def test_variance_reduction_factor():
    assert variance_reduction_factor(0.5) == pytest.approx(0.75)
