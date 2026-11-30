import numpy as np
import pytest
from scipy import stats
from statsmodels.stats.proportion import proportions_ztest

from abtest.inference import bootstrap_diff_ci, srm_check, two_proportion_ztest, welch_ttest


def test_ztest_p_value_matches_statsmodels():
    res = two_proportion_ztest(400, 10_000, 460, 10_000)
    _, p_sm = proportions_ztest([460, 400], [10_000, 10_000])
    assert res.p_value == pytest.approx(p_sm, rel=1e-6)
    assert res.diff == pytest.approx(0.006)
    assert res.lift == pytest.approx(0.15)
    assert res.ci_low < res.diff < res.ci_high


def test_welch_matches_scipy():
    rng = np.random.default_rng(0)
    a, b = rng.normal(10, 2, 500), rng.normal(10.4, 3, 400)
    res = welch_ttest(a, b)
    expected = stats.ttest_ind(b, a, equal_var=False)
    assert res.p_value == pytest.approx(expected.pvalue, rel=1e-6)
    assert res.diff == pytest.approx(b.mean() - a.mean())


def test_bootstrap_ci_close_to_t_interval():
    rng = np.random.default_rng(1)
    a, b = rng.exponential(5, 3000), rng.exponential(5.5, 3000)
    t = welch_ttest(a, b)
    low, high = bootstrap_diff_ci(a, b, n_boot=1000, seed=3)
    assert low == pytest.approx(t.ci_low, abs=0.12)
    assert high == pytest.approx(t.ci_high, abs=0.12)


def test_srm_passes_for_fair_split():
    assert not srm_check(50_100, 49_900).has_mismatch


def test_srm_catches_one_percent_skew_at_scale():
    # 50.5 / 49.5 looks harmless but with 200k users it is clearly broken.
    assert srm_check(99_000, 101_000).has_mismatch
