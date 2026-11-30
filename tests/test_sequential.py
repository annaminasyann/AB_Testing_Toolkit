import pytest

from abtest.sequential import (
    obrien_fleming_boundaries,
    peeking_false_positive_rate,
    sequential_false_positive_rate,
)


def test_single_look_has_nominal_error():
    assert peeking_false_positive_rate(1, n_sims=40_000) == pytest.approx(0.05, abs=0.005)


def test_peeking_inflates_false_positives():
    assert peeking_false_positive_rate(10, n_sims=40_000) > 0.15


def test_obrien_fleming_controls_error():
    b = obrien_fleming_boundaries(5, n_sims=100_000)
    assert sequential_false_positive_rate(b, n_sims=50_000) == pytest.approx(0.05, abs=0.006)


def test_obrien_fleming_shape():
    b = obrien_fleming_boundaries(3, n_sims=100_000)
    # Strict early, close to 1.96 at the end, decreasing in between.
    assert b.z_crit[0] > 3.2
    assert 1.95 < b.z_crit[-1] < 2.1
    assert list(b.z_crit) == sorted(b.z_crit, reverse=True)
