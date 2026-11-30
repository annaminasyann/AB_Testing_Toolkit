import pandas as pd

from abtest.data import ExperimentConfig, simulate_experiment
from abtest.segments import interaction_test, segment_conversion


def test_generator_is_deterministic():
    cfg = ExperimentConfig(n_users=5_000)
    pd.testing.assert_frame_equal(simulate_experiment(cfg), simulate_experiment(cfg))


def test_generator_shape_and_ranges():
    df = simulate_experiment(ExperimentConfig(n_users=20_000))
    assert len(df) == 20_000
    assert set(df["variant"]) == {"control", "treatment"}
    assert df["converted"].between(0, 1).all()
    assert (df.loc[df["converted"] == 0, "revenue"] == 0).all()
    assert 0.03 < df["converted"].mean() < 0.055


def test_segment_table_has_corrections():
    df = simulate_experiment(ExperimentConfig(n_users=20_000))
    seg = segment_conversion(df, ["device", "user_type"])
    assert len(seg) == 4
    assert (seg["p_holm"] >= seg["p_value"]).all()
    assert (seg["p_bh"] >= seg["p_value"]).all()
    assert (seg["p_holm"] >= seg["p_bh"] - 1e-12).all()


def test_interaction_detects_large_known_difference():
    df = simulate_experiment(
        ExperimentConfig(n_users=300_000, lift_mobile=0.4, lift_desktop=0.0, seed=5)
    )
    assert interaction_test(df, "device", "mobile", "desktop") < 0.01
