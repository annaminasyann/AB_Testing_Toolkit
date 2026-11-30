"""Segment breakdowns with multiple testing correction.

Looking at 10 segments at alpha = 0.05 gives a good chance of at least one
false 'win'. Every segment result here comes with Holm (family-wise error)
and Benjamini-Hochberg (false discovery rate) adjusted p-values.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm
from statsmodels.stats.multitest import multipletests

from abtest.inference import two_proportion_ztest


def segment_conversion(
    df: pd.DataFrame,
    segment_cols: list[str],
    variant_col: str = "variant",
    outcome_col: str = "converted",
    control: str = "control",
    treatment: str = "treatment",
) -> pd.DataFrame:
    """Conversion lift for every level of every segment column."""
    rows = []
    for col in segment_cols:
        for level, part in df.groupby(col, observed=True):
            c = part[part[variant_col] == control][outcome_col]
            t = part[part[variant_col] == treatment][outcome_col]
            res = two_proportion_ztest(int(c.sum()), len(c), int(t.sum()), len(t))
            low, high = res.lift_ci
            rows.append(
                {
                    "segment": col,
                    "level": level,
                    "n_control": len(c),
                    "n_treatment": len(t),
                    "cr_control": res.control,
                    "cr_treatment": res.treatment,
                    "lift": res.lift,
                    "lift_ci_low": low,
                    "lift_ci_high": high,
                    "p_value": res.p_value,
                }
            )
    out = pd.DataFrame(rows)
    out["p_holm"] = multipletests(out["p_value"], method="holm")[1]
    out["p_bh"] = multipletests(out["p_value"], method="fdr_bh")[1]
    return out


def interaction_test(
    df: pd.DataFrame,
    segment_col: str,
    level_a: str,
    level_b: str,
    variant_col: str = "variant",
    outcome_col: str = "converted",
) -> float:
    """p-value for 'the treatment effect differs between two segment levels'.

    A significant lift in one segment and a non significant one in another
    does not prove the effects differ. This tests the difference directly
    (difference of absolute lifts, z-test).
    """
    diffs, variances = [], []
    for level in (level_a, level_b):
        part = df[df[segment_col] == level]
        c = part[part[variant_col] == "control"][outcome_col]
        t = part[part[variant_col] == "treatment"][outcome_col]
        pc, pt = c.mean(), t.mean()
        diffs.append(pt - pc)
        variances.append(pc * (1 - pc) / len(c) + pt * (1 - pt) / len(t))
    z = (diffs[0] - diffs[1]) / np.sqrt(sum(variances))
    return float(2 * norm.sf(abs(z)))
