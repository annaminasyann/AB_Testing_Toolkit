"""Deterministic synthetic experiment: a checkout page redesign.

Every user is randomly assigned to control or treatment and observed for the
experiment period. The generator has a known ground truth so the analysis
can be checked against it:

* baseline conversion is about 4%
* the new checkout helps mobile users (+18% relative) and does almost
  nothing on desktop (+1% relative)
* revenue per buyer depends on a hidden "propensity" that also drives
  pre-experiment revenue. That correlation is what CUPED uses.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ExperimentConfig:
    n_users: int = 90_000
    days: int = 21
    base_logit: float = -4.1
    mobile_share: float = 0.62
    returning_share: float = 0.45
    lift_mobile: float = 0.18  # relative lift in conversion probability
    lift_desktop: float = 0.01
    treatment_share: float = 0.5
    seed: int = 2026


COUNTRIES = np.array(["AM", "GE", "DE", "US", "GB"])
COUNTRY_P = np.array([0.35, 0.15, 0.2, 0.18, 0.12])


def simulate_experiment(cfg: ExperimentConfig | None = None) -> pd.DataFrame:
    """Return one row per user with assignment, covariates and outcomes."""
    cfg = cfg or ExperimentConfig()
    rng = np.random.default_rng(cfg.seed)
    n = cfg.n_users

    variant = np.where(rng.random(n) < cfg.treatment_share, "treatment", "control")
    device = np.where(rng.random(n) < cfg.mobile_share, "mobile", "desktop")
    returning = rng.random(n) < cfg.returning_share
    country = rng.choice(COUNTRIES, size=n, p=COUNTRY_P)
    # Users arrive over the period, a bit more on weekends.
    day = rng.integers(0, cfg.days, size=n)
    weekend = np.isin(day % 7, [5, 6])

    # Hidden propensity to buy. Returning users are on average more engaged.
    propensity = rng.normal(0.0, 1.0, n) + 0.5 * returning

    # Pre-period revenue (30 days before the test): only some users bought.
    pre_buyer = rng.random(n) < 1 / (1 + np.exp(-(-1.0 + 1.8 * propensity)))
    pre_revenue = np.where(pre_buyer, np.exp(3.6 + 1.0 * propensity + rng.normal(0, 0.5, n)), 0.0)

    logit = cfg.base_logit + 1.3 * propensity - 0.25 * (device == "mobile") + 0.10 * weekend
    p_control = 1 / (1 + np.exp(-logit))
    lift = np.where(device == "mobile", cfg.lift_mobile, cfg.lift_desktop)
    p = np.where(variant == "treatment", np.minimum(p_control * (1 + lift), 1.0), p_control)
    converted = rng.random(n) < p

    order_value = np.exp(3.9 + 0.70 * propensity + rng.normal(0, 0.45, n))
    revenue = np.where(converted, order_value, 0.0)

    return pd.DataFrame(
        {
            "user_id": np.arange(1, n + 1),
            "variant": variant,
            "day": day,
            "device": device,
            "user_type": np.where(returning, "returning", "new"),
            "country": country,
            "pre_revenue": pre_revenue.round(2),
            "converted": converted.astype(int),
            "revenue": revenue.round(2),
        }
    )
