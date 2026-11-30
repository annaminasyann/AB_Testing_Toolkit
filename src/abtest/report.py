"""Run the full analysis of the synthetic checkout experiment and write the report.

    python -m abtest.report --out reports

Produces reports/ab_test_report.md, reports/results.json and the PNG
figures in reports/figures. Everything is seeded, so the numbers are the
same on every run.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from abtest import plots
from abtest.cuped import compare_with_cuped
from abtest.data import ExperimentConfig, simulate_experiment
from abtest.inference import (
    TestResult,
    bootstrap_diff_ci,
    srm_check,
    two_proportion_ztest,
    welch_ttest,
)
from abtest.power import mde_for_sample_size, sample_size_proportions
from abtest.segments import interaction_test, segment_conversion
from abtest.sequential import (
    obrien_fleming_boundaries,
    peeking_false_positive_rate,
    sequential_false_positive_rate,
)

ALPHA = 0.05
PLANNED_BASELINE = 0.04
PLANNED_MDE = 0.10
PLANNED_LOOKS = 3  # end of week 1, 2 and 3
SEGMENTS = ["device", "user_type", "country"]


@dataclass
class Plan:
    baseline: float
    mde_relative: float
    n_per_arm: int
    looks: int
    obf_z: list[float]
    obf_alpha: list[float]


def make_plan() -> Plan:
    """Design numbers, worked out before looking at experiment outcomes."""
    n = sample_size_proportions(PLANNED_BASELINE, PLANNED_MDE, ALPHA, 0.8)
    bounds = obrien_fleming_boundaries(PLANNED_LOOKS, ALPHA)
    return Plan(
        baseline=PLANNED_BASELINE,
        mde_relative=PLANNED_MDE,
        n_per_arm=n,
        looks=PLANNED_LOOKS,
        obf_z=[round(float(z), 3) for z in bounds.z_crit],
        obf_alpha=[float(a) for a in bounds.nominal_alpha],
    )


def conversion_test(df: pd.DataFrame) -> TestResult:
    c = df[df["variant"] == "control"]["converted"]
    t = df[df["variant"] == "treatment"]["converted"]
    return two_proportion_ztest(int(c.sum()), len(c), int(t.sum()), len(t), ALPHA)


def daily_pvalues(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for day in range(int(df["day"].max()) + 1):
        res = conversion_test(df[df["day"] <= day])
        rows.append({"day": day + 1, "p_value": res.p_value, "lift": res.lift})
    return pd.DataFrame(rows)


def run(out_dir: Path) -> dict:
    cfg = ExperimentConfig()
    df = simulate_experiment(cfg)
    fig_dir = out_dir / "figures"

    plan = make_plan()

    # 1. Health check before reading any metric.
    counts = df["variant"].value_counts()
    srm = srm_check(int(counts["control"]), int(counts["treatment"]), cfg.treatment_share)

    # 2. Primary metric: conversion.
    conv = conversion_test(df)
    achieved_mde = mde_for_sample_size(conv.control, int(counts.min()), ALPHA, 0.8)

    # 3. Sequential view with the planned weekly looks.
    daily = daily_pvalues(df)
    look_days = [7 * k for k in range(1, PLANNED_LOOKS + 1)]
    look_results = []
    for k, day in enumerate(look_days):
        res = conversion_test(df[df["day"] < day])
        z = abs(res.diff) / ((res.ci_high - res.ci_low) / (2 * 1.959964))
        look_results.append(
            {
                "look": k + 1,
                "day": day,
                "p_value": res.p_value,
                "z": float(z),
                "z_boundary": plan.obf_z[k],
                "stop": bool(z > plan.obf_z[k]),
            }
        )
    first_naive_win = daily[daily["p_value"] < ALPHA]["day"]
    first_naive_win_day = int(first_naive_win.iloc[0]) if len(first_naive_win) else None

    # 4. Peeking simulation on A/A tests.
    looks_grid = [1, 2, 3, 5, 7, 10, 14, 21]
    peek_fpr = [peeking_false_positive_rate(k, ALPHA, seed=10 + k) for k in looks_grid]
    obf_fpr = [
        sequential_false_positive_rate(obrien_fleming_boundaries(k, ALPHA, seed=100 + k), seed=k)
        for k in looks_grid
    ]

    # 5. Secondary metric: revenue per user, plain and CUPED.
    is_t = (df["variant"] == "treatment").to_numpy()
    revenue = df["revenue"].to_numpy()
    cuped = compare_with_cuped(revenue, df["pre_revenue"].to_numpy(), is_t, "revenue_per_user")
    boot_low, boot_high = bootstrap_diff_ci(revenue[~is_t], revenue[is_t], n_boot=2000, seed=7)

    # 6. Segments (exploratory) and the interaction that matters.
    seg = segment_conversion(df, SEGMENTS)
    p_interaction = interaction_test(df, "device", "mobile", "desktop")

    # Guardrail: average order value among buyers should not drop.
    buyers = df[df["converted"] == 1]
    aov = welch_ttest(
        buyers[buyers["variant"] == "control"]["revenue"],
        buyers[buyers["variant"] == "treatment"]["revenue"],
        metric="aov",
    )

    figures = {
        "power": plots.power_curve(PLANNED_BASELINE, PLANNED_MDE, fig_dir / "power_curve.png"),
        "peeking": plots.peeking_chart(
            looks_grid, peek_fpr, obf_fpr, ALPHA, fig_dir / "peeking_false_positives.png"
        ),
        "pvalue": plots.cumulative_pvalue(
            daily, look_days, plan.obf_alpha, fig_dir / "cumulative_pvalue.png"
        ),
        "cuped": plots.cuped_chart(
            (cuped.raw.diff, cuped.raw.ci_low, cuped.raw.ci_high),
            (cuped.adjusted.diff, cuped.adjusted.ci_low, cuped.adjusted.ci_high),
            fig_dir / "cuped_revenue_ci.png",
        ),
        "segments": plots.segment_forest(
            seg, (conv.lift, *conv.lift_ci), fig_dir / "segment_lift.png"
        ),
    }

    results = {
        "n_users": len(df),
        "plan": asdict(plan),
        "srm": {**asdict(srm), "has_mismatch": srm.has_mismatch},
        "conversion": {**asdict(conv), "lift": conv.lift, "lift_ci": list(conv.lift_ci)},
        "achieved_mde": achieved_mde,
        "looks": look_results,
        "first_naive_win_day": first_naive_win_day,
        "naive_p_below_alpha_days": int((daily["p_value"] < ALPHA).sum()),
        "peeking": {"looks": looks_grid, "naive_fpr": peek_fpr, "obf_fpr": obf_fpr},
        "revenue_raw": asdict(cuped.raw),
        "revenue_cuped": asdict(cuped.adjusted),
        "revenue_bootstrap_ci": [boot_low, boot_high],
        "cuped_theta": cuped.theta,
        "cuped_correlation": cuped.correlation,
        "cuped_variance_reduction": cuped.variance_reduction,
        "aov": asdict(aov),
        "segments": seg.to_dict(orient="records"),
        "p_interaction_device": p_interaction,
        "figures": {k: str(v.relative_to(out_dir)) for k, v in figures.items()},
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results.json").write_text(
        json.dumps(results, indent=2, default=_json_default), encoding="utf-8"
    )
    (out_dir / "ab_test_report.md").write_text(render_markdown(results), encoding="utf-8")
    return results


def _json_default(value: object) -> object:
    if isinstance(value, np.integer | np.floating):
        return value.item()
    if isinstance(value, np.bool_):
        return bool(value)
    raise TypeError(f"not serialisable: {type(value)}")


def _pct(x: float, digits: int = 1) -> str:
    return f"{x * 100:.{digits}f}%"


def _p(x: float) -> str:
    return "< 0.0001" if x < 1e-4 else f"{x:.4f}"


def render_markdown(r: dict) -> str:
    """Report text. The wording is fixed, the numbers come from the analysis."""
    plan, conv, srm = r["plan"], r["conversion"], r["srm"]
    raw, adj = r["revenue_raw"], r["revenue_cuped"]
    seg = pd.DataFrame(r["segments"])
    lines = [
        "# Checkout redesign: A/B test report",
        "",
        "Synthetic data from `abtest.data.simulate_experiment` (seed 2026). "
        "The true effect is known: +18% relative conversion on mobile, +1% on desktop.",
        "",
        "## 1. Plan (before the test)",
        "",
        f"* Primary metric: conversion rate. Baseline {_pct(plan['baseline'])}, "
        f"minimum detectable effect {_pct(plan['mde_relative'], 0)} relative, "
        "alpha 0.05 two sided, power 0.8.",
        f"* Required sample: **{plan['n_per_arm']:,} users per arm**.",
        f"* {plan['looks']} planned looks (end of each week) with O'Brien-Fleming boundaries: "
        + ", ".join(
            f"look {i + 1} |z| > {z:.2f} (p < {a:.4f})"
            for i, (z, a) in enumerate(zip(plan["obf_z"], plan["obf_alpha"], strict=True))
        )
        + ".",
        "* Secondary metric: revenue per user, analysed with CUPED using revenue in the "
        "30 days before the test.",
        "* Guardrail: average order value among buyers.",
        "",
        "![power curve](figures/power_curve.png)",
        "",
        "## 2. Sample ratio check",
        "",
        f"Control {srm['n_control']:,}, treatment {srm['n_treatment']:,} "
        f"(treatment share {_pct(srm['observed_share'], 2)}, planned "
        f"{_pct(srm['expected_share'], 0)}). Chi-square p = {_p(srm['p_value'])}. "
        + (
            "**Mismatch: stop and find the assignment bug before reading results.**"
            if srm["has_mismatch"]
            else "No sign of a sample ratio mismatch, so the results can be read."
        ),
        "",
        "## 3. Primary metric: conversion",
        "",
        "| | Control | Treatment | Lift | 95% CI of lift | p-value |",
        "| --- | --- | --- | --- | --- | --- |",
        f"| Conversion | {_pct(conv['control'], 2)} | {_pct(conv['treatment'], 2)} | "
        f"{_pct(conv['lift'])} | {_pct(conv['lift_ci'][0])} to {_pct(conv['lift_ci'][1])} | "
        f"{_p(conv['p_value'])} |",
        "",
        f"With the sample we actually got, the smallest lift we could reliably detect was "
        f"{_pct(r['achieved_mde'])}.",
        "",
        "## 4. Sequential looks and the peeking problem",
        "",
        "| Look | Day | p-value | abs(z) | O'Brien-Fleming boundary | Crossed? |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for look in r["looks"]:
        lines.append(
            f"| {look['look']} | {look['day']} | {_p(look['p_value'])} | {look['z']:.2f} | "
            f"{look['z_boundary']:.2f} | {'yes' if look['stop'] else 'no'} |"
        )
    stop_look = next((lk for lk in r["looks"] if lk["stop"]), None)
    if stop_look:
        lines += [
            "",
            f"Under the plan the test could have stopped for efficacy at look "
            f"{stop_look['look']} (day {stop_look['day']}). The numbers in the rest of this "
            "report use all 21 days, which is the conservative reading: early stopping "
            "tends to overstate the effect size.",
        ]
    pk = r["peeking"]
    naive_10 = pk["naive_fpr"][pk["looks"].index(10)]
    obf_10 = pk["obf_fpr"][pk["looks"].index(10)]
    first = r["first_naive_win_day"]
    lines += [
        "",
        (
            f"If someone had checked the plain p-value every day, it would first have dropped "
            f"below 0.05 on day {first}. In this test the effect is real, so that early call "
            "would have happened to be right, but the same habit on a test with no effect "
            "produces false winners far too often:"
            if first
            else "The daily p-value never dropped below 0.05."
        ),
        "",
        f"* A/A simulation, 10 looks, stop at first p < 0.05: false positive rate "
        f"**{_pct(naive_10)}** instead of 5%.",
        f"* Same 10 looks with O'Brien-Fleming boundaries: {_pct(obf_10)}.",
        "",
        "![peeking](figures/peeking_false_positives.png)",
        "",
        "![cumulative p-value](figures/cumulative_pvalue.png)",
        "",
        "## 5. Secondary metric: revenue per user, with CUPED",
        "",
        "| Method | Difference (EUR) | 95% CI | p-value |",
        "| --- | --- | --- | --- |",
        f"| Plain Welch t-test | {raw['diff']:+.3f} | {raw['ci_low']:+.3f} to "
        f"{raw['ci_high']:+.3f} | {_p(raw['p_value'])} |",
        f"| Bootstrap (check) | {raw['diff']:+.3f} | {r['revenue_bootstrap_ci'][0]:+.3f} to "
        f"{r['revenue_bootstrap_ci'][1]:+.3f} | |",
        f"| CUPED | {adj['diff']:+.3f} | {adj['ci_low']:+.3f} to {adj['ci_high']:+.3f} | "
        f"{_p(adj['p_value'])} |",
        "",
        f"Correlation between pre-period revenue and test revenue: "
        f"{r['cuped_correlation']:.3f}. CUPED removed {_pct(r['cuped_variance_reduction'])} "
        f"of the variance, close to the rho squared of {r['cuped_correlation'] ** 2:.3f} "
        "that theory predicts. In sample size terms, reaching the plain test's precision "
        f"with CUPED needs about {_pct(r['cuped_variance_reduction'], 0)} fewer users.",
        "",
        "![cuped](figures/cuped_revenue_ci.png)",
        "",
        "## 6. Guardrail: average order value",
        "",
        f"Buyers only: control {r['aov']['control']:.2f} EUR, treatment "
        f"{r['aov']['treatment']:.2f} EUR, difference {r['aov']['diff']:+.2f} "
        f"(95% CI {r['aov']['ci_low']:+.2f} to {r['aov']['ci_high']:+.2f}), "
        f"p = {_p(r['aov']['p_value'])}.",
        "",
        guardrail_text(r["aov"]),
        "",
        "## 7. Segments (exploratory)",
        "",
        "| Segment | Level | Users | Lift | 95% CI | p | p Holm | p BH |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in seg.itertuples():
        lines.append(
            f"| {row.segment} | {row.level} | {row.n_control + row.n_treatment:,} | "
            f"{_pct(row.lift)} | {_pct(row.lift_ci_low)} to {_pct(row.lift_ci_high)} | "
            f"{_p(row.p_value)} | {_p(row.p_holm)} | {_p(row.p_bh)} |"
        )
    lines += [
        "",
        f"Interaction test, is the effect on mobile different from desktop: "
        f"p = {_p(r['p_interaction_device'])}.",
        "",
        "![segments](figures/segment_lift.png)",
        "",
        "## 8. Decision",
        "",
    ]
    lines += decision_text(r, seg)
    return "\n".join(lines) + "\n"


def guardrail_text(aov: dict) -> str:
    """Plain language reading of the AOV guardrail."""
    low_pct = aov["ci_low"] / aov["control"]
    high_pct = aov["ci_high"] / aov["control"]
    if aov["p_value"] < ALPHA and aov["diff"] < 0:
        return (
            f"Order value dropped significantly ({_pct(low_pct)} to {_pct(high_pct)}). "
            "This has to be weighed against the conversion gain before shipping."
        )
    return (
        f"No significant change. The interval is wide though ({_pct(low_pct)} to "
        f"{_pct(high_pct)} of control AOV), because only buyers count here, so a "
        "moderate drop can not be ruled out. I would keep watching AOV after launch."
    )


def decision_text(r: dict, seg: pd.DataFrame) -> list[str]:
    """Decision bullets. Each one follows from a number above, not from the true effect."""
    if r["srm"]["has_mismatch"]:
        return ["No decision: the sample ratio check failed."]
    conv, adj = r["conversion"], r["revenue_cuped"]
    mobile = seg[(seg["segment"] == "device") & (seg["level"] == "mobile")].iloc[0]
    desktop = seg[(seg["segment"] == "device") & (seg["level"] == "desktop")].iloc[0]
    out = []
    if conv["p_value"] < ALPHA and conv["lift_ci"][0] > 0:
        out.append(
            f"* Ship the redesign. Conversion went up {_pct(conv['lift'])} "
            f"(95% CI {_pct(conv['lift_ci'][0])} to {_pct(conv['lift_ci'][1])}), and the "
            "primary metric was the one decided on before the test."
        )
    else:
        out.append("* Do not ship on this evidence: the primary metric did not improve.")
    if adj["p_value"] >= ALPHA:
        out.append(
            f"* Revenue per user changed by {adj['diff']:+.2f} EUR with CUPED, not "
            "significant. The test was sized for conversion, not revenue, so this is "
            "expected and is not a reason to block the launch."
        )
    guard = guardrail_text(r["aov"])
    out.append(f"* Order value guardrail: {guard[0].lower()}{guard[1:]}")
    p_int = r["p_interaction_device"]
    if p_int < ALPHA:
        device_line = (
            f"The interaction test (p = {_p(p_int)}) says the mobile and desktop effects "
            "really differ."
        )
    else:
        device_line = (
            f"But the interaction test (p = {_p(p_int)}) does not confirm that the two "
            "effects differ, so the gap could still be noise."
        )
    out.append(
        f"* Mobile shows a {_pct(mobile['lift'])} lift and desktop {_pct(desktop['lift'])} "
        f"(CI includes zero). {device_line} Segments were not pre-registered, so I treat "
        "this as a lead for the next test, not as a finding."
    )
    fragile = seg[(seg["p_value"] < ALPHA) & (seg["p_holm"] >= ALPHA)]
    if len(fragile):
        names = ", ".join(f"{row.segment} = {row.level}" for row in fragile.itertuples())
        out.append(
            f"* {names}: significant before correction, not after Holm. This is the "
            "trap the correction is there for."
        )
    out.append(
        f"* For future revenue tests, CUPED on pre-period revenue cut variance by "
        f"{_pct(r['cuped_variance_reduction'])} at no cost, so it should be the default."
    )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path("reports"))
    args = parser.parse_args()
    results = run(args.out)
    conv = results["conversion"]
    print(
        f"conversion lift {conv['lift']:.2%} (p={conv['p_value']:.4g}), "
        f"CUPED variance reduction {results['cuped_variance_reduction']:.1%}"
    )
    print(f"report written to {args.out / 'ab_test_report.md'}")


if __name__ == "__main__":
    main()
