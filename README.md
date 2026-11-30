# A/B Testing Toolkit

I built this to have one place with the checks I want to run on every A/B test, written as small tested functions instead of a notebook I copy around. The example is a checkout page redesign for an online shop: did the new checkout increase conversion, did it change revenue per user, and did it hurt anything? Getting a p-value is the easy part. Most mistakes in experiment analysis come from somewhere else: the test is too small to detect the effect, the traffic split is broken, someone stops the test the first day it looks good, or a segment "win" is just one of ten lucky draws. Each module here covers one of those problems, and `abtest.report` runs them in order and writes a report with figures.

The data is synthetic and generated with a fixed seed, so the true effect is known (+18% relative conversion on mobile, +1% on desktop) and I can check whether the methods recover it. This is a personal portfolio project, not an analysis of any real company's experiment.

## Architecture

```mermaid
flowchart TD
    D[data.py<br/>seeded experiment simulator] --> R

    subgraph R[report.py: analysis in order]
        P1[1. power.py<br/>sample size, MDE, power curve]
        P2[2. inference.srm_check<br/>sample ratio mismatch]
        P3[3. inference.two_proportion_ztest<br/>primary metric]
        P4[4. sequential.py<br/>planned looks, peeking simulation]
        P5[5. cuped.py<br/>revenue per user with CUPED + bootstrap check]
        P6[6. guardrail: average order value]
        P7[7. segments.py<br/>Holm and BH corrections, interaction test]
        P1 --> P2 --> P3 --> P4 --> P5 --> P6 --> P7
    end

    R --> MD[reports/ab_test_report.md]
    R --> JS[reports/results.json]
    R --> FG[reports/figures/*.png]
```

## How to run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest                                  # 25 tests
python -m abtest.report --out reports   # about 10 seconds, rewrites the report and figures
```

The full report is in [`reports/ab_test_report.md`](reports/ab_test_report.md).

## What each module does

**`power.py`**. Sample size per arm for a conversion rate (unpooled normal approximation) and for a mean, power for a given sample, and the smallest detectable lift for a given sample (by bisection). I checked the sample size against statsmodels in the tests.

**`inference.py`**. Two-proportion z-test (pooled SE for the p-value, unpooled for the interval), Welch t-test with a Welch-Satterthwaite interval, a percentile bootstrap for skewed metrics, and a chi-square sample ratio mismatch check. SRM uses p < 0.001, because a false alarm only costs a look at the assignment code, while a missed one invalidates the whole test.

**`cuped.py`**. CUPED (Deng et al., 2013). Subtracts the part of the metric that a pre-experiment covariate predicts: `y - theta * (x - mean(x))` with `theta = cov(x, y) / var(x)`. The covariate is measured before assignment, so the estimate stays unbiased (there is a test for that over 200 simulated experiments) and the variance drops by about `rho^2`.

**`sequential.py`**. Simulates A/A tests to show what happens when you stop at the first p < 0.05, and computes O'Brien-Fleming style boundaries (`z_k = C * sqrt(K / k)`, with `C` calibrated by simulation) that keep the overall false positive rate at 5% with several planned looks. The simulation uses the fact that z statistics at equally spaced looks behave like a scaled random walk, so it does not need to simulate individual users and runs in a second.

**`segments.py`**. Conversion lift for every level of every segment column, with Holm and Benjamini-Hochberg adjusted p-values next to the raw ones, plus a direct interaction test for "is the effect different between these two segments".

**`plots.py`**. One function per figure, same simple style for all of them.

## Key results

From `reports/ab_test_report.md` (90,000 simulated users over 21 days):

| Check | Result |
| --- | --- |
| Plan | 39,473 users per arm to detect a 10% relative lift from 4% baseline (alpha 0.05, power 0.8) |
| Sample ratio | 44,779 vs 45,221, p = 0.14, no mismatch |
| Conversion | 4.01% to 4.34%, lift **+8.2%** (95% CI +1.7% to +14.7%), p = 0.014 |
| Planned looks | O'Brien-Fleming boundary crossed at look 2 (day 14), so stopping there would have been valid |
| Peeking, A/A, 10 looks | 19.1% false positives when stopping at first p < 0.05, 4.9% with the boundaries |
| Revenue per user | +0.38 EUR plain (CI -0.30 to +1.05), +0.50 EUR with CUPED (CI -0.11 to +1.12), not significant |
| CUPED | correlation 0.418 with pre-period revenue, 17.4% of variance removed |
| AOV guardrail | -5.83 EUR (CI -16.97 to +5.32), not significant |
| Segments | mobile +12.2% (Holm p = 0.048), desktop +2.4% (CI includes zero), interaction p = 0.20 |

My decision as written in the report: ship the redesign on the primary metric, keep watching order value after launch, and treat the mobile vs desktop gap as a lead for the next test rather than a finding, because the interaction test does not confirm it and segments were not the pre-registered hypothesis. The `user_type = new` segment is a good example of why the corrections matter: p = 0.024 before correction, 0.19 after Holm.

One honest note on how well the methods did. The true overall lift built into the simulator is about +11%, and the estimate of +8.2% is inside its confidence interval but lower. That is normal sampling noise for a test sized for a 10% effect, and it is a reminder that a significant result with a wide interval says "there is an effect", not "the effect is exactly 8.2%".

![Peeking simulation](reports/figures/peeking_false_positives.png)

![CUPED interval](reports/figures/cuped_revenue_ci.png)

![Segment lift](reports/figures/segment_lift.png)

The power curve and the day by day p-value chart are in the report.

## Design decisions

* **Functions, not a notebook.** Each method is a small function with a test, so I can reuse it on a real test by passing arrays or a DataFrame. The report is a script that calls them in the order I would follow in practice.
* **Simulated data with a known truth.** On real data you never know if the method is right. Here the tests can check that CUPED is unbiased, that the boundaries hold the error at 5%, and that the interaction test finds a difference when one exists.
* **CUPED on the secondary metric only.** Conversion was the pre-registered primary metric with a plain z-test. CUPED is applied to revenue, where variance is the real problem. In a real setup I would decide this before the test, not after seeing results.
* **Holm and BH side by side.** Holm controls the chance of any false positive and is what I would use for a ship decision. BH controls the share of false positives and is fine for picking which segments to explore next.
* **Full period numbers even though a look crossed the boundary.** Effects estimated at an early stop tend to be inflated, so the report uses all 21 days and says so.
* **Not included on purpose.** Bayesian analysis and always valid (mSPRT) p-values are both good alternatives to fixed looks, but I kept the scope to the methods I would defend in a review today.

## Project layout

```
src/abtest/
  data.py          seeded experiment simulator
  power.py         sample size, power, MDE
  inference.py     z-test, Welch t-test, bootstrap, SRM
  cuped.py         CUPED adjustment and comparison
  sequential.py    peeking simulation, O'Brien-Fleming boundaries
  segments.py      segment table, multiple testing, interaction test
  plots.py         figures
  report.py        runs everything, writes reports/
tests/             pytest suite (checked against scipy and statsmodels where possible)
reports/           ab_test_report.md, results.json, figures/
```

## License

MIT, see `LICENSE`.
