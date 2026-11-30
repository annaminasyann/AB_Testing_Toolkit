# Checkout redesign: A/B test report

Synthetic data from `abtest.data.simulate_experiment` (seed 2026). The true effect is known: +18% relative conversion on mobile, +1% on desktop.

## 1. Plan (before the test)

* Primary metric: conversion rate. Baseline 4.0%, minimum detectable effect 10% relative, alpha 0.05 two sided, power 0.8.
* Required sample: **39,473 users per arm**.
* 3 planned looks (end of each week) with O'Brien-Fleming boundaries: look 1 |z| > 3.46 (p < 0.0005), look 2 |z| > 2.45 (p < 0.0143), look 3 |z| > 2.00 (p < 0.0455).
* Secondary metric: revenue per user, analysed with CUPED using revenue in the 30 days before the test.
* Guardrail: average order value among buyers.

![power curve](figures/power_curve.png)

## 2. Sample ratio check

Control 44,779, treatment 45,221 (treatment share 50.25%, planned 50%). Chi-square p = 0.1407. No sign of a sample ratio mismatch, so the results can be read.

## 3. Primary metric: conversion

| | Control | Treatment | Lift | 95% CI of lift | p-value |
| --- | --- | --- | --- | --- | --- |
| Conversion | 4.01% | 4.34% | 8.2% | 1.7% to 14.7% | 0.0139 |

With the sample we actually got, the smallest lift we could reliably detect was 9.4%.

## 4. Sequential looks and the peeking problem

| Look | Day | p-value | abs(z) | O'Brien-Fleming boundary | Crossed? |
| --- | --- | --- | --- | --- | --- |
| 1 | 7 | 0.0053 | 2.79 | 3.46 | no |
| 2 | 14 | 0.0031 | 2.96 | 2.45 | yes |
| 3 | 21 | 0.0139 | 2.46 | 2.00 | yes |

Under the plan the test could have stopped for efficacy at look 2 (day 14). The numbers in the rest of this report use all 21 days, which is the conservative reading: early stopping tends to overstate the effect size.

If someone had checked the plain p-value every day, it would first have dropped below 0.05 on day 1. In this test the effect is real, so that early call would have happened to be right, but the same habit on a test with no effect produces false winners far too often:

* A/A simulation, 10 looks, stop at first p < 0.05: false positive rate **19.1%** instead of 5%.
* Same 10 looks with O'Brien-Fleming boundaries: 4.9%.

![peeking](figures/peeking_false_positives.png)

![cumulative p-value](figures/cumulative_pvalue.png)

## 5. Secondary metric: revenue per user, with CUPED

| Method | Difference (EUR) | 95% CI | p-value |
| --- | --- | --- | --- |
| Plain Welch t-test | +0.375 | -0.301 to +1.051 | 0.2773 |
| Bootstrap (check) | +0.375 | -0.268 to +1.011 | |
| CUPED | +0.502 | -0.112 to +1.117 | 0.1093 |

Correlation between pre-period revenue and test revenue: 0.418. CUPED removed 17.4% of the variance, close to the rho squared of 0.175 that theory predicts. In sample size terms, reaching the plain test's precision with CUPED needs about 17% fewer users.

![cuped](figures/cuped_revenue_ci.png)

## 6. Guardrail: average order value

Buyers only: control 191.44 EUR, treatment 185.61 EUR, difference -5.83 (95% CI -16.97 to +5.32), p = 0.3054.

No significant change. The interval is wide though (-8.9% to 2.8% of control AOV), because only buyers count here, so a moderate drop can not be ruled out. I would keep watching AOV after launch.

## 7. Segments (exploratory)

| Segment | Level | Users | Lift | 95% CI | p | p Holm | p BH |
| --- | --- | --- | --- | --- | --- | --- | --- |
| device | desktop | 33,981 | 2.4% | -7.6% to 12.5% | 0.6341 | 1.0000 | 0.6341 |
| device | mobile | 56,019 | 12.2% | 3.6% to 20.7% | 0.0053 | 0.0481 | 0.0481 |
| user_type | new | 49,353 | 12.0% | 1.6% to 22.4% | 0.0235 | 0.1880 | 0.1058 |
| user_type | returning | 40,647 | 5.7% | -2.7% to 14.0% | 0.1824 | 0.9122 | 0.3284 |
| country | AM | 31,533 | 4.0% | -7.0% to 14.9% | 0.4761 | 1.0000 | 0.5356 |
| country | DE | 18,071 | 6.4% | -7.7% to 20.4% | 0.3737 | 1.0000 | 0.5254 |
| country | GB | 10,767 | 18.7% | -1.0% to 38.4% | 0.0633 | 0.4430 | 0.1899 |
| country | GE | 13,364 | 15.1% | -2.5% to 32.7% | 0.0930 | 0.5580 | 0.2092 |
| country | US | 16,265 | 6.4% | -8.8% to 21.6% | 0.4087 | 1.0000 | 0.5254 |

Interaction test, is the effect on mobile different from desktop: p = 0.1972.

![segments](figures/segment_lift.png)

## 8. Decision

* Ship the redesign. Conversion went up 8.2% (95% CI 1.7% to 14.7%), and the primary metric was the one decided on before the test.
* Revenue per user changed by +0.50 EUR with CUPED, not significant. The test was sized for conversion, not revenue, so this is expected and is not a reason to block the launch.
* Order value guardrail: no significant change. The interval is wide though (-8.9% to 2.8% of control AOV), because only buyers count here, so a moderate drop can not be ruled out. I would keep watching AOV after launch.
* Mobile shows a 12.2% lift and desktop 2.4% (CI includes zero). But the interaction test (p = 0.1972) does not confirm that the two effects differ, so the gap could still be noise. Segments were not pre-registered, so I treat this as a lead for the next test, not as a finding.
* user_type = new: significant before correction, not after Holm. This is the trap the correction is there for.
* For future revenue tests, CUPED on pre-period revenue cut variance by 17.4% at no cost, so it should be the default.
