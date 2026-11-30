"""Figures for the report. One function per chart, each saves a PNG."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from abtest.power import sample_size_proportions  # noqa: E402

BLUE = "#257de0"
ORANGE = "#f47230"
INK = "#191919"
MUTED = "#666666"
REFERENCE = "#9c9c9c"
GRID = "#e6e6e6"


def _style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": GRID,
            "axes.labelcolor": MUTED,
            "axes.titlecolor": INK,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "font.size": 10,
            "legend.frameon": False,
            "legend.labelcolor": MUTED,
            "lines.linewidth": 2,
        }
    )


def _save(fig: plt.Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def power_curve(baseline: float, chosen_mde: float, path: Path) -> Path:
    """Users per arm needed for a range of relative MDEs."""
    _style()
    mdes = np.linspace(0.04, 0.30, 60)
    n = [sample_size_proportions(baseline, m) for m in mdes]
    chosen_n = sample_size_proportions(baseline, chosen_mde)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(mdes * 100, np.array(n) / 1000, color=BLUE)
    ax.scatter(
        [chosen_mde * 100],
        [chosen_n / 1000],
        s=64,
        color=BLUE,
        zorder=3,
        edgecolor="white",
        linewidth=2,
    )
    ax.annotate(
        f"{chosen_mde:.0%} lift needs {chosen_n:,} per arm",
        (chosen_mde * 100, chosen_n / 1000),
        xytext=(12, 12),
        textcoords="offset points",
        color=INK,
    )
    ax.set_yscale("log")
    ticks = [5, 10, 20, 50, 100, 200]
    ax.set_yticks(ticks, [str(t) for t in ticks])
    ax.minorticks_off()
    ax.set_xlabel("Minimum detectable effect (relative lift, %)")
    ax.set_ylabel("Users per arm (thousands, log scale)")
    ax.set_title(f"Sample size for baseline conversion {baseline:.1%}, alpha 0.05, power 0.8")
    return _save(fig, path)


def peeking_chart(
    looks: list[int], peeking_fpr: list[float], obf_fpr: list[float], alpha: float, path: Path
) -> Path:
    """False positive rate in A/A tests: daily peeking vs O'Brien-Fleming."""
    _style()
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(
        looks,
        np.array(peeking_fpr) * 100,
        color=ORANGE,
        marker="o",
        markersize=8,
        markeredgecolor="white",
        markeredgewidth=2,
        label="Stop at first p < 0.05",
    )
    ax.plot(
        looks,
        np.array(obf_fpr) * 100,
        color=BLUE,
        marker="o",
        markersize=8,
        markeredgecolor="white",
        markeredgewidth=2,
        label="O'Brien-Fleming boundaries",
    )
    ax.axhline(alpha * 100, color=REFERENCE, linestyle="--", linewidth=1)
    ax.text(looks[-1], alpha * 100 + 0.6, "planned 5%", color=MUTED, ha="right")
    ax.set_xticks(looks)
    ax.set_xlabel("Number of looks at the data")
    ax.set_ylabel("False positive rate (%)")
    ax.set_title("Peeking at an A/A test: how often a 'winner' appears by chance")
    ax.set_ylim(0, max(peeking_fpr) * 100 * 1.15)
    ax.legend(loc="upper left")
    return _save(fig, path)


def cumulative_pvalue(
    daily: pd.DataFrame, look_days: list[int], look_alpha: list[float], path: Path
) -> Path:
    """p-value of the primary metric recomputed each day on all data so far."""
    _style()
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(daily["day"], daily["p_value"], color=BLUE)
    ax.axhline(0.05, color=REFERENCE, linestyle="--", linewidth=1)
    ax.text(daily["day"].max(), 0.058, "p = 0.05", color=MUTED, ha="right")
    ax.scatter(
        look_days,
        look_alpha,
        marker="_",
        s=400,
        color=ORANGE,
        linewidth=3,
        zorder=3,
        label="O'Brien-Fleming threshold at planned looks",
    )
    ax.set_yscale("log")
    ax.set_xlabel("Day of experiment")
    ax.set_ylabel("p-value (log scale)")
    ax.set_title("Conversion p-value by day, computed on cumulative data")
    ax.legend(loc="lower right")
    return _save(fig, path)


def cuped_chart(
    raw: tuple[float, float, float], adjusted: tuple[float, float, float], path: Path
) -> Path:
    """Revenue per user difference with 95% CI, without and with CUPED."""
    _style()
    fig, ax = plt.subplots(figsize=(7, 2.8))
    labels = ["Plain t-test", "CUPED"]
    for i, (est, lo, hi) in enumerate([raw, adjusted]):
        color = BLUE if i == 0 else ORANGE
        ax.plot([lo, hi], [i, i], color=color, linewidth=2, solid_capstyle="round")
        ax.scatter([est], [i], s=64, color=color, zorder=3, edgecolor="white", linewidth=2)
        ax.text(hi, i + 0.18, f"{est:+.3f}  [{lo:+.3f}, {hi:+.3f}]", color=INK, ha="right")
    ax.axvline(0, color=REFERENCE, linestyle="--", linewidth=1)
    ax.set_yticks([0, 1], labels)
    ax.set_ylim(-0.6, 1.7)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Revenue per user, treatment minus control (EUR), 95% CI")
    ax.set_title("Same data, narrower interval with CUPED")
    return _save(fig, path)


def segment_forest(seg: pd.DataFrame, overall: tuple[float, float, float], path: Path) -> Path:
    """Relative conversion lift with 95% CI per segment level."""
    _style()
    rows = seg.sort_values(["segment", "level"]).reset_index(drop=True)
    labels = ["All users"] + [f"{r.segment}: {r.level}" for r in rows.itertuples()]
    est = [overall[0]] + list(rows["lift"])
    lo = [overall[1]] + list(rows["lift_ci_low"])
    hi = [overall[2]] + list(rows["lift_ci_high"])
    y = np.arange(len(labels))[::-1]
    fig, ax = plt.subplots(figsize=(7, 0.42 * len(labels) + 1.2))
    for yi, e, a, b, lab in zip(y, est, lo, hi, labels, strict=True):
        color = ORANGE if lab == "All users" else BLUE
        ax.plot([a * 100, b * 100], [yi, yi], color=color, solid_capstyle="round")
        ax.scatter([e * 100], [yi], s=48, color=color, zorder=3, edgecolor="white", linewidth=1.5)
    ax.axvline(0, color=REFERENCE, linestyle="--", linewidth=1)
    ax.set_yticks(y, labels)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Relative lift in conversion (%), 95% CI, not adjusted for multiple tests")
    ax.set_title("Conversion lift by segment")
    return _save(fig, path)
