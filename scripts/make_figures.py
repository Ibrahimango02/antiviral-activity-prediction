"""Build the two result figures for the report.

Both are written to docs/figures/ as SVG so they stay sharp in the README and
can be regenerated from results/ without retraining.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
PREDICTIONS = RESULTS / "predictions"
# Only unweighted runs feed the figures; the stage 4 ablation lives in its
# own prefixes and is reported as a table, not a curve.
UNWEIGHTED = ("baseline", "gnn_det", "gnn_rand", "gnn_randomctl")
FIGURES = ROOT / "docs" / "figures"

# One colour per model, held constant across both figures so a reader who
# learns the mapping in one keeps it in the other.
COLOURS = {
    "random_forest": "#1f6f8b",
    "logistic_regression": "#c77400",
    "gin": "#6b4ca8",
}
LABELS = {
    "random_forest": "Random forest",
    "logistic_regression": "Logistic regression",
    "gin": "GIN",
}

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Segoe UI", "DejaVu Sans"],
        "font.size": 10,
        "axes.edgecolor": "#878787",
        "axes.labelcolor": "#2c2c2c",
        "text.color": "#2c2c2c",
        "xtick.color": "#5e5e5e",
        "ytick.color": "#5e5e5e",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
    }
)


def split_family(name: str) -> str:
    if name.startswith("random_"):
        return "Random\n(leakage control)"
    if name.startswith("scaffold_random"):
        return "Scaffold,\nseeded (3)"
    return "Scaffold,\ndeterministic"


FAMILY_ORDER = [
    "Random\n(leakage control)",
    "Scaffold,\nseeded (3)",
    "Scaffold,\ndeterministic",
]


def collect_auprc() -> pd.DataFrame:
    """One row per (model, split family) with mean and std of test AUPRC."""
    frames = []

    baseline = pd.read_csv(RESULTS / "baseline_runs.csv")
    frames.append(baseline[["split_name", "model", "auprc"]])

    for path, model in [
        ("gnn_det_runs.csv", "gin"),
        ("gnn_rand_runs.csv", "gin"),
        ("gnn_randomctl_runs.csv", "gin"),
    ]:
        f = RESULTS / path
        if f.exists():
            df = pd.read_csv(f)
            frames.append(df[["split_name", "auprc"]].assign(model=model))

    runs = pd.concat(frames, ignore_index=True)
    runs["family"] = runs["split_name"].map(split_family)
    agg = (
        runs.groupby(["model", "family"])["auprc"]
        .agg(["mean", "std", "count"])
        .reset_index()
    )
    agg["std"] = agg["std"].fillna(0.0)
    return agg


def chance_by_family() -> dict[str, float]:
    """Mean test positive rate per protocol: the AUPRC a random ranker scores.

    Taken from the saved predictions rather than from the split files, so the
    chance level is computed over exactly the test sets the bars summarise. A
    split that exists on disk but was never scored must not move the line.
    """
    rates: dict[str, list[float]] = {f: [] for f in FAMILY_ORDER}
    seen: set[str] = set()
    for path in sorted(p for d in UNWEIGHTED for p in (PREDICTIONS / d).glob("*.npz")):
        split_name = path.stem.split("__", 1)[0]
        if split_name in seen:
            continue
        seen.add(split_name)
        rates[split_family(split_name)].append(
            float(np.load(path)["y_true"].mean())
        )
    return {f: float(np.mean(v)) for f, v in rates.items() if v}


def figure_leakage_bars(agg: pd.DataFrame, chance_levels: dict[str, float]) -> Path:
    """AUPRC by split family: the cost of removing structural leakage."""
    models = ["random_forest", "logistic_regression", "gin"]
    width = 0.26
    x = np.arange(len(FAMILY_ORDER))

    fig, ax = plt.subplots(figsize=(7.6, 4.3))

    for i, model in enumerate(models):
        means, errs = [], []
        for family in FAMILY_ORDER:
            row = agg[(agg.model == model) & (agg.family == family)]
            means.append(float(row["mean"].iloc[0]) if len(row) else np.nan)
            # A single run has no spread to draw; np.nan leaves the bar bare.
            errs.append(
                float(row["std"].iloc[0])
                if len(row) and int(row["count"].iloc[0]) > 1
                else 0.0
            )
        offset = (i - 1) * width
        bars = ax.bar(
            x + offset,
            means,
            width,
            label=LABELS[model],
            color=COLOURS[model],
            edgecolor="white",
            linewidth=0.8,
        )
        ax.errorbar(
            x + offset,
            means,
            yerr=errs,
            fmt="none",
            ecolor="#2c2c2c",
            elinewidth=1.1,
            capsize=3.5,
        )
        for bar, mean, err in zip(bars, means, errs):
            if not np.isnan(mean):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    # Clear the error-bar cap, not just the bar top.
                    mean + err + 0.016,
                    f"{mean:.3f}",
                    ha="center",
                    va="bottom",
                    fontsize=8.5,
                    color="#2c2c2c",
                )

    # Chance AUPRC is the positive rate of the test set being scored, and the
    # three protocols hold out test sets with different positive rates (2.2%
    # to 4.8%). A single line across all three would be wrong for at least two
    # of them, and would flatter the deterministic bars most, so each group
    # gets its own marker.
    for i, family in enumerate(FAMILY_ORDER):
        level = chance_levels[family]
        ax.plot(
            [i - 0.45, i + 0.45],
            [level, level],
            color="#878787",
            linestyle="--",
            linewidth=1,
        )
        # Parked in the gap between groups: every position over a group is
        # covered by a bar.
        ax.text(
            i + 0.52,
            level,
            f"{level:.1%}",
            fontsize=8,
            color="#5e5e5e",
            ha="center",
            va="center",
        )
    ax.set_xlim(-0.55, 2.6)

    ax.set_xticks(x)
    ax.set_xticklabels(FAMILY_ORDER)
    ax.set_ylabel("Test AUPRC")
    ax.set_ylim(0, 0.58)
    ax.set_title(
        "Every model scores about three times higher when the split leaks",
        fontsize=11.5,
        pad=12,
        loc="left",
    )
    handles, labels = ax.get_legend_handles_labels()
    handles.append(Line2D([0], [0], color="#878787", linestyle="--", linewidth=1))
    labels.append("Chance (test positive rate)")
    ax.legend(handles, labels, frameon=False, loc="upper right", fontsize=9)
    ax.yaxis.grid(True, color="#efefef", linewidth=0.8)
    ax.set_axisbelow(True)

    fig.tight_layout()
    out = FIGURES / "auprc-by-split.svg"
    fig.savefig(out, format="svg")
    plt.close(fig)
    return out


def _draw_pr_panel(ax, split: str, title: str) -> bool:
    """One precision-recall panel. Returns False if predictions are missing."""
    available = (
        [p for d in UNWEIGHTED for p in sorted((PREDICTIONS / d).glob(f"{split}__*.npz"))]
    )
    if not available:
        return False

    seen_gin = False
    for path in available:
        stem = path.stem.split("__", 1)[1]
        data = np.load(path)
        precision, recall, _ = precision_recall_curve(data["y_true"], data["y_score"])

        if stem.startswith("gin_seed"):
            # Seeds are drawn individually rather than averaged: the spread
            # between them is itself a finding, and averaging precision at
            # fixed recall distorts the shape of a PR curve.
            ax.plot(
                recall,
                precision,
                color=COLOURS["gin"],
                linewidth=1.2,
                alpha=0.75,
                label=None if seen_gin else LABELS["gin"],
            )
            seen_gin = True
        elif stem in COLOURS:
            ax.plot(
                recall,
                precision,
                color=COLOURS[stem],
                linewidth=2.0,
                label=LABELS[stem],
            )

    positive_rate = float(np.load(available[0])["y_true"].mean())
    ax.axhline(positive_rate, color="#878787", linestyle="--", linewidth=1)
    ax.text(
        0.98,
        positive_rate + 0.015,
        f"chance {positive_rate:.1%}",
        fontsize=8,
        color="#5e5e5e",
        ha="right",
    )

    ax.set_xlabel("Recall")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_title(title, fontsize=10.5, pad=8, loc="left")
    ax.grid(True, color="#efefef", linewidth=0.8)
    ax.set_axisbelow(True)
    return True


def figure_pr_curves() -> Path | None:
    """Both scaffold protocols side by side.

    The deterministic split alone would show the models only under the
    protocol whose fill order the log criticises, and only at their worst. The
    seeded panel is the same comparison without that flaw.
    """
    panels = [
        ("scaffold_deterministic", "Deterministic scaffold split (GIN: 3 seeds)"),
        ("scaffold_random_seed0", "Seeded scaffold split, seed 0"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.6), sharey=True)

    drawn = [
        _draw_pr_panel(ax, split, title)
        for ax, (split, title) in zip(axes, panels)
    ]
    if not any(drawn):
        plt.close(fig)
        return None

    axes[0].set_ylabel("Precision")
    axes[0].legend(frameon=False, fontsize=9)
    fig.suptitle(
        "Precision falls away quickly: these models pick shortlists, not complete sets",
        fontsize=11.5,
        x=0.012,
        ha="left",
    )

    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out = FIGURES / "precision-recall.svg"
    fig.savefig(out, format="svg")
    plt.close(fig)
    return out


def main() -> int:
    FIGURES.mkdir(parents=True, exist_ok=True)
    agg = collect_auprc()

    bars = figure_leakage_bars(agg, chance_by_family())
    print(f"wrote {bars.relative_to(ROOT)}")

    curves = figure_pr_curves()
    if curves is None:
        print(
            "skipped precision-recall curves: no saved predictions in "
            f"{PREDICTIONS.relative_to(ROOT)}. Re-run the training scripts, "
            "which now save test scores."
        )
    else:
        print(f"wrote {curves.relative_to(ROOT)}")

    print()
    print(agg.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
