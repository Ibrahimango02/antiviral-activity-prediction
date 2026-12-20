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
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
PREDICTIONS = RESULTS / "predictions"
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


def figure_leakage_bars(agg: pd.DataFrame) -> Path:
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

    # Chance level is the positive rate, so AUPRC must be read against it
    # rather than against zero.
    ax.axhline(0.035, color="#878787", linestyle="--", linewidth=1)
    # Parked in margin kept clear to the right of the last group, since every
    # position inside the axes is covered by a bar.
    ax.text(
        2.78,
        0.045,
        "chance = 3.5%",
        fontsize=8.5,
        color="#5e5e5e",
        ha="right",
    )
    ax.set_xlim(-0.55, 2.82)

    ax.set_xticks(x)
    ax.set_xticklabels(FAMILY_ORDER)
    ax.set_ylabel("Test AUPRC")
    ax.set_ylim(0, 0.58)
    ax.set_title(
        "The same models score two to three times higher when the split leaks",
        fontsize=11.5,
        pad=12,
        loc="left",
    )
    ax.legend(frameon=False, loc="upper right", fontsize=9)
    ax.yaxis.grid(True, color="#efefef", linewidth=0.8)
    ax.set_axisbelow(True)

    fig.tight_layout()
    out = FIGURES / "auprc-by-split.svg"
    fig.savefig(out, format="svg")
    plt.close(fig)
    return out


def figure_pr_curves() -> Path | None:
    """Precision-recall on the deterministic split, the hardest setting."""
    split = "scaffold_deterministic"
    available = sorted(PREDICTIONS.glob(f"{split}__*.npz")) if PREDICTIONS.exists() else []
    if not available:
        return None

    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    seen_gin = False

    for path in available:
        stem = path.stem.split("__", 1)[1]
        data = np.load(path)
        precision, recall, _ = precision_recall_curve(data["y_true"], data["y_score"])

        if stem.startswith("gin_seed"):
            # Three seeds are drawn individually rather than averaged: the
            # spread between them is itself a finding.
            ax.plot(
                recall,
                precision,
                color=COLOURS["gin"],
                linewidth=1.2,
                alpha=0.75,
                label=LABELS["gin"] + " (3 seeds)" if not seen_gin else None,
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
        positive_rate + 0.012,
        f"chance ({positive_rate:.1%} actives)",
        fontsize=8.5,
        color="#5e5e5e",
        ha="right",
    )

    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_title(
        "Precision-recall, deterministic scaffold split",
        fontsize=11.5,
        pad=12,
        loc="left",
    )
    ax.legend(frameon=False, fontsize=9)
    ax.grid(True, color="#efefef", linewidth=0.8)
    ax.set_axisbelow(True)

    fig.tight_layout()
    out = FIGURES / "precision-recall-deterministic.svg"
    fig.savefig(out, format="svg")
    plt.close(fig)
    return out


def main() -> int:
    FIGURES.mkdir(parents=True, exist_ok=True)
    agg = collect_auprc()

    bars = figure_leakage_bars(agg)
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
