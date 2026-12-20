"""Metrics for a heavily imbalanced ranking problem.

Accuracy is deliberately absent from the headline. With 3.5% positives, a
model that predicts "inactive" for every molecule scores 96.5% accuracy while
being useless. The metrics here all evaluate the *ranking* the model produces,
which is what a screening campaign actually consumes: you take the top N
compounds off the list and send them to the lab.

  AUROC  probability that a randomly chosen active is ranked above a randomly
         chosen inactive. Baseline 0.5 regardless of class balance. Easy to
         read, but on heavy imbalance it is dominated by the many inactives
         and can look respectable while the top of the ranking is poor.

  AUPRC  area under the precision-recall curve (average precision). Baseline
         equals the positive rate, so ~0.035 here. Far more sensitive to what
         happens at the top of the ranking, which is why it is the headline
         metric for this project.

  EF     enrichment factor at k%: how many times more actives appear in the
         top k% of the ranking than chance would give. This is the metric a
         screening chemist actually cares about -- "if I test the top 1%, how
         much better than random am I doing?" -- and it makes the result
         legible to a domain audience.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def enrichment_factor(y_true: np.ndarray, y_score: np.ndarray, fraction: float = 0.01) -> float:
    """Enrichment in the top `fraction` of the ranking, relative to chance.

    EF = (actives found in top k%) / (actives expected in top k% by chance).
    An EF of 10 at 1% means testing the top 1% of the list finds ten times as
    many actives as testing 1% at random.
    """
    n = len(y_true)
    k = max(1, int(round(fraction * n)))
    order = np.argsort(-np.asarray(y_score, dtype=float), kind="stable")
    hits_in_top_k = float(np.asarray(y_true)[order[:k]].sum())
    expected = float(np.asarray(y_true).sum()) * k / n
    if expected == 0:
        return float("nan")
    return hits_in_top_k / expected


def evaluate_scores(y_true: np.ndarray, y_score: np.ndarray) -> dict[str, float]:
    """All reported metrics for one set of predictions."""
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score, dtype=float)
    if y_true.sum() == 0 or y_true.sum() == len(y_true):
        raise ValueError("cannot score a split containing only one class")
    prevalence = float(y_true.mean())
    auprc = float(average_precision_score(y_true, y_score))
    return {
        "auroc": float(roc_auc_score(y_true, y_score)),
        "auprc": auprc,
        # AUPRC divided by its own chance baseline, so values are comparable
        # across splits whose positive rates differ (they do here: 2.2% to 4.8%).
        "auprc_over_baseline": auprc / prevalence,
        "ef_1pct": enrichment_factor(y_true, y_score, 0.01),
        "ef_5pct": enrichment_factor(y_true, y_score, 0.05),
        "n": int(len(y_true)),
        "n_positive": int(y_true.sum()),
        "positive_rate": prevalence,
    }


def bootstrap_ci(
    y_true: np.ndarray,
    y_score: np.ndarray,
    metric: str = "auprc",
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float]:
    """Percentile bootstrap interval for one metric on one test set.

    This answers a different question from the across-seed standard deviation.
    The bootstrap says "how precisely is this metric pinned down by *these*
    test molecules" -- it is driven by the 91 positives in the deterministic
    test set. The across-seed std says "how much does the answer move when a
    different slice of chemistry is held out". Both are reported, because a
    narrow bootstrap interval alongside a wide seed-to-seed spread is itself
    the finding: the uncertainty is in the choice of test chemistry, not in
    the size of the test set.
    """
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score, dtype=float)
    rng = np.random.default_rng(seed)
    n = len(y_true)
    values = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        if y_true[idx].sum() == 0:
            continue
        values.append(evaluate_scores(y_true[idx], y_score[idx])[metric])
    if not values:
        return (float("nan"), float("nan"))
    lower = float(np.percentile(values, 100 * alpha / 2))
    upper = float(np.percentile(values, 100 * (1 - alpha / 2)))
    return lower, upper


def summarise_runs(rows: list[dict], group_keys: tuple[str, ...]) -> "object":
    """Mean +/- std of each metric across seeds, for the results table."""
    import pandas as pd

    frame = pd.DataFrame(rows)
    metrics = ["auroc", "auprc", "auprc_over_baseline", "ef_1pct", "ef_5pct"]
    grouped = frame.groupby(list(group_keys))[metrics].agg(["mean", "std", "count"])
    grouped.columns = ["_".join(c) for c in grouped.columns]
    return grouped.reset_index()
