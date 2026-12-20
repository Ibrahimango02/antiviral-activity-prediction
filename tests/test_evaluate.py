"""Tests for the evaluation metrics.

Several of these encode the imbalance facts the README relies on, so a
mistaken claim about a baseline value would fail here rather than in the
write-up.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.evaluate import bootstrap_ci, enrichment_factor, evaluate_scores


@pytest.fixture
def imbalanced():
    """1000 molecules, 35 active -- roughly this dataset's balance."""
    rng = np.random.default_rng(0)
    y = np.zeros(1000, dtype=int)
    y[:35] = 1
    rng.shuffle(y)
    return y


def test_perfect_ranking_scores_one(imbalanced):
    scores = imbalanced.astype(float)
    metrics = evaluate_scores(imbalanced, scores)
    assert metrics["auroc"] == pytest.approx(1.0)
    assert metrics["auprc"] == pytest.approx(1.0)


def test_random_ranking_matches_the_chance_baselines(imbalanced):
    """AUROC chance is 0.5; AUPRC chance is the positive rate, not 0.5.

    This is the single most common misreading of AUPRC, and the number the
    README quotes, so it is worth pinning down in a test.
    """
    rng = np.random.default_rng(1)
    scores = rng.random(len(imbalanced))
    metrics = evaluate_scores(imbalanced, scores)
    assert metrics["auroc"] == pytest.approx(0.5, abs=0.08)
    assert metrics["auprc"] == pytest.approx(imbalanced.mean(), abs=0.03)
    assert metrics["auprc_over_baseline"] == pytest.approx(1.0, abs=0.8)


def test_inverted_ranking_is_worse_than_chance(imbalanced):
    scores = 1.0 - imbalanced.astype(float)
    assert evaluate_scores(imbalanced, scores)["auroc"] == pytest.approx(0.0)


def test_constant_prediction_gives_chance_auroc(imbalanced):
    """The 'predict inactive for everything' model: 96.5% accurate, AUROC 0.5.

    Encodes why accuracy is excluded from the headline metrics.
    """
    scores = np.full(len(imbalanced), 0.03)
    metrics = evaluate_scores(imbalanced, scores)
    assert metrics["auroc"] == pytest.approx(0.5)
    accuracy = (imbalanced == 0).mean()
    assert accuracy > 0.96


def test_enrichment_factor_of_perfect_ranking(imbalanced):
    """Top 5% contains 50 slots and only 35 actives, so a perfect ranking
    puts every active inside it: EF = 1 / 0.05 = 20."""
    scores = imbalanced.astype(float)
    assert enrichment_factor(imbalanced, scores, 0.05) == pytest.approx(20.0, rel=0.05)


def test_enrichment_factor_of_random_ranking_is_about_one(imbalanced):
    rng = np.random.default_rng(2)
    values = [
        enrichment_factor(imbalanced, rng.random(len(imbalanced)), 0.05) for _ in range(40)
    ]
    assert np.mean(values) == pytest.approx(1.0, abs=0.3)


def test_single_class_split_is_rejected():
    """Scoring a split with no positives is meaningless, so it must fail loudly."""
    with pytest.raises(ValueError):
        evaluate_scores(np.zeros(50, dtype=int), np.random.default_rng(0).random(50))


def test_bootstrap_interval_brackets_the_point_estimate(imbalanced):
    rng = np.random.default_rng(3)
    scores = 0.3 * imbalanced + rng.random(len(imbalanced))
    point = evaluate_scores(imbalanced, scores)["auprc"]
    low, high = bootstrap_ci(imbalanced, scores, metric="auprc", n_boot=300, seed=0)
    assert low <= point <= high
    assert high > low


def test_bootstrap_is_reproducible(imbalanced):
    rng = np.random.default_rng(4)
    scores = 0.3 * imbalanced + rng.random(len(imbalanced))
    a = bootstrap_ci(imbalanced, scores, n_boot=200, seed=11)
    b = bootstrap_ci(imbalanced, scores, n_boot=200, seed=11)
    assert a == b
