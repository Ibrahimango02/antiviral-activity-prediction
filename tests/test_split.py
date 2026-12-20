"""Tests that the split does not leak.

These are the most important tests in the project. Every claim the README
makes about generalisation rests on the assertions below: if a scaffold or a
molecule crosses between train and test, the reported scores are inflated and
the whole comparison is void.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.split import random_split, scaffold_split, split_summary

SEEDS = (0, 1, 2)


# --------------------------------------------------------------------------
# Core leakage guarantees, on the real dataset
# --------------------------------------------------------------------------


@pytest.mark.parametrize("seed", [None, *SEEDS])
def test_no_scaffold_in_more_than_one_split(clean_df, seed):
    """The central guarantee: a scaffold family lives in exactly one split."""
    split = scaffold_split(clean_df["scaffold"], seed=seed)
    sets = {
        name: set(clean_df.iloc[idx]["scaffold"])
        for name, idx in split.as_dict().items()
    }
    assert not sets["train"] & sets["valid"], "scaffold shared by train and valid"
    assert not sets["train"] & sets["test"], "scaffold shared by train and test"
    assert not sets["valid"] & sets["test"], "scaffold shared by valid and test"


@pytest.mark.parametrize("seed", [None, *SEEDS])
def test_no_molecule_in_more_than_one_split(clean_df, seed):
    """Molecule-level check, independent of the scaffold check.

    A correct scaffold split implies this, but asserting it separately catches
    an indexing bug that a scaffold-only test would miss.
    """
    split = scaffold_split(clean_df["scaffold"], seed=seed)
    sets = {name: set(clean_df.iloc[idx]["smiles"]) for name, idx in split.as_dict().items()}
    assert not sets["train"] & sets["valid"]
    assert not sets["train"] & sets["test"]
    assert not sets["valid"] & sets["test"]


@pytest.mark.parametrize("seed", [None, *SEEDS])
def test_split_is_a_partition(clean_df, seed):
    """Every row used exactly once: nothing dropped, nothing duplicated."""
    split = scaffold_split(clean_df["scaffold"], seed=seed)
    all_idx = np.concatenate([split.train, split.valid, split.test])
    assert len(all_idx) == len(clean_df)
    assert len(np.unique(all_idx)) == len(clean_df)
    assert set(all_idx.tolist()) == set(range(len(clean_df)))


def test_no_duplicate_molecules_in_cleaned_data(clean_df):
    """Deduplication happened, so the molecule-level test above can mean something."""
    assert clean_df["smiles"].duplicated().sum() == 0


@pytest.mark.parametrize("seed", [None, *SEEDS])
def test_split_sizes_are_close_to_target(clean_df, seed):
    """80/10/10, within the slack that indivisible scaffold groups force.

    Groups cannot be cut, so exact fractions are impossible. 2 percentage
    points of tolerance is tight enough to catch a real bug and loose enough
    to survive the 2090-molecule benzene group.
    """
    split = scaffold_split(clean_df["scaffold"], seed=seed)
    n = len(clean_df)
    assert len(split.train) / n == pytest.approx(0.80, abs=0.02)
    assert len(split.valid) / n == pytest.approx(0.10, abs=0.02)
    assert len(split.test) / n == pytest.approx(0.10, abs=0.02)


# --------------------------------------------------------------------------
# Reproducibility
# --------------------------------------------------------------------------


def test_deterministic_split_is_reproducible(clean_df):
    a = scaffold_split(clean_df["scaffold"], seed=None)
    b = scaffold_split(clean_df["scaffold"], seed=None)
    assert np.array_equal(a.train, b.train)
    assert np.array_equal(a.test, b.test)


@pytest.mark.parametrize("seed", SEEDS)
def test_seeded_split_is_reproducible(clean_df, seed):
    a = scaffold_split(clean_df["scaffold"], seed=seed)
    b = scaffold_split(clean_df["scaffold"], seed=seed)
    assert np.array_equal(a.test, b.test)


def test_different_seeds_give_different_test_sets(clean_df):
    """Otherwise the 'error bars across seeds' claim would be empty."""
    a = scaffold_split(clean_df["scaffold"], seed=0)
    b = scaffold_split(clean_df["scaffold"], seed=1)
    assert not np.array_equal(a.test, b.test)


def test_split_order_does_not_depend_on_row_order(clean_df):
    """Shuffling the input rows must not change which scaffolds go where.

    Guards against the split silently depending on pandas row order or dict
    insertion order instead of only on the seed.
    """
    shuffled = clean_df.sample(frac=1.0, random_state=7).reset_index(drop=True)
    original = scaffold_split(clean_df["scaffold"], seed=None)
    reordered = scaffold_split(shuffled["scaffold"], seed=None)
    assert set(clean_df.iloc[original.test]["scaffold"]) == set(
        shuffled.iloc[reordered.test]["scaffold"]
    )


# --------------------------------------------------------------------------
# Class balance is reported per split
# --------------------------------------------------------------------------


@pytest.mark.parametrize("seed", [None, *SEEDS])
def test_class_balance_is_reported_per_split(clean_df, seed):
    """The summary table must carry a positive rate for all three splits."""
    split = scaffold_split(clean_df["scaffold"], seed=seed)
    table = split_summary(clean_df, split)
    assert set(table["split"]) == {"train", "valid", "test"}
    assert table["positive_rate"].notna().all()
    assert (table["n_active"] > 0).all(), "a split with no positives cannot be scored"
    for _, row in table.iterrows():
        print(
            f"  {split.kind} seed={split.seed} {row['split']:<5} "
            f"n={row['n_molecules']:>6} active={row['n_active']:>5} "
            f"rate={row['positive_rate']:.4f} scaffolds={row['n_scaffolds']:>6}"
        )


# --------------------------------------------------------------------------
# Behaviour on a toy input, where the right answer is known by hand
# --------------------------------------------------------------------------


def test_toy_groups_stay_intact(toy_scaffolds):
    split = scaffold_split(toy_scaffolds, seed=None)
    sets = {
        name: {toy_scaffolds[i] for i in idx} for name, idx in split.as_dict().items()
    }
    assert not sets["train"] & sets["valid"] & sets["test"]
    # Largest group first means the 8-row group A must be in train.
    assert "A" in sets["train"]


def test_fractions_must_sum_to_one(toy_scaffolds):
    with pytest.raises(ValueError):
        scaffold_split(toy_scaffolds, frac_train=0.5, frac_valid=0.1, frac_test=0.1)


def test_acyclic_molecules_are_not_pooled(clean_df):
    """Each ring-free molecule is its own group, not one giant 'empty' family.

    If they shared a key, ~1.5k unrelated molecules would be forced into a
    single split, distorting both the sizes and the class balance.
    """
    acyclic = clean_df[clean_df["is_acyclic"]]
    if acyclic.empty:
        pytest.skip("no acyclic molecules in this dataset")
    assert acyclic["scaffold"].nunique() == len(acyclic)
    assert (acyclic["scaffold"].str.startswith("__acyclic__")).all()
    assert "" not in set(clean_df["scaffold"])


# --------------------------------------------------------------------------
# The random split, kept only as a leakage yardstick
# --------------------------------------------------------------------------


def test_random_split_leaks_scaffolds(clean_df):
    """Demonstrates the problem the scaffold split solves.

    This asserts that the random split DOES share scaffolds across train and
    test. It is the control condition: if this ever stopped being true, the
    random-vs-scaffold comparison in the README would be meaningless.
    """
    split = random_split(len(clean_df), seed=0)
    train = set(clean_df.iloc[split.train]["scaffold"])
    test = set(clean_df.iloc[split.test]["scaffold"])
    assert train & test, "expected a random split to share scaffolds across splits"
