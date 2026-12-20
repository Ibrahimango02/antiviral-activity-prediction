"""Tests for the Morgan fingerprint featuriser."""

from __future__ import annotations

import numpy as np
import pytest

from src.features import N_BITS, RADIUS, featurise_smiles, fingerprint_stats


def test_shape_and_dtype():
    features = featurise_smiles(["CCO", "c1ccccc1", "CC(=O)Oc1ccccc1C(=O)O"])
    assert features.shape == (3, N_BITS)
    assert features.dtype == np.uint8


def test_fingerprint_is_binary():
    """Binary presence/absence, not fragment counts."""
    features = featurise_smiles(["CCCCCCCCCC", "c1ccccc1c1ccccc1"])
    assert set(np.unique(features).tolist()) <= {0, 1}


def test_identical_molecules_give_identical_fingerprints():
    """Determinism: the same structure must always hash the same way."""
    a = featurise_smiles(["CC(=O)Oc1ccccc1C(=O)O"])
    b = featurise_smiles(["CC(=O)Oc1ccccc1C(=O)O"])
    assert np.array_equal(a, b)


def test_different_molecules_give_different_fingerprints():
    features = featurise_smiles(["CCO", "c1ccc2ccccc2c1"])
    assert not np.array_equal(features[0], features[1])


def test_related_molecules_share_bits():
    """Benzene's bits should largely be a subset of toluene's.

    This is the property that makes the representation work at all: shared
    substructures produce shared bits, so a model can transfer what it learns
    from one molecule to a structurally related one.
    """
    features = featurise_smiles(["c1ccccc1", "Cc1ccccc1"])
    benzene, toluene = features[0].astype(bool), features[1].astype(bool)
    shared = (benzene & toluene).sum()
    assert shared / benzene.sum() > 0.5


def test_radius_changes_the_fingerprint():
    """Radius controls fragment size, so it must actually alter the output."""
    small = featurise_smiles(["CC(=O)Oc1ccccc1C(=O)O"], radius=1)
    large = featurise_smiles(["CC(=O)Oc1ccccc1C(=O)O"], radius=RADIUS)
    assert small.sum() < large.sum()


def test_unparseable_smiles_raises():
    """Cleaning should have removed these; silence here would hide a real bug."""
    with pytest.raises(ValueError):
        featurise_smiles(["not_a_molecule"])


def test_stats_report_sparsity():
    features = featurise_smiles(["CCO", "c1ccccc1", "CC(=O)Oc1ccccc1C(=O)O"])
    stats = fingerprint_stats(features)
    assert stats["n_bits"] == N_BITS
    assert 0 < stats["density"] < 0.2, "fingerprints of this size should be sparse"
    assert stats["min_bits_set"] > 0, "no molecule should fingerprint to all zeros"


def test_real_dataset_has_no_all_zero_molecules(clean_df):
    """A molecule with an empty fingerprint would be invisible to the model."""
    sample = clean_df["smiles"].sample(300, random_state=0).to_numpy()
    features = featurise_smiles(sample)
    assert (features.sum(axis=1) == 0).sum() == 0
