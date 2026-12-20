"""Tests for loading and scaffold assignment."""

from __future__ import annotations

import pytest
from rdkit import Chem

from src.data import LEAKY_COL, assign_scaffold, murcko_scaffold


@pytest.mark.parametrize(
    ("smiles", "expected"),
    [
        # Aspirin: strip the acetyl and the acid, leave the benzene ring.
        ("CC(=O)Oc1ccccc1C(=O)O", "c1ccccc1"),
        # Side chains differ, skeleton identical -- these two MUST share a scaffold.
        ("CCCCc1ccccc1", "c1ccccc1"),
        ("OCCc1ccccc1", "c1ccccc1"),
        # Two rings joined by a linker: the linker is part of the scaffold.
        ("c1ccc(CCc2ccccc2)cc1", "c1ccc(CCc2ccccc2)cc1"),
    ],
)
def test_known_scaffolds(smiles, expected):
    mol = Chem.MolFromSmiles(smiles)
    assert murcko_scaffold(mol) == expected


def test_decorated_relatives_share_a_scaffold():
    """The property the split depends on: cousins collapse to one key."""
    a = murcko_scaffold(Chem.MolFromSmiles("CCCCc1ccccc1"))
    b = murcko_scaffold(Chem.MolFromSmiles("OCCc1ccccc1"))
    assert a == b


def test_acyclic_molecule_gets_a_unique_key():
    """Ethanol has no ring, so RDKit returns "" and we substitute a unique key."""
    mol = Chem.MolFromSmiles("CCO")
    assert murcko_scaffold(mol) == ""
    key_a, acyclic_a = assign_scaffold(mol, row_id=3)
    key_b, acyclic_b = assign_scaffold(mol, row_id=9)
    assert acyclic_a and acyclic_b
    assert key_a != key_b, "acyclic molecules must not be pooled into one group"


def test_stereoisomers_share_a_scaffold():
    """include_chirality=False, so a molecule and its enantiomer cannot be split apart."""
    r = murcko_scaffold(Chem.MolFromSmiles("C[C@H](N)c1ccccc1"))
    s = murcko_scaffold(Chem.MolFromSmiles("C[C@@H](N)c1ccccc1"))
    assert r == s


def test_leaky_column_is_not_in_the_clean_frame(clean_df):
    """`activity` is a recoding of the label and must never reach a model."""
    assert LEAKY_COL not in clean_df.columns
    assert set(clean_df["y"].unique()) <= {0, 1}


def test_clean_frame_has_expected_columns(clean_df):
    expected = {"smiles", "y", "scaffold", "is_acyclic", "n_heavy_atoms", "scaffold_size"}
    assert expected <= set(clean_df.columns)


def test_all_smiles_are_parseable(clean_df):
    """Cleaning dropped the unparseable rows, so every surviving SMILES must load."""
    sample = clean_df["smiles"].sample(500, random_state=0)
    assert all(Chem.MolFromSmiles(s) is not None for s in sample)
