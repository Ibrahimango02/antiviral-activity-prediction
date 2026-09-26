"""Tests for the molecular graph featuriser and the GIN model.

The batching tests matter most: concatenating graphs with offset node indices
is where an off-by-one silently mixes two molecules together, and the model
would still train and produce plausible numbers.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from rdkit import Chem

from src.gnn import GIN, GINELayer
from src.graph import (
    ATOM_DIM,
    BOND_DIM,
    ELEMENTS,
    atom_features,
    build_graphs,
    collate,
    mol_to_graph,
)


# --------------------------------------------------------------------------
# Graph construction
# --------------------------------------------------------------------------


def test_atom_and_bond_counts_match_rdkit():
    smiles = "CC(=O)Oc1ccccc1C(=O)O"
    mol = Chem.MolFromSmiles(smiles)
    graph = mol_to_graph(smiles, 0)
    assert graph.n_atoms == mol.GetNumHeavyAtoms()
    # Every bond is stored in both directions.
    assert graph.edge_index.shape[1] == 2 * mol.GetNumBonds()
    assert graph.edge_attr.shape == (2 * mol.GetNumBonds(), BOND_DIM)


def test_feature_dimensions_are_fixed():
    graph = mol_to_graph("c1ccccc1", 1)
    assert graph.x.shape[1] == ATOM_DIM
    assert graph.y == 1


def test_edges_are_symmetric():
    """An undirected bond must appear as two directed edges."""
    graph = mol_to_graph("CCO", 0)
    pairs = set(zip(graph.edge_index[0].tolist(), graph.edge_index[1].tolist()))
    for i, j in pairs:
        assert (j, i) in pairs


def test_edge_indices_are_within_range():
    graph = mol_to_graph("c1ccc2ccccc2c1", 0)
    assert graph.edge_index.min() >= 0
    assert graph.edge_index.max() < graph.n_atoms


def test_unknown_element_falls_into_other_bucket():
    """Uranium is not in the vocabulary; it must be flagged, not zeroed."""
    mol = Chem.MolFromSmiles("[U]")
    features = np.asarray(atom_features(mol.GetAtomWithIdx(0)))
    assert features[len(ELEMENTS)] == 1.0, "the 'other element' slot should be set"
    assert features[: len(ELEMENTS)].sum() == 0.0


def test_bondless_molecule_produces_empty_edge_arrays():
    graph = mol_to_graph("[Na+]", 0)
    assert graph.n_atoms == 1
    assert graph.edge_index.shape == (2, 0)
    assert graph.edge_attr.shape == (0, BOND_DIM)


def test_unparseable_smiles_raises():
    with pytest.raises(ValueError):
        mol_to_graph("not_a_molecule", 0)


# --------------------------------------------------------------------------
# Batching -- where a silent bug would corrupt the whole experiment
# --------------------------------------------------------------------------


def test_collate_offsets_node_indices_so_molecules_stay_separate():
    graphs = build_graphs(["CCO", "c1ccccc1", "CC(=O)O"], np.array([0, 1, 0]))
    batch = collate(graphs)

    assert batch.x.shape[0] == sum(g.n_atoms for g in graphs)
    assert batch.n_graphs == 3
    assert batch.y.tolist() == [0.0, 1.0, 0.0]

    # Every edge must join two atoms belonging to the SAME molecule. If the
    # offsets were wrong, an edge would bridge two molecules and the model
    # would pass messages between unrelated structures.
    source_graph = batch.batch[batch.edge_index[0]]
    target_graph = batch.batch[batch.edge_index[1]]
    assert torch.equal(source_graph, target_graph)


def test_batch_vector_counts_atoms_per_graph():
    graphs = build_graphs(["CCO", "c1ccccc1"], np.array([0, 1]))
    batch = collate(graphs)
    counts = torch.bincount(batch.batch, minlength=2)
    assert counts.tolist() == [graphs[0].n_atoms, graphs[1].n_atoms]


def test_batching_is_order_independent_for_features():
    """A molecule's own features must not depend on its position in the batch."""
    graphs = build_graphs(["CCO", "c1ccccc1"], np.array([0, 1]))
    forward = collate(graphs)
    reverse = collate(graphs[::-1])
    n = graphs[0].n_atoms
    assert torch.allclose(forward.x[:n], reverse.x[-n:])


# --------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------


def test_model_output_shape_is_one_logit_per_graph():
    graphs = build_graphs(["CCO", "c1ccccc1", "CC(=O)O"], np.array([0, 1, 0]))
    model = GIN(hidden_dim=16, n_layers=2, dropout=0.0)
    model.eval()
    out = model(collate(graphs))
    assert out.shape == (3,)


def test_prediction_is_invariant_to_graph_order_in_the_batch():
    """Permuting molecules within a batch must permute the outputs identically.

    This is the strongest single check that pooling and offsets are correct:
    if atoms leaked between molecules, reordering would change the answers.
    """
    smiles = ["CCO", "c1ccccc1", "CC(=O)Oc1ccccc1C(=O)O", "CCN"]
    graphs = build_graphs(smiles, np.array([0, 1, 1, 0]))
    torch.manual_seed(0)
    model = GIN(hidden_dim=16, n_layers=2, dropout=0.0)
    model.eval()

    with torch.no_grad():
        straight = model(collate(graphs))
        shuffled = model(collate([graphs[i] for i in (2, 0, 3, 1)]))
    assert torch.allclose(straight[torch.tensor([2, 0, 3, 1])], shuffled, atol=1e-5)


def test_single_molecule_batch_matches_its_slot_in_a_larger_batch():
    """A molecule's prediction must not depend on what it is batched with.

    BatchNorm in eval mode uses running statistics, so this holds; in train
    mode it would not, which is why evaluation always runs under model.eval().
    """
    smiles = ["CCO", "c1ccc2ccccc2c1"]
    graphs = build_graphs(smiles, np.array([0, 1]))
    torch.manual_seed(0)
    model = GIN(hidden_dim=16, n_layers=2, dropout=0.0)
    model.eval()
    with torch.no_grad():
        together = model(collate(graphs))
        alone = model(collate([graphs[1]]))
    assert torch.allclose(together[1], alone[0], atol=1e-5)


def test_sum_aggregation_distinguishes_duplicate_neighbours():
    """The reason GIN uses sum rather than mean.

    Mean aggregation gives the same result for one neighbour as for two
    identical neighbours. Sum does not. Chemically that is the difference
    between a carbon bearing one methyl group and one bearing two.
    """
    torch.manual_seed(0)
    layer = GINELayer(hidden_dim=8, bond_dim=BOND_DIM, dropout=0.0)
    layer.eval()

    h = torch.ones(3, 8)
    edge_attr = torch.zeros(2, BOND_DIM)
    one_neighbour = torch.tensor([[1], [0]])
    two_neighbours = torch.tensor([[1, 2], [0, 0]])

    with torch.no_grad():
        a = layer(h, one_neighbour, edge_attr[:1])
        b = layer(h, two_neighbours, edge_attr)
    assert not torch.allclose(a[0], b[0]), "sum aggregation must see the difference"


def test_model_trains_a_step_without_error():
    graphs = build_graphs(["CCO", "c1ccccc1", "CC(=O)O", "CCN"], np.array([0, 1, 0, 1]))
    model = GIN(hidden_dim=16, n_layers=2, dropout=0.1)
    optimiser = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = torch.nn.BCEWithLogitsLoss()
    batch = collate(graphs)

    before = [p.detach().clone() for p in model.parameters()]
    loss = criterion(model(batch), batch.y)
    loss.backward()
    optimiser.step()
    after = list(model.parameters())
    assert any(not torch.equal(b, a) for b, a in zip(before, after, strict=True))


def test_seeding_makes_initialisation_reproducible():
    torch.manual_seed(7)
    a = GIN(hidden_dim=16, n_layers=2)
    torch.manual_seed(7)
    b = GIN(hidden_dim=16, n_layers=2)
    for pa, pb in zip(a.parameters(), b.parameters(), strict=True):
        assert torch.equal(pa, pb)
