"""Molecules as graphs: atoms are nodes, bonds are edges.

This is the alternative representation to a Morgan fingerprint. A fingerprint
is a fixed, hand-designed summary of which fragments are present. A graph is
the molecule itself, and the model learns its own features from it.

No PyTorch Geometric. It requires matching torch-scatter / torch-sparse builds
that routinely fail to install on CPU-only Windows, and everything needed here
is a few dozen lines of indexing. Batching follows the same convention PyG
uses: several small graphs are concatenated into one big disconnected graph,
with node indices offset and a `batch` vector recording which graph each node
came from. Message passing is then a single `index_add_`.

Feature vocabulary is hard-coded rather than derived from the data. Deriving
the element list from the dataset would mean test molecules influencing the
input encoding -- mild transductive leakage, and easy to avoid.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

# Common organic elements, plus the metals that actually occur in this screen.
# Anything else falls into a single "other" bucket, which is counted so the
# number of out-of-vocabulary atoms can be reported rather than hidden.
ELEMENTS = (
    "C", "N", "O", "S", "F", "Cl", "Br", "I", "P",
    "Si", "B", "Se", "Na", "K", "Ca", "Mg", "Zn", "Fe", "Cu", "Sn", "As", "Hg", "Pt",
)
DEGREES = (0, 1, 2, 3, 4, 5)
CHARGES = (-2, -1, 0, 1, 2)
NUM_HS = (0, 1, 2, 3, 4)

BOND_TYPES = (
    Chem.BondType.SINGLE,
    Chem.BondType.DOUBLE,
    Chem.BondType.TRIPLE,
    Chem.BondType.AROMATIC,
)

ATOM_DIM = (
    len(ELEMENTS) + 1      # element one-hot + other
    + len(DEGREES) + 1     # heavy-atom degree
    + len(CHARGES) + 1     # formal charge
    + len(NUM_HS) + 1      # attached hydrogens
    + 1                    # aromatic
    + 1                    # in a ring
)
BOND_DIM = len(BOND_TYPES) + 1 + 1 + 1  # type one-hot + other + conjugated + in ring


def _one_hot(value, choices: tuple) -> list[float]:
    """One-hot with a trailing catch-all slot, so an unseen value is marked
    as 'other' rather than silently encoded as all-zeros."""
    vector = [0.0] * (len(choices) + 1)
    try:
        vector[choices.index(value)] = 1.0
    except ValueError:
        vector[-1] = 1.0
    return vector


def atom_features(atom: Chem.Atom) -> list[float]:
    return (
        _one_hot(atom.GetSymbol(), ELEMENTS)
        + _one_hot(atom.GetDegree(), DEGREES)
        + _one_hot(atom.GetFormalCharge(), CHARGES)
        + _one_hot(atom.GetTotalNumHs(), NUM_HS)
        + [float(atom.GetIsAromatic()), float(atom.IsInRing())]
    )


def bond_features(bond: Chem.Bond) -> list[float]:
    return _one_hot(bond.GetBondType(), BOND_TYPES) + [
        float(bond.GetIsConjugated()),
        float(bond.IsInRing()),
    ]


@dataclass
class MolGraph:
    """One molecule. `edge_index` is (2, n_edges), each bond stored in both
    directions so messages flow both ways."""

    x: np.ndarray           # (n_atoms, ATOM_DIM) float32
    edge_index: np.ndarray  # (2, n_edges) int64
    edge_attr: np.ndarray   # (n_edges, BOND_DIM) float32
    y: int

    @property
    def n_atoms(self) -> int:
        return self.x.shape[0]


def mol_to_graph(smiles: str, label: int) -> MolGraph:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"unparseable SMILES reached the graph featuriser: {smiles!r}")

    x = np.asarray([atom_features(a) for a in mol.GetAtoms()], dtype=np.float32)

    sources: list[int] = []
    targets: list[int] = []
    attrs: list[list[float]] = []
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        features = bond_features(bond)
        # Both directions: an undirected bond is two directed edges.
        sources += [i, j]
        targets += [j, i]
        attrs += [features, features]

    if sources:
        edge_index = np.asarray([sources, targets], dtype=np.int64)
        edge_attr = np.asarray(attrs, dtype=np.float32)
    else:
        # A single-atom molecule has no bonds. Empty arrays of the right shape
        # keep the batching code free of special cases.
        edge_index = np.zeros((2, 0), dtype=np.int64)
        edge_attr = np.zeros((0, BOND_DIM), dtype=np.float32)

    return MolGraph(x=x, edge_index=edge_index, edge_attr=edge_attr, y=int(label))


def build_graphs(smiles: list[str] | np.ndarray, labels: np.ndarray) -> list[MolGraph]:
    return [mol_to_graph(s, int(y)) for s, y in zip(smiles, labels, strict=True)]


@dataclass
class Batch:
    """Several graphs concatenated into one disconnected graph."""

    x: torch.Tensor           # (total_atoms, ATOM_DIM)
    edge_index: torch.Tensor  # (2, total_edges)
    edge_attr: torch.Tensor   # (total_edges, BOND_DIM)
    batch: torch.Tensor       # (total_atoms,) graph id per atom
    y: torch.Tensor           # (n_graphs,)
    n_graphs: int


def collate(graphs: list[MolGraph]) -> Batch:
    """Concatenate graphs, offsetting node indices so edges stay within their
    own molecule. This is why one `index_add_` can do message passing for a
    whole batch at once."""
    xs, edge_indices, edge_attrs, batch_ids, ys = [], [], [], [], []
    offset = 0
    for graph_id, graph in enumerate(graphs):
        xs.append(graph.x)
        edge_indices.append(graph.edge_index + offset)
        edge_attrs.append(graph.edge_attr)
        batch_ids.append(np.full(graph.n_atoms, graph_id, dtype=np.int64))
        ys.append(graph.y)
        offset += graph.n_atoms

    return Batch(
        x=torch.from_numpy(np.concatenate(xs, axis=0)),
        edge_index=torch.from_numpy(np.concatenate(edge_indices, axis=1)),
        edge_attr=torch.from_numpy(np.concatenate(edge_attrs, axis=0)),
        batch=torch.from_numpy(np.concatenate(batch_ids)),
        y=torch.tensor(ys, dtype=torch.float32),
        n_graphs=len(graphs),
    )


def graph_stats(graphs: list[MolGraph]) -> dict[str, float]:
    atoms = np.asarray([g.n_atoms for g in graphs])
    edges = np.asarray([g.edge_index.shape[1] for g in graphs])
    # Count atoms that fell into the "other" element slot, which is the last
    # position of the element block.
    other_element = sum(int(g.x[:, len(ELEMENTS)].sum()) for g in graphs)
    return {
        "n_graphs": len(graphs),
        "atom_dim": ATOM_DIM,
        "bond_dim": BOND_DIM,
        "mean_atoms": float(atoms.mean()),
        "max_atoms": int(atoms.max()),
        "mean_directed_edges": float(edges.mean()),
        "n_single_atom_graphs": int((atoms == 1).sum()),
        "n_out_of_vocab_atoms": other_element,
    }
