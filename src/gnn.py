"""A GIN-style message-passing network, written in plain PyTorch.

One layer does this, for every atom v:

    h_v  <-  MLP( (1 + eps) * h_v  +  sum over neighbours u of  ReLU(h_u + e_uv) )

Three things about that formula are worth being able to defend.

**Why sum, not mean.** This is the Graph Isomorphism Network (GIN) choice.
Mean aggregation cannot distinguish a node with two identical neighbours from
a node with one -- the average is the same -- whereas a sum can. For molecules
that matters: a carbon with two methyl groups is chemically different from one
with a single methyl. GIN is provably as expressive as the Weisfeiler-Lehman
graph isomorphism test, which is the strongest guarantee available for this
family of models.

**Why an MLP after aggregation.** The expressiveness proof needs the function
applied to the aggregated vector to be injective, and a single linear layer is
not. Two hidden layers with a non-linearity between them suffice.

**Why eps.** It scales the node's own features relative to its neighbours'. It
is learnable here, so the model decides how much to weight itself.

Edge features are folded in by adding the bond embedding to the neighbour's
representation before the non-linearity (the GINE variant). This is how bond
type, conjugation and ring membership enter the model at all -- without it the
network would see only the connectivity, not what kind of bond each edge is.
"""

from __future__ import annotations

import torch
from torch import nn

from src.graph import ATOM_DIM, BOND_DIM, Batch


class GINELayer(nn.Module):
    """One round of message passing with edge features."""

    def __init__(self, hidden_dim: int, bond_dim: int = BOND_DIM, dropout: float = 0.0):
        super().__init__()
        self.edge_encoder = nn.Linear(bond_dim, hidden_dim)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, 2 * hidden_dim),
            nn.BatchNorm1d(2 * hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(2 * hidden_dim, hidden_dim),
        )
        self.eps = nn.Parameter(torch.zeros(1))

    def forward(self, h: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
        source, target = edge_index[0], edge_index[1]

        if source.numel() == 0:
            # Molecules with no bonds: nothing to aggregate.
            aggregated = torch.zeros_like(h)
        else:
            edge_h = self.edge_encoder(edge_attr)
            messages = torch.relu(h[source] + edge_h)
            # Sum each atom's incoming messages. One scatter-add for the whole
            # batch, which is the only operation PyTorch Geometric was needed for.
            aggregated = torch.zeros_like(h).index_add_(0, target, messages)

        return self.mlp((1.0 + self.eps) * h + aggregated)


class GIN(nn.Module):
    """Atom encoder, several message-passing layers, graph readout, classifier."""

    def __init__(
        self,
        hidden_dim: int = 64,
        n_layers: int = 3,
        dropout: float = 0.2,
        atom_dim: int = ATOM_DIM,
        bond_dim: int = BOND_DIM,
    ):
        super().__init__()
        self.atom_encoder = nn.Linear(atom_dim, hidden_dim)
        self.layers = nn.ModuleList(
            GINELayer(hidden_dim, bond_dim, dropout) for _ in range(n_layers)
        )
        self.norms = nn.ModuleList(nn.BatchNorm1d(hidden_dim) for _ in range(n_layers))
        self.dropout = nn.Dropout(dropout)
        # Readout concatenates mean and sum pooling: the mean describes the
        # average local environment, the sum carries molecule size and total
        # count of each motif. Either alone discards something relevant.
        self.head = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, batch: Batch) -> torch.Tensor:
        h = self.atom_encoder(batch.x)
        for layer, norm in zip(self.layers, self.norms, strict=True):
            # Residual connection: with 3+ rounds of averaging-like updates,
            # node representations drift toward each other (over-smoothing).
            # Adding the input back preserves what made each atom distinct.
            h = h + self.dropout(torch.relu(norm(layer(h, batch.edge_index, batch.edge_attr))))

        pooled = torch.cat(
            [
                _pool(h, batch.batch, batch.n_graphs, reduce="mean"),
                _pool(h, batch.batch, batch.n_graphs, reduce="sum"),
            ],
            dim=1,
        )
        return self.head(pooled).squeeze(-1)

    def n_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def _pool(h: torch.Tensor, batch_ids: torch.Tensor, n_graphs: int, reduce: str) -> torch.Tensor:
    """Collapse each molecule's atom representations into one vector."""
    out = torch.zeros(n_graphs, h.size(1), dtype=h.dtype).index_add_(0, batch_ids, h)
    if reduce == "sum":
        return out
    counts = torch.zeros(n_graphs, dtype=h.dtype).index_add_(
        0, batch_ids, torch.ones_like(batch_ids, dtype=h.dtype)
    )
    return out / counts.clamp(min=1).unsqueeze(1)
