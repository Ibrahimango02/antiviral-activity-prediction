"""Scaffold splitting.

The whole point of this module is that no Bemis-Murcko scaffold may appear in
more than one split. A random split would scatter close structural relatives
across train and test, and the model could then score well by recognising a
family it had already been trained on rather than by learning transferable
chemistry. On a screening library like this one that inflates the headline
number and tells you nothing about the only question that matters in drug
discovery: will it work on chemistry we have not seen?

Two variants, both leakage-free:

  deterministic (seed=None)
      Groups are ordered largest-first and greedily packed into train, then
      validation, then test. No randomness at all, so repeated runs give an
      identical split. This is the MoleculeNet convention, which makes the
      numbers comparable with published results. Because the largest families
      go to train, the test set is dominated by rare and singleton scaffolds,
      making this a deliberately pessimistic estimate.

  seeded (seed=int)
      Groups are shuffled with a seeded RNG before the same greedy packing.
      Still no scaffold crosses a split, but which chemistry lands in test now
      varies with the seed, so error bars across seeds capture split variance
      as well as model variance.

`random_split` exists only to quantify the leakage the scaffold split avoids;
it is never used to report a headline result.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Split:
    """Row indices for one train/validation/test partition."""

    train: np.ndarray
    valid: np.ndarray
    test: np.ndarray
    kind: str
    seed: int | None

    def __post_init__(self) -> None:
        total = len(self.train) + len(self.valid) + len(self.test)
        overlap = (
            set(self.train.tolist()) & set(self.valid.tolist())
            | set(self.train.tolist()) & set(self.test.tolist())
            | set(self.valid.tolist()) & set(self.test.tolist())
        )
        if overlap:
            raise ValueError(f"indices appear in more than one split: {sorted(overlap)[:10]}")
        if total != len(set(self.train.tolist()) | set(self.valid.tolist()) | set(self.test.tolist())):
            raise ValueError("duplicate indices within a split")

    def as_dict(self) -> dict[str, np.ndarray]:
        return {"train": self.train, "valid": self.valid, "test": self.test}

    def sizes(self) -> dict[str, int]:
        return {k: len(v) for k, v in self.as_dict().items()}


def _group_by_scaffold(scaffolds: pd.Series | list[str]) -> dict[str, list[int]]:
    groups: dict[str, list[int]] = defaultdict(list)
    for idx, scaffold in enumerate(scaffolds):
        groups[scaffold].append(idx)
    return dict(groups)


def scaffold_split(
    scaffolds: pd.Series | list[str],
    frac_train: float = 0.8,
    frac_valid: float = 0.1,
    frac_test: float = 0.1,
    seed: int | None = None,
) -> Split:
    """Partition row indices so that each scaffold lands in exactly one split.

    Args:
        scaffolds: scaffold key per row, positionally aligned with the frame.
        seed: None for the deterministic largest-first split; an int to shuffle
            the scaffold groups first (leakage-free either way).

    The fractions are targets, not guarantees. Groups are indivisible, so the
    realised sizes drift slightly -- a 2090-molecule benzene group cannot be
    cut in half. The drift is small here because 75% of scaffolds are
    singletons.
    """
    if not np.isclose(frac_train + frac_valid + frac_test, 1.0):
        raise ValueError("fractions must sum to 1")

    groups = _group_by_scaffold(scaffolds)
    n_total = sum(len(v) for v in groups.values())

    # Sort before shuffling so the ordering never depends on dict insertion
    # order or on pandas' row order -- only on the seed.
    keys = sorted(groups)
    if seed is None:
        # Largest group first; scaffold string breaks ties so equal-sized
        # groups always resolve the same way.
        keys.sort(key=lambda k: (-len(groups[k]), k))
        kind = "scaffold_deterministic"
    else:
        np.random.default_rng(seed).shuffle(keys)
        kind = "scaffold_random"

    train_cutoff = frac_train * n_total
    valid_cutoff = (frac_train + frac_valid) * n_total

    train: list[int] = []
    valid: list[int] = []
    test: list[int] = []
    for key in keys:
        group = groups[key]
        if len(train) + len(group) > train_cutoff:
            if len(train) + len(valid) + len(group) > valid_cutoff:
                test.extend(group)
            else:
                valid.extend(group)
        else:
            train.extend(group)

    return Split(
        train=np.sort(np.asarray(train, dtype=int)),
        valid=np.sort(np.asarray(valid, dtype=int)),
        test=np.sort(np.asarray(test, dtype=int)),
        kind=kind,
        seed=seed,
    )


def random_split(
    n_rows: int,
    frac_train: float = 0.8,
    frac_valid: float = 0.1,
    frac_test: float = 0.1,
    seed: int = 0,
) -> Split:
    """Plain random split. Used ONLY to measure how much the scaffold split costs.

    The gap between random-split and scaffold-split scores is the leakage that
    scaffold splitting removes, so reporting both makes the case concretely
    rather than rhetorically.
    """
    if not np.isclose(frac_train + frac_valid + frac_test, 1.0):
        raise ValueError("fractions must sum to 1")
    idx = np.arange(n_rows)
    np.random.default_rng(seed).shuffle(idx)
    n_train = int(frac_train * n_rows)
    n_valid = int(frac_valid * n_rows)
    return Split(
        train=np.sort(idx[:n_train]),
        valid=np.sort(idx[n_train : n_train + n_valid]),
        test=np.sort(idx[n_train + n_valid :]),
        kind="random",
        seed=seed,
    )


def split_summary(df: pd.DataFrame, split: Split) -> pd.DataFrame:
    """Per-split size, class balance and scaffold count -- the table the README needs."""
    rows = []
    for name, idx in split.as_dict().items():
        part = df.iloc[idx]
        rows.append(
            {
                "split": name,
                "kind": split.kind,
                "seed": split.seed,
                "n_molecules": len(part),
                "frac_of_total": len(part) / len(df),
                "n_active": int(part["y"].sum()),
                "positive_rate": float(part["y"].mean()),
                "n_scaffolds": part["scaffold"].nunique(),
            }
        )
    return pd.DataFrame(rows)
