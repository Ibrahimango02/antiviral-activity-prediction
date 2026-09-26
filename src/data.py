"""Loading and cleaning the MoleculeNet HIV dataset.

The raw file has three columns:

    smiles      structure as a SMILES string
    activity    the original three-way lab call: CI / CM / CA
                (confirmed inactive / moderately active / active)
    HIV_active  the binary label, = 1 for CM or CA, 0 for CI

`activity` is deliberately dropped. It is a deterministic recoding of the
label, so using it as an input feature would be target leakage: the model
would score near-perfectly by reading the answer off its own input.
"""

from __future__ import annotations

import pathlib
from collections import Counter
from dataclasses import dataclass, field

import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold

# RDKit prints a warning per unparseable molecule; we count them ourselves instead.
RDLogger.DisableLog("rdApp.*")

SMILES_COL = "smiles"
LABEL_COL = "HIV_active"
LEAKY_COL = "activity"


@dataclass
class PrepareReport:
    """What cleaning did, so the README can state it instead of hiding it."""

    n_raw: int = 0
    n_unparseable: int = 0
    n_duplicate_rows: int = 0
    n_label_conflicts: int = 0
    n_final: int = 0
    n_acyclic: int = 0
    unparseable_smiles: list[str] = field(default_factory=list)

    def as_lines(self) -> list[str]:
        return [
            f"raw rows                     : {self.n_raw}",
            f"dropped, unparseable SMILES  : {self.n_unparseable}",
            f"dropped, duplicate structures: {self.n_duplicate_rows}",
            f"  of which labels disagreed  : {self.n_label_conflicts} (resolved to active)",
            f"acyclic (no Murcko scaffold) : {self.n_acyclic}",
            f"final rows                   : {self.n_final}",
        ]


def murcko_scaffold(mol: Chem.Mol, include_chirality: bool = False) -> str:
    """Bemis-Murcko scaffold of a molecule, as a canonical SMILES string.

    The scaffold is what remains after stripping every side chain, keeping the
    ring systems and the linkers that join them. Two molecules sharing a
    scaffold are close structural relatives.

    include_chirality=False on purpose. Stereochemistry is a decoration on a
    skeleton, not a different skeleton; treating (R)- and (S)- forms as
    separate scaffolds would let a molecule and its own enantiomer land on
    opposite sides of the split, which is precisely the leakage we are trying
    to prevent.
    """
    return MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=include_chirality)


def assign_scaffold(mol: Chem.Mol, row_id: int, include_chirality: bool = False) -> tuple[str, bool]:
    """Return (scaffold_key, is_acyclic) for one molecule.

    A molecule with no rings has no Murcko scaffold and RDKit returns "".
    Those molecules are *not* a chemical family -- they have nothing in common
    beyond lacking rings -- so pooling them under one key would force ~1.5k
    unrelated molecules into a single split. Each acyclic molecule therefore
    gets its own unique group key, which makes it a singleton for splitting
    purposes. This is the conservative choice: it can only make the split
    harder, never leakier.
    """
    scaffold = murcko_scaffold(mol, include_chirality=include_chirality)
    if scaffold == "":
        return f"__acyclic__{row_id}", True
    return scaffold, False


def prepare_dataset(
    raw_csv: str | pathlib.Path,
    cache_csv: str | pathlib.Path | None = None,
    include_chirality: bool = False,
    force: bool = False,
) -> tuple[pd.DataFrame, PrepareReport]:
    """Load the raw CSV and return a clean frame plus a report of what was dropped.

    Output columns:
        smiles          canonical SMILES (RDKit round-tripped)
        y               int label, 1 = active
        scaffold        Murcko scaffold key used for splitting
        is_acyclic      True if the molecule has no ring system
        n_heavy_atoms   heavy-atom count of the molecule
        scaffold_size   heavy-atom count of the scaffold (0 for acyclic)
    """
    cache_csv = pathlib.Path(cache_csv) if cache_csv else None
    if cache_csv and cache_csv.exists() and not force:
        df = pd.read_csv(cache_csv)
        report = PrepareReport(n_raw=len(df), n_final=len(df), n_acyclic=int(df["is_acyclic"].sum()))
        return df, report

    raw = pd.read_csv(raw_csv)
    report = PrepareReport(n_raw=len(raw))

    records: list[dict] = []
    for row_id, (smi, label) in enumerate(zip(raw[SMILES_COL], raw[LABEL_COL], strict=True)):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            report.n_unparseable += 1
            if len(report.unparseable_smiles) < 10:
                report.unparseable_smiles.append(smi)
            continue
        try:
            scaffold, is_acyclic = assign_scaffold(mol, row_id, include_chirality)
        except Exception:  # noqa: BLE001 - RDKit can raise on pathological valences
            report.n_unparseable += 1
            continue
        scaffold_mol = None if is_acyclic else Chem.MolFromSmiles(scaffold)
        records.append(
            {
                "smiles": Chem.MolToSmiles(mol),
                "y": int(label),
                "scaffold": scaffold,
                "is_acyclic": is_acyclic,
                "n_heavy_atoms": mol.GetNumHeavyAtoms(),
                "scaffold_size": 0 if scaffold_mol is None else scaffold_mol.GetNumHeavyAtoms(),
            }
        )

    df = pd.DataFrame.from_records(records)

    # Deduplicate on canonical SMILES. Two rows that canonicalise to the same
    # structure are the same molecule; leaving both in would let one copy sit
    # in train and another in test, which is molecule-level leakage even when
    # the scaffold split is correct.
    before = len(df)
    label_by_smiles = df.groupby("smiles")["y"].agg(["max", "nunique"])
    report.n_label_conflicts = int((label_by_smiles["nunique"] > 1).sum())
    df = df.drop_duplicates(subset="smiles", keep="first").copy()
    # Where duplicates disagreed, trust the positive call: a confirmed active
    # result is harder to produce by accident than an inactive one.
    df["y"] = df["smiles"].map(label_by_smiles["max"]).astype(int)
    report.n_duplicate_rows = before - len(df)

    df = df.reset_index(drop=True)
    report.n_final = len(df)
    report.n_acyclic = int(df["is_acyclic"].sum())

    if cache_csv:
        cache_csv.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(cache_csv, index=False)

    return df, report


def dataset_summary(df: pd.DataFrame) -> dict[str, float | int]:
    """Headline numbers for the README and for sanity-checking a reload."""
    counts = Counter(df["scaffold"])
    return {
        "n_molecules": len(df),
        "n_active": int(df["y"].sum()),
        "n_inactive": int((df["y"] == 0).sum()),
        "positive_rate": float(df["y"].mean()),
        "n_scaffolds": len(counts),
        "n_singleton_scaffolds": sum(1 for v in counts.values() if v == 1),
        "largest_scaffold_group": max(counts.values()),
        "n_acyclic": int(df["is_acyclic"].sum()),
    }
