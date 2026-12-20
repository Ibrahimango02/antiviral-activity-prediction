"""Stage 1: clean the raw CSV, build every split, and write the summary tables.

Run after scripts/download_data.py. Produces:

    data/processed/hiv_clean.csv          cleaned molecules + scaffold keys
    data/processed/splits/<name>.npz      row indices per split, for the models
    results/dataset_summary.csv           headline dataset numbers
    results/split_summary.csv             per-split size and class balance

Every split is written to disk rather than recomputed inside each model
script, so the baseline and the GNN are guaranteed to see byte-identical
partitions. Recomputing in two places is how a comparison quietly stops being
a comparison.
"""

from __future__ import annotations

import pathlib
import sys

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import dataset_summary, prepare_dataset  # noqa: E402
from src.split import random_split, scaffold_split, split_summary  # noqa: E402

RAW = ROOT / "data" / "raw" / "HIV.csv"
CLEAN = ROOT / "data" / "processed" / "hiv_clean.csv"
SPLIT_DIR = ROOT / "data" / "processed" / "splits"
RESULTS = ROOT / "results"

# The three seeds used for every reported mean +/- std in this project.
SEEDS = (0, 1, 2)


def build_splits(df: pd.DataFrame) -> dict[str, object]:
    """All partitions used anywhere in the project, keyed by a stable name."""
    splits: dict[str, object] = {
        "scaffold_deterministic": scaffold_split(df["scaffold"], seed=None),
    }
    for seed in SEEDS:
        splits[f"scaffold_random_seed{seed}"] = scaffold_split(df["scaffold"], seed=seed)
    # Leakage demonstration only -- never a headline result.
    for seed in SEEDS:
        splits[f"random_seed{seed}"] = random_split(len(df), seed=seed)
    return splits


def main() -> None:
    if not RAW.exists():
        raise SystemExit(f"missing {RAW}\nrun: python scripts/download_data.py")

    df, report = prepare_dataset(RAW, cache_csv=CLEAN, force=True)
    print("cleaning report")
    print("-" * 46)
    for line in report.as_lines():
        print("  " + line)
    if report.unparseable_smiles:
        print("  examples of unparseable SMILES:")
        for smi in report.unparseable_smiles[:3]:
            print(f"    {smi[:70]}")

    summary = dataset_summary(df)
    print("\ndataset summary")
    print("-" * 46)
    for key, value in summary.items():
        shown = f"{value:.4f}" if isinstance(value, float) else value
        print(f"  {key:<24}: {shown}")

    RESULTS.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([summary]).to_csv(RESULTS / "dataset_summary.csv", index=False)

    SPLIT_DIR.mkdir(parents=True, exist_ok=True)
    splits = build_splits(df)
    frames = []
    for name, split in splits.items():
        np.savez(
            SPLIT_DIR / f"{name}.npz",
            train=split.train,
            valid=split.valid,
            test=split.test,
        )
        frames.append(split_summary(df, split).assign(split_name=name))

    split_table = pd.concat(frames, ignore_index=True)
    split_table.to_csv(RESULTS / "split_summary.csv", index=False)

    print("\nper-split class balance")
    print("-" * 46)
    shown = split_table[split_table["split_name"].isin(["scaffold_deterministic", "random_seed0"])]
    print(
        shown[["split_name", "split", "n_molecules", "frac_of_total", "n_active", "positive_rate", "n_scaffolds"]]
        .to_string(index=False, float_format=lambda v: f"{v:.4f}")
    )
    print(f"\nwrote {len(splits)} split files to {SPLIT_DIR.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
