from __future__ import annotations

import pathlib
import sys

import pandas as pd
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

CLEAN = ROOT / "data" / "processed" / "hiv_clean.csv"


@pytest.fixture(scope="session")
def clean_df() -> pd.DataFrame:
    """The real cleaned dataset.

    Skips rather than fails when the data has not been prepared yet, so the
    fast synthetic tests still run on a fresh clone.
    """
    if not CLEAN.exists():
        pytest.skip("run scripts/download_data.py then scripts/prepare_data.py first")
    return pd.read_csv(CLEAN)


@pytest.fixture
def toy_scaffolds() -> list[str]:
    """A tiny hand-built scaffold column with a known group structure.

    20 rows: one group of 8, one of 6, one of 4, and two singletons.
    """
    return ["A"] * 8 + ["B"] * 6 + ["C"] * 4 + ["D", "E"]
