"""Stage 4 error analysis on the deterministic scaffold split.

Three questions:
  1. What do the confident mistakes look like?
  2. Does performance depend on how unlike the training set a molecule is?
  3. Does class weighting damage predictions on structurally isolated
     actives? The Stage 4 log offers label noise on isolated actives as an
     interpretation of why weighting hurt; this tests it rather than
     asserting it.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.features import featurise_cached  # noqa: E402

RESULTS = ROOT / "results"
PREDICTIONS = RESULTS / "predictions"
SPLIT = "scaffold_deterministic"


def max_tanimoto(query: np.ndarray, reference: np.ndarray, chunk: int = 256) -> np.ndarray:
    """Greatest Tanimoto similarity from each query row to any reference row."""
    q = query.astype(np.float32)
    r = reference.astype(np.float32)
    r_bits = r.sum(1)
    out = np.empty(len(q), dtype=np.float32)
    for start in range(0, len(q), chunk):
        block = q[start : start + chunk]
        intersection = block @ r.T
        union = block.sum(1)[:, None] + r_bits[None, :] - intersection
        out[start : start + chunk] = (intersection / np.maximum(union, 1)).max(1)
    return out


def main() -> int:
    clean = pd.read_csv(ROOT / "data" / "processed" / "hiv_clean.csv")
    features = featurise_cached(
        clean["smiles"].tolist(),
        ROOT / "data" / "processed" / "morgan_r2_2048.npy",
    )
    idx = np.load(ROOT / "data" / "processed" / "splits" / f"{SPLIT}.npz")
    train, test = idx["train"], idx["test"]
    y = clean["y"].values

    scores = {}
    for path in sorted(PREDICTIONS.glob(f"{SPLIT}__*.npz")):
        scores[path.stem.split("__", 1)[1]] = np.load(path)["y_score"]

    frame = clean.iloc[test].reset_index(drop=True)
    frame["y"] = y[test]
    for name, s in scores.items():
        frame[f"score_{name}"] = s

    # Average the three GIN seeds for a single per-molecule number; the
    # seed spread is reported elsewhere and is not the question here.
    gin_cols = [c for c in frame.columns if c.startswith("score_gin_seed")]
    frame["score_gin"] = frame[gin_cols].mean(axis=1)

    print("computing nearest-neighbour similarities ...")
    frame["nn_train"] = max_tanimoto(features[test], features[train])
    train_actives = train[y[train] == 1]
    frame["nn_train_active"] = max_tanimoto(features[test], features[train_actives])

    # ---- 1. confident mistakes -------------------------------------------
    models = ["random_forest", "logistic_regression", "gin"]
    rows = []
    for m in models:
        col = f"score_{m}"
        fp = frame[frame.y == 0].nlargest(5, col)
        fn = frame[frame.y == 1].nsmallest(5, col)
        for kind, sub in [("false_positive", fp), ("false_negative", fn)]:
            for _, r in sub.iterrows():
                rows.append(
                    {
                        "model": m,
                        "kind": kind,
                        "score": round(float(r[col]), 4),
                        "nn_train": round(float(r.nn_train), 3),
                        "n_heavy_atoms": int(r.n_heavy_atoms),
                        "scaffold_size": int(r.scaffold_size),
                        "smiles": r.smiles,
                    }
                )
    mistakes = pd.DataFrame(rows)
    mistakes.to_csv(RESULTS / "error_confident_mistakes.csv", index=False)

    print("\n--- confident mistakes: similarity to the nearest training molecule ---")
    print(
        mistakes.groupby(["model", "kind"])["nn_train"]
        .agg(["mean", "min", "max"])
        .round(3)
        .to_string()
    )
    print("\ntest set overall: nn_train mean %.3f" % frame.nn_train.mean())

    # ---- 2. performance by similarity to training ------------------------
    from src.evaluate import evaluate_scores

    frame["bucket"] = pd.qcut(
        frame.nn_train, 4, labels=["most isolated", "Q2", "Q3", "most similar"]
    )
    print("\n--- performance by similarity to the training set (quartiles) ---")
    bucket_rows = []
    for name, sub in frame.groupby("bucket", observed=True):
        row = {"bucket": name, "n": len(sub), "n_active": int(sub.y.sum())}
        for m in models:
            if sub.y.nunique() < 2:
                row[m] = np.nan
                continue
            row[m] = round(evaluate_scores(sub.y.values, sub[f"score_{m}"].values)["auprc"], 4)
        row["nn_train_mean"] = round(float(sub.nn_train.mean()), 3)
        bucket_rows.append(row)
    buckets = pd.DataFrame(bucket_rows)
    buckets.to_csv(RESULTS / "error_by_similarity.csv", index=False)
    print(buckets.to_string(index=False))

    # ---- 3. does weighting damage isolated actives? ----------------------
    wpath = PREDICTIONS / f"{SPLIT}__gin_seed0.npz"
    print("\n--- class weighting vs structural isolation of actives ---")
    weighted_files = sorted(PREDICTIONS.glob(f"{SPLIT}__ginw_seed*.npz"))
    if not weighted_files:
        print(
            "weighted predictions were not saved under a distinct name, so this\n"
            "test cannot run from stored files; see note in the log."
        )
    actives = frame[frame.y == 1]
    print(
        "test actives: %d, mean similarity to nearest TRAIN ACTIVE %.3f (median %.3f)"
        % (len(actives), actives.nn_train_active.mean(), actives.nn_train_active.median())
    )
    rank = frame["score_random_forest"].rank(pct=True)
    frame["rf_pct"] = rank
    iso = actives.nn_train_active < actives.nn_train_active.median()
    print(
        "actives isolated from train actives: mean forest percentile %.3f\n"
        "actives close to a train active:     mean forest percentile %.3f"
        % (
            frame.loc[actives.index[iso], "rf_pct"].mean(),
            frame.loc[actives.index[~iso], "rf_pct"].mean(),
        )
    )

    frame.drop(columns=["bucket"]).to_csv(RESULTS / "error_test_molecules.csv", index=False)
    print("\nwrote results/error_confident_mistakes.csv, error_by_similarity.csv, error_test_molecules.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
