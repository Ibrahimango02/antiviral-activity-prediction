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
from scipy import stats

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

    # Explicit about which run each prediction set comes from: the stage 4
    # ablation previously overwrote these files because the path did not say.
    scores = {}
    for folder in ("baseline", "gnn_det"):
        for path in sorted((PREDICTIONS / folder).glob(f"{SPLIT}__*.npz")):
            scores[path.stem.split("__", 1)[1]] = np.load(path)["y_score"]
    required = {"random_forest", "logistic_regression", "gin_seed0", "gin_seed1", "gin_seed2"}
    missing = required - scores.keys()
    if missing:
        raise SystemExit(f"missing unweighted predictions: {sorted(missing)}")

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
    print("\n--- class weighting vs structural isolation of actives ---")
    weighted = {}
    for path in sorted((PREDICTIONS / "gnnw_det").glob(f"{SPLIT}__*.npz")):
        weighted[path.stem.split("__", 1)[1]] = np.load(path)["y_score"]
    if len(weighted) != 3:
        raise SystemExit("expected three weighted GIN seeds in predictions/gnnw_det")

    frame["score_gin_weighted"] = np.mean(list(weighted.values()), axis=0)

    # The Stage 4 log offers this as an interpretation: weighting forces the
    # model to accommodate actives unlike any other active, at a cost to
    # ranking. If true, weighting should damage the ranking of isolated
    # actives more than that of actives with a close analogue in training.
    actives = frame[frame.y == 1].copy()
    actives["rank_un"] = frame["score_gin"].rank(pct=True)[actives.index]
    actives["rank_we"] = frame["score_gin_weighted"].rank(pct=True)[actives.index]
    actives["rank_shift"] = actives.rank_we - actives.rank_un

    median = actives.nn_train_active.median()
    isolated = actives[actives.nn_train_active < median]
    similar = actives[actives.nn_train_active >= median]
    print(
        "test actives: %d, similarity to nearest TRAIN ACTIVE mean %.3f median %.3f"
        % (len(actives), actives.nn_train_active.mean(), median)
    )
    print(
        "  isolated actives (n=%d): mean percentile %.3f -> %.3f  (shift %+.3f)"
        % (len(isolated), isolated.rank_un.mean(), isolated.rank_we.mean(), isolated.rank_shift.mean())
    )
    print(
        "  similar  actives (n=%d): mean percentile %.3f -> %.3f  (shift %+.3f)"
        % (len(similar), similar.rank_un.mean(), similar.rank_we.mean(), similar.rank_shift.mean())
    )
    t, pv = stats.ttest_ind(isolated.rank_shift, similar.rank_shift)
    print("  difference in shift: t=%.2f  p=%.3f" % (t, pv))
    corr = stats.spearmanr(actives.nn_train_active, actives.rank_shift)
    print(
        "  spearman(similarity to train active, rank shift) rho=%.3f p=%.3f"
        % (corr.statistic, corr.pvalue)
    )

    frame.drop(columns=["bucket"]).to_csv(RESULTS / "error_test_molecules.csv", index=False)
    print("\nwrote results/error_confident_mistakes.csv, error_by_similarity.csv, error_test_molecules.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
