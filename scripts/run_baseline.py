"""Stage 2: fingerprint baselines -- random forest and logistic regression.

Protocol, which is the part that matters more than the models:

  train        fit the model
  validation   choose hyperparameters, by AUPRC
  test         scored exactly once per configuration, never used to choose
               anything

The model is NOT refit on train+validation after selection. Refitting is
common and usually fine, but keeping train fixed means the reported test score
belongs to a model whose training set never touched the data used to pick its
hyperparameters, which is the cleaner story to defend.

Outputs:
    results/baseline_runs.csv     one row per (split, model) with test metrics
    results/baseline_summary.csv  mean +/- std across the scaffold_random seeds
    results/baseline_selection.csv  the validation scores behind each choice
"""

from __future__ import annotations

import argparse
import pathlib
import sys
import time

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluate import bootstrap_ci, evaluate_scores, summarise_runs  # noqa: E402
from src.features import featurise_cached, fingerprint_stats  # noqa: E402

CLEAN = ROOT / "data" / "processed" / "hiv_clean.csv"
FP_CACHE = ROOT / "data" / "processed" / "morgan_r2_2048.npy"
SPLIT_DIR = ROOT / "data" / "processed" / "splits"
RESULTS = ROOT / "results"
PREDICTIONS = RESULTS / "predictions"

# The deterministic split is the headline; the three seeded splits give error
# bars; one random split is kept purely to quantify the leakage being avoided.
SPLITS = (
    "scaffold_deterministic",
    "scaffold_random_seed0",
    "scaffold_random_seed1",
    "scaffold_random_seed2",
    "random_seed0",
)

# Deliberately small grids. A large search would blow the CPU budget and, with
# only ~100-200 validation actives, would mostly be fitting noise.
RF_GRID = (
    {"max_features": "sqrt"},
    {"max_features": 0.05},
)
# scikit-learn 1.10 deprecated `C` in favour of `alpha = 1 / C`, and deprecated
# the liblinear solver. These three values are the old C = 0.03 / 0.3 / 3.0,
# i.e. strong to weak L2 regularisation.
LR_GRID = (
    {"alpha": 33.333},
    {"alpha": 3.333},
    {"alpha": 0.333},
)


def load_split(name: str) -> dict[str, np.ndarray]:
    with np.load(SPLIT_DIR / f"{name}.npz") as handle:
        return {k: handle[k] for k in ("train", "valid", "test")}


def fit_random_forest(x_train, y_train, params: dict, seed: int, n_estimators: int, class_weight):
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        random_state=seed,
        n_jobs=-1,
        class_weight=class_weight,
        **params,
    )
    model.fit(x_train, y_train)
    return model


def fit_logistic_regression(x_train, y_train, params: dict, seed: int, class_weight):
    model = LogisticRegression(
        max_iter=2000,
        random_state=seed,
        class_weight=class_weight,
        **params,
    )
    model.fit(x_train, y_train)
    return model


def run_one_split(
    split_name: str,
    features: np.ndarray,
    sparse_features: sparse.csr_matrix,
    y: np.ndarray,
    model_seed: int,
    n_estimators: int,
    class_weight,
    out_prefix: str,
    verbose: bool = True,
) -> tuple[list[dict], list[dict]]:
    idx = load_split(split_name)
    y_train, y_valid, y_test = (y[idx[k]] for k in ("train", "valid", "test"))

    runs: list[dict] = []
    selections: list[dict] = []

    for family in ("random_forest", "logistic_regression"):
        grid = RF_GRID if family == "random_forest" else LR_GRID
        best = None
        for params in grid:
            started = time.time()
            if family == "random_forest":
                model = fit_random_forest(
                    features[idx["train"]], y_train, params, model_seed, n_estimators, class_weight
                )
                valid_score = model.predict_proba(features[idx["valid"]])[:, 1]
            else:
                model = fit_logistic_regression(
                    sparse_features[idx["train"]], y_train, params, model_seed, class_weight
                )
                valid_score = model.predict_proba(sparse_features[idx["valid"]])[:, 1]
            elapsed = time.time() - started
            valid_metrics = evaluate_scores(y_valid, valid_score)
            selections.append(
                {
                    "split_name": split_name,
                    "model": family,
                    "params": str(params),
                    "valid_auprc": valid_metrics["auprc"],
                    "valid_auroc": valid_metrics["auroc"],
                    "fit_seconds": round(elapsed, 1),
                }
            )
            if verbose:
                print(
                    f"  {family:<20} {str(params):<26} "
                    f"valid AUPRC={valid_metrics['auprc']:.4f} "
                    f"AUROC={valid_metrics['auroc']:.4f}  ({elapsed:.0f}s)"
                )
            if best is None or valid_metrics["auprc"] > best["valid_auprc"]:
                best = {"params": params, "valid_auprc": valid_metrics["auprc"], "model": model}

        # Selection is complete; only now does the test set get touched.
        matrix = features if family == "random_forest" else sparse_features
        test_score = best["model"].predict_proba(matrix[idx["test"]])[:, 1]
        # Keep the raw test scores: precision-recall curves cannot be
        # reconstructed from summary metrics, and regenerating them means
        # retraining.
        # Keyed on the run's prefix; see the note in run_gnn.py.
        out_dir = PREDICTIONS / out_prefix
        out_dir.mkdir(parents=True, exist_ok=True)
        np.savez(
            out_dir / f"{split_name}__{family}.npz",
            y_true=y_test,
            y_score=test_score,
        )
        metrics = evaluate_scores(y_test, test_score)
        lo, hi = bootstrap_ci(y_test, test_score, metric="auprc", seed=model_seed)
        runs.append(
            {
                "split_name": split_name,
                "split_family": "random" if split_name.startswith("random") else "scaffold",
                "model": family,
                "chosen_params": str(best["params"]),
                "model_seed": model_seed,
                "class_weight": str(class_weight),
                "valid_auprc": best["valid_auprc"],
                **metrics,
                "auprc_ci_low": lo,
                "auprc_ci_high": hi,
            }
        )
        if verbose:
            print(
                f"  -> {family:<20} TEST AUROC={metrics['auroc']:.4f} "
                f"AUPRC={metrics['auprc']:.4f} [{lo:.4f}, {hi:.4f}] "
                f"EF1%={metrics['ef_1pct']:.1f}"
            )
    return runs, selections


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-estimators", type=int, default=300)
    parser.add_argument("--model-seed", type=int, default=0)
    parser.add_argument(
        "--class-weight",
        default="none",
        choices=["none", "balanced"],
        help="stage 4 runs both; the stage 2 headline uses none",
    )
    parser.add_argument("--splits", nargs="*", default=list(SPLITS))
    parser.add_argument("--out-prefix", default="baseline")
    args = parser.parse_args()

    class_weight = None if args.class_weight == "none" else "balanced"

    if not CLEAN.exists():
        raise SystemExit(f"missing {CLEAN}\nrun: python scripts/prepare_data.py")

    df = pd.read_csv(CLEAN)
    y = df["y"].to_numpy()

    started = time.time()
    features = featurise_cached(df["smiles"].to_numpy(), FP_CACHE)
    print(f"fingerprints: {features.shape} in {time.time() - started:.0f}s")
    for key, value in fingerprint_stats(features).items():
        shown = f"{value:.4f}" if isinstance(value, float) else value
        print(f"  {key:<22}: {shown}")

    # liblinear is far faster on a sparse matrix; the dense copy stays for the
    # random forest, which cannot consume sparse input efficiently.
    sparse_features = sparse.csr_matrix(features)

    all_runs: list[dict] = []
    all_selections: list[dict] = []
    for split_name in args.splits:
        print(f"\n{split_name}")
        runs, selections = run_one_split(
            split_name, features, sparse_features, y, args.model_seed,
            args.n_estimators, class_weight, args.out_prefix,
        )
        all_runs.extend(runs)
        all_selections.extend(selections)

    RESULTS.mkdir(parents=True, exist_ok=True)
    runs_frame = pd.DataFrame(all_runs)
    runs_frame.to_csv(RESULTS / f"{args.out_prefix}_runs.csv", index=False)
    pd.DataFrame(all_selections).to_csv(RESULTS / f"{args.out_prefix}_selection.csv", index=False)

    seeded = runs_frame[runs_frame["split_name"].str.startswith("scaffold_random")]
    if not seeded.empty:
        summary = summarise_runs(seeded.to_dict("records"), group_keys=("model",))
        summary.to_csv(RESULTS / f"{args.out_prefix}_summary.csv", index=False)
        print("\nscaffold_random, mean +/- std across 3 split seeds")
        print("-" * 64)
        for _, row in summary.iterrows():
            print(
                f"  {row['model']:<20} AUROC={row['auroc_mean']:.4f}+/-{row['auroc_std']:.4f}  "
                f"AUPRC={row['auprc_mean']:.4f}+/-{row['auprc_std']:.4f}"
            )

    print(f"\ntotal wall time: {time.time() - started:.0f}s")


if __name__ == "__main__":
    main()
