"""Stage 3: train the graph neural network on the same splits as the baseline.

Protocol matches stage 2 exactly -- same split files, same metrics, same
"test is scored once" rule -- so the comparison is like for like.

One deliberate difference in how hyperparameters are handled. The baseline
searched a small grid; here the architecture is fixed a priori (3 layers, 64
hidden units, dropout 0.2, lr 1e-3) and the only quantity selected on
validation is **the epoch to stop at**, by validation AUPRC. Searching
architectures as well would multiply an already CPU-bound job. This is
recorded as a limitation: the baseline received a modest hyperparameter
search and the network effectively did not, which if anything biases the
comparison in the baseline's favour. Stating that is better than quietly
tuning the network harder and claiming a win.

Two kinds of repetition, because they answer different questions:
  --model-seeds on the deterministic split   -> how much the training run varies
  one seed on each scaffold_random split     -> how much the held-out chemistry varies

Outputs:
    results/gnn_runs.csv        one row per (split, model seed)
    results/gnn_summary.csv     mean +/- std per split family
    results/gnn_curves.csv      per-epoch train loss and validation AUPRC
"""

from __future__ import annotations

import argparse
import pathlib
import random
import sys
import time

import numpy as np
import pandas as pd
import torch
from torch import nn

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluate import bootstrap_ci, evaluate_scores  # noqa: E402
from src.gnn import GIN  # noqa: E402
from src.graph import build_graphs, collate, graph_stats  # noqa: E402

CLEAN = ROOT / "data" / "processed" / "hiv_clean.csv"
SPLIT_DIR = ROOT / "data" / "processed" / "splits"
RESULTS = ROOT / "results"
PREDICTIONS = RESULTS / "predictions"


def set_seed(seed: int) -> None:
    """Everything stochastic in one place: weight init, dropout, shuffling.

    Seeding the generators is not sufficient on its own. The GINE layer
    aggregates with index_add_, which PyTorch documents as non-deterministic:
    when several threads add into the same row, the summation order varies
    between runs, and floating-point addition is not associative. Two runs
    with identical seeds then diverge in the last bits of the first epoch's
    loss, and that difference compounds. Because early stopping selects on a
    noisy validation curve, a difference far below any meaningful tolerance
    flips which epoch is chosen, and the test score moves with it.

    Observed directly: two runs of this script with the same seed gave epoch-0
    losses of 0.225786 and 0.226585, and whole-run test AUPRC differing by
    more than the spread across seeds.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.use_deterministic_algorithms(True)


def iterate_batches(graphs, indices, batch_size, rng=None):
    order = np.asarray(indices)
    if rng is not None:
        order = rng.permutation(order)
    for start in range(0, len(order), batch_size):
        chunk = order[start : start + batch_size]
        yield collate([graphs[i] for i in chunk])


@torch.no_grad()
def predict(model: nn.Module, graphs, indices, batch_size: int) -> np.ndarray:
    model.eval()
    scores = []
    for batch in iterate_batches(graphs, indices, batch_size):
        scores.append(torch.sigmoid(model(batch)).numpy())
    return np.concatenate(scores)


def train_one(
    graphs,
    idx: dict[str, np.ndarray],
    y: np.ndarray,
    seed: int,
    hidden_dim: int,
    n_layers: int,
    dropout: float,
    lr: float,
    batch_size: int,
    max_epochs: int,
    patience: int,
    pos_weight: float | None,
    verbose: bool = True,
) -> tuple[nn.Module, list[dict], int]:
    """Train with early stopping on validation AUPRC.

    The best epoch's weights are kept, not the last epoch's -- otherwise
    'early stopping' would only stop late, never restore.
    """
    set_seed(seed)
    model = GIN(hidden_dim=hidden_dim, n_layers=n_layers, dropout=dropout)
    optimiser = torch.optim.Adam(model.parameters(), lr=lr)
    weight = None if pos_weight is None else torch.tensor([pos_weight])
    criterion = nn.BCEWithLogitsLoss(pos_weight=weight)
    rng = np.random.default_rng(seed)

    best_auprc = -1.0
    best_state = None
    best_epoch = -1
    curves: list[dict] = []

    for epoch in range(max_epochs):
        model.train()
        total_loss, n_seen = 0.0, 0
        started = time.time()
        for batch in iterate_batches(graphs, idx["train"], batch_size, rng):
            optimiser.zero_grad()
            loss = criterion(model(batch), batch.y)
            loss.backward()
            optimiser.step()
            total_loss += loss.detach().item() * batch.n_graphs
            n_seen += batch.n_graphs

        valid_scores = predict(model, graphs, idx["valid"], batch_size)
        valid_metrics = evaluate_scores(y[idx["valid"]], valid_scores)
        curves.append(
            {
                "epoch": epoch,
                "train_loss": total_loss / n_seen,
                "valid_auprc": valid_metrics["auprc"],
                "valid_auroc": valid_metrics["auroc"],
                "seconds": round(time.time() - started, 1),
            }
        )
        if verbose:
            print(
                f"    epoch {epoch:>3}  loss={total_loss / n_seen:.4f}  "
                f"valid AUPRC={valid_metrics['auprc']:.4f} "
                f"AUROC={valid_metrics['auroc']:.4f}  ({time.time() - started:.0f}s)"
            )

        if valid_metrics["auprc"] > best_auprc:
            best_auprc = valid_metrics["auprc"]
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            best_epoch = epoch
        elif epoch - best_epoch >= patience:
            if verbose:
                print(f"    early stop: no improvement for {patience} epochs")
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, curves, best_epoch


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--n-layers", type=int, default=3)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--max-epochs", type=int, default=40)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument(
        "--pos-weight",
        default=None,
        help=(
            "stage 4 ablation. A float, or 'balanced' for the train set's "
            "negative-to-positive ratio, matching what scikit-learn's "
            "class_weight='balanced' does for the baselines. Omit for no "
            "class weighting."
        ),
    )
    parser.add_argument("--splits", nargs="*", default=["scaffold_deterministic"])
    parser.add_argument("--model-seeds", nargs="*", type=int, default=[0])
    parser.add_argument("--out-prefix", default="gnn")
    args = parser.parse_args()

    if not CLEAN.exists():
        raise SystemExit(f"missing {CLEAN}\nrun: python scripts/prepare_data.py")

    df = pd.read_csv(CLEAN)
    y = df["y"].to_numpy()

    started = time.time()
    graphs = build_graphs(df["smiles"].to_numpy(), y)
    print(f"built {len(graphs)} molecular graphs in {time.time() - started:.0f}s")
    for key, value in graph_stats(graphs).items():
        shown = f"{value:.2f}" if isinstance(value, float) else value
        print(f"  {key:<22}: {shown}")

    print(f"\nmodel parameters: {GIN(args.hidden_dim, args.n_layers, args.dropout).n_parameters():,}")

    runs: list[dict] = []
    all_curves: list[dict] = []
    for split_name in args.splits:
        with np.load(SPLIT_DIR / f"{split_name}.npz") as handle:
            idx = {k: handle[k] for k in ("train", "valid", "test")}
        if args.pos_weight is None:
            pos_weight = None
        elif args.pos_weight == "balanced":
            # n_negative / n_positive on this split's train set, the same
            # quantity scikit-learn uses for class_weight='balanced'.
            y_train = y[idx["train"]]
            pos_weight = float((len(y_train) - y_train.sum()) / y_train.sum())
            print(f"  pos_weight (balanced) = {pos_weight:.2f}")
        else:
            pos_weight = float(args.pos_weight)

        for seed in args.model_seeds:
            print(f"\n{split_name}  model seed {seed}")
            model, curves, best_epoch = train_one(
                graphs, idx, y, seed,
                args.hidden_dim, args.n_layers, args.dropout, args.lr,
                args.batch_size, args.max_epochs, args.patience, pos_weight,
            )
            for row in curves:
                all_curves.append({"split_name": split_name, "model_seed": seed, **row})

            test_scores = predict(model, graphs, idx["test"], args.batch_size)
            # Raw scores are kept so precision-recall curves can be drawn
            # without retraining.
            # Keyed on the run's prefix: without it the stage 4 ablation
            # overwrites the stage 3 predictions, silently, because the
            # split and model names are identical.
            out_dir = PREDICTIONS / args.out_prefix
            out_dir.mkdir(parents=True, exist_ok=True)
            np.savez(
                out_dir / f"{split_name}__gin_seed{seed}.npz",
                y_true=y[idx["test"]],
                y_score=test_scores,
            )
            metrics = evaluate_scores(y[idx["test"]], test_scores)
            lo, hi = bootstrap_ci(y[idx["test"]], test_scores, metric="auprc", seed=seed)
            runs.append(
                {
                    "split_name": split_name,
                    "split_family": "random" if split_name.startswith("random") else "scaffold",
                    "model": "gin",
                    "model_seed": seed,
                    "best_epoch": best_epoch,
                    "pos_weight": pos_weight,
                    "valid_auprc": max(c["valid_auprc"] for c in curves),
                    **metrics,
                    "auprc_ci_low": lo,
                    "auprc_ci_high": hi,
                }
            )
            print(
                f"  -> best epoch {best_epoch}  TEST AUROC={metrics['auroc']:.4f} "
                f"AUPRC={metrics['auprc']:.4f} [{lo:.4f}, {hi:.4f}] "
                f"EF1%={metrics['ef_1pct']:.1f}"
            )

    RESULTS.mkdir(parents=True, exist_ok=True)
    runs_frame = pd.DataFrame(runs)
    runs_frame.to_csv(RESULTS / f"{args.out_prefix}_runs.csv", index=False)
    pd.DataFrame(all_curves).to_csv(RESULTS / f"{args.out_prefix}_curves.csv", index=False)

    metrics_cols = ["auroc", "auprc", "ef_1pct"]
    summary = (
        runs_frame.assign(
            group=np.where(
                runs_frame["split_name"].str.startswith("scaffold_random"),
                "scaffold_random",
                runs_frame["split_name"],
            )
        )
        .groupby("group")[metrics_cols]
        .agg(["mean", "std", "count"])
    )
    summary.columns = ["_".join(c) for c in summary.columns]
    summary.reset_index().to_csv(RESULTS / f"{args.out_prefix}_summary.csv", index=False)

    print("\nsummary")
    print("-" * 64)
    for group, row in summary.iterrows():
        print(
            f"  {group:<24} AUROC={row['auroc_mean']:.4f}+/-{row['auroc_std']:.4f}  "
            f"AUPRC={row['auprc_mean']:.4f}+/-{row['auprc_std']:.4f}  n={int(row['auroc_count'])}"
        )
    print(f"\ntotal wall time: {time.time() - started:.0f}s")


if __name__ == "__main__":
    main()
