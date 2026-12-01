"""Command-line cross-validation for sample-aligned CSV files."""

import argparse
import json
from pathlib import Path
import pandas as pd

from .model import ModelConfig
from .training import cross_validate


def load_csvs(labels_path: str, omics_spec: list[str], label_column: str):
    labels = pd.read_csv(labels_path, index_col=0)
    if labels.index.has_duplicates or label_column not in labels:
        raise ValueError("labels must have unique sample IDs and the requested label column")
    omics = {}
    for spec in omics_spec:
        if "=" not in spec:
            raise ValueError("use --omics NAME=FILE.csv")
        name, path = spec.split("=", 1)
        if not name or name in omics:
            raise ValueError("omics names must be nonempty and unique")
        frame = pd.read_csv(path, index_col=0)
        if frame.index.has_duplicates or not labels.index.equals(frame.index):
            raise ValueError(f"{name}: sample IDs and row order must exactly match labels")
        try:
            omics[name] = frame.astype(float)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} must contain numeric features") from exc
    if labels[label_column].isna().any():
        raise ValueError("labels contain missing values")
    return omics, labels[label_column].to_numpy()


def main(argv=None):
    parser = argparse.ArgumentParser(description="Leakage-safe DMOIT cross-validation")
    parser.add_argument("--labels", required=True, help="CSV with sample IDs as first column")
    parser.add_argument("--label-column", default="label")
    parser.add_argument("--omics", action="append", required=True, metavar="NAME=FILE.csv")
    parser.add_argument("--features", type=int, default=100, help="features retained per omics")
    parser.add_argument("--imputation", choices=["gain", "median"], default="gain")
    parser.add_argument("--missing-zeros", action="append", default=[], metavar="NAME")
    parser.add_argument("--gain-epochs", type=int, default=100)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--embed-dim", type=int, default=64)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--num-blocks", type=int, default=2)
    parser.add_argument("--num-tokens", type=int, default=8)
    parser.add_argument("--dense-dim", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["cpu", "cuda", "mps"], default=None)
    parser.add_argument("--output", type=Path, help="save per-fold metrics as JSON")
    args = parser.parse_args(argv)
    omics, labels = load_csvs(args.labels, args.omics, args.label_column)
    if any(name not in omics for name in args.missing_zeros):
        parser.error("--missing-zeros must name a supplied omics matrix")
    config = ModelConfig(args.embed_dim, args.num_heads, args.num_blocks,
                         args.num_tokens, args.dense_dim, args.dropout)
    rows = cross_validate(
        omics, labels, n_splits=args.folds, model_config=config,
        preprocessor_options={"n_features": args.features, "imputation": args.imputation,
                              "missing_zeros": tuple(args.missing_zeros),
                              "gain_epochs": args.gain_epochs, "random_state": args.seed},
        epochs=args.epochs, batch_size=args.batch_size,
        learning_rate=args.learning_rate, seed=args.seed, device=args.device)
    means = {key: sum(r[key] for r in rows if r[key] is not None) /
             sum(r[key] is not None for r in rows)
             for key in ("accuracy", "weighted_f1", "roc_auc")
             if any(r[key] is not None for r in rows)}
    report = {"folds": rows, "mean": means}
    result = json.dumps(report, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(result + "\n")
    print(result)


if __name__ == "__main__":
    main()
