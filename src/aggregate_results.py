"""Aggregate per-model evaluation results into a single master CSV.

Usage:
    python -m src.aggregate_results \
        --results_dirs train_results_nodulemnist train_results_lidc \
        --output results/master_results.csv
"""

import argparse
import os
import pickle
import re

import pandas as pd


def _infer_dataset(results_dir: str) -> str:
    name = os.path.basename(results_dir.rstrip("/"))
    for key in ("nodulemnist", "lidc"):
        if key in name:
            return key
    return name


def _extract_metrics(pkl_path: str):
    try:
        with open(pkl_path, "rb") as f:
            data = pickle.load(f)
    except Exception as e:
        print(f"  WARNING: could not load {pkl_path}: {e}")
        return None

    before = data.get("test_results_uncalibrated", {}).get("metrics", {})
    after  = data.get("test_results_calibrated",   {}).get("metrics", {})

    return {
        "optimal_temperature":        data.get("optimal_temperature"),
        "val_ece_before":             data.get("val_ece_before"),
        "val_ece_after":              data.get("val_ece_after"),
        # --- uncalibrated ---
        "accuracy_before":            before.get("accuracy"),
        "precision_before":           before.get("precision"),
        "recall_before":              before.get("recall"),
        "f1_before":                  before.get("f1"),
        "auc_before":                 before.get("auc"),
        "ece_before":                 before.get("ece"),
        "mce_before":                 before.get("mce"),
        "brier_before":               before.get("brier_score"),
        # --- calibrated ---
        "accuracy_after":             after.get("accuracy"),
        "precision_after":            after.get("precision"),
        "recall_after":               after.get("recall"),
        "f1_after":                   after.get("f1"),
        "auc_after":                  after.get("auc"),
        "ece_after":                  after.get("ece"),
        "mce_after":                  after.get("mce"),
        "brier_after":                after.get("brier_score"),
        "unc_error_correlation":      after.get("unc_error_correlation"),
        "unc_error_spearman":         after.get("unc_error_spearman"),
        "auroc_error_detection":      after.get("auroc_error_detection"),
        "error_rate_top_quantile":    after.get("error_rate_top_quantile"),
        "uncertainty_separation":     after.get("uncertainty_separation"),
        "confidence_gap":             after.get("confidence_gap"),
        "uncertainty_source":         after.get("uncertainty_source"),
        "aurc":                       after.get("aurc"),
        "referral_acc_10":            after.get("referral_acc_10"),
        "referral_acc_20":            after.get("referral_acc_20"),
        "referral_acc_30":            after.get("referral_acc_30"),
    }


def _parse_subdir_name(subdir_name: str) -> tuple[str, str]:
    """Split 'DenseNet121_BNN_mc_dropout' → (model, mode)."""
    modes = ("baseline", "mc_dropout", "evidential", "static_weights", "calibration_aware")
    for mode in modes:
        if subdir_name.endswith("_" + mode):
            model = subdir_name[: -(len(mode) + 1)]
            return model, mode
    return subdir_name, "unknown"


def aggregate(results_dirs: list[str], output_path: str) -> pd.DataFrame:
    rows = []
    for results_dir in results_dirs:
        if not os.path.isdir(results_dir):
            print(f"WARNING: directory not found — {results_dir}")
            continue
        dataset = _infer_dataset(results_dir)
        print(f"\n[{dataset}]  scanning {results_dir}")

        for subdir_name in sorted(os.listdir(results_dir)):
            pkl_path = os.path.join(results_dir, subdir_name, "calibration_results.pkl")
            if not os.path.isfile(pkl_path):
                continue

            model, mode = _parse_subdir_name(subdir_name)
            metrics = _extract_metrics(pkl_path)
            if metrics is None:
                continue

            rows.append({"dataset": dataset, "model": model, "mode": mode, **metrics})
            print(f"  {model} / {mode}")

    if not rows:
        print("No results found.")
        return pd.DataFrame()

    df = pd.DataFrame(rows)
    mode_order = {m: i for i, m in enumerate(
        ["baseline", "mc_dropout", "evidential", "static_weights", "calibration_aware"]
    )}
    df["_mode_sort"] = df["mode"].map(mode_order).fillna(99)
    df = df.sort_values(["dataset", "model", "_mode_sort"]).drop("_mode_sort", axis=1)
    df = df.reset_index(drop=True)

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"\nMaster CSV saved to: {output_path}  ({len(df)} rows)")
    return df


def main():
    parser = argparse.ArgumentParser(description="Aggregate evaluation results into master CSV")
    parser.add_argument(
        "--results_dirs", nargs="+",
        default=["train_results_nodulemnist", "train_results_lidc"],
        help="One or more per-dataset result directories",
    )
    parser.add_argument("--output", default="results/master_results.csv")
    args = parser.parse_args()

    df = aggregate(args.results_dirs, args.output)
    if not df.empty:
        print(df[["dataset", "model", "mode", "accuracy_after", "ece_after", "auroc_error_detection"]].to_string(index=False))


if __name__ == "__main__":
    main()
