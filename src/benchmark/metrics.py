"""Benchmark metrics: EM, CER, NES, AUC, bootstrap."""

from typing import Tuple, Optional
import numpy as np
import pandas as pd


def edit_distance(a: str, b: str) -> int:
    """Levenshtein distance between two strings."""
    if len(a) < len(b):
        a, b = b, a
    if len(b) == 0:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a):
        curr = [i + 1]
        for j, cb in enumerate(b):
            cost = 0 if ca == cb else 1
            curr.append(min(
                prev[j + 1] + 1,     # deletion
                curr[j] + 1,          # insertion
                prev[j] + cost,       # substitution
            ))
        prev = curr
    return prev[-1]


def exact_match(pred_norm: str, gt_norm: str) -> int:
    """Return 1 if normalized strings match exactly, else 0."""
    return 1 if pred_norm == gt_norm else 0


def cer(pred_norm: str, gt_norm: str) -> float:
    """Character error rate with an empty-target-safe denominator."""
    return edit_distance(pred_norm, gt_norm) / max(1, len(gt_norm))


def normalized_edit_similarity(pred_norm: str, gt_norm: str) -> float:
    """1 - edit_distance / max(len(pred), len(gt), 1). Range [0, 1]."""
    d = edit_distance(pred_norm, gt_norm)
    denom = max(len(pred_norm), len(gt_norm), 1)
    return 1.0 - d / denom


def accuracy_by_group(df: pd.DataFrame,
                      group_cols: list) -> pd.DataFrame:
    """Mean exact_match and count per group."""
    return df.groupby(group_cols).agg(
        accuracy=("exact_match", "mean"),
        n=("exact_match", "count"),
    ).reset_index()


def ratio_auc(df: pd.DataFrame) -> pd.DataFrame:
    """Area under accuracy-vs-ratio curve, per model.

    Uses trapezoidal rule over the configured target-ratio bins. Falling back
    to achieved_ratio keeps compatibility with older callers that do not have
    target_ratio, but benchmark reports should use target_ratio. Integrating
    over nearly unique per-sample achieved ratios makes AUC depend on sample
    ordering noise instead of the measured robustness curve.
    Returns DataFrame with model_id and auc columns.
    """
    results = []
    ratio_col = "target_ratio" if "target_ratio" in df.columns else "achieved_ratio"
    for model_id, g in df.groupby("model_id"):
        by_ratio = g.groupby(ratio_col)["exact_match"].mean().sort_index()
        ratios = by_ratio.index.values.astype(float)
        accs = by_ratio.values.astype(float)
        if len(ratios) >= 2:
            rng = ratios[-1] - ratios[0]
            if rng > 0:
                auc = float(np.trapezoid(accs, ratios)) / rng
            else:
                auc = float(accs.mean())
        else:
            auc = float(accs[0]) if len(accs) > 0 else 0.0
        results.append({"model_id": model_id, "ratio_auc": auc})
    return pd.DataFrame(results)


def robustness_drop(df: pd.DataFrame) -> pd.DataFrame:
    """Clean accuracy minus occluded accuracy, paired by base_id.

    Expects df with columns: model_id, base_id, occluder_type, exact_match.
    'clean' rows have occluder_type == 'clean'.
    """
    clean = df[df["occluder_type"] == "clean"].groupby(["model_id", "base_id"])["exact_match"].max()
    occluded = df[df["occluder_type"] != "clean"].groupby(["model_id", "base_id"])["exact_match"].mean()

    merged = pd.merge(
        clean.rename("clean_acc").reset_index(),
        occluded.rename("occluded_acc").reset_index(),
        on=["model_id", "base_id"], how="inner",
    )
    merged["drop"] = merged["clean_acc"] - merged["occluded_acc"]

    return merged.groupby("model_id").agg(
        mean_drop=("drop", "mean"),
        median_drop=("drop", "median"),
        n_pairs=("drop", "count"),
    ).reset_index()


def bootstrap_ci(values: np.ndarray, n_iters: int = 1000,
                 confidence: float = 0.95, seed: int = 42) -> Tuple[float, float]:
    """Bootstrap confidence interval for the mean."""
    rng = np.random.RandomState(seed)
    means = []
    for _ in range(n_iters):
        sample = rng.choice(values, size=len(values), replace=True)
        means.append(float(np.mean(sample)))
    means = np.sort(means)
    alpha = (1.0 - confidence) / 2.0
    lo = means[int(alpha * n_iters)]
    hi = means[int((1.0 - alpha) * n_iters)]
    return float(lo), float(hi)


def paired_bootstrap_diff(df_a: pd.DataFrame, df_b: pd.DataFrame,
                          key_cols: list, metric_col: str = "exact_match",
                          n_iters: int = 1000, confidence: float = 0.95,
                          seed: int = 42) -> dict:
    """Paired bootstrap of metric difference between two models.

    Merges on key_cols, computes per-pair metric diff, bootstraps the mean.
    """
    merged = pd.merge(
        df_a[key_cols + [metric_col]],
        df_b[key_cols + [metric_col]],
        on=key_cols, suffixes=("_a", "_b"),
    )
    diffs = (merged[f"{metric_col}_a"] - merged[f"{metric_col}_b"]).values
    rng = np.random.RandomState(seed)
    means = []
    for _ in range(n_iters):
        sample = rng.choice(diffs, size=len(diffs), replace=True)
        means.append(float(np.mean(sample)))
    means = np.sort(means)
    alpha = (1.0 - confidence) / 2.0
    lo = means[int(alpha * n_iters)]
    hi = means[int((1.0 - alpha) * n_iters)]
    return {
        "mean_diff": float(np.mean(diffs)),
        "ci_lower": float(lo),
        "ci_upper": float(hi),
        "n_pairs": len(diffs),
    }
