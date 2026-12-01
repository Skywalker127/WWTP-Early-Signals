"""Robust cross-validation and metrics for all model families."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import FOLD_WEIGHTS, ROBUST_PENALTY

from core.tasks import TaskData


# ── Metrics ────────────────────────────────────────────────────────────────

def compute_metrics(y_true: np.ndarray, pred: np.ndarray) -> dict:
    ss_res = np.sum((y_true - pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 0.0
    mae = float(np.mean(np.abs(y_true - pred)))
    rmse = float(np.sqrt(np.mean((y_true - pred) ** 2)))
    denom = np.maximum(np.abs(y_true), 1e-6)
    mape = float(np.mean(np.abs((y_true - pred) / denom)) * 100)
    return {"R2": float(r2), "MAE": mae, "RMSE": rmse, "MAPE": mape}


# ── Fold construction ──────────────────────────────────────────────────────

def robust_folds(task: TaskData) -> list[tuple[np.ndarray, np.ndarray, float]]:
    """Two expanding-window folds with weights (0.35, 0.65)."""
    first_train_end = int(task.val_start * 0.75)
    return [
        (np.arange(first_train_end),
         np.arange(first_train_end, task.val_start),
         FOLD_WEIGHTS[0]),
        (np.arange(task.val_start),
         np.arange(task.val_start, task.test_start),
         FOLD_WEIGHTS[1]),
    ]


def robust_summary(fold_results: list[tuple[dict, float]]) -> dict:
    """Aggregate per-fold metrics into a weighted robust score."""
    weighted: dict = {}
    keys = list(fold_results[0][0].keys())
    for key in keys:
        weighted[key] = float(sum(m[key] * w for m, w in fold_results))
    r2_vals = [m["R2"] for m, _ in fold_results]
    weighted["R2_std"] = float(np.std(r2_vals))
    weighted["Robust_score"] = (
        weighted["R2"] - ROBUST_PENALTY * weighted["R2_std"]
    )
    return weighted


# ── Tabular validation ─────────────────────────────────────────────────────

def validate_tabular(
    task: TaskData,
    bank,
    family: str,
    mode: str,
    params: dict,
    features: list[str],
    fit_fn,
    predict_fn,
) -> dict:
    """Evaluate a tabular model on both robust folds; return aggregated metrics."""
    target = task.y - task.persistence if mode == "delta" else task.y
    fold_results = []
    for train_idx, val_idx, weight in robust_folds(task):
        fitted = fit_fn(
            family, params,
            bank.iloc[train_idx][features].values,
            target[train_idx],
        )
        pred = predict_fn(family, fitted, bank.iloc[val_idx][features].values)
        if mode == "delta":
            pred = task.persistence[val_idx] + pred
        fold_results.append((compute_metrics(task.y[val_idx], pred), weight))
    return robust_summary(fold_results)


# ── Sequence validation ────────────────────────────────────────────────────

def validate_sequence(
    task: TaskData,
    bank,
    features: list[str],
    family: str,
    lookback: int,
    mode: str,
    train_seq_fn,
    n_epochs: int,
    seeds: tuple[int, ...],
    device,
    params: dict | None = None,
) -> dict:
    """Multi-seed sequence validation over both robust folds."""
    fold_results = []
    for train_idx, val_idx, weight in robust_folds(task):
        train_end = int(train_idx[-1]) + 1
        val_start = int(val_idx[0])
        val_end = int(val_idx[-1]) + 1
        seed_preds = []
        for seed in seeds:
            args = (
                task, bank, features, family, lookback, mode,
                train_end, val_start, val_end, seed, n_epochs, device,
            )
            pred, indices = (
                train_seq_fn(*args)
                if params is None
                else train_seq_fn(*args, params)
            )
            # re-index predictions back to the full fold
            full_pred = np.full(len(val_idx), np.nan)
            for local_i, global_i in enumerate(indices):
                if val_start <= global_i < val_end:
                    full_pred[global_i - val_start] = pred[local_i]
            seed_preds.append(full_pred)
        # average across seeds, drop positions where any seed failed
        avg_pred = np.nanmean(seed_preds, axis=0)
        valid_mask = ~np.isnan(avg_pred)
        if valid_mask.sum() < 2:
            fold_results.append(({"R2": 0.0, "MAE": 9.9, "RMSE": 9.9, "MAPE": 99.0}, weight))
            continue
        fold_results.append((
            compute_metrics(task.y[val_idx][valid_mask], avg_pred[valid_mask]),
            weight,
        ))
    return robust_summary(fold_results)


# ── Lookback candidates ────────────────────────────────────────────────────

def lookback_candidates(task: TaskData) -> list[int]:
    """Return a small set of lookback values centred on the prediction horizon."""
    h = task.horizon
    candidates = sorted({h, min(h * 2, 24), min(h * 3, 36), 12})
    return [c for c in candidates if c >= 4]
