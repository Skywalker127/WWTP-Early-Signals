"""Universal feature importance ranking for a task.

Strategy (no external SHAP library required):
  1. XGBoost gain importance  – fast (GPU), tree-based, captures nonlinear relations
  2. |Pearson correlation|    – both direct (vs y) and delta (vs y - persistence)
  3. Blended rank = 70% XGB rank + 30% correlation rank (average of direct & delta)

The target variable itself is always placed first (rank 0).
Returns the top-K feature names (K = IMPORTANCE_TOP_K from config) plus the
full ranked list for diagnostic use.
"""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.impute import SimpleImputer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import (
    IMPORTANCE_TOP_K,
    RANK_XGB_ROUNDS,
    RANK_CORR_WEIGHT,
    MRMR_REDUNDANCY_WEIGHT,
)
from core.tasks import TaskData

import torch


def _xgb_importance(
    x_train: np.ndarray,
    y_direct: np.ndarray,
    y_delta: np.ndarray,
    feature_names: list[str],
    device: torch.device,
    n_jobs: int = -1,
) -> pd.Series:
    """Return direct/delta averaged XGBoost gain importance (sum = 1)."""
    kwargs: dict = {
        "n_estimators": RANK_XGB_ROUNDS,
        "max_depth": 3,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "tree_method": "hist",
        "random_state": 42,
        "verbosity": 0,
        "n_jobs": n_jobs,
    }
    if device.type == "cuda":
        kwargs["device"] = "cuda"

    def fit_importance(y_train: np.ndarray) -> np.ndarray:
        model = xgb.XGBRegressor(**kwargs)
        model.fit(x_train, y_train)
        imp = model.feature_importances_      # gain importance
        total = imp.sum()
        if total < 1e-12:
            return np.ones(len(imp)) / len(imp)
        return imp / total

    imp = (fit_importance(y_direct) + fit_importance(y_delta)) / 2.0
    return pd.Series(imp, index=feature_names)


def _corr_importance(
    bank_train: pd.DataFrame,
    y_direct: np.ndarray,
    y_delta: np.ndarray,
    feature_names: list[str],
) -> pd.Series:
    """Return |Pearson corr| averaged over direct and delta targets."""
    sub = bank_train[feature_names]
    y_d = pd.Series(y_direct, index=sub.index)
    y_delta_s = pd.Series(y_delta, index=sub.index)
    corr_direct = sub.corrwith(y_d).abs().fillna(0.0)
    corr_delta = sub.corrwith(y_delta_s).abs().fillna(0.0)
    return ((corr_direct + corr_delta) / 2.0)


def _rank_series(s: pd.Series) -> pd.Series:
    """Convert values to rank positions (0 = most important)."""
    return s.rank(ascending=False, method="min") - 1


def _mrmr_select(
    candidates: list[str],
    relevance: pd.Series,
    corr_abs: pd.DataFrame,
    k: int,
    redundancy_weight: float,
) -> list[str]:
    """mRMR greedy: pick k features maximizing relevance minus mean redundancy
    (|corr|) with the already-selected set.  De-duplicates collinear clusters
    (e.g. smoothed-target features) so individually-redundant but
    combinatorially-useful features (horizon-aligned lags) can surface into the
    pool instead of being crowded out by importance-splitting.
    """
    remaining = list(candidates)
    first = max(remaining, key=lambda f: relevance[f])
    selected = [first]
    remaining.remove(first)
    while remaining and len(selected) < k:
        nxt = max(
            remaining,
            key=lambda f: relevance[f] - redundancy_weight * corr_abs.loc[f, selected].mean(),
        )
        selected.append(nxt)
        remaining.remove(nxt)
    return selected


def rank_features(
    task: TaskData,
    bank: pd.DataFrame,
    device: torch.device | None = None,
    top_k: int = IMPORTANCE_TOP_K,
    use_mrmr: bool = False,
    ranking_train_end: int | None = None,
    xgb_n_jobs: int = -1,
) -> tuple[list[str], pd.DataFrame]:
    """Rank all features in *bank* and return (top_k_list, full_ranking_df).

    The target column is always placed at rank 0 (position 0 in the output list).
    Returns:
        pool       – list of top_k feature names (target first, then ranked)
        ranking_df – DataFrame with columns [feature, xgb_imp, corr_imp, blended_rank]
                     sorted by blended_rank ascending (0 = most important)
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Only rank features that are present in the bank
    all_features = [c for c in bank.columns if c in bank.columns]
    # Use only training data for ranking (strict no-lookahead)
    train_end = task.val_start if ranking_train_end is None else int(ranking_train_end)
    if train_end <= 0 or train_end > task.val_start:
        raise ValueError(
            f"ranking_train_end must be in [1, task.val_start], got {train_end} "
            f"for task.val_start={task.val_start}"
        )
    bank_train = bank.iloc[:train_end]

    y_direct = task.y[:train_end]
    y_delta = (task.y - task.persistence)[:train_end]

    imputer = SimpleImputer(strategy="median")
    x_train = imputer.fit_transform(bank_train[all_features].values).astype(np.float32)

    # ── XGBoost importance ──────────────────────────────────────────────────
    xgb_imp = _xgb_importance(
        x_train, y_direct, y_delta, all_features, device, n_jobs=xgb_n_jobs
    )

    # ── Correlation importance ──────────────────────────────────────────────
    corr_imp = _corr_importance(bank_train, y_direct, y_delta, all_features)

    # ── Blend ───────────────────────────────────────────────────────────────
    xgb_rank = _rank_series(xgb_imp)
    corr_rank = _rank_series(corr_imp)
    blended_rank = (
        (1.0 - RANK_CORR_WEIGHT) * xgb_rank
        + RANK_CORR_WEIGHT * corr_rank
    )

    ranking_df = pd.DataFrame({
        "feature": all_features,
        "xgb_importance": xgb_imp.values,
        "corr_importance": corr_imp.values,
        "blended_rank": blended_rank.values,
    }).sort_values("blended_rank").reset_index(drop=True)

    # Target always first; then fill up to top_k
    target = task.target
    ranked_without_target = [
        f for f in ranking_df["feature"].tolist() if f != target
    ]
    if use_mrmr:
        # relevance = inverted blended rank, normalized to [0,1] so it is on the
        # same scale as the redundancy penalty (mean |corr|, also [0,1]).
        rel = pd.Series(blended_rank.values, index=all_features)
        span = rel.max() - rel.min()
        relevance = (rel.max() - rel) / span if span else rel * 0.0
        corr_abs = bank_train[all_features].corr().abs().fillna(0.0)
        selected = _mrmr_select(
            ranked_without_target, relevance, corr_abs,
            top_k - 1, MRMR_REDUNDANCY_WEIGHT,
        )
        pool = [target] + selected
    else:
        pool = [target] + ranked_without_target[: top_k - 1]

    return pool, ranking_df
