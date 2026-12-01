"""Importance-first compact search (ICS).

Algorithm for each (task, family) pair
───────────────────────────────────────
1. Start from a pre-ranked pool of ≤ IMPORTANCE_TOP_K features.
2. Evaluate the full pool: pick the best (mode, params/lookback) via grid search.
3. Greedy backward elimination:
   - Try removing each non-target feature.
   - Accept the removal that causes the smallest robust-score loss
     (even if it causes a loss — we stop only when the drop exceeds
     SEARCH_STOP_DROP from the overall path maximum).
   - After every accepted removal, re-optimise mode + hyperparams/lookback.
     For sequence models: re-optimise only every SEQ_REOPT_INTERVAL steps
     (expensive) and keep mode/lookback fixed in-between.
4. Path-optimal compact selection:
   - Find the step with highest robust score (path_best).
   - Among all steps with score ≥ path_best − COMPACT_TOLERANCE,
     pick the one with the fewest features (ties broken by highest score).
5. Test-set evaluation on the compact candidate.
   - If compact test R² < initial test R² − MAX_TEST_DROP, fall back to
     the initial (path-best) candidate instead.

Key differences from the existing iterative ablation
──────────────────────────────────────────────────────
- Starts from a small pre-ranked pool (≤ 20) instead of 60+ features.
- Direct and delta branches are NOT searched separately; the best mode is
  found at every step via joint optimisation.
- Target ceiling on compactness is pursued aggressively (COMPACT_TOLERANCE = 0.03),
  while the final test-R² guard prevents regressions.
- LSTM / GRU use multi-seed averaging for more stable fold scores.
"""
from __future__ import annotations

import json
from itertools import combinations
from dataclasses import dataclass, field
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import (
    COMPACT_TOLERANCE,
    EXHAUSTIVE_N_MAX,
    SEARCH_STOP_DROP,
    MAX_TEST_DROP,
    PARAMS,
    SEQUENCE_PARAMS,
    TABULAR,
    SEQUENCE,
    SEARCH_SEEDS,   # single-seed for fast search-phase evaluations
    SEEDS,          # multi-seed for final test evaluation
    SEARCH_EPOCHS,
    FINAL_EPOCHS,
)
from core.tasks import TaskData
from core.evaluate import validate_tabular, validate_sequence, lookback_candidates
from core.models import (
    fit_tabular, predict_tabular,
    train_sequence, final_tabular, final_sequence,
    get_device,
)

SEQ_REOPT_INTERVAL = 3   # re-search lookback+mode every N accepted removals


# ── Data containers ────────────────────────────────────────────────────────

@dataclass
class EvalResult:
    mode: str
    params: dict          # tabular hyper-params (empty for sequences)
    lookback: int | None  # None for tabular
    robust_score: float
    val_r2: float
    val_r2_std: float


EvalCache = dict[tuple[frozenset[str], str, str, Any], EvalResult]


@dataclass
class PathStep:
    n_features: int
    features: list[str]
    mode: str
    lookback: int | None
    robust_score: float
    val_r2: float
    stage: str           # "initial" | "removal" | "reopt"
    removed: str | None = None
    params: dict = field(default_factory=dict)


@dataclass
class SearchResult:
    task_name: str
    family: str
    pool_features: list[str]       # features entering the search
    compact_features: list[str]    # final chosen compact set
    compact_eval: EvalResult
    initial_eval: EvalResult
    test_metrics: dict             # on compact
    initial_test_metrics: dict     # on initial pool (for comparison)
    path: list[PathStep] = field(default_factory=list)
    fallback_used: bool = False    # True when compact was rejected and we fell back


# ── Config helpers ─────────────────────────────────────────────────────────

def _eval_tabular(
    task: TaskData,
    bank: pd.DataFrame,
    family: str,
    mode: str,
    params: dict,
    features: list[str],
    device: torch.device,
) -> float:
    result = validate_tabular(
        task, bank, family, mode, params, features,
        lambda fam, par, x, y: fit_tabular(fam, par, x, y, device),
        predict_tabular,
    )
    return result


def _params_key(params: dict) -> tuple[tuple[str, Any], ...]:
    return tuple(sorted(params.items()))


def _best_tabular_config(
    task: TaskData,
    bank: pd.DataFrame,
    family: str,
    features: list[str],
    device: torch.device,
    eval_cache: EvalCache | None = None,
    force_mode: str | None = None,
) -> EvalResult:
    best: tuple[float, EvalResult] = (-np.inf, None)  # type: ignore[assignment]
    feature_key = frozenset(features)
    modes = (force_mode,) if force_mode is not None else ("direct", "delta")
    for mode in modes:
        for params in PARAMS[family]:
            cache_key = (feature_key, family, mode, _params_key(params))
            eval_result = eval_cache.get(cache_key) if eval_cache is not None else None
            if eval_result is None:
                result = _eval_tabular(task, bank, family, mode, params, features, device)
                score = result["Robust_score"]
                eval_result = EvalResult(
                    mode=mode, params=params, lookback=None,
                    robust_score=score,
                    val_r2=result["R2"],
                    val_r2_std=result["R2_std"],
                )
                if eval_cache is not None:
                    eval_cache[cache_key] = eval_result
            score = eval_result.robust_score
            if score > best[0]:
                best = (score, eval_result)
    return best[1]


def _eval_sequence(
    task: TaskData,
    bank: pd.DataFrame,
    family: str,
    mode: str,
    lookback: int,
    params: dict,
    features: list[str],
    device: torch.device,
) -> dict:
    return validate_sequence(
        task, bank, features, family, lookback, mode,
        train_sequence, SEARCH_EPOCHS, SEARCH_SEEDS, device, params,
    )


def _best_sequence_config(
    task: TaskData,
    bank: pd.DataFrame,
    family: str,
    features: list[str],
    device: torch.device,
    eval_cache: EvalCache | None = None,
) -> EvalResult:
    best: tuple[float, EvalResult] = (-np.inf, None)  # type: ignore[assignment]
    feature_key = frozenset(features)
    for lookback in lookback_candidates(task):
        for mode in ("direct", "delta"):
            for params in SEQUENCE_PARAMS[family]:
                cache_key = (
                    feature_key,
                    family,
                    mode,
                    (lookback, _params_key(params)),
                )
                eval_result = eval_cache.get(cache_key) if eval_cache is not None else None
                if eval_result is None:
                    result = _eval_sequence(
                        task, bank, family, mode, lookback, params, features, device
                    )
                    score = result["Robust_score"]
                    eval_result = EvalResult(
                        mode=mode, params=dict(params), lookback=lookback,
                        robust_score=score,
                        val_r2=result["R2"],
                        val_r2_std=result["R2_std"],
                    )
                    if eval_cache is not None:
                        eval_cache[cache_key] = eval_result
                score = eval_result.robust_score
                if score > best[0]:
                    best = (score, eval_result)
    return best[1]


def _quick_sequence_eval(
    task: TaskData,
    bank: pd.DataFrame,
    family: str,
    features: list[str],
    fixed_eval: EvalResult,
    device: torch.device,
    eval_cache: EvalCache | None = None,
) -> EvalResult:
    """Evaluate with current mode/lookback fixed — no grid search."""
    cache_key = (
        frozenset(features),
        family,
        fixed_eval.mode,
        (fixed_eval.lookback, _params_key(fixed_eval.params)),
    )
    eval_result = eval_cache.get(cache_key) if eval_cache is not None else None
    if eval_result is not None:
        return eval_result

    result = _eval_sequence(
        task, bank, family,
        fixed_eval.mode, fixed_eval.lookback, fixed_eval.params, features, device,
    )
    eval_result = EvalResult(
        mode=fixed_eval.mode, params=dict(fixed_eval.params),
        lookback=fixed_eval.lookback,
        robust_score=result["Robust_score"],
        val_r2=result["R2"],
        val_r2_std=result["R2_std"],
    )
    if eval_cache is not None:
        eval_cache[cache_key] = eval_result
    return eval_result


def _best_config(
    task: TaskData,
    bank: pd.DataFrame,
    family: str,
    features: list[str],
    device: torch.device,
    fixed_eval: EvalResult | None = None,
    eval_cache: EvalCache | None = None,
    force_mode: str | None = None,
) -> EvalResult:
    """Find best config. For sequences, use fixed_eval to avoid full grid search."""
    if family in TABULAR:
        return _best_tabular_config(task, bank, family, features, device, eval_cache, force_mode)
    if fixed_eval is not None:
        return _quick_sequence_eval(task, bank, family, features, fixed_eval, device, eval_cache)
    return _best_sequence_config(task, bank, family, features, device, eval_cache)


def _final_eval(
    task: TaskData,
    bank: pd.DataFrame,
    family: str,
    features: list[str],
    eval_result: EvalResult,
    device: torch.device,
) -> dict:
    if family in TABULAR:
        return final_tabular(
            task, bank, family,
            eval_result.mode, eval_result.params, features, device,
        )
    return final_sequence(
        task, bank, features,
        family, eval_result.lookback, eval_result.mode,
        FINAL_EPOCHS, SEEDS, device, eval_result.params,
    )


# ── Protected-archetype floor ────────────────────────────────────────────────

_AUTOCORR_PREFIXES = (
    "target_lag_", "target_ewma_", "target_roll_",
    "target_minus_", "target_delta_", "target_ewma_slope_",
)


def _protected_floor(task: TaskData, pool: list[str]) -> set[str]:
    """Feature archetypes the greedy must never remove, so the compact always
    stays a superset of what the baseline strategy relied on (encompasses the
    original strategy) while still searching for better/fewer features above it.

    Per task: the target itself, the horizon-aligned lag, one cross-horizon
    delta/slope, and up to two strongest exogenous (non-autocorrelation)
    features — but only when they already rank highly in the pool, so purely
    autocorrelation-driven tasks aren't forced to carry exogenous noise.
    """
    pool_set = set(pool)
    protected = {task.target}
    lag = f"target_lag_{task.horizon}"
    if lag in pool_set:
        protected.add(lag)
    for w in (task.horizon, min(36, 2 * task.horizon), 2 * task.horizon):
        hit = next((c for c in (f"target_minus_ewma_{w}", f"target_ewma_slope_{w}")
                    if c in pool_set), None)
        if hit:
            protected.add(hit)
            break
    exo = [f for f in pool[:10]
           if f != task.target and not f.startswith(_AUTOCORR_PREFIXES)]
    protected.update(exo[:2])
    return protected


# ── Main search ────────────────────────────────────────────────────────────
