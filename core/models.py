"""Model creation, training, and prediction for all six model families.

GPU usage:
  - XGBoost: device="cuda", tree_method="hist"   (XGBoost ≥ 2.0 syntax)
  - LSTM / GRU: torch CUDA tensors, pin_memory DataLoader
  - LightGBM: CPU (current lgb build lacks GPU support in this env)
  - Ridge / Huber: CPU (sklearn, negligible cost at these feature counts)
"""
from __future__ import annotations

import math
import os
import random
import warnings
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.impute import SimpleImputer
from sklearn.linear_model import HuberRegressor, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler
import xgboost as xgb
import lightgbm as lgb

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import (
    BATCH_SIZE, PATIENCE, HIDDEN, LSTM_LAYERS, GRU_LAYERS, DROPOUT,
    SEQUENCE_LR, SEQUENCE_WEIGHT_DECAY, VAL_FRAC_OF_PRETEST,
)
from core.tasks import TaskData

SEED = 42


# ── Utilities ──────────────────────────────────────────────────────────────

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ── Tabular ────────────────────────────────────────────────────────────────

def _make_linear(family: str, params: dict):
    if family == "Ridge":
        return make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            Ridge(alpha=params["alpha"]),
        )
    return make_pipeline(
        SimpleImputer(strategy="median"),
        RobustScaler(),
        HuberRegressor(
            alpha=params["alpha"],
            epsilon=params["epsilon"],
            max_iter=3000,
            tol=1e-5,
        ),
    )


def fit_tabular(
    family: str,
    params: dict,
    train_x: np.ndarray,
    train_y: np.ndarray,
    device: torch.device | None = None,
):
    if family in {"Ridge", "Huber"}:
        model = _make_linear(family, params)
        model.fit(train_x, train_y)
        return model

    imputer = SimpleImputer(strategy="median")
    x = imputer.fit_transform(train_x)

    # Existing behavior remains -1 unless a task runner explicitly limits it.
    n_jobs = int(os.environ.get("WWTP_TABULAR_N_JOBS", "4"))
    if family == "XGBoost":
        kwargs = dict(params)
        if device is not None and device.type == "cuda":
            kwargs["device"] = "cuda"
            kwargs["tree_method"] = "hist"
        model = xgb.XGBRegressor(
            objective="reg:absoluteerror",
            random_state=SEED,
            n_jobs=n_jobs,
            verbosity=0,
            **kwargs,
        )
    else:  # LightGBM — CPU
        model = lgb.LGBMRegressor(
            objective="regression_l1",
            random_state=SEED,
            n_jobs=n_jobs,
            verbosity=-1,
            subsample_freq=1,
            **params,
        )
    model.fit(x, train_y)
    return imputer, model


def predict_tabular(family: str, fitted, x: np.ndarray) -> np.ndarray:
    if family in {"Ridge", "Huber"}:
        return fitted.predict(x)
    imputer, model = fitted
    return model.predict(imputer.transform(x))


def final_tabular(
    task: TaskData,
    bank,
    family: str,
    mode: str,
    params: dict,
    features: list[str],
    device: torch.device,
) -> dict:
    """Train on full train+val, evaluate on test split."""
    from core.evaluate import compute_metrics
    target = task.y - task.persistence if mode == "delta" else task.y
    fitted = fit_tabular(
        family, params,
        bank.iloc[:task.test_start][features].values,
        target[:task.test_start],
        device,
    )
    pred = predict_tabular(family, fitted, bank.iloc[task.test_start:][features].values)
    if mode == "delta":
        pred = task.persistence[task.test_start:] + pred
    return compute_metrics(task.y[task.test_start:], pred)


# ── Sequence model ─────────────────────────────────────────────────────────

class SequenceModel(nn.Module):
    def __init__(
        self,
        kind: str,
        n_features: int,
        params: dict | None = None,
    ) -> None:
        super().__init__()
        params = params or {}
        default_layers = LSTM_LAYERS if kind == "LSTM" else GRU_LAYERS
        hidden = int(params.get("hidden", HIDDEN))
        n_layers = int(params.get("layers", default_layers))
        if hidden <= 0 or n_layers <= 0:
            raise ValueError("Sequence hidden and layers must be positive")
        rnn_cls = nn.LSTM if kind == "LSTM" else nn.GRU
        self.rnn = rnn_cls(
            input_size=n_features,
            hidden_size=hidden,
            num_layers=n_layers,
            batch_first=True,
            dropout=DROPOUT if n_layers > 1 else 0.0,
        )
        self.head = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.rnn(x)
        return self.head(out[:, -1, :]).squeeze(-1)


def _sequence_arrays(
    matrix: np.ndarray,
    target: np.ndarray,
    lookback: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Slide a window over the matrix; return (X, y, end_indices)."""
    n = len(matrix)
    xs, ys, ends = [], [], []
    for i in range(lookback, n):
        xs.append(matrix[i - lookback: i])
        ys.append(target[i])
        ends.append(i)
    return (
        np.array(xs, dtype=np.float32),
        np.array(ys, dtype=np.float32),
        np.array(ends, dtype=int),
    )


def _train_sequence_validation(
    task: TaskData,
    bank,
    features: list[str],
    kind: str,
    lookback: int,
    mode: str,
    train_end: int,
    eval_start: int,
    eval_end: int,
    seed: int,
    n_epochs: int,
    device: torch.device,
    params: dict | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Train one LSTM/GRU and return (predictions, global_indices) on eval window."""
    set_seed(seed)

    imputer = SimpleImputer(strategy="median")
    scaler = MinMaxScaler()
    train_matrix = imputer.fit_transform(bank.iloc[:train_end][features].values)
    scaler.fit(train_matrix)
    matrix = scaler.transform(
        imputer.transform(bank[features].values)
    ).astype(np.float32)

    raw_target = task.y - task.persistence if mode == "delta" else task.y
    tgt_scaler = MinMaxScaler()
    tgt_scaler.fit(raw_target[:train_end].reshape(-1, 1))
    scaled_target = tgt_scaler.transform(raw_target.reshape(-1, 1)).ravel()

    xs, ys, ends = _sequence_arrays(matrix, scaled_target, lookback)
    train_mask = ends < train_end
    eval_mask = (ends >= eval_start) & (ends < eval_end)

    params = params or {}
    model = SequenceModel(kind, len(features), params).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(params.get("lr", SEQUENCE_LR)),
        weight_decay=float(params.get("weight_decay", SEQUENCE_WEIGHT_DECAY)),
    )
    loss_fn = nn.SmoothL1Loss(beta=0.5)

    loader = DataLoader(
        TensorDataset(
            torch.from_numpy(xs[train_mask]),
            torch.from_numpy(ys[train_mask]),
        ),
        batch_size=BATCH_SIZE,
        shuffle=True,
        pin_memory=(device.type == "cuda"),
    )
    eval_x = torch.from_numpy(xs[eval_mask]).to(device)
    eval_y_t = torch.from_numpy(ys[eval_mask]).to(device)

    best_state, best_loss, stall = None, math.inf, 0
    for _ in range(n_epochs):
        model.train()
        for xb, yb in loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        model.eval()
        with torch.no_grad():
            v_loss = float(loss_fn(model(eval_x), eval_y_t))
        if v_loss < best_loss - 1e-6:
            best_loss, stall = v_loss, 0
            best_state = {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()}
        else:
            stall += 1
            if stall >= PATIENCE:
                break

    if best_state:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        scaled_pred = model(eval_x).detach().cpu().numpy()

    pred = tgt_scaler.inverse_transform(
        scaled_pred.reshape(-1, 1)
    ).ravel()
    indices = ends[eval_mask]
    if mode == "delta":
        pred = task.persistence[indices] + pred
    return pred, indices


def _prepare_clean_sequence_arrays(
    matrix: np.ndarray,
    pretest_target: np.ndarray,
    lookback: int,
    train_end: int,
):
    """Fit preprocessing on the training prefix; never receive test targets."""
    if train_end > len(pretest_target):
        raise ValueError("Training targets exceed the supplied pre-test prefix")
    imputer = SimpleImputer(strategy="median")
    scaler = MinMaxScaler()
    train_matrix = imputer.fit_transform(matrix[:train_end])
    scaler.fit(train_matrix)
    transformed = scaler.transform(imputer.transform(matrix)).astype(np.float32)
    target_scaler = MinMaxScaler()
    target_scaler.fit(pretest_target[:train_end].reshape(-1, 1))
    # Future targets are synthetic placeholders, never held-out labels.
    target = np.zeros(len(matrix), dtype=np.float32)
    target[:len(pretest_target)] = target_scaler.transform(
        pretest_target.reshape(-1, 1)
    ).ravel()
    xs, ys, ends = _sequence_arrays(transformed, target, lookback)
    return xs, ys, ends, target_scaler


def _fit_clean_sequence(
    matrix: np.ndarray,
    pretest_target: np.ndarray,
    kind: str,
    lookback: int,
    params: dict,
    seed: int,
    train_end: int,
    eval_start: int,
    eval_end: int,
    epochs: int,
    device: torch.device,
    validation_end: int | None = None,
):
    """T302 trainer: prefix-validation epoch selection or fixed-epoch refit."""
    set_seed(seed)
    xs, ys, ends, target_scaler = _prepare_clean_sequence_arrays(
        matrix, pretest_target, lookback, train_end
    )
    mask = ends < train_end
    model = SequenceModel(kind, matrix.shape[1], params).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(params.get("lr", SEQUENCE_LR)),
        weight_decay=float(params.get("weight_decay", SEQUENCE_WEIGHT_DECAY)),
    )
    loss_fn = nn.SmoothL1Loss(beta=0.5)
    loader = DataLoader(
        TensorDataset(torch.from_numpy(xs[mask]), torch.from_numpy(ys[mask])),
        batch_size=BATCH_SIZE,
        shuffle=True,
        pin_memory=(device.type == "cuda"),
    )
    if validation_end is not None:
        if validation_end > len(pretest_target) or validation_end <= train_end:
            raise ValueError("Validation must stay inside the pre-test prefix")
        vm = (ends >= train_end) & (ends < validation_end)
        vx = torch.from_numpy(xs[vm]).to(device)
        vy = torch.from_numpy(ys[vm]).to(device)
    history = []
    best_loss, best_epoch, stall = math.inf, None, 0
    for epoch in range(1, epochs + 1):
        model.train()
        for xb, yb in loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        if validation_end is not None:
            model.eval()
            with torch.no_grad():
                v_loss = float(loss_fn(model(vx), vy))
            history.append({"epoch": epoch, "validation_loss": v_loss})
            if v_loss < best_loss - 1e-6:
                best_loss, best_epoch, stall = v_loss, epoch, 0
            else:
                stall += 1
                if stall >= PATIENCE:
                    break
    if validation_end is not None:
        return {
            "selected_epoch": best_epoch,
            "trained_epochs": epoch,
            "validation_history": history,
            "validation_start": train_end,
            "validation_end": validation_end,
            "max_epochs": epochs,
            "patience": PATIENCE,
        }
    em = (ends >= eval_start) & (ends < eval_end)
    model.eval()
    with torch.no_grad():
        scaled_pred = model(torch.from_numpy(xs[em]).to(device)).cpu().numpy()
    pred = target_scaler.inverse_transform(scaled_pred.reshape(-1, 1)).ravel()
    return pred, ends[em], {
        "trained_epochs": epoch,
        "selected_epoch": epochs,
        "checkpoint": "last_weight",
    }


def train_sequence(
    task: TaskData,
    bank,
    features: list[str],
    kind: str,
    lookback: int,
    mode: str,
    train_end: int,
    eval_start: int,
    eval_end: int,
    seed: int,
    n_epochs: int,
    device: torch.device,
    params: dict | None = None,
    *,
    checkpoint_policy: str = "auto",
    return_details: bool = False,
):
    """Predict a validation/test window without default test-label selection.

    Auto preserves the existing pre-test CV trainer for validation windows.
    Held-out prediction selects the epoch on the last20% of pre-test, resets
    the same seed, and refits all pre-test for the selected epoch.
    internal_valid_refit explicitly requests that final policy.
    Default return is (prediction, indices); return_details adds the actual
    epoch-selection/refit trace as a third item.
    """
    if checkpoint_policy not in {"auto", "internal_valid_refit"}:
        raise ValueError(f"Unknown sequence checkpoint policy: {checkpoint_policy}")
    if kind not in {"GRU", "LSTM"} or mode not in {"direct", "delta"}:
        raise ValueError("Expected GRU/LSTM and direct/delta")
    if n_epochs < 1 or not 0 < lookback < train_end <= eval_start < eval_end <= len(bank):
        raise ValueError("Invalid epochs or train/evaluation sequence bounds")
    if checkpoint_policy == "auto" and eval_end <= task.test_start:
        # Keep the frozen search/CV numerical path unchanged.
        pred, indices = _train_sequence_validation(
            task, bank, features, kind, lookback, mode,
            train_end, eval_start, eval_end, seed, n_epochs, device, params,
        )
        details = {
            "checkpoint_policy": "pretest_validation",
            "test_loss_used_for_checkpoint": False,
            "validation_start": eval_start,
            "validation_end": eval_end,
        }
    else:
        n = task.test_start
        if train_end != n or eval_start < n:
            raise ValueError(
                "Final fitting requires train_end == task.test_start and "
                "an evaluation window entirely at/after that boundary"
            )
        split = int(n * (1.0 - VAL_FRAC_OF_PRETEST))
        if split <= lookback or split >= n:
            raise ValueError("Insufficient pre-test data for internal validation")
        # The clean trainer receives no held-out targets.
        target = task.y[:n].copy()
        if mode == "delta":
            target = target - task.persistence[:n]
        matrix = bank[features].values
        fit_params = params or {}
        trace = _fit_clean_sequence(
            matrix[:n], target, kind, lookback, fit_params, seed,
            split, split, n, n_epochs, device, validation_end=n,
        )
        epoch = int(trace["selected_epoch"])
        pred, indices, refit = _fit_clean_sequence(
            matrix, target, kind, lookback, fit_params, seed,
            n, eval_start, eval_end, epoch, device,
        )
        if mode == "delta":
            pred = task.persistence[indices] + pred
        details = {
            "checkpoint_policy": "internal_valid_refit",
            "checkpoint": "pretest_validation_epoch_then_all_pretest_refit",
            "epoch_selection": trace,
            "refit": refit,
            "fit_calls": 2,
            "test_loss_used_for_checkpoint": False,
        }
    if return_details:
        return pred, indices, details
    return pred, indices


def final_sequence(
    task: TaskData,
    bank,
    features: list[str],
    kind: str,
    lookback: int,
    mode: str,
    n_epochs: int,
    seeds: tuple[int, ...],
    device: torch.device,
    params: dict | None = None,
    *,
    checkpoint_policy: str = "auto",
    return_details: bool = False,
) -> dict:
    """Final clean-default metrics with native-dtype seed averaging.

    Existing callers still receive metrics only. Optional details expose
    predictions and epoch traces for reproducibility without refitting.
    """
    from core.evaluate import compute_metrics
    if not seeds:
        raise ValueError("At least one final-fit seed is required")
    test_start, test_end = task.test_start, len(task.y)
    seed_preds, seed_details = [], []
    expected = np.arange(test_start, test_end)
    for seed in seeds:
        pred, indices, details = train_sequence(
            task, bank, features, kind, lookback, mode,
            test_start, test_start, test_end, seed, n_epochs, device,
            params=params, checkpoint_policy=checkpoint_policy, return_details=True,
        )
        if not np.array_equal(indices, expected):
            raise RuntimeError("Final prediction indices differ from test origins")
        seed_preds.append(pred)
        seed_details.append({"seed": seed, **details})
    # T302 averages direct float32 before metrics; avoid float64 padding.
    avg = np.mean(np.vstack(seed_preds), axis=0)
    metrics = compute_metrics(task.y[test_start:], avg)
    if return_details:
        return {
            "metrics": metrics,
            "prediction": avg,
            "indices": expected,
            "seed_predictions": np.vstack(seed_preds),
            "seed_details": seed_details,
        }
    return metrics
