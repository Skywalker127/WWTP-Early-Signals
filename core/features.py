"""Causal feature construction for the operational forecasting tasks."""
from __future__ import annotations

import numpy as np
import pandas as pd


def build_v3_bank(task, *, ewma_with_lags: bool, row_limit: int | None = None) -> pd.DataFrame:
    """Build causal features, optionally without even materialising later rows."""
    raw = task.raw.iloc[:row_limit].copy() if row_limit is not None else task.raw.copy()
    persistence = task.persistence[:row_limit] if row_limit is not None else task.persistence
    tgt = pd.Series(persistence, index=raw.index)
    bank = raw.copy()
    target_lag_max = 14 if task.dataset == "plant_b" else 30
    for lag in range(1, target_lag_max + 1):
        bank[f"target_lag_{lag}"] = tgt.shift(lag)
    bank["target_delta_1"] = tgt.diff(1).fillna(0.0)
    target_windows = sorted({max(2, task.horizon // 2), task.horizon,
                             min(36, 2 * task.horizon), min(36, 3 * task.horizon)})
    for w in target_windows:
        level = tgt.ewm(span=w, adjust=False, min_periods=1).mean()
        bank[f"target_ewma_{w}"] = level
        bank[f"target_minus_ewma_{w}"] = tgt - level
        bank[f"target_ewma_slope_{w}"] = level.diff().fillna(0.0)
        bank[f"target_roll_mean_{w}"] = tgt.rolling(w, min_periods=1).mean()
        bank[f"target_delta_{w}"] = tgt.diff(w).fillna(0.0)

    if task.influent and task.flow and task.influent in raw and task.flow in raw:
        sources = (("influent", raw[task.influent]), ("flow", raw[task.flow]),
                   ("load", raw[task.influent] * raw[task.flow]))
        for src_name, series in sources:
            bank[f"{src_name}_t"] = series
            bank[f"{src_name}_delta_1"] = series.diff(1).fillna(0.0)
            for w in sorted({task.horizon, min(36, 2 * task.horizon), min(36, 3 * task.horizon)}):
                level = series.ewm(span=w, adjust=False, min_periods=1).mean()
                bank[f"{src_name}_ewma_{w}"] = level
                bank[f"{src_name}_minus_ewma_{w}"] = series - level
                bank[f"{src_name}_ewma_slope_{w}"] = level.diff().fillna(0.0)
                bank[f"{src_name}_roll_mean_{w}"] = series.rolling(w, min_periods=1).mean()
                bank[f"{src_name}_delta_{w}"] = series.diff(w).fillna(0.0)

    offsets = sorted({max(1, task.horizon // 2), task.horizon, 2 * task.horizon})
    special = {task.target, task.influent, task.flow}
    for source in [c for c in raw.columns if c not in special]:
        series = raw[source]
        for lag in offsets:
            bank[f"{source}__raw_lag{lag}"] = series.shift(lag)
        for span in offsets:
            level = series.ewm(span=span, adjust=False, min_periods=1).mean()
            bank[f"{source}__ewma{span}_lag0"] = level
            if ewma_with_lags:
                for lag in offsets:
                    bank[f"{source}__ewma{span}_lag{lag}"] = level.shift(lag)

    bank = bank.loc[:, ~bank.columns.duplicated()]
    non_const = [c for c in bank if bank[c].std(skipna=True) > 1e-10]
    return bank[non_const]
