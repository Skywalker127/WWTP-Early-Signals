"""TaskData construction and feature bank generation."""
from __future__ import annotations

import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import DATA_ROOT, TEST_FRAC, VAL_FRAC_OF_PRETEST


@dataclass
class TaskData:
    name: str
    dataset: str
    target: str
    horizon: int
    raw: pd.DataFrame
    y: np.ndarray
    persistence: np.ndarray
    val_start: int
    test_start: int
    influent: str | None = None
    flow: str | None = None


def _load_excel(path: Path, kind: str) -> pd.DataFrame:
    df = pd.read_excel(path, engine="openpyxl")
    if kind == "xy":
        df = (
            df.sort_values("date_time")
            .drop_duplicates("date_time")
            .reset_index(drop=True)
        )
        excluded = {
            "id", "date_time", "date", "time",
            "Unnamed: 25", "Unnamed: 26",
            "bio_do_1", "bio_do_2", "bio_mlss_1", "bio_mlss_2",
        }
    elif kind == "simulation":
        excluded = {"t", "t.1"}
    else:
        excluded = {"B"}
    excluded.update(c for c in df.columns if str(c).startswith("Unnamed"))
    out = pd.DataFrame(index=df.index)
    for col in df.columns:
        if col not in excluded:
            out[col] = pd.to_numeric(df[col], errors="coerce")
    out = out.loc[:, out.notna().any()]
    return out.loc[:, ~out.columns.duplicated()]


def _align(raw: pd.DataFrame, target: str, horizon: int):
    raw = raw.dropna(subset=[target]).reset_index(drop=True)
    future = raw[target].shift(-horizon)
    valid = future.notna() & raw[target].notna()
    frame = raw.loc[valid].reset_index(drop=True)
    y = future.loc[valid].to_numpy(dtype=float)
    persistence = frame[target].to_numpy(dtype=float)
    test_start = int(len(y) * (1 - TEST_FRAC))
    val_start = int(test_start * (1 - VAL_FRAC_OF_PRETEST))
    return frame, y, persistence, val_start, test_start
