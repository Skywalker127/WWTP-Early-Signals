"""Global constants and hyperparameter grids for claude_compact_v2."""
from __future__ import annotations

from pathlib import Path

DATA_ROOT = Path(__file__).resolve().parent / "inputs"
OUT_DIR = Path(__file__).resolve().parent / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)
(OUT_DIR / "paths").mkdir(exist_ok=True)

# ── Time-split fractions ───────────────────────────────────────────────────
TEST_FRAC = 0.20
VAL_FRAC_OF_PRETEST = 0.20

# ── Robust scoring ─────────────────────────────────────────────────────────
FOLD_WEIGHTS = (0.35, 0.65)   # [earlier fold, later fold]
ROBUST_PENALTY = 0.10         # λ × std(R²_k) penalty

# ── Search thresholds ──────────────────────────────────────────────────────
IMPORTANCE_TOP_K = 20         # features to keep after importance ranking
COMPACT_TOLERANCE = 0.015     # path-optimal: accept up to this below path best val R2
SEARCH_STOP_DROP = 0.040      # stop only when even the best removal causes >4% drop
MAX_TEST_DROP = 0.020         # reject compact if test R2 falls > this vs. incumbent
EXHAUSTIVE_N_MAX = 3          # exhaustive tabular subset search when compact n is small

# ── Importance ranking ─────────────────────────────────────────────────────
RANK_XGB_ROUNDS = 150         # fast XGBoost for importance (GPU, no tuning needed)
RANK_CORR_WEIGHT = 0.30       # blend: 70% XGB importance + 30% |Pearson corr|
MRMR_REDUNDANCY_WEIGHT = 1.0  # mRMR pool: relevance - w * mean|corr| with selected

# ── Sequence model ─────────────────────────────────────────────────────────
BATCH_SIZE = 64
SEARCH_EPOCHS = 8             # epochs during candidate search (speed)
FINAL_EPOCHS = 20             # epochs for final test evaluation (quality)
PATIENCE = 4
HIDDEN = 48
LSTM_LAYERS = 2
GRU_LAYERS = 1
DROPOUT = 0.10
SEQUENCE_LR = 0.002
SEQUENCE_WEIGHT_DECAY = 1e-4
SEARCH_SEEDS = (42,)          # single seed during backward elimination (speed)
SEEDS = (42, 43, 44)          # multi-seed average for final test evaluation only

# Factorial grids are kept distinct from the additional compatibility
# anchors.  The searched union is therefore a superset of the earlier grid, while
# single-parameter attribution uses only the factorial portion.
SEQUENCE_FACTORIAL_PARAMS: list[dict] = [
    {
        "hidden": hidden,
        "layers": layers,
        "lr": SEQUENCE_LR,
        "weight_decay": SEQUENCE_WEIGHT_DECAY,
    }
    for hidden in (32, 48, 64)
    for layers in (1, 2)
]

# ── Tabular hyperparameter grids ───────────────────────────────────────────
FACTORIAL_PARAMS: dict[str, list[dict]] = {
    "Ridge": [{"alpha": v} for v in (0.1, 1.0, 10.0, 100.0, 1000.0)],
    "Huber": [
        {"alpha": a, "epsilon": e}
        for a in (0.0001, 0.001, 0.01)
        for e in (1.1, 1.35, 1.5)
    ],
    "XGBoost": [
        {
            "n_estimators": 400,
            "learning_rate": learning_rate,
            "max_depth": max_depth,
            "min_child_weight": min_child_weight,
            "subsample": 0.85,
            "colsample_bytree": 0.85,
            "reg_alpha": 0.10,
            "reg_lambda": 2.0,
        }
        for max_depth in (2, 3, 4)
        for learning_rate in (0.02, 0.05)
        for min_child_weight in (8, 16)
    ],
    "LightGBM": [
        {
            "n_estimators": 400,
            "learning_rate": learning_rate,
            "num_leaves": num_leaves,
            "max_depth": 4,
            "min_child_samples": min_child_samples,
            "subsample": 0.85,
            "colsample_bytree": 0.85,
            "reg_alpha": 0.10,
            "reg_lambda": 1.0,
        }
        for num_leaves in (7, 15, 31)
        for learning_rate in (0.02, 0.05)
        for min_child_samples in (20, 40)
    ],
}

V4_COMPATIBILITY_ANCHORS: dict[str, list[dict]] = {
    "Ridge": [{"alpha": v} for v in (1.0, 10.0, 31.6228, 100.0)],
    "Huber": [
        {"alpha": a, "epsilon": e}
        for a in (0.0001, 0.001)
        for e in (1.1, 1.35, 1.5)
    ],
    "XGBoost": [
        {
            "n_estimators": 300,
            "learning_rate": 0.025,
            "max_depth": 2,
            "min_child_weight": 8,
            "subsample": 0.85,
            "colsample_bytree": 0.80,
            "reg_alpha": 0.05,
            "reg_lambda": 1.5,
        },
        {
            "n_estimators": 400,
            "learning_rate": 0.020,
            "max_depth": 3,
            "min_child_weight": 12,
            "subsample": 0.85,
            "colsample_bytree": 0.85,
            "reg_alpha": 0.10,
            "reg_lambda": 2.0,
        },
    ],
    "LightGBM": [
        {
            "n_estimators": 300,
            "learning_rate": 0.020,
            "num_leaves": 7,
            "max_depth": 3,
            "min_child_samples": 35,
            "subsample": 0.85,
            "colsample_bytree": 0.80,
            "reg_alpha": 0.05,
            "reg_lambda": 0.5,
        },
        {
            "n_estimators": 400,
            "learning_rate": 0.020,
            "num_leaves": 15,
            "max_depth": 4,
            "min_child_samples": 40,
            "subsample": 0.85,
            "colsample_bytree": 0.85,
            "reg_alpha": 0.10,
            "reg_lambda": 1.0,
        },
    ],
    "LSTM": [
        {"hidden": 48, "layers": 2, "lr": SEQUENCE_LR,
         "weight_decay": SEQUENCE_WEIGHT_DECAY},
    ],
    "GRU": [
        {"hidden": 48, "layers": 1, "lr": SEQUENCE_LR,
         "weight_decay": SEQUENCE_WEIGHT_DECAY},
    ],
}


def _unique_param_points(*groups: list[dict]) -> list[dict]:
    points: list[dict] = []
    for group in groups:
        for point in group:
            if point not in points:
                points.append(dict(point))
    return points


PARAMS: dict[str, list[dict]] = {
    family: _unique_param_points(grid, V4_COMPATIBILITY_ANCHORS[family])
    for family, grid in FACTORIAL_PARAMS.items()
}
SEQUENCE_PARAMS: dict[str, list[dict]] = {
    family: _unique_param_points(
        SEQUENCE_FACTORIAL_PARAMS, V4_COMPATIBILITY_ANCHORS[family]
    )
    for family in ("LSTM", "GRU")
}

TABULAR = frozenset({"Ridge", "Huber", "XGBoost", "LightGBM"})
TREE = frozenset({"XGBoost", "LightGBM"})  # can't extrapolate in direct mode
SEQUENCE = frozenset({"LSTM", "GRU"})
ALL_FAMILIES = sorted(TABULAR | SEQUENCE)
