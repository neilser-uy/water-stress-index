import logging
from pathlib import Path
from typing import List, Dict, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)


def standardize_columns(df: pd.DataFrame, columns: Sequence[str]) -> Tuple[pd.DataFrame, Dict[str, StandardScaler]]:
    """Standardize selected columns and return new df plus scalers per column."""
    df_out = df.copy()
    scalers: Dict[str, StandardScaler] = {}
    for col in columns:
        scaler = StandardScaler()
        vals = df_out[col].values.reshape(-1, 1)
        mask = ~np.isnan(vals).ravel()
        if mask.sum() == 0:
            logger.warning(f"Column {col} has no data to standardize.")
            continue
        fitted = scaler.fit(vals[mask].reshape(-1, 1))
        vals_scaled = vals.copy()
        vals_scaled[mask] = fitted.transform(vals[mask].reshape(-1, 1))
        df_out[col] = vals_scaled.ravel()
        scalers[col] = scaler
    return df_out, scalers


def make_time_windows(
    df: pd.DataFrame,
    feature_cols: Sequence[str],
    target_cols: Sequence[str],
    input_len: int,
    pred_len: int,
    step: int = 1,
) -> Tuple[np.ndarray, np.ndarray, List[pd.Timestamp]]:
    """Build sliding windows X (T,input_len,features) and y (T,pred_len,targets).

    Returns (X, y, end_dates) where end_dates align with the end of input window.
    """
    df_sorted = df.sort_values('date')
    dates = pd.to_datetime(df_sorted['date']).to_numpy()

    feats = df_sorted[feature_cols].to_numpy(dtype=float)
    targs = df_sorted[target_cols].to_numpy(dtype=float)

    n = len(df_sorted)
    X_list: List[np.ndarray] = []
    y_list: List[np.ndarray] = []
    end_dates: List[pd.Timestamp] = []

    for start in range(0, n - (input_len + pred_len) + 1, step):
        x = feats[start : start + input_len]
        y = targs[start + input_len : start + input_len + pred_len]

        # Require no NaNs in X; allow NaNs in y partially but prefer complete sequences
        if np.isnan(x).any():
            continue
        if np.isnan(y).any():
            continue

        X_list.append(x)
        y_list.append(y)
        end_dates.append(pd.Timestamp(dates[start + input_len - 1]))

    X = np.stack(X_list) if X_list else np.empty((0, input_len, len(feature_cols)))
    Y = np.stack(y_list) if y_list else np.empty((0, pred_len, len(target_cols)))
    logger.info(f"Built windows: X{X.shape}, Y{Y.shape}")
    return X, Y, end_dates


def _max_consecutive_true(values: np.ndarray) -> int:
    """Return max consecutive True run length for a boolean 1D array."""
    max_run = 0
    run = 0
    for v in values:
        if v:
            run += 1
            if run > max_run:
                max_run = run
        else:
            run = 0
    return int(max_run)


def make_time_windows_with_quality(
    df: pd.DataFrame,
    feature_cols: Sequence[str],
    target_cols: Sequence[str],
    input_len: int,
    pred_len: int,
    step: int = 1,
    quality_flag_col: str | None = None,
    valid_day_col: str | None = None,
    max_imputed_days_ratio: float = 0.2,
    max_consecutive_imputed_days: int = 5,
) -> Tuple[np.ndarray, np.ndarray, List[pd.Timestamp], Dict[str, np.ndarray]]:
    """Build sliding windows and keep only quality-approved samples.

    quality_flag_col marks days where satellite features were imputed/fallback.
    A window is accepted only when:
      - ratio(imputed_days) <= max_imputed_days_ratio
      - max consecutive imputed days <= max_consecutive_imputed_days
      - X and y contain no NaN
    """
    df_sorted = df.sort_values('date')
    dates = pd.to_datetime(df_sorted['date']).to_numpy()

    feats = df_sorted[feature_cols].to_numpy(dtype=float)
    targs = df_sorted[target_cols].to_numpy(dtype=float)

    if quality_flag_col and quality_flag_col in df_sorted.columns:
        q_flags = df_sorted[quality_flag_col].fillna(False).astype(bool).to_numpy()
    else:
        q_flags = np.zeros(len(df_sorted), dtype=bool)

    if valid_day_col and valid_day_col in df_sorted.columns:
        valid_day_flags = df_sorted[valid_day_col].fillna(False).astype(bool).to_numpy()
    else:
        valid_day_flags = np.ones(len(df_sorted), dtype=bool)

    n = len(df_sorted)
    X_list: List[np.ndarray] = []
    y_list: List[np.ndarray] = []
    end_dates: List[pd.Timestamp] = []

    pct_imputed_days_list: List[float] = []
    max_consecutive_imputed_days_list: List[int] = []

    rejected_nan = 0
    rejected_quality = 0
    rejected_invalid_day = 0

    for start in range(0, n - (input_len + pred_len) + 1, step):
        x = feats[start : start + input_len]
        y = targs[start + input_len : start + input_len + pred_len]

        full_window_valid = valid_day_flags[start : start + input_len + pred_len]
        if not bool(np.all(full_window_valid)):
            rejected_invalid_day += 1
            continue

        if np.isnan(x).any() or np.isnan(y).any():
            rejected_nan += 1
            continue

        q_window = q_flags[start : start + input_len]
        pct_imputed_days = float(np.mean(q_window))
        max_run = _max_consecutive_true(q_window)

        if pct_imputed_days > max_imputed_days_ratio or max_run > max_consecutive_imputed_days:
            rejected_quality += 1
            continue

        X_list.append(x)
        y_list.append(y)
        end_dates.append(pd.Timestamp(dates[start + input_len - 1]))
        pct_imputed_days_list.append(pct_imputed_days)
        max_consecutive_imputed_days_list.append(max_run)

    X = np.stack(X_list) if X_list else np.empty((0, input_len, len(feature_cols)))
    Y = np.stack(y_list) if y_list else np.empty((0, pred_len, len(target_cols)))

    metadata: Dict[str, np.ndarray] = {
        'window_pct_imputed_days': np.array(pct_imputed_days_list, dtype=float),
        'window_max_consecutive_imputed_days': np.array(max_consecutive_imputed_days_list, dtype=int),
        'rejected_nan_count': np.array([rejected_nan], dtype=int),
        'rejected_quality_count': np.array([rejected_quality], dtype=int),
        'rejected_invalid_day_count': np.array([rejected_invalid_day], dtype=int),
    }

    logger.info(
        'Built quality windows: X%s, Y%s, rejected_nan=%d, rejected_quality=%d, rejected_invalid_day=%d, max_imputed_ratio=%.3f, max_consecutive=%d',
        X.shape,
        Y.shape,
        rejected_nan,
        rejected_quality,
        rejected_invalid_day,
        max_imputed_days_ratio,
        max_consecutive_imputed_days,
    )
    return X, Y, end_dates, metadata


def save_npz(out_path: str, **arrays):
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **arrays)
    logger.info(f"Saved NPZ: {path} with keys {list(arrays.keys())}")
