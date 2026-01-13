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


def save_npz(out_path: str, **arrays):
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **arrays)
    logger.info(f"Saved NPZ: {path} with keys {list(arrays.keys())}")
