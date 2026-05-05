import logging
from typing import Optional

import numpy as np
import pandas as pd


logger = logging.getLogger(__name__)


def _fill_short_gaps_linear(values: np.ndarray, max_gap_days: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fill interior NaN runs with linear interpolation only for short gaps.

    A run is filled only when:
      - it is bounded by valid values on both sides
      - run_length <= max_gap_days

    Returns:
      filled_values,
      reconstructed_mask (True where value was reconstructed),
      long_gap_mask (True where NaN remained from an unfilled gap)
    """
    filled = values.astype(float).copy()
    n = len(filled)
    orig_missing = np.isnan(filled)
    reconstructed = np.zeros(n, dtype=bool)

    i = 0
    while i < n:
        if not np.isnan(filled[i]):
            i += 1
            continue

        start = i
        while i < n and np.isnan(filled[i]):
            i += 1
        end = i - 1

        run_len = end - start + 1
        left = start - 1
        right = end + 1

        bounded = left >= 0 and right < n and (not np.isnan(filled[left])) and (not np.isnan(filled[right]))
        if bounded and run_len <= max_gap_days:
            left_val = filled[left]
            right_val = filled[right]
            for k in range(1, run_len + 1):
                frac = k / (run_len + 1)
                idx = start + (k - 1)
                filled[idx] = left_val + frac * (right_val - left_val)
                reconstructed[idx] = True

    long_gap = orig_missing & np.isnan(filled)
    return filled, reconstructed, long_gap


def _cyclic_doy_distance(a: np.ndarray, b: int) -> np.ndarray:
    """Compute cyclic day-of-year distance in days."""
    diff = np.abs(a - b)
    return np.minimum(diff, 366 - diff)


def _seasonal_percentile(
    df: pd.DataFrame,
    value_col: str,
    date_col: str = 'date',
    window_days: int = 7,
    fallback_window_days: int = 14,
    min_samples: int = 5,
) -> pd.Series:
    """Compute seasonal percentile per row using day-of-year windows.

    For each row, values from +-window_days around day-of-year are used.
    If not enough values are found, the window expands to fallback_window_days.
    """
    if value_col not in df.columns:
        raise ValueError(f"Column not found for percentile calculation: {value_col}")

    dates = pd.to_datetime(df[date_col], errors='coerce')
    values = pd.to_numeric(df[value_col], errors='coerce').to_numpy(dtype=float)
    doys = dates.dt.dayofyear.to_numpy(dtype=float)

    out = np.full(len(df), np.nan, dtype=float)

    for i in range(len(df)):
        val = values[i]
        doy = doys[i]

        if np.isnan(val) or np.isnan(doy):
            continue

        # First pass: +-window_days around current day-of-year.
        dist = _cyclic_doy_distance(doys.astype(int), int(doy))
        mask = dist <= window_days

        # Exclude current row to avoid trivial self-ranking.
        mask[i] = False
        pool = values[mask]
        pool = pool[~np.isnan(pool)]

        if len(pool) < min_samples:
            # Fallback pass: wider window.
            mask = dist <= fallback_window_days
            mask[i] = False
            pool = values[mask]
            pool = pool[~np.isnan(pool)]

        if len(pool) == 0:
            continue

        # Percentile rank in [0,1] with tie-friendly averaging.
        lower = np.sum(pool < val)
        equal = np.sum(pool == val)
        out[i] = (lower + 0.5 * equal) / len(pool)

    return pd.Series(out, index=df.index, name=f'p_{value_col}')


def add_wsi_target(
    df: pd.DataFrame,
    date_col: str = 'date',
    precip_col: str = 'precipitation_mm',
    precip_window_days: int = 30,
    seasonal_window_days: int = 7,
    seasonal_fallback_window_days: int = 14,
    seasonal_min_samples: int = 5,
    p_low: float = 0.60,
    p_high: float = 0.80,
    gamma: float = 2.0,
    delta: float = 2.0,
    deficit_scale: float = 1.0,
    lambda_excess: float = 0.5,
    alpha: float = 0.40,
    ndmi_weight: float = 0.45,
    msi_weight: float = 0.30,
    ndvi_weight: float = 0.25,
    target_max_reconstruction_gap_days: int = 5,
    use_climate_fallback: bool = True,
    custom_logger: Optional[logging.Logger] = None,
) -> pd.DataFrame:
    """Add WSI target and diagnostics columns to dataframe.

    WSI is computed from:
      WSI_t = alpha * C_P(t) + (1-alpha) * C_V(t)
    with asymmetric precipitation penalty and vegetation response.
    """
    log = custom_logger or logger

    required_cols = [date_col, 'NDVI', 'NDMI', 'MSI', precip_col]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns for WSI calculation: {missing}")

    if not (0.0 <= alpha <= 1.0):
        raise ValueError('alpha must be in [0,1]')
    if not (0.0 < p_low < p_high < 1.0):
        raise ValueError('Require 0 < p_low < p_high < 1')

    out = df.copy()
    out[date_col] = pd.to_datetime(out[date_col], errors='coerce')
    out = out.sort_values(date_col).reset_index(drop=True)

    out['NDVI'] = pd.to_numeric(out['NDVI'], errors='coerce')
    out['NDMI'] = pd.to_numeric(out['NDMI'], errors='coerce')
    out['MSI'] = pd.to_numeric(out['MSI'], errors='coerce')
    out[precip_col] = pd.to_numeric(out[precip_col], errors='coerce')

    if target_max_reconstruction_gap_days < 0:
        raise ValueError('target_max_reconstruction_gap_days must be >= 0')

    # Reconstruct short vegetation gaps with linear interpolation.
    rec_masks = []
    long_masks = []
    for col in ['NDVI', 'NDMI', 'MSI']:
        filled, rec_mask, long_mask = _fill_short_gaps_linear(
            out[col].to_numpy(dtype=float),
            max_gap_days=target_max_reconstruction_gap_days,
        )
        out[col] = filled
        rec_masks.append(rec_mask)
        long_masks.append(long_mask)

    out['is_reconstructed_short_gap_day'] = np.any(np.column_stack(rec_masks), axis=1)
    out['is_missing_long_gap_day'] = np.any(np.column_stack(long_masks), axis=1)

    out['P30'] = out[precip_col].rolling(window=precip_window_days, min_periods=1).sum()

    log.info('Calculating seasonal percentiles with +- %d days (fallback +- %d).', seasonal_window_days, seasonal_fallback_window_days)

    out['p_NDVI'] = _seasonal_percentile(
        out,
        value_col='NDVI',
        date_col=date_col,
        window_days=seasonal_window_days,
        fallback_window_days=seasonal_fallback_window_days,
        min_samples=seasonal_min_samples,
    )
    out['p_NDMI'] = _seasonal_percentile(
        out,
        value_col='NDMI',
        date_col=date_col,
        window_days=seasonal_window_days,
        fallback_window_days=seasonal_fallback_window_days,
        min_samples=seasonal_min_samples,
    )
    out['p_MSI'] = _seasonal_percentile(
        out,
        value_col='MSI',
        date_col=date_col,
        window_days=seasonal_window_days,
        fallback_window_days=seasonal_fallback_window_days,
        min_samples=seasonal_min_samples,
    )
    out['p_P30'] = _seasonal_percentile(
        out,
        value_col='P30',
        date_col=date_col,
        window_days=seasonal_window_days,
        fallback_window_days=seasonal_fallback_window_days,
        min_samples=seasonal_min_samples,
    )

    p_p = out['p_P30'].to_numpy(dtype=float)

    deficit_part = np.power(np.clip((p_low - p_p) / p_low, 0.0, None), gamma)
    excess_part = np.power(np.clip((p_p - p_high) / (1.0 - p_high), 0.0, None), delta)

    cp = np.where(
        p_p < p_low,
        deficit_scale * deficit_part,
        np.where(
            p_p <= p_high,
            0.0,
            lambda_excess * excess_part,
        ),
    )
    out['C_P'] = np.clip(cp, 0.0, 1.0)

    out['C_V'] = (
        ndmi_weight * (1.0 - out['p_NDMI'])
        + msi_weight * out['p_MSI']
        + ndvi_weight * (1.0 - out['p_NDVI'])
    )
    out['C_V'] = out['C_V'].clip(0.0, 1.0)

    has_veg = out[['p_NDMI', 'p_MSI', 'p_NDVI']].notna().all(axis=1)
    has_cp = out['C_P'].notna()

    # New policy: single-regime WSI formula, no WSI = C_P fallback for training target.
    valid_mask = has_veg & has_cp
    out['WSI'] = np.where(
        valid_mask,
        alpha * out['C_P'] + (1.0 - alpha) * out['C_V'],
        np.nan,
    )

    observed_mask = valid_mask & (~out['is_reconstructed_short_gap_day'])
    reconstructed_mask = valid_mask & out['is_reconstructed_short_gap_day']
    missing_long_gap_mask = ~valid_mask

    out['WSI_source'] = np.select(
        [observed_mask, reconstructed_mask, missing_long_gap_mask],
        ['observed', 'reconstructed_short_gap', 'missing_long_gap'],
        default='missing_long_gap',
    )

    out['WSI'] = out['WSI'].clip(0.0, 1.0)

    valid_ratio = float(out['WSI'].notna().mean()) if len(out) else 0.0
    observed_count = int((out['WSI_source'] == 'observed').sum())
    reconstructed_count = int((out['WSI_source'] == 'reconstructed_short_gap').sum())
    missing_count = int((out['WSI_source'] == 'missing_long_gap').sum())

    log.info(
        'WSI computed. valid=%d/%d (%.2f%%), observed=%d, reconstructed=%d, missing_long_gap=%d, p_low=%.2f, p_high=%.2f, gamma=%.2f, delta=%.2f, deficit_scale=%.2f, lambda_excess=%.2f, alpha=%.2f, target_gap_limit_days=%d',
        int(out['WSI'].notna().sum()),
        len(out),
        valid_ratio * 100.0,
        observed_count,
        reconstructed_count,
        missing_count,
        p_low,
        p_high,
        gamma,
        delta,
        deficit_scale,
        lambda_excess,
        alpha,
        target_max_reconstruction_gap_days,
    )

    return out
