from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

import joblib
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class InputBuilderV2Config:
    historical_days: int = 30
    forecast_horizon_days: int = 7
    historical_date_col: str = "date"
    forecast_date_col: str = "forecast_date"


DEFAULT_HISTORICAL_FEATURES: tuple[str, ...] = (
    "NDVI",
    "GNDVI",
    "EVI",
    "SAVI",
    "NDMI",
    "MSI",
    "NDWI_McFeeters",
    "NBR",
    "precipitation_mm",
    "NDVI_quality",
)

DEFAULT_FORECAST_FEATURES: tuple[str, ...] = (
    "precip_mm_forecast",
    "temp_mean_c",
    "temp_max_c",
    "temp_min_c",
    "wind_speed_ms",
    "forecast_confidence",
)


def _normalize_run_date(run_date: str | date | datetime | None) -> pd.Timestamp:
    if run_date is None:
        return pd.Timestamp(date.today())
    if isinstance(run_date, datetime):
        return pd.Timestamp(run_date.date())
    if isinstance(run_date, date):
        return pd.Timestamp(run_date)
    return pd.Timestamp(datetime.strptime(run_date, "%Y-%m-%d").date())


def _load_scaler(scaler: Any | None = None, scaler_path: str | Path | None = None) -> Any | None:
    if scaler is not None:
        return scaler
    if scaler_path is None:
        return None
    return joblib.load(scaler_path)


def _apply_scaler_2d(values_2d: np.ndarray, feature_names: Sequence[str], scaler_obj: Any | None) -> np.ndarray:
    """Apply either global scaler or per-feature scaler dictionary."""
    if scaler_obj is None:
        return values_2d

    out = values_2d.copy()

    # Case 1: scaler dict by feature name.
    if isinstance(scaler_obj, dict):
        for j, name in enumerate(feature_names):
            scaler_j = scaler_obj.get(name)
            if scaler_j is None:
                continue
            col = out[:, j]
            out[:, j] = scaler_j.transform(col.reshape(-1, 1)).reshape(-1)
        return out

    # Case 2: single multi-feature scaler with transform(X).
    if hasattr(scaler_obj, "transform"):
        return np.asarray(scaler_obj.transform(out), dtype=float)

    raise TypeError("Unsupported scaler object. Use dict[str, scaler] or estimator with transform().")


def _ensure_columns(df: pd.DataFrame, required: Iterable[str], label: str) -> None:
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns for {label}: {missing}")


def _fill_remaining_nans(window_df: pd.DataFrame, feature_cols: Sequence[str]) -> pd.DataFrame:
    out = window_df.copy()
    out[feature_cols] = out[feature_cols].apply(pd.to_numeric, errors="coerce")
    out[feature_cols] = out[feature_cols].interpolate(method="linear", limit_direction="both")
    out[feature_cols] = out[feature_cols].ffill().bfill()

    if out[feature_cols].isna().any().any():
        nan_cols = [c for c in feature_cols if out[c].isna().any()]
        raise ValueError(f"NaN values remain after fill for columns: {nan_cols}")

    return out


def build_historical_input(
    historical_df: pd.DataFrame,
    run_date: str | date | datetime | None = None,
    feature_cols: Sequence[str] = DEFAULT_HISTORICAL_FEATURES,
    config: Optional[InputBuilderV2Config] = None,
    scaler: Any | None = None,
    scaler_path: str | Path | None = None,
) -> np.ndarray:
    cfg = config or InputBuilderV2Config()
    run_ts = _normalize_run_date(run_date)

    _ensure_columns(historical_df, [cfg.historical_date_col, *feature_cols], "historical input")

    df = historical_df.copy()
    df[cfg.historical_date_col] = pd.to_datetime(df[cfg.historical_date_col], errors="coerce")
    df = df.sort_values(cfg.historical_date_col).reset_index(drop=True)

    end_ts = run_ts
    start_ts = run_ts - pd.Timedelta(days=cfg.historical_days - 1)

    window = df[(df[cfg.historical_date_col] >= start_ts) & (df[cfg.historical_date_col] <= end_ts)].copy()

    if len(window) < cfg.historical_days:
        raise ValueError(
            f"Insufficient historical rows for window: required={cfg.historical_days}, got={len(window)}"
        )

    # Keep latest exact window length.
    window = window.tail(cfg.historical_days).reset_index(drop=True)
    window = _fill_remaining_nans(window, feature_cols)

    values_2d = window.loc[:, feature_cols].to_numpy(dtype=float, copy=True)

    scaler_obj = _load_scaler(scaler=scaler, scaler_path=scaler_path)
    values_2d = _apply_scaler_2d(values_2d=values_2d, feature_names=feature_cols, scaler_obj=scaler_obj)

    x = values_2d.astype(np.float32).reshape(1, cfg.historical_days, len(feature_cols))
    return x


def build_forecast_input(
    forecast_df: pd.DataFrame,
    run_date: str | date | datetime | None = None,
    feature_cols: Sequence[str] = DEFAULT_FORECAST_FEATURES,
    config: Optional[InputBuilderV2Config] = None,
    scaler: Any | None = None,
    scaler_path: str | Path | None = None,
) -> np.ndarray:
    cfg = config or InputBuilderV2Config()
    run_ts = _normalize_run_date(run_date)

    df = forecast_df.copy()
    if cfg.forecast_date_col not in df.columns and "date" in df.columns:
        df[cfg.forecast_date_col] = df["date"]

    _ensure_columns(df, [cfg.forecast_date_col, *feature_cols], "forecast input")

    df[cfg.forecast_date_col] = pd.to_datetime(df[cfg.forecast_date_col], errors="coerce")
    df = df.sort_values(cfg.forecast_date_col).reset_index(drop=True)

    expected_dates = pd.date_range(
        start=run_ts + timedelta(days=1),
        periods=cfg.forecast_horizon_days,
        freq="D",
    )

    window = df[df[cfg.forecast_date_col].isin(expected_dates)].copy()

    # Reindex to enforce exact +1..+horizon shape.
    window = window.set_index(cfg.forecast_date_col).reindex(expected_dates).reset_index()
    window = window.rename(columns={"index": cfg.forecast_date_col})

    window = _fill_remaining_nans(window, feature_cols)

    # Safety clamp for confidence feature when present.
    if "forecast_confidence" in feature_cols:
        window["forecast_confidence"] = pd.to_numeric(window["forecast_confidence"], errors="coerce").clip(0.0, 1.0)

    values_2d = window.loc[:, feature_cols].to_numpy(dtype=float, copy=True)

    scaler_obj = _load_scaler(scaler=scaler, scaler_path=scaler_path)
    values_2d = _apply_scaler_2d(values_2d=values_2d, feature_names=feature_cols, scaler_obj=scaler_obj)

    x = values_2d.astype(np.float32).reshape(1, cfg.forecast_horizon_days, len(feature_cols))
    return x


def validate_dual_inputs(input_a: np.ndarray, input_b: np.ndarray) -> dict[str, bool]:
    checks = {
        "input_a_3d": input_a.ndim == 3,
        "input_b_3d": input_b.ndim == 3,
        "input_a_no_nan": not np.isnan(input_a).any(),
        "input_b_no_nan": not np.isnan(input_b).any(),
        "input_a_finite": np.isfinite(input_a).all(),
        "input_b_finite": np.isfinite(input_b).all(),
    }
    if not all(checks.values()):
        raise ValueError(f"Dual-input validation failed: {checks}")
    return checks


def save_input_snapshots(output_dir: str | Path, input_a: np.ndarray, input_b: np.ndarray) -> Path:
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    snap_path = out_dir / "input_snapshot.npz"
    np.savez(snap_path, input_a=input_a, input_b=input_b)
    return snap_path
