from __future__ import annotations

import argparse
import json
from datetime import date, datetime
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import requests

import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.pipeline.build_inputs_v2 import (  # noqa: E402
    InputBuilderV2Config,
    build_forecast_input,
    build_historical_input,
)


HISTORICAL_FEATURES = [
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
]

FORECAST_FEATURES = [
    "precip_mm_forecast",
    "temp_mean_c",
    "temp_max_c",
    "temp_min_c",
    "wind_speed_ms",
    "forecast_confidence",
]


def _read_date(value: str | date | datetime | None) -> date:
    if value is None:
        return date.today()
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    return datetime.strptime(value, "%Y-%m-%d").date()


def _load_csv(path: Path, date_col: str) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"No existe el archivo: {path}")
    df = pd.read_csv(path)
    if date_col not in df.columns:
        raise ValueError(f"Falta la columna {date_col} en {path}")
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df = df.dropna(subset=[date_col]).sort_values(date_col).reset_index(drop=True)
    return df


def _derive_ndvi_quality(df: pd.DataFrame) -> pd.Series:
    long_gap = df.get("is_missing_long_gap_day", False)
    short_gap = df.get("is_reconstructed_short_gap_day", False)
    imputed = df.get("is_satellite_imputed_day", False)

    long_gap = pd.Series(long_gap, index=df.index).fillna(False).astype(bool)
    short_gap = pd.Series(short_gap, index=df.index).fillna(False).astype(bool)
    imputed = pd.Series(imputed, index=df.index).fillna(False).astype(bool)

    quality = pd.Series(np.ones(len(df), dtype=int), index=df.index)
    quality.loc[short_gap | imputed] = 0
    quality.loc[long_gap] = 2
    return quality


def _is_meaningful_forecast_frame(df: pd.DataFrame) -> bool:
    required = ["precipitation_mm_forecast", "t2m_max_forecast", "t2m_min_forecast", "windspeed_10m_max_forecast"]
    present = [c for c in required if c in df.columns]
    if len(present) < len(required):
        return False
    coverage = df[required].notna().any(axis=1).mean()
    return coverage >= 0.5


def _aoi_centroid_from_geojson(aoi_geojson_path: Path) -> tuple[float, float]:
    with aoi_geojson_path.open("r", encoding="utf-8") as fh:
        geojson = json.load(fh)

    if "features" not in geojson:
        raise ValueError(f"AOI GeoJSON invalido: {aoi_geojson_path}")
    feature = geojson["features"][0]
    coords = feature["geometry"]["coordinates"]

    def _flatten(points: Iterable) -> list[tuple[float, float]]:
        flat: list[tuple[float, float]] = []
        for item in points:
            if isinstance(item, (list, tuple)) and item and isinstance(item[0], (int, float)):
                flat.append((float(item[0]), float(item[1])))
            else:
                flat.extend(_flatten(item))
        return flat

    pts = _flatten(coords)
    if not pts:
        raise ValueError(f"No se pudieron extraer coordenadas del AOI: {aoi_geojson_path}")
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    return float(sum(ys) / len(ys)), float(sum(xs) / len(xs))


def _fetch_open_meteo_archive(
    latitude: float,
    longitude: float,
    start_date: date,
    end_date: date,
) -> pd.DataFrame:
    url = "https://archive-api.open-meteo.com/v1/archive"
    params = {
        "latitude": latitude,
        "longitude": longitude,
        "start_date": start_date.isoformat(),
        "end_date": end_date.isoformat(),
        "daily": "precipitation_sum,temperature_2m_max,temperature_2m_min,windspeed_10m_max",
        "timezone": "UTC",
    }
    resp = requests.get(url, params=params, timeout=60)
    resp.raise_for_status()
    payload = resp.json()
    daily = payload.get("daily", {})

    archive = pd.DataFrame(
        {
            "forecast_date": pd.to_datetime(daily.get("time", []), errors="coerce"),
            "precip_mm_forecast": pd.to_numeric(daily.get("precipitation_sum", []), errors="coerce"),
            "temp_max_c": pd.to_numeric(daily.get("temperature_2m_max", []), errors="coerce"),
            "temp_min_c": pd.to_numeric(daily.get("temperature_2m_min", []), errors="coerce"),
            "wind_speed_ms": pd.to_numeric(daily.get("windspeed_10m_max", []), errors="coerce"),
        }
    )
    archive["temp_mean_c"] = (archive["temp_max_c"] + archive["temp_min_c"]) / 2.0
    archive["forecast_confidence"] = 0.7
    archive = archive[
        [
            "forecast_date",
            "precip_mm_forecast",
            "temp_mean_c",
            "temp_max_c",
            "temp_min_c",
            "wind_speed_ms",
            "forecast_confidence",
        ]
    ].sort_values("forecast_date").reset_index(drop=True)
    return archive


def _make_windows_for_split(
    split_df: pd.DataFrame,
    cfg: InputBuilderV2Config,
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray], list[str]]:
    x_a_list: list[np.ndarray] = []
    x_b_list: list[np.ndarray] = []
    y_list: list[np.ndarray] = []
    end_dates: list[str] = []

    split_df = split_df.sort_values("date").reset_index(drop=True)
    candidate_dates = split_df["date"].drop_duplicates().tolist()

    for run_ts in candidate_dates:
        start_hist = run_ts - pd.Timedelta(days=cfg.historical_days - 1)
        end_forecast = run_ts + pd.Timedelta(days=cfg.forecast_horizon_days)

        hist_window = split_df[(split_df["date"] >= start_hist) & (split_df["date"] <= run_ts)]
        forecast_window = split_df[(split_df["date"] > run_ts) & (split_df["date"] <= end_forecast)]

        if len(hist_window) < cfg.historical_days:
            continue
        if len(forecast_window) < cfg.forecast_horizon_days:
            continue
        if forecast_window["WSI"].isna().any():
            continue

        try:
            x_a = build_historical_input(
                historical_df=split_df,
                run_date=run_ts,
                feature_cols=HISTORICAL_FEATURES,
                config=cfg,
                scaler=None,
            )
            x_b = build_forecast_input(
                forecast_df=split_df,
                run_date=run_ts,
                feature_cols=FORECAST_FEATURES,
                config=cfg,
                scaler=None,
            )
        except ValueError:
            continue

        if x_a.shape != (1, cfg.historical_days, len(HISTORICAL_FEATURES)):
            continue
        if x_b.shape != (1, cfg.forecast_horizon_days, len(FORECAST_FEATURES)):
            continue

        x_a_list.append(x_a[0])
        x_b_list.append(x_b[0])
        y_list.append(forecast_window["WSI"].to_numpy(dtype=np.float32))
        end_dates.append(run_ts.date().isoformat())

    return x_a_list, x_b_list, y_list, end_dates


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepara windows.npz dual-input para entrenamiento v2")
    parser.add_argument(
        "--historical-csv",
        type=str,
        default="experiments/v1_0_20260423_limit7/preprocessed/dataset_standardized.csv",
    )
    parser.add_argument(
        "--forecast-csv",
        type=str,
        default="results/datasets/water_stress_dataset_with_forecast.csv",
    )
    parser.add_argument("--aoi-geojson", type=str, default="data/raw/aoi.geojson")
    parser.add_argument("--output-dir", type=str, default="experiments/v2_0/preprocessed")
    parser.add_argument("--historical-days", type=int, default=30)
    parser.add_argument("--forecast-horizon-days", type=int, default=7)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    hist_path = Path(args.historical_csv)
    forecast_path = Path(args.forecast_csv)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    hist_df = _load_csv(hist_path, "date")
    if "dataset_split" not in hist_df.columns:
        raise ValueError(f"La columna dataset_split no existe en {hist_path}")

    forecast_df = _load_csv(forecast_path, "date")
    if _is_meaningful_forecast_frame(forecast_df):
        forecast_source_df = forecast_df.copy()
    else:
        lat, lon = _aoi_centroid_from_geojson(Path(args.aoi_geojson))
        forecast_source_df = _fetch_open_meteo_archive(
            latitude=lat,
            longitude=lon,
            start_date=hist_df["date"].min().date(),
            end_date=hist_df["date"].max().date(),
        )

    if "forecast_date" in forecast_source_df.columns and "date" not in forecast_source_df.columns:
        forecast_source_df = forecast_source_df.rename(columns={"forecast_date": "date"})

    merged = hist_df.merge(forecast_source_df, on="date", how="left")

    if "NDVI_quality" not in merged.columns:
        merged["NDVI_quality"] = _derive_ndvi_quality(merged)
    else:
        merged["NDVI_quality"] = pd.to_numeric(merged["NDVI_quality"], errors="coerce").fillna(1).astype(int)

    if "forecast_confidence" not in merged.columns:
        merged["forecast_confidence"] = 0.7
    merged["forecast_confidence"] = pd.to_numeric(merged["forecast_confidence"], errors="coerce").fillna(0.7)

    if "precip_mm_forecast" not in merged.columns and "precipitation_mm_forecast" in merged.columns:
        merged["precip_mm_forecast"] = merged["precipitation_mm_forecast"]
    if "wind_speed_ms" not in merged.columns and "windspeed_10m_max_forecast" in merged.columns:
        merged["wind_speed_ms"] = merged["windspeed_10m_max_forecast"]
    if "temp_max_c" not in merged.columns and "t2m_max_forecast" in merged.columns:
        merged["temp_max_c"] = merged["t2m_max_forecast"]
    if "temp_min_c" not in merged.columns and "t2m_min_forecast" in merged.columns:
        merged["temp_min_c"] = merged["t2m_min_forecast"]
    if "temp_mean_c" not in merged.columns:
        merged["temp_mean_c"] = (pd.to_numeric(merged.get("temp_max_c"), errors="coerce") + pd.to_numeric(merged.get("temp_min_c"), errors="coerce")) / 2.0

    cfg = InputBuilderV2Config(
        historical_days=args.historical_days,
        forecast_horizon_days=args.forecast_horizon_days,
    )

    x_train_a_parts: list[np.ndarray] = []
    x_train_b_parts: list[np.ndarray] = []
    y_train_parts: list[np.ndarray] = []
    x_val_a_parts: list[np.ndarray] = []
    x_val_b_parts: list[np.ndarray] = []
    y_val_parts: list[np.ndarray] = []
    x_test_a_parts: list[np.ndarray] = []
    x_test_b_parts: list[np.ndarray] = []
    y_test_parts: list[np.ndarray] = []
    end_dates_all: list[str] = []

    for split_name in ["train", "val", "test"]:
        split_df = merged[merged["dataset_split"] == split_name].copy()
        if split_df.empty:
            continue
        x_a_list, x_b_list, y_list, end_dates = _make_windows_for_split(split_df, cfg)
        if split_name == "train":
            x_train_a_parts.extend(x_a_list)
            x_train_b_parts.extend(x_b_list)
            y_train_parts.extend(y_list)
        elif split_name == "val":
            x_val_a_parts.extend(x_a_list)
            x_val_b_parts.extend(x_b_list)
            y_val_parts.extend(y_list)
        else:
            x_test_a_parts.extend(x_a_list)
            x_test_b_parts.extend(x_b_list)
            y_test_parts.extend(y_list)
        end_dates_all.extend(end_dates)

    def _stack(parts: list[np.ndarray], shape_tail: tuple[int, ...]) -> np.ndarray:
        if not parts:
            return np.empty((0, *shape_tail), dtype=np.float32)
        return np.asarray(parts, dtype=np.float32)

    x_train_a = _stack(x_train_a_parts, (cfg.historical_days, len(HISTORICAL_FEATURES)))
    x_train_b = _stack(x_train_b_parts, (cfg.forecast_horizon_days, len(FORECAST_FEATURES)))
    y_train = _stack(y_train_parts, (cfg.forecast_horizon_days,))

    x_val_a = _stack(x_val_a_parts, (cfg.historical_days, len(HISTORICAL_FEATURES)))
    x_val_b = _stack(x_val_b_parts, (cfg.forecast_horizon_days, len(FORECAST_FEATURES)))
    y_val = _stack(y_val_parts, (cfg.forecast_horizon_days,))

    x_test_a = _stack(x_test_a_parts, (cfg.historical_days, len(HISTORICAL_FEATURES)))
    x_test_b = _stack(x_test_b_parts, (cfg.forecast_horizon_days, len(FORECAST_FEATURES)))
    y_test = _stack(y_test_parts, (cfg.forecast_horizon_days,))

    np.savez(
        out_dir / "windows.npz",
        X_train_a=x_train_a,
        X_train_b=x_train_b,
        Y_train=y_train,
        X_val_a=x_val_a,
        X_val_b=x_val_b,
        Y_val=y_val,
        X_test_a=x_test_a,
        X_test_b=x_test_b,
        Y_test=y_test,
        end_dates=np.asarray(end_dates_all, dtype="U10"),
        feature_cols_hist=np.asarray(HISTORICAL_FEATURES, dtype="U64"),
        feature_cols_forecast=np.asarray(FORECAST_FEATURES, dtype="U64"),
    )

    merged.to_csv(out_dir / "training_frame_v2_debug.csv", index=False)

    print("windows.npz v2 listo")
    print(f"Archivo: {out_dir / 'windows.npz'}")
    print(f"Train A: {x_train_a.shape}")
    print(f"Train B: {x_train_b.shape}")
    print(f"Val A: {x_val_a.shape}")
    print(f"Val B: {x_val_b.shape}")
    print(f"Test A: {x_test_a.shape}")
    print(f"Test B: {x_test_b.shape}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())