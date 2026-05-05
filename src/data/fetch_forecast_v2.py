from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Optional, Sequence

import pandas as pd

from .fetch_gee import geojson_to_ee_geometry
from .forecast import open_meteo_daily_forecast


@dataclass(frozen=True)
class ForecastV2Config:
    horizon_days: int = 7
    source_priority: Sequence[str] = ("open_meteo", "cached")
    cache_dir: str = "cache/forecasts"
    cache_ttl_hours: int = 72


def _normalize_run_date(run_date: str | date | datetime | None) -> date:
    if run_date is None:
        return date.today()
    if isinstance(run_date, datetime):
        return run_date.date()
    if isinstance(run_date, date):
        return run_date
    return datetime.strptime(run_date, "%Y-%m-%d").date()


def _cache_path(cache_dir: str, run_day: date, source: str) -> Path:
    cache_root = Path(cache_dir)
    cache_root.mkdir(parents=True, exist_ok=True)
    return cache_root / f"{run_day.isoformat()}_{source}.csv"


def _is_cache_fresh(path: Path, ttl_hours: int) -> bool:
    if not path.exists():
        return False
    modified = datetime.fromtimestamp(path.stat().st_mtime)
    age = datetime.now() - modified
    return age.total_seconds() <= ttl_hours * 3600


def _to_standard_frame(raw_df: pd.DataFrame, source: str, confidence: float) -> pd.DataFrame:
    out = raw_df.copy()

    rename_map = {
        "date": "forecast_date",
        "precipitation_mm_forecast": "precip_mm_forecast",
        "t2m_max_forecast": "temp_max_c",
        "t2m_min_forecast": "temp_min_c",
        "windspeed_10m_max_forecast": "wind_speed_ms",
    }
    out = out.rename(columns=rename_map)

    if "temp_max_c" not in out.columns:
        out["temp_max_c"] = pd.NA
    if "temp_min_c" not in out.columns:
        out["temp_min_c"] = pd.NA

    out["temp_mean_c"] = (
        pd.to_numeric(out["temp_max_c"], errors="coerce")
        + pd.to_numeric(out["temp_min_c"], errors="coerce")
    ) / 2.0

    if "precip_mm_forecast" not in out.columns:
        out["precip_mm_forecast"] = pd.NA
    if "wind_speed_ms" not in out.columns:
        out["wind_speed_ms"] = pd.NA

    out["forecast_source"] = source
    out["forecast_confidence"] = float(confidence)
    out["forecast_available"] = 1

    cols = [
        "forecast_date",
        "precip_mm_forecast",
        "temp_mean_c",
        "temp_max_c",
        "temp_min_c",
        "wind_speed_ms",
        "forecast_source",
        "forecast_confidence",
        "forecast_available",
    ]
    out = out[cols].sort_values("forecast_date").reset_index(drop=True)
    return out


def _build_climatology_fallback(run_day: date, horizon_days: int, cached_hint: Optional[pd.DataFrame]) -> pd.DataFrame:
    forecast_dates = pd.date_range(start=run_day + timedelta(days=1), periods=horizon_days, freq="D")

    if cached_hint is not None and not cached_hint.empty:
        precip_ref = float(pd.to_numeric(cached_hint.get("precip_mm_forecast"), errors="coerce").mean())
        tmean_ref = float(pd.to_numeric(cached_hint.get("temp_mean_c"), errors="coerce").mean())
        tmax_ref = float(pd.to_numeric(cached_hint.get("temp_max_c"), errors="coerce").mean())
        tmin_ref = float(pd.to_numeric(cached_hint.get("temp_min_c"), errors="coerce").mean())
        wind_ref = float(pd.to_numeric(cached_hint.get("wind_speed_ms"), errors="coerce").mean())
    else:
        precip_ref = 0.0
        tmean_ref = 25.0
        tmax_ref = 30.0
        tmin_ref = 20.0
        wind_ref = 3.0

    if pd.isna(precip_ref):
        precip_ref = 0.0
    if pd.isna(tmean_ref):
        tmean_ref = 25.0
    if pd.isna(tmax_ref):
        tmax_ref = 30.0
    if pd.isna(tmin_ref):
        tmin_ref = 20.0
    if pd.isna(wind_ref):
        wind_ref = 3.0

    out = pd.DataFrame(
        {
            "forecast_date": forecast_dates.strftime("%Y-%m-%d"),
            "precip_mm_forecast": [precip_ref] * horizon_days,
            "temp_mean_c": [tmean_ref] * horizon_days,
            "temp_max_c": [tmax_ref] * horizon_days,
            "temp_min_c": [tmin_ref] * horizon_days,
            "wind_speed_ms": [wind_ref] * horizon_days,
            "forecast_source": ["climatology"] * horizon_days,
            "forecast_confidence": [0.3] * horizon_days,
            "forecast_available": [0] * horizon_days,
        }
    )
    return out


def fetch_forecast_frame_v2(
    aoi_geojson_path: str | Path,
    run_date: str | date | datetime | None = None,
    config: Optional[ForecastV2Config] = None,
) -> pd.DataFrame:
    """Fetch forecast features with graceful fallback: open_meteo -> cached -> climatology."""
    cfg = config or ForecastV2Config()
    run_day = _normalize_run_date(run_date)

    start_date = (run_day + timedelta(days=1)).isoformat()
    end_date = (run_day + timedelta(days=cfg.horizon_days)).isoformat()

    aoi = geojson_to_ee_geometry(str(aoi_geojson_path))

    cached_any: Optional[pd.DataFrame] = None

    for source in cfg.source_priority:
        if source == "open_meteo":
            try:
                raw = open_meteo_daily_forecast(
                    aoi=aoi,
                    start_date=start_date,
                    end_date=end_date,
                )
                if raw:
                    standardized = _to_standard_frame(pd.DataFrame(raw), source="open_meteo", confidence=0.7)
                    if len(standardized) >= cfg.horizon_days:
                        out_path = _cache_path(cfg.cache_dir, run_day, "open_meteo")
                        standardized.to_csv(out_path, index=False)
                        return standardized.head(cfg.horizon_days)
            except Exception:
                pass

        if source == "cached":
            cache_file = _cache_path(cfg.cache_dir, run_day, "open_meteo")
            if _is_cache_fresh(cache_file, cfg.cache_ttl_hours):
                cached = pd.read_csv(cache_file)
                if not cached.empty:
                    cached["forecast_source"] = "cached"
                    cached["forecast_confidence"] = 0.5
                    cached["forecast_available"] = 1
                    return cached.head(cfg.horizon_days)

    # If no fresh cache for run_date, search the newest cached file as hint + fallback.
    cache_root = Path(cfg.cache_dir)
    if cache_root.exists():
        all_cached = sorted(cache_root.glob("*_open_meteo.csv"), key=lambda p: p.stat().st_mtime, reverse=True)
        if all_cached:
            cached_any = pd.read_csv(all_cached[0])

    return _build_climatology_fallback(
        run_day=run_day,
        horizon_days=cfg.horizon_days,
        cached_hint=cached_any,
    )
