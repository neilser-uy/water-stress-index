from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Optional

import pandas as pd
import logging

logger = logging.getLogger(__name__)

from .climate import chirps_daily_timeseries
from .fetch_gee import geojson_to_ee_geometry, initialize_gee
from .timeseries import s2_indices_timeseries


@dataclass(frozen=True)
class GEEV2Config:
    max_cloud_cover: int = 40
    s2_scale_m: int = 10
    chirps_scale_m: int = 1000
    history_days: int = 35


def _normalize_run_date(run_date: str | date | datetime | None) -> date:
    if run_date is None:
        return date.today()
    if isinstance(run_date, datetime):
        return run_date.date()
    if isinstance(run_date, date):
        return run_date
    return datetime.strptime(run_date, "%Y-%m-%d").date()


def build_gee_window(run_date: str | date | datetime | None, history_days: int) -> tuple[str, str]:
    run_day = _normalize_run_date(run_date)
    start_day = run_day - timedelta(days=history_days)
    end_day = run_day + timedelta(days=1)
    return start_day.isoformat(), end_day.isoformat()


def fetch_historical_frame_v2(
    aoi_geojson_path: str | Path,
    run_date: str | date | datetime | None = None,
    config: Optional[GEEV2Config] = None,
    service_account: Optional[str] = None,
    key_path: Optional[str] = None,
) -> pd.DataFrame:
    """Fetch daily S2 indices + CHIRPS up to run_date with missing values preserved."""
    cfg = config or GEEV2Config()
    start, end = build_gee_window(run_date=run_date, history_days=cfg.history_days)

    initialize_gee(service_account=service_account, key_path=key_path)
    aoi = geojson_to_ee_geometry(str(aoi_geojson_path))

    s2_rows = s2_indices_timeseries(
        aoi=aoi,
        start=start,
        end=end,
        cloud_perc=cfg.max_cloud_cover,
        scale=cfg.s2_scale_m,
    )
    chirps_rows = chirps_daily_timeseries(
        aoi=aoi,
        start=start,
        end=end,
        scale=cfg.chirps_scale_m,
    )
    for row in chirps_rows:
        row.setdefault("source", "CHIRPS")

    # Si CHIRPS devuelve pocos días observados, intentar fallback vía otras colecciones en GEE
    try:
        chirps_obs_count = sum(1 for r in chirps_rows if r.get('precipitation_mm') is not None)
    except Exception:
        chirps_obs_count = 0

    # Umbral: si menos del 50% de la ventana tienen precipitación observada, usar fallback
    try:
        from .climate import precip_fallback_via_gee
        if chirps_obs_count < max(7, int(cfg.history_days * 0.5)):
            logger.info(f"CHIRPS observados={chirps_obs_count} < threshold, intentando fallback GEE")
            fallback_rows = precip_fallback_via_gee(aoi=aoi, start=start, end=end, scale=cfg.chirps_scale_m)
            if len(fallback_rows) > chirps_obs_count:
                logger.info(f"Usando fallback de precipitación con {len(fallback_rows)} filas")
                chirps_rows = fallback_rows
    except Exception as e:
        logger.warning(f"No se pudo ejecutar fallback de precipitación: {e}")

    s2_df = pd.DataFrame(s2_rows)
    chirps_df = pd.DataFrame(chirps_rows)

    if s2_df.empty:
        s2_df = pd.DataFrame(columns=[
            "date",
            "NDVI",
            "GNDVI",
            "EVI",
            "SAVI",
            "NDMI",
            "MSI",
            "NDWI_McFeeters",
            "NBR",
        ])
    if chirps_df.empty:
        chirps_df = pd.DataFrame(columns=["date", "precipitation_mm", "source"])

    s2_df["date"] = pd.to_datetime(s2_df["date"], errors="coerce")
    chirps_df["date"] = pd.to_datetime(chirps_df["date"], errors="coerce")

    # Normalizar a una fila por fecha antes de unir.
    # IMERG/ERA5 puede devolver varias observaciones por día y eso multiplica el merge.
    if not s2_df.empty:
        s2_numeric_cols = [c for c in s2_df.columns if c != "date" and pd.api.types.is_numeric_dtype(s2_df[c])]
        s2_agg = {col: "mean" for col in s2_numeric_cols}
        s2_df = (
            s2_df.sort_values("date")
            .groupby("date", as_index=False)
            .agg(s2_agg)
        )

    if not chirps_df.empty:
        chirps_agg = {
            "precipitation_mm": "mean",
        }
        if "source" in chirps_df.columns:
            chirps_agg["source"] = "first"
        chirps_df = (
            chirps_df.sort_values("date")
            .groupby("date", as_index=False)
            .agg(chirps_agg)
        )

    daily = pd.DataFrame({
        "date": pd.date_range(start=start, end=pd.to_datetime(end) - pd.Timedelta(days=1), freq="D")
    })

    merged = daily.merge(s2_df, on="date", how="left")
    merged = merged.merge(chirps_df, on="date", how="left")

    if "source" in merged.columns:
        merged["precip_source"] = merged["source"].fillna("CHIRPS")
        merged.drop(columns=["source"], inplace=True)
    else:
        merged["precip_source"] = "CHIRPS"

    s2_cols = ["NDVI", "GNDVI", "EVI", "SAVI", "NDMI", "MSI", "NDWI_McFeeters", "NBR"]
    merged["s2_observed"] = merged[s2_cols].notna().all(axis=1).astype(int)
    merged["precip_observed"] = merged["precipitation_mm"].notna().astype(int)

    merged = merged.sort_values("date").reset_index(drop=True)
    merged["date"] = merged["date"].dt.strftime("%Y-%m-%d")
    return merged
