import logging
from pathlib import Path
from typing import List, Dict

import ee
import pandas as pd

from ..data.fetch_gee import initialize_gee, geojson_to_ee_geometry
from ..data.timeseries import s2_indices_timeseries
from ..data.climate import chirps_daily_timeseries
from ..data.forecast import open_meteo_daily_forecast

logger = logging.getLogger(__name__)


def build_and_save_dataset(
    aoi_geojson_path: str,
    start: str,
    end: str,
    out_csv_path: str = 'results/datasets/water_stress_dataset.csv',
    cloud_perc: int = 60,
    s2_scale: int = 10,
    chirps_scale: int = 5000,
) -> Path:
    """Build integrated dataset and save as CSV.

    Columns: date, precipitation_mm, NDVI, GNDVI, EVI, SAVI, NDMI, MSI, NDWI_McFeeters, NBR
    """
    initialize_gee()
    aoi = geojson_to_ee_geometry(aoi_geojson_path)

    # Fetch time series
    s2_rows: List[Dict] = s2_indices_timeseries(
        aoi=aoi, start=start, end=end, cloud_perc=cloud_perc, scale=s2_scale
    )
    chirps_rows: List[Dict] = chirps_daily_timeseries(
        aoi=aoi, start=start, end=end, scale=chirps_scale
    )

    # Columns that come from Sentinel-2 indices
    s2_indices = ['NDVI','GNDVI','EVI','SAVI','NDMI','MSI','NDWI_McFeeters','NBR']

    # To DataFrames
    df_s2 = pd.DataFrame(s2_rows)
    df_ch = pd.DataFrame(chirps_rows)

    # Normalize dtypes and collapse duplicate dates to daily unique rows.
    # Over long periods, Sentinel-2 can have multiple acquisitions on the same day.
    df_s2['date'] = pd.to_datetime(df_s2['date'], errors='coerce')
    for col in s2_indices:
        if col not in df_s2.columns:
            df_s2[col] = pd.NA
        df_s2[col] = pd.to_numeric(df_s2[col], errors='coerce')

    s2_dup_count = int(df_s2.duplicated(subset=['date']).sum())
    if s2_dup_count > 0:
        logger.warning(
            "Detected %d duplicate S2 date rows; aggregating by daily mean before merge.",
            s2_dup_count,
        )
    df_s2 = df_s2.groupby('date', as_index=False)[s2_indices].mean()

    df_ch['date'] = pd.to_datetime(df_ch['date'], errors='coerce')
    if 'precipitation_mm' not in df_ch.columns:
        df_ch['precipitation_mm'] = pd.NA
    df_ch['precipitation_mm'] = pd.to_numeric(df_ch['precipitation_mm'], errors='coerce')

    ch_dup_count = int(df_ch.duplicated(subset=['date']).sum())
    if ch_dup_count > 0:
        logger.warning(
            "Detected %d duplicate CHIRPS date rows; aggregating by daily mean before merge.",
            ch_dup_count,
        )
    df_ch = df_ch.groupby('date', as_index=False)['precipitation_mm'].mean()

    # Merge by date
    df = (
        df_s2.merge(df_ch, on='date', how='outer')
        .sort_values('date')
        .reset_index(drop=True)
    )

    # Synchronize to daily frequency
    df['date'] = pd.to_datetime(df['date'], errors='coerce')
    df = df.set_index('date').asfreq('D')

    # Detect gaps in S2 observations by checking differences between consecutive available dates
    s2_dates = df.index[df[s2_indices].notna().any(axis=1)]
    if len(s2_dates) > 1:
        gap_days = s2_dates.to_series().diff().dt.days
        max_gap = int(gap_days.max())
        gap_limit = 7
        if max_gap > gap_limit:
            logger.warning(
                f"S2 observation gap detected: max_gap={max_gap} days exceeds gap_limit={gap_limit}. "
                f"Gaps >7 days will remain NaN after interpolation."
            )
    else:
        gap_limit = 7

    # Interpolate S2 indices with limit to avoid speculating across long gaps
    # and forward-fill climate data (conservative approach for precipitation)
    df_interp = df.copy()
    df_interp[s2_indices] = df_interp[s2_indices].apply(pd.to_numeric, errors='coerce')
    all_nan_indices = [name for name in s2_indices if df_interp[name].notna().sum() == 0]
    if all_nan_indices:
        logger.warning(
            "S2 indices with no valid numeric values before interpolation: %s",
            all_nan_indices,
        )
    df_interp[s2_indices] = df_interp[s2_indices].interpolate(method='time', limit=gap_limit)
    df_interp['precipitation_mm'] = pd.to_numeric(df_interp['precipitation_mm'], errors='coerce').ffill()

    # Save
    out_path = Path(out_csv_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df_interp.reset_index().rename(columns={'date':'date'}).to_csv(out_path, index=False)
    logger.info(f"Dataset saved: {out_path} (rows={len(df_interp)})")
    return out_path


def extend_with_forecast_and_save(
    base_csv_path: str = 'results/datasets/water_stress_dataset.csv',
    aoi_geojson_path: str = 'data/raw/aoi.geojson',
    start_date: str | None = None,
    end_date: str | None = None,
    out_csv_path: str = 'results/datasets/water_stress_dataset_with_forecast.csv',
) -> Path:
    """Append Open-Meteo daily forecast to the integrated dataset and save.

    Adds columns: precipitation_mm_forecast, t2m_max_forecast, t2m_min_forecast, windspeed_10m_max_forecast.
    """
    # Load base dataset
    base_path = Path(base_csv_path)
    if not base_path.exists():
        raise FileNotFoundError(f"Base dataset not found: {base_path}. Build it first.")
    df = pd.read_csv(base_path)

    # Initialize GEE and AOI for centroid
    initialize_gee()
    aoi = geojson_to_ee_geometry(aoi_geojson_path)

    # Fetch forecast
    rows = open_meteo_daily_forecast(aoi=aoi, start_date=start_date, end_date=end_date)
    df_fc = pd.DataFrame(rows)

    # Merge on date (future rows may not have satellite indices)
    df['date'] = pd.to_datetime(df['date'])
    df_fc['date'] = pd.to_datetime(df_fc['date'])
    df_all = (
        pd.concat([df.set_index('date'), df_fc.set_index('date')], axis=1)
        .sort_index()
    )

    out_path = Path(out_csv_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df_all.reset_index().to_csv(out_path, index=False)
    logger.info(f"Forecast-extended dataset saved: {out_path} (rows={len(df_all)})")
    return out_path
