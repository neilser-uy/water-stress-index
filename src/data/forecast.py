import logging
from typing import List, Dict, Optional
import datetime as dt
import requests
import ee

logger = logging.getLogger(__name__)


def _aoi_centroid_latlon(aoi: ee.Geometry) -> tuple[float, float]:
    """Obtiene lat/lon del centroide del AOI usando Earth Engine."""
    coords = aoi.centroid().coordinates().getInfo()
    lon, lat = float(coords[0]), float(coords[1])
    return lat, lon


def open_meteo_daily_forecast(
    aoi: ee.Geometry,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    timezone: str = 'auto',
) -> List[Dict]:
    """Fetch daily forecast from Open-Meteo for AOI centroid.

    Returns list of {date, precipitation_mm, t2m_max, t2m_min, windspeed_10m_max}.
    If start/end not provided, uses today to today+7d.
    """
    lat, lon = _aoi_centroid_latlon(aoi)

    # Date window
    if start_date is None or end_date is None:
        today = dt.date.today()
        start_date = start_date or today.strftime('%Y-%m-%d')
        end_date = end_date or (today + dt.timedelta(days=7)).strftime('%Y-%m-%d')

    url = (
        'https://api.open-meteo.com/v1/forecast'
        f'?latitude={lat}&longitude={lon}'
        '&daily=precipitation_sum,temperature_2m_max,temperature_2m_min,windspeed_10m_max'
        f'&timezone={timezone}'
        f'&start_date={start_date}&end_date={end_date}'
    )

    logger.info(f"Fetching Open-Meteo forecast: {url}")
    resp = requests.get(url, timeout=30)
    resp.raise_for_status()
    data = resp.json()

    daily = data.get('daily', {})
    times = daily.get('time', [])
    precip = daily.get('precipitation_sum', [])
    tmax = daily.get('temperature_2m_max', [])
    tmin = daily.get('temperature_2m_min', [])
    wmax = daily.get('windspeed_10m_max', [])

    out: List[Dict] = []
    for i in range(len(times)):
        out.append({
            'date': times[i],
            'precipitation_mm_forecast': precip[i] if i < len(precip) else None,
            't2m_max_forecast': tmax[i] if i < len(tmax) else None,
            't2m_min_forecast': tmin[i] if i < len(tmin) else None,
            'windspeed_10m_max_forecast': wmax[i] if i < len(wmax) else None,
        })

    logger.info(f"Open-Meteo forecast length: {len(out)}")
    return out
