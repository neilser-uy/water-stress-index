import logging
from typing import List, Dict
import ee

logger = logging.getLogger(__name__)


def chirps_daily_timeseries(aoi: ee.Geometry, start: str, end: str, scale: int = 5000) -> List[Dict]:
    """Fetch CHIRPS daily precipitation and return AOI-mean time series.

    Returns list of {date: 'YYYY-MM-DD', precipitation_mm: float}.
    """
    col = (
        ee.ImageCollection('UCSB-CHG/CHIRPS/DAILY')
        .filterBounds(aoi)
        .filterDate(start, end)
    )

    def _to_feature(img: ee.Image):
        date = img.date().format('YYYY-MM-dd')
        stats = img.select('precipitation').reduceRegion(
            reducer=ee.Reducer.mean(),
            geometry=aoi,
            scale=scale,
            maxPixels=1_000_000
        )
        return ee.Feature(None, {
            'date': date,
            'precipitation_mm': stats.get('precipitation')
        })

    fc = ee.FeatureCollection(col.map(_to_feature))
    features = fc.getInfo()['features']
    out: List[Dict] = []
    for ft in features:
        props = ft['properties']
        out.append({
            'date': props.get('date'),
            'precipitation_mm': props.get('precipitation_mm')
        })
    logger.info(f"CHIRPS timeseries length: {len(out)}")
    return out
