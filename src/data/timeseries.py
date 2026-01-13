import logging
from typing import List, Dict, Sequence
import ee

from .fetch_gee import prepare_collection, mask_s2_sr, add_indices

logger = logging.getLogger(__name__)


DEFAULT_INDICES: Sequence[str] = (
    'NDVI', 'GNDVI', 'EVI', 'SAVI', 'NDMI', 'MSI', 'NDWI_McFeeters', 'NBR'
)


def s2_indices_timeseries(
    aoi: ee.Geometry,
    start: str,
    end: str,
    cloud_perc: int = 60,
    scale: int = 10,
    indices: Sequence[str] = DEFAULT_INDICES,
) -> List[Dict]:
    """Compute AOI-mean time series for masked Sentinel-2 indices.

    Returns list of dicts with keys: date + each requested index name.
    """
    col = prepare_collection(aoi=aoi, start=start, end=end, cloud_perc=cloud_perc)
    col = col.map(mask_s2_sr).map(add_indices)

    def _to_feature(img: ee.Image):
        date = img.date().format('YYYY-MM-dd')
        stats = img.select(list(indices)).reduceRegion(
            reducer=ee.Reducer.mean(),
            geometry=aoi,
            scale=scale,
            maxPixels=10_000_000
        )
        props = {'date': date}
        # Attach index stats by name
        for name in indices:
            props[name] = stats.get(name)
        return ee.Feature(None, props)

    fc = ee.FeatureCollection(col.map(_to_feature))
    features = fc.getInfo()['features']
    out: List[Dict] = []
    for ft in features:
        props = ft['properties']
        row = {'date': props.get('date')}
        for name in indices:
            row[name] = props.get(name)
        out.append(row)
    logger.info(f"S2 indices timeseries length: {len(out)} for {len(indices)} indices")
    return out
