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


def precip_fallback_via_gee(aoi: ee.Geometry, start: str, end: str, scale: int = 1000) -> List[Dict]:
    """
    Intentar obtener series de precipitación desde colecciones alternativas en GEE.

    Estrategia (ordenada):
    - Intentar NASA/GPM IMERG (si está disponible)
    - Si IMERG no aporta, intentar ERA5 (daily total_precipitation) y convertir a mm

    Retorna lista de dicts {'date': 'YYYY-MM-DD', 'precipitation_mm': float, 'source': str}
    """
    candidate_scales = []
    for value in [scale, max(250, scale // 2), max(2000, scale * 2)]:
        if value not in candidate_scales:
            candidate_scales.append(value)

    candidates = [
        # IMERG V07 expone bandas distintas a V06; priorizamos la precipitación calibrada
        ("NASA/GPM_L3/IMERG_V07", ["precipitation", "MWprecipitation", "IRprecipitation", "precipitationUncal"]),
        ("ECMWF/ERA5/DAILY", ["total_precipitation"]),
    ]

    for collection_id, bands in candidates:
        try:
            col = ee.ImageCollection(collection_id).filterBounds(aoi).filterDate(start, end)

            def _to_feature(img):
                date = img.date().format('YYYY-MM-dd')
                props = {
                    'date': date,
                    'precipitation_mm': None,
                    'source': collection_id,
                    'band': None,
                }
                for band in bands:
                    for current_scale in candidate_scales:
                        try:
                            stats = img.select(band).reduceRegion(
                                reducer=ee.Reducer.mean(),
                                geometry=aoi,
                                scale=current_scale,
                                bestEffort=True,
                                tileScale=4,
                                maxPixels=10_000_000,
                            )
                            val = stats.get(band)
                            if val is not None:
                                props['precipitation_mm'] = val
                                props['band'] = band
                                props['scale'] = current_scale
                                break
                        except Exception:
                            continue
                    if props['precipitation_mm'] is not None:
                        break
                return ee.Feature(None, props)

            fc = ee.FeatureCollection(col.map(_to_feature))
            features = fc.getInfo().get('features', [])
            out: List[Dict] = []
            for ft in features:
                props = ft.get('properties', {})
                v = props.get('precipitation_mm')
                if v is None:
                    continue
                v = float(v)
                # Si la fuente es ERA5 daily, convertir de metros a mm
                if collection_id.startswith('ECMWF/ERA5'):
                    v = v * 1000.0
                out.append({
                    'date': props.get('date'),
                    'precipitation_mm': v,
                    'source': collection_id,
                })

            if len(out) > 0:
                logger.info(
                    f"Fallback precip: {collection_id} returned {len(out)} rows "
                    f"using scales={candidate_scales}"
                )
                return out
        except Exception as e:
            logger.warning(f"Fallback attempt {collection_id} failed: {e}")

    logger.info("No fallback precipitation source returned data")
    return []
