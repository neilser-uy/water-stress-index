
import ee
import json
import logging
from pathlib import Path

LOG = logging.getLogger(__name__)

def initialize_gee(service_account=None, key_path=None):
    if service_account and key_path:
        creds = ee.ServiceAccountCredentials(service_account, key_path)
        ee.Initialize(creds)
        LOG.info("EE initialized with service account")
        return
    try:
        ee.Initialize()
        LOG.info("EE initialized with user credentials")
    except Exception:
        ee.Authenticate()
        ee.Initialize()
        LOG.info("Authenticated interactively and initialized")

def geojson_to_ee_geometry(path):
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"GeoJSON not found: {path}")
    with p.open('r', encoding='utf-8') as f:
        gj = json.load(f)
    feature0 = gj.get('features', [None])[0]
    if feature0 is None:
        raise ValueError("GeoJSON does not contain features")
    geom = feature0.get('geometry')
    if geom is None:
        raise ValueError("Feature has no geometry")
    return ee.Geometry(geom)

def prepare_collection(aoi, start, end, cloud_perc=60):
    col = (ee.ImageCollection("COPERNICUS/S2_SR")
           .filterBounds(aoi)
           .filterDate(start, end)
           .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', cloud_perc)))
    return col
