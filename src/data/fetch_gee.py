
import ee
import json
from pathlib import Path

def initialize_gee(service_account=None, key_path=None):
    if service_account and key_path:
        creds = ee.ServiceAccountCredentials(service_account, key_path)
        ee.Initialize(creds)
    else:
        ee.Initialize()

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

# --- máscara SCL: devuelve máscara booleana (1 para píxel "bueno") ---
def mask_scl(image):
    band_names = image.bandNames()
    has_scl = ee.Algorithms.If(band_names.contains('SCL'), True, False)

    def _mask_by_scl(img):
        scl = img.select('SCL')
        good = scl.eq(4).Or(scl.eq(5)).Or(scl.eq(6)).Or(scl.eq(7))
        return good.rename('scl_mask')

    mask = ee.Image(ee.Algorithms.If(has_scl, _mask_by_scl(image), ee.Image.constant(1).rename('scl_mask')))
    return mask

# --- obtener imagen de probabilidad de nube acorde a la fecha/aoi ---
def get_cloud_probability_image(image):

    image = ee.Image(image)
    date = ee.Date(image.get('system:time_start'))

    cprob_coll = (ee.ImageCollection('COPERNICUS/S2_CLOUD_PROBABILITY')
                  .filterDate(date, date.advance(1, 'day'))
                  .filterBounds(image.geometry()))
    first = cprob_coll.first()
    fallback = ee.Image.constant(0).rename('probability')
    cprob = ee.Image(ee.Algorithms.If(first, first, fallback))
    has_prob = ee.List(cprob.bandNames()).contains('probability')
    cprob = ee.Image(ee.Algorithms.If(has_prob, cprob.select('probability'), fallback))
    return ee.Image(cprob)

# --- construcción de máscara de nube dilatada según bins de probabilidad ---
def variable_dilate_from_prob(prob_image, bins=None, kernel_shape='circle'):

    if bins is None:
        bins = [(0, 35, 0), (35, 70, 10), (70, 100, 20)]
    prob_img = ee.Image(prob_image)
    fallback = ee.Image.constant(0).rename('probability')
    has_prob = ee.List(prob_img.bandNames()).contains('probability')
    prob = ee.Image(ee.Algorithms.If(has_prob, prob_img.select('probability'), fallback))
    prob = prob.unmask(0)
    prob = prob.where(prob.lt(0), 0).where(prob.gt(100), 100)
    masks = []
    for (lower, upper, radius) in bins:
        if lower == 0:
            mask_bin = prob.lte(upper)
        else:
            mask_bin = prob.gt(lower).And(prob.lte(upper))
        mask_bin = mask_bin.rename('mask_bin')
        if radius is None or radius <= 0:
            dilated = mask_bin
        else:
            if kernel_shape == 'circle':
                dilated = mask_bin.focal_max(radius, 'meters')
            elif kernel_shape == 'square':
                kernel = ee.Kernel.square(radius, units='meters')
                dilated = mask_bin.reduceNeighborhood(reducer=ee.Reducer.max(), kernel=kernel)
            else:
                dilated = mask_bin.focal_max(radius, 'meters')
        masks.append(dilated)
    masks_coll = ee.ImageCollection(masks)
    combined = masks_coll.max()
    combined = combined.gt(0).rename('cloud_prob_dilated')
    return ee.Image(combined)


# --- máscara final por probabilidad con dilatación variable ---
def mask_cloudprob_variable(image, bins=None):

    cprob = get_cloud_probability_image(image)
    dilated_cloud = variable_dilate_from_prob(cprob, bins=bins)
    good_mask = dilated_cloud.eq(0).rename('prob_good_mask')
    return good_mask

# --- combinar máscaras y producir imagen enmascarada (sin shadow) ---
def mask_s2_sr(image, bins=None, kernel_shape='circle'):

    img = ee.Image(image)
    if bins is None:
        bins = [(0,35,0), (35,70,10), (70,100,20)]
    scl_mask = mask_scl(img)
    prob_good_mask = mask_cloudprob_variable(img, bins=bins)
    combined = scl_mask.And(prob_good_mask).rename('combined_mask')
    masked = img.updateMask(combined)
    return masked

# --- añadir índices (NDVI, NDWI) ---
def add_indices(image, scale_to_reflectance=True):
    """
    Añade índices espectrales comunes para monitoreo de vegetación y estrés hídrico
    usando Sentinel-2 SR.

    Índices añadidos:
      NDVI, GNDVI, EVI, SAVI, NDMI, MSI, NDWI_McFeeters, NBR

    Se aplican protecciones contra división por cero usando clamp() o where(),
    garantizando estabilidad numérica.

    scale_to_reflectance:
        Si True, divide las bandas originales por 10000 (reflectancia 0–1).
    """
    
    img = ee.Image(image).copyProperties(image, ['system:time_start'])

    if scale_to_reflectance:
        img = img.divide(10000.0)

    blue  = img.select('B2')
    green = img.select('B3')
    red   = img.select('B4')
    nir   = img.select('B8')
    swir1 = img.select('B11')
    swir2 = img.select('B12')

    # Evitar divisiones inestables
    eps = 1e-6   # pequeño valor numérico seguro

    ndvi_den = nir.add(red).clamp(eps, 1e6)
    ndvi = nir.subtract(red).divide(ndvi_den).rename('NDVI')
    gndvi_den = nir.add(green).clamp(eps, 1e6)
    gndvi = nir.subtract(green).divide(gndvi_den).rename('GNDVI')
    evi_den = nir.add(red.multiply(6))\
                 .subtract(blue.multiply(7.5))\
                 .add(1)\
                 .clamp(eps, 1e6)
    evi = nir.subtract(red).multiply(2.5).divide(evi_den).rename('EVI')
    L = 0.5
    savi_den = nir.add(red).add(L).clamp(eps, 1e6)
    savi = nir.subtract(red).multiply(1+L).divide(savi_den).rename('SAVI')
    ndmi_den = nir.add(swir1).clamp(eps, 1e6)
    ndmi = nir.subtract(swir1).divide(ndmi_den).rename('NDMI')
    msi = swir1.divide(nir.clamp(eps, 1e6)).rename('MSI')
    ndwi_mcf_den = green.add(nir).clamp(eps, 1e6)
    ndwi_mcf = green.subtract(nir).divide(ndwi_mcf_den).rename('NDWI_McFeeters')
    nbr_den = nir.add(swir2).clamp(eps, 1e6)
    nbr = nir.subtract(swir2).divide(nbr_den).rename('NBR')

    out = img.addBands([
        ndvi, gndvi, evi, savi, ndmi, msi, ndwi_mcf, nbr
    ]).copyProperties(img, ['system:time_start'])

    return out


