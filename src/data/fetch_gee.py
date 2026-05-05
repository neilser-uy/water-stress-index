import ee
import json
import logging
import os
from pathlib import Path
from typing import Optional, List, Tuple
from datetime import datetime
from dotenv import load_dotenv

# Cargar variables de entorno desde .env
load_dotenv()

# Configurar logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Constantes desde variables de entorno
DEFAULT_CLOUD_PERC = int(os.getenv('GEE_CLOUD_PERCENTAGE', '60'))
DEFAULT_SCALE = int(os.getenv('GEE_SCALE', '10'))
GEE_SERVICE_ACCOUNT = os.getenv('GEE_SERVICE_ACCOUNT')
GEE_KEY_PATH = os.getenv('GEE_KEY_PATH')
DEBUG_GEE_METADATA = os.getenv('DEBUG_GEE_METADATA', 'false').strip().lower() in ('1', 'true', 'yes', 'on')
DEBUG_GEE_METADATA_SAMPLE = int(os.getenv('DEBUG_GEE_METADATA_SAMPLE', '8'))


def initialize_gee(service_account: Optional[str] = None, key_path: Optional[str] = None) -> None:
    """Inicializa Google Earth Engine."""
    try:
        account = service_account or GEE_SERVICE_ACCOUNT
        key = key_path or GEE_KEY_PATH

        if account and key:
            key = str(key)
            if not Path(key).exists():
                raise FileNotFoundError(f"GEE key file not found: {key}")
            logger.info(f"Initializing GEE with service account: {account}")
            creds = ee.ServiceAccountCredentials(account, key)
            ee.Initialize(creds)
        else:
            logger.info("Initializing GEE with default credentials")
            ee.Initialize()

        logger.info("GEE initialized successfully")
    except Exception as e:
        logger.error(f"Failed to initialize GEE: {e}")
        raise


def validate_date(date_str: str) -> bool:
    """Valida que una fecha tenga formato YYYY-MM-DD."""
    try:
        datetime.strptime(date_str, '%Y-%m-%d')
        return True
    except ValueError:
        return False


def geojson_to_ee_geometry(path: str) -> ee.Geometry:
    """Convierte un archivo GeoJSON a geometría de Earth Engine."""
    logger.info(f"Loading GeoJSON from: {path}")

    p = Path(path)
    if not p.exists():
        logger.error(f"GeoJSON file not found: {path}")
        raise FileNotFoundError(f"GeoJSON not found: {path}")

    if p.suffix.lower() != '.geojson':
        logger.warning(f"File extension is not .geojson: {path}")

    try:
        with p.open('r', encoding='utf-8') as f:
            gj = json.load(f)
    except json.JSONDecodeError as e:
        logger.error(f"Invalid JSON format: {e}")
        raise ValueError(f"Invalid JSON in file: {path}")

    features = gj.get('features', [])
    if not features:
        logger.error("GeoJSON contains no features")
        raise ValueError("GeoJSON does not contain features")

    feature0 = features[0]
    geom = feature0.get('geometry')
    if geom is None:
        logger.error("Feature has no geometry")
        raise ValueError("Feature has no geometry")

    logger.info(f"Successfully loaded geometry with {len(features)} feature(s)")
    return ee.Geometry(geom)


def prepare_collection(
    aoi: ee.Geometry,
    start: str,
    end: str,
    cloud_perc: int = DEFAULT_CLOUD_PERC
) -> ee.ImageCollection:
    """Prepara colección de imágenes Sentinel-2."""
    # Validar fechas
    if not validate_date(start):
        raise ValueError(f"Invalid start date format: {start}. Use YYYY-MM-DD")
    if not validate_date(end):
        raise ValueError(f"Invalid end date format: {end}. Use YYYY-MM-DD")

    if datetime.strptime(start, '%Y-%m-%d') >= datetime.strptime(end, '%Y-%m-%d'):
        raise ValueError("Start date must be before end date")

    # Validar cloud_perc
    if not 0 <= cloud_perc <= 100:
        raise ValueError(f"cloud_perc must be between 0-100, got: {cloud_perc}")

    logger.info(f"Preparing collection: {start} to {end}, cloud < {cloud_perc}%")

    # Dataset actualizado
    col = (ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
           .filterBounds(aoi)
           .filterDate(start, end)
           .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', cloud_perc)))

    size = col.size().getInfo()
    logger.info(f"Collection contains {size} images")

    if size == 0:
        logger.warning("No images found for the specified criteria")

    return col


def log_collection_metadata_checkpoint(
    col: ee.ImageCollection,
    stage: str,
    sample_size: Optional[int] = None,
) -> None:
    """Registra estado de metadata crítica en una muestra de imágenes.

    Diseñado para diagnóstico profesional fuera de funciones map().
    """
    if not DEBUG_GEE_METADATA:
        return

    n = sample_size if sample_size is not None else DEBUG_GEE_METADATA_SAMPLE
    n = max(1, n)

    try:
        size = int(col.size().getInfo())
    except Exception as exc:
        logger.warning(f"[META-DEBUG:{stage}] No se pudo obtener tamaño de colección: {exc}")
        return

    if size == 0:
        logger.info(f"[META-DEBUG:{stage}] Colección vacía")
        return

    limit = min(size, n)
    logger.info(f"[META-DEBUG:{stage}] Revisando {limit}/{size} imágenes")

    sample_list = col.limit(limit).toList(limit)
    missing_time = 0

    for idx in range(limit):
        img = ee.Image(sample_list.get(idx))
        try:
            system_index = img.get('system:index').getInfo()
        except Exception:
            system_index = None

        try:
            system_id = img.get('system:id').getInfo()
        except Exception:
            system_id = None

        try:
            time_start = img.get('system:time_start').getInfo()
        except Exception:
            time_start = None

        has_time_start = time_start is not None
        if not has_time_start:
            missing_time += 1

        logger.info(
            "[META-DEBUG:%s] #%d index=%s id=%s has_time_start=%s time_start=%s",
            stage,
            idx + 1,
            system_index,
            system_id,
            has_time_start,
            time_start,
        )

    logger.info(
        "[META-DEBUG:%s] Resumen: missing system:time_start = %d/%d",
        stage,
        missing_time,
        limit,
    )


def mask_scl(image: ee.Image) -> ee.Image:
    """Crea máscara usando la banda SCL."""
    band_names = image.bandNames()
    has_scl = ee.Algorithms.If(band_names.contains('SCL'), True, False)

    def _mask_by_scl(img):
        scl = img.select('SCL')
        #Clases Válidas: 4 (Vegetación densa), 5 (Vegetación baja), 6 (Suelo desnudo), 7 (Nubes delgadas)
        good = scl.eq(4).Or(scl.eq(5)).Or(scl.eq(6)).Or(scl.eq(7))
        return good.rename('scl_mask')

    mask = ee.Image(ee.Algorithms.If(
        has_scl,
        _mask_by_scl(image),
        ee.Image.constant(1).rename('scl_mask')
    ))

    return mask


def get_cloud_probability_image(image: ee.Image) -> ee.Image:
    """Obtiene imagen de probabilidad de nube."""
    image = ee.Image(image)
    date = ee.Date(image.get('system:time_start'))

    cprob_coll = (ee.ImageCollection('COPERNICUS/S2_CLOUD_PROBABILITY')
                  .filterDate(date, date.advance(1, 'day'))
                  .filterBounds(image.geometry()))

    first = cprob_coll.first()
    fallback = ee.Image.constant(0).rename('probability')
    cprob = ee.Image(ee.Algorithms.If(first, first, fallback))
    has_prob = ee.List(cprob.bandNames()).contains('probability')
    cprob = ee.Image(ee.Algorithms.If(
        has_prob,
        cprob.select('probability'),
        fallback
    ))

    return ee.Image(cprob)


def variable_dilate_from_prob(
    prob_image: ee.Image,
    bins: Optional[List[Tuple[int, int, int]]] = None,
    kernel_shape: str = 'circle'
) -> ee.Image:
    """Crea máscara de nube dilatada según bins de probabilidad."""
    if kernel_shape not in ['circle', 'square']:
        raise ValueError(f"kernel_shape must be 'circle' or 'square', got: {kernel_shape}")

    if bins is None:
        bins = [(60, 80, 10), (80, 100, 20)]

    logger.debug(f"Dilating cloud mask with {len(bins)} bins, kernel: {kernel_shape}")

    prob_img = ee.Image(prob_image)
    fallback = ee.Image.constant(0).rename('probability')
    has_prob = ee.List(prob_img.bandNames()).contains('probability')
    prob = ee.Image(ee.Algorithms.If(
        has_prob,
        prob_img.select('probability'),
        fallback
    ))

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
                dilated = mask_bin.focal_max(radius, 'circle',  'meters')
            else:  # square
                kernel = ee.Kernel.square(radius, units='meters')
                dilated = mask_bin.reduceNeighborhood(
                    reducer=ee.Reducer.max(),
                    kernel=kernel
                )

        masks.append(dilated)

    masks_coll = ee.ImageCollection(masks)
    combined = masks_coll.max()
    combined = combined.gt(0).rename('cloud_prob_dilated')

    return ee.Image(combined)


def mask_cloudprob_variable(
    image: ee.Image,
    bins: Optional[List[Tuple[int, int, int]]] = None
) -> ee.Image:
    """Máscara final por probabilidad con dilatación variable."""
    cprob = get_cloud_probability_image(image)
    dilated_cloud = variable_dilate_from_prob(cprob, bins=bins)
    good_mask = dilated_cloud.eq(0).rename('prob_good_mask')
    return good_mask


def mask_s2_sr(
    image: ee.Image,
    bins: Optional[List[Tuple[int, int, int]]] = None,
    kernel_shape: str = 'circle'
) -> ee.Image:
    """Combina máscaras SCL y prob. de nube para enmascarar imagen."""
    img = ee.Image(image)

    if bins is None:
        bins = [(60, 80, 10), (80, 100, 20)]

    scl_mask = mask_scl(img)
    prob_good_mask = mask_cloudprob_variable(img, bins=bins)
    combined = scl_mask.And(prob_good_mask).rename('combined_mask')
    masked = img.updateMask(combined)

    masked = ee.Image(masked.copyProperties(img))

    return masked


def add_indices(image: ee.Image, scale_to_reflectance: bool = True) -> ee.Image:
    """Añade índices espectrales para monitoreo de vegetación y estrés hídrico."""
    try:
        source = ee.Image(image)  # referencia al original para preservar metadata
    except Exception as exc:
        raise TypeError("add_indices expects an ee.Image") from exc

    logger.debug("Adding spectral indices to image")

    img = source.toFloat()
    if scale_to_reflectance:
        img = img.divide(10000.0)

    blue = img.select('B2')
    green = img.select('B3')
    red = img.select('B4')
    nir = img.select('B8')
    swir1 = img.select('B11')
    swir2 = img.select('B12')

    eps = 1e-6

    ndvi_den = nir.add(red).clamp(eps, 1e6)
    ndvi = nir.subtract(red).divide(ndvi_den).rename('NDVI')

    gndvi_den = nir.add(green).clamp(eps, 1e6)
    gndvi = nir.subtract(green).divide(gndvi_den).rename('GNDVI')

    evi_den = nir.add(red.multiply(6)).subtract(blue.multiply(7.5)).add(1).clamp(eps, 1e6)
    evi = nir.subtract(red).multiply(2.5).divide(evi_den).rename('EVI')

    L = 0.5
    savi_den = nir.add(red).add(L).clamp(eps, 1e6)
    savi = nir.subtract(red).multiply(1 + L).divide(savi_den).rename('SAVI')

    ndmi_den = nir.add(swir1).clamp(eps, 1e6)
    ndmi = nir.subtract(swir1).divide(ndmi_den).rename('NDMI')

    msi = swir1.divide(nir.clamp(eps, 1e6)).rename('MSI')

    ndwi_mcf_den = green.add(nir).clamp(eps, 1e6)
    ndwi_mcf = green.subtract(nir).divide(ndwi_mcf_den).rename('NDWI_McFeeters')

    nbr_den = nir.add(swir2).clamp(eps, 1e6)
    nbr = nir.subtract(swir2).divide(nbr_den).rename('NBR')

    out = img.addBands([
        ndvi, gndvi, evi, savi, ndmi, msi, ndwi_mcf, nbr
    ])
    # Copiar propiedades no-system desde el original, luego fijar system:time_start
    # explícitamente porque copyProperties() excluye propiedades system:* por defecto en GEE
    out = ee.Image(out.copyProperties(source))
    out = out.set('system:time_start', source.get('system:time_start'))

    logger.debug("Successfully added 8 spectral indices")
    return out