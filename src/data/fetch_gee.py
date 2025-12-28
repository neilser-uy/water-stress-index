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

def initialize_gee(service_account: Optional[str] = None, key_path: Optional[str] = None) -> None:
    """
    Inicializa Google Earth Engine.
    
    Args:
        service_account: Email de la cuenta de servicio (opcional)
        key_path: Ruta al archivo de claves JSON (opcional)
        
    Raises:
        FileNotFoundError: Si key_path no existe
        ee.EEException: Si falla la autenticación
    """
    try:
        # Usar variables de entorno si no se proporcionan parámetros
        account = service_account or GEE_SERVICE_ACCOUNT
        key = key_path or GEE_KEY_PATH
        
        if account and key:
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
    """
    Valida que una fecha tenga formato YYYY-MM-DD.
    
    Args:
        date_str: Fecha en formato string
        
    Returns:
        True si es válida, False en caso contrario
    """
    try:
        datetime.strptime(date_str, '%Y-%m-%d')
        return True
    except ValueError:
        return False

def geojson_to_ee_geometry(path: str) -> ee.Geometry:
    """
    Convierte un archivo GeoJSON a geometría de Earth Engine.
    
    Args:
        path: Ruta al archivo GeoJSON
        
    Returns:
        ee.Geometry object
        
    Raises:
        FileNotFoundError: Si el archivo no existe
        ValueError: Si el GeoJSON es inválido
    """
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
    """
    Prepara colección de imágenes Sentinel-2.
    
    Args:
        aoi: Área de interés (ee.Geometry)
        start: Fecha inicio (YYYY-MM-DD)
        end: Fecha fin (YYYY-MM-DD)
        cloud_perc: Porcentaje máximo de nubes (0-100)
        
    Returns:
        ee.ImageCollection filtrada
        
    Raises:
        ValueError: Si las fechas o cloud_perc son inválidos
    """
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
    
    col = (ee.ImageCollection("COPERNICUS/S2_SR")
           .filterBounds(aoi)
           .filterDate(start, end)
           .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', cloud_perc)))
    
    size = col.size().getInfo()
    logger.info(f"Collection contains {size} images")
    
    if size == 0:
        logger.warning("No images found for the specified criteria")
    
    return col

def mask_scl(image: ee.Image) -> ee.Image:
    """
    Crea máscara usando la banda Scene Classification Layer (SCL).
    
    Args:
        image: Imagen Sentinel-2
        
    Returns:
        Imagen con máscara booleana (1 = píxel válido)
    """
    band_names = image.bandNames()
    has_scl = ee.Algorithms.If(band_names.contains('SCL'), True, False)

    def _mask_by_scl(img):
        scl = img.select('SCL')
        # Clases SCL válidas: 4=Vegetation, 5=Not-vegetated, 6=Water, 7=Unclassified
        good = scl.eq(4).Or(scl.eq(5)).Or(scl.eq(6)).Or(scl.eq(7))
        return good.rename('scl_mask')

    mask = ee.Image(ee.Algorithms.If(
        has_scl,
        _mask_by_scl(image),
        ee.Image.constant(1).rename('scl_mask')
    ))
    
    return mask

def get_cloud_probability_image(image: ee.Image) -> ee.Image:
    """
    Obtiene imagen de probabilidad de nube para una imagen dada.
    
    Args:
        image: Imagen Sentinel-2
        
    Returns:
        Imagen con banda 'probability' (0-100)
    """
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
    """
    Crea máscara de nube dilatada según bins de probabilidad.
    
    Args:
        prob_image: Imagen con banda 'probability'
        bins: Lista de tuplas (lower, upper, radius) en metros
        kernel_shape: 'circle' o 'square'
        
    Returns:
        Máscara binaria dilatada
        
    Raises:
        ValueError: Si kernel_shape no es válido
    """
    if kernel_shape not in ['circle', 'square']:
        raise ValueError(f"kernel_shape must be 'circle' or 'square', got: {kernel_shape}")
    
    if bins is None:
        bins = [(0, 35, 0), (35, 70, 10), (70, 100, 20)]
    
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
                dilated = mask_bin.focal_max(radius, 'meters')
            elif kernel_shape == 'square':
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
    """
    Máscara final por probabilidad con dilatación variable.
    
    Args:
        image: Imagen Sentinel-2
        bins: Lista de tuplas (lower, upper, radius)
        
    Returns:
        Máscara binaria (1 = píxel sin nube)
    """
    cprob = get_cloud_probability_image(image)
    dilated_cloud = variable_dilate_from_prob(cprob, bins=bins)
    good_mask = dilated_cloud.eq(0).rename('prob_good_mask')
    
    return good_mask

def mask_s2_sr(
    image: ee.Image,
    bins: Optional[List[Tuple[int, int, int]]] = None,
    kernel_shape: str = 'circle'
) -> ee.Image:
    """
    Combina máscaras SCL y probabilidad de nube para enmascarar imagen.
    
    Args:
        image: Imagen Sentinel-2
        bins: Bins de probabilidad para dilatación
        kernel_shape: Forma del kernel de dilatación
        
    Returns:
        Imagen enmascarada
    """
    img = ee.Image(image)
    
    if bins is None:
        bins = [(0, 35, 0), (35, 70, 10), (70, 100, 20)]
    
    scl_mask = mask_scl(img)
    prob_good_mask = mask_cloudprob_variable(img, bins=bins)
    combined = scl_mask.And(prob_good_mask).rename('combined_mask')
    masked = img.updateMask(combined)
    
    return masked

def add_indices(image: ee.Image, scale_to_reflectance: bool = True) -> ee.Image:
    """
    Añade índices espectrales para monitoreo de vegetación y estrés hídrico.
    
    Índices añadidos:
      - NDVI: Normalized Difference Vegetation Index
      - GNDVI: Green NDVI
      - EVI: Enhanced Vegetation Index
      - SAVI: Soil Adjusted Vegetation Index
      - NDMI: Normalized Difference Moisture Index
      - MSI: Moisture Stress Index
      - NDWI_McFeeters: Normalized Difference Water Index
      - NBR: Normalized Burn Ratio
    
    Args:
        image: Imagen Sentinel-2
        scale_to_reflectance: Si True, divide bandas por 10000
        
    Returns:
        Imagen con bandas de índices añadidas
    """
    logger.debug("Adding spectral indices to image")
    
    img = ee.Image(image).copyProperties(image, ['system:time_start'])

    if scale_to_reflectance:
        img = img.divide(10000.0)

    blue  = img.select('B2')
    green = img.select('B3')
    red   = img.select('B4')
    nir   = img.select('B8')
    swir1 = img.select('B11')
    swir2 = img.select('B12')

    eps = 1e-6  # Evitar división por cero

    # NDVI
    ndvi_den = nir.add(red).clamp(eps, 1e6)
    ndvi = nir.subtract(red).divide(ndvi_den).rename('NDVI')
    
    # GNDVI
    gndvi_den = nir.add(green).clamp(eps, 1e6)
    gndvi = nir.subtract(green).divide(gndvi_den).rename('GNDVI')
    
    # EVI
    evi_den = nir.add(red.multiply(6))\
                 .subtract(blue.multiply(7.5))\
                 .add(1)\
                 .clamp(eps, 1e6)
    evi = nir.subtract(red).multiply(2.5).divide(evi_den).rename('EVI')
    
    # SAVI
    L = 0.5
    savi_den = nir.add(red).add(L).clamp(eps, 1e6)
    savi = nir.subtract(red).multiply(1 + L).divide(savi_den).rename('SAVI')
    
    # NDMI
    ndmi_den = nir.add(swir1).clamp(eps, 1e6)
    ndmi = nir.subtract(swir1).divide(ndmi_den).rename('NDMI')
    
    # MSI
    msi = swir1.divide(nir.clamp(eps, 1e6)).rename('MSI')
    
    # NDWI McFeeters
    ndwi_mcf_den = green.add(nir).clamp(eps, 1e6)
    ndwi_mcf = green.subtract(nir).divide(ndwi_mcf_den).rename('NDWI_McFeeters')
    
    # NBR
    nbr_den = nir.add(swir2).clamp(eps, 1e6)
    nbr = nir.subtract(swir2).divide(nbr_den).rename('NBR')

    out = img.addBands([
        ndvi, gndvi, evi, savi, ndmi, msi, ndwi_mcf, nbr
    ]).copyProperties(img, ['system:time_start'])
    
    logger.debug("Successfully added 8 spectral indices")

    return out