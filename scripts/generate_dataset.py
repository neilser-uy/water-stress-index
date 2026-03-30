"""
Script para generar el dataset completo de estrés hídrico.

Este script ejecuta el pipeline completo:
1. Genera CSV histórico con datos S2 + CHIRPS
2. Extiende con pronóstico de Open-Meteo
3. Guarda logs y reportes

Uso:
    pipenv run python scripts/generate_dataset.py

Autor: [Tu nombre]
Fecha: 2026-02-25
"""

import logging
import sys
from datetime import datetime, timedelta
from pathlib import Path

# Agregar src/ al path para imports
sys.path.insert(0, str(Path(__file__).parent.parent))

# ⚠️ IMPORTANTE: Configurar logging PRIMERO antes de otros imports
from src.utils.logging_config import configure_logging

from src.pipeline.dataset import build_and_save_dataset, extend_with_forecast_and_save


# =============================================================================
# CONFIGURACIÓN
# =============================================================================

# Periodo temporal (ajusta según tu necesidad)
START_DATE = '2022-01-01'  # Fecha inicio
END_DATE = '2026-01-31'    # Fecha fin

# Archivos de entrada
AOI_GEOJSON = 'data/raw/aoi.geojson'

# Archivos de salida
OUTPUT_DIR = Path('results/datasets')
LOG_DIR = Path('results/logs')
HISTORICAL_CSV = OUTPUT_DIR / 'water_stress_dataset.csv'
FORECAST_CSV = OUTPUT_DIR / 'water_stress_dataset_with_forecast.csv'

# Parámetros de procesamiento
CLOUD_PERCENTAGE = 60  # Máximo % de nubes
S2_SCALE = 10          # Resolución S2 (metros)
CHIRPS_SCALE = 1000    # Resolución CHIRPS (metros)


# =============================================================================
# CONFIGURACIÓN DE LOGGING
# =============================================================================

def setup_logging():
    """
    Configura logging usando el módulo centralizado.
    
    Retorna logger y ruta del archivo de log.
    """
    logger, log_file = configure_logging(log_level=logging.INFO)
    return logger


# =============================================================================
# VALIDACIONES PREVIAS
# =============================================================================

def validate_environment(logger):
    """Valida que todo esté configurado antes de ejecutar."""
    logger.info("=== Validando Entorno ===")
    
    # 1. Verificar que existe el AOI
    if not Path(AOI_GEOJSON).exists():
        logger.error(f"❌ No se encontró el archivo AOI: {AOI_GEOJSON}")
        logger.error("   Solución: Crea el archivo aoi.geojson en data/raw/")
        return False
    logger.info(f"✅ AOI encontrado: {AOI_GEOJSON}")
    
    # 2. Verificar que existe .env
    env_file = Path('.env')
    if not env_file.exists():
        logger.error("❌ No se encontró el archivo .env")
        logger.error("   Solución: Crea .env con las credenciales de GEE")
        return False
    logger.info("✅ Archivo .env encontrado")
    
    # 3. Verificar fechas válidas
    try:
        start = datetime.strptime(START_DATE, '%Y-%m-%d')
        end = datetime.strptime(END_DATE, '%Y-%m-%d')
        
        if start >= end:
            logger.error("❌ Fecha de inicio debe ser anterior a fecha fin")
            return False
        
        dias = (end - start).days
        logger.info(f"✅ Periodo válido: {dias} días ({START_DATE} a {END_DATE})")
        
        if dias > 730:  # 2 años
            logger.warning(f"⚠️  Periodo largo ({dias} días). Puede tomar mucho tiempo.")
            logger.warning("   Considera empezar con 3-6 meses para pruebas.")
        
    except ValueError as e:
        logger.error(f"❌ Formato de fecha inválido: {e}")
        return False
    
    # 4. Crear directorios de salida
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    logger.info(f"✅ Directorio de salida: {OUTPUT_DIR}")
    
    logger.info("=== Validación Completada ===\n")
    return True


def log_data_quality_checks(logger, df, profile: str):
    """Registra chequeos mínimos de calidad para validar dataset generado."""
    if 'date' not in df.columns:
        logger.warning(f"[{profile}] No existe columna 'date' para chequeo de calidad")
        return

    total_rows = len(df)
    if total_rows == 0:
        logger.warning(f"[{profile}] Dataset vacío")
        return

    logger.info(f"[{profile}] Chequeo de calidad (filas={total_rows})")

    s2_cols = ['NDVI', 'GNDVI', 'EVI', 'SAVI', 'NDMI', 'MSI', 'NDWI_McFeeters', 'NBR']
    available_s2_cols = [col for col in s2_cols if col in df.columns]
    if available_s2_cols:
        rows_with_any_s2 = df[available_s2_cols].notna().any(axis=1).sum()
        s2_ratio = rows_with_any_s2 / total_rows
        logger.info(
            f"[{profile}] Cobertura S2 (>=1 índice no nulo): {rows_with_any_s2}/{total_rows} ({s2_ratio:.2%})"
        )

    if 'precipitation_mm' in df.columns:
        precip_non_null = df['precipitation_mm'].notna().sum()
        precip_ratio = precip_non_null / total_rows
        logger.info(
            f"[{profile}] Cobertura CHIRPS precipitation_mm: {precip_non_null}/{total_rows} ({precip_ratio:.2%})"
        )

    forecast_cols = [
        'precipitation_mm_forecast',
        't2m_max_forecast',
        't2m_min_forecast',
        'windspeed_10m_max_forecast',
    ]
    available_fc_cols = [col for col in forecast_cols if col in df.columns]
    if available_fc_cols:
        rows_with_any_fc = df[available_fc_cols].notna().any(axis=1).sum()
        fc_ratio = rows_with_any_fc / total_rows
        logger.info(
            f"[{profile}] Cobertura forecast (>=1 variable no nula): {rows_with_any_fc}/{total_rows} ({fc_ratio:.2%})"
        )


# =============================================================================
# PASO 1: GENERAR CSV HISTÓRICO
# =============================================================================

def step1_generate_historical(logger):
    """Genera el CSV con datos históricos (S2 + CHIRPS)."""
    logger.info("=" * 70)
    logger.info("PASO 1: GENERANDO DATASET HISTÓRICO")
    logger.info("=" * 70)
    
    logger.info(f"Periodo: {START_DATE} → {END_DATE}")
    logger.info(f"AOI: {AOI_GEOJSON}")
    logger.info(f"Parámetros:")
    logger.info(f"  - Cloud percentage: {CLOUD_PERCENTAGE}%")
    logger.info(f"  - S2 scale: {S2_SCALE}m")
    logger.info(f"  - CHIRPS scale: {CHIRPS_SCALE}m")
    logger.info("")
    
    logger.info("Iniciando descarga de datos...")
    logger.info("⏳ Esto puede tomar 10-30 minutos dependiendo de:")
    logger.info("   - Tamaño del AOI")
    logger.info("   - Periodo temporal")
    logger.info("   - Velocidad de internet")
    logger.info("   - Carga de servidores de GEE")
    logger.info("")
    
    try:
        start_time = datetime.now()
        
        csv_path = build_and_save_dataset(
            aoi_geojson_path=AOI_GEOJSON,
            start=START_DATE,
            end=END_DATE,
            out_csv_path=str(HISTORICAL_CSV),
            cloud_perc=CLOUD_PERCENTAGE,
            s2_scale=S2_SCALE,
            chirps_scale=CHIRPS_SCALE
        )
        
        elapsed = (datetime.now() - start_time).total_seconds()
        
        logger.info("")
        logger.info("=" * 70)
        logger.info("✅ PASO 1 COMPLETADO")
        logger.info("=" * 70)
        logger.info(f"CSV generado: {csv_path}")
        logger.info(f"Tiempo transcurrido: {elapsed:.1f} segundos ({elapsed/60:.1f} minutos)")
        logger.info("")
        
        # Leer y mostrar estadísticas básicas
        import pandas as pd
        df = pd.read_csv(csv_path)
        logger.info("Estadísticas del CSV generado:")
        logger.info(f"  - Filas (días): {len(df)}")
        logger.info(f"  - Columnas: {len(df.columns)}")
        logger.info(f"  - Columnas: {list(df.columns)}")
        logger.info(f"  - Rango de fechas: {df['date'].min()} → {df['date'].max()}")
        log_data_quality_checks(logger, df, profile='PASO 1 / HISTÓRICO')
        logger.info("")
        
        return True
        
    except Exception as e:
        logger.error("")
        logger.error("=" * 70)
        logger.error("❌ ERROR EN PASO 1")
        logger.error("=" * 70)
        logger.error(f"Tipo: {type(e).__name__}")
        logger.error(f"Mensaje: {str(e)}")
        logger.error("")
        logger.error("Posibles causas:")
        logger.error("  1. Credenciales de GEE inválidas o expiradas")
        logger.error("  2. AOI demasiado grande (reducir área o periodo)")
        logger.error("  3. Sin conexión a internet")
        logger.error("  4. Timeout de Google Earth Engine")
        logger.error("")
        logger.error("Soluciones sugeridas:")
        logger.error("  - Verificar archivo .env y credenciales")
        logger.error("  - Reducir periodo temporal (ej. 3 meses)")
        logger.error("  - Verificar conexión a internet")
        logger.error("  - Reintentar en unos minutos")
        logger.error("")
        
        # Re-lanzar excepción para debugging
        raise


# =============================================================================
# PASO 2: EXTENDER CON PRONÓSTICO
# =============================================================================

def step2_extend_with_forecast(logger):
    """Extiende el CSV con pronóstico meteorológico."""
    logger.info("=" * 70)
    logger.info("PASO 2: EXTENDIENDO CON PRONÓSTICO")
    logger.info("=" * 70)
    
    # Verificar que existe el CSV histórico
    if not HISTORICAL_CSV.exists():
        logger.error(f"❌ No se encontró el CSV histórico: {HISTORICAL_CSV}")
        logger.error("   Debes ejecutar primero el Paso 1")
        return False
    
    logger.info(f"CSV base: {HISTORICAL_CSV}")
    logger.info(f"Obteniendo pronóstico de Open-Meteo...")
    logger.info("")
    
    try:
        start_time = datetime.now()
        
        forecast_path = extend_with_forecast_and_save(
            base_csv_path=str(HISTORICAL_CSV),
            aoi_geojson_path=AOI_GEOJSON,
            start_date=None,  # Usa fecha actual
            end_date=None,    # 7 días adelante por defecto
            out_csv_path=str(FORECAST_CSV)
        )
        
        elapsed = (datetime.now() - start_time).total_seconds()
        
        logger.info("")
        logger.info("=" * 70)
        logger.info("✅ PASO 2 COMPLETADO")
        logger.info("=" * 70)
        logger.info(f"CSV extendido generado: {forecast_path}")
        logger.info(f"Tiempo transcurrido: {elapsed:.1f} segundos")
        logger.info("")
        
        # Leer y mostrar estadísticas
        import pandas as pd
        df = pd.read_csv(forecast_path)
        logger.info("Estadísticas del CSV extendido:")
        logger.info(f"  - Filas totales: {len(df)}")
        logger.info(f"  - Columnas: {len(df.columns)}")
        
        # Contar filas históricas vs pronóstico
        df['date'] = pd.to_datetime(df['date'])
        historico = df[df['NDVI'].notna()]
        pronostico = df[df['NDVI'].isna()]
        logger.info(f"  - Filas históricas: {len(historico)}")
        logger.info(f"  - Filas de pronóstico: {len(pronostico)}")
        logger.info(f"  - Rango histórico: {historico['date'].min()} → {historico['date'].max()}")
        if len(pronostico) > 0:
            logger.info(f"  - Rango pronóstico: {pronostico['date'].min()} → {pronostico['date'].max()}")
        log_data_quality_checks(logger, df, profile='PASO 2 / EXTENDIDO')
        logger.info("")
        
        return True
        
    except Exception as e:
        logger.error("")
        logger.error("=" * 70)
        logger.error("❌ ERROR EN PASO 2")
        logger.error("=" * 70)
        logger.error(f"Tipo: {type(e).__name__}")
        logger.error(f"Mensaje: {str(e)}")
        logger.error("")
        logger.error("Posibles causas:")
        logger.error("  1. Sin conexión a Open-Meteo API")
        logger.error("  2. CSV histórico corrupto")
        logger.error("  3. Error al inicializar GEE (para centroide)")
        logger.error("")
        
        # Re-lanzar para debugging
        raise


# =============================================================================
# REPORTE FINAL
# =============================================================================

def generate_report(logger, success):
    """Genera reporte final de la ejecución."""
    logger.info("")
    logger.info("=" * 70)
    logger.info("REPORTE FINAL")
    logger.info("=" * 70)
    
    if success:
        logger.info("✅ Pipeline ejecutado exitosamente")
        logger.info("")
        logger.info("Archivos generados:")
        logger.info(f"  1. CSV histórico: {HISTORICAL_CSV}")
        logger.info(f"     - Contiene: S2 indices + CHIRPS precipitation")
        logger.info(f"     - Uso: Entrenamiento del modelo")
        logger.info("")
        logger.info(f"  2. CSV extendido: {FORECAST_CSV}")
        logger.info(f"     - Contiene: Histórico + pronóstico Open-Meteo")
        logger.info(f"     - Uso: Predicción operacional")
        logger.info("")
        logger.info("Próximos pasos:")
        logger.info("  1. Inspeccionar los CSVs generados")
        logger.info("  2. Ejecutar análisis exploratorio")
        logger.info("  3. Validar preprocesamiento")
        logger.info("")
        logger.info("Scripts sugeridos:")
        logger.info("  - scripts/inspect_dataset.py (crear)")
        logger.info("  - scripts/test_preprocess.py (crear)")
    else:
        logger.error("❌ Pipeline falló")
        logger.error("")
        logger.error("Revisa los logs arriba para ver el error específico.")
        logger.error("Si necesitas ayuda, adjunta el archivo de log completo.")
    
    logger.info("=" * 70)


# =============================================================================
# FUNCIÓN PRINCIPAL
# =============================================================================

def main():
    """Función principal que orquesta todo el pipeline."""
    # Configurar logging
    logger = setup_logging()
    
    logger.info("")
    logger.info("╔" + "=" * 68 + "╗")
    logger.info("║" + " " * 15 + "GENERACIÓN DE DATASET - WATER STRESS" + " " * 16 + "║")
    logger.info("╚" + "=" * 68 + "╝")
    logger.info("")
    
    success = False
    
    try:
        # Validar entorno
        if not validate_environment(logger):
            logger.error("Validación falló. Corrige los errores y vuelve a ejecutar.")
            return 1
        
        # Paso 1: Generar CSV histórico
        step1_generate_historical(logger)
        
        # Paso 2: Extender con pronóstico
        step2_extend_with_forecast(logger)
        
        success = True
        
    except KeyboardInterrupt:
        logger.warning("")
        logger.warning("⚠️  Ejecución interrumpida por el usuario (Ctrl+C)")
        logger.warning("")
        
    except Exception as e:
        logger.exception("Error inesperado en el pipeline:")
        
    finally:
        # Generar reporte final
        generate_report(logger, success)
    
    # Código de salida
    return 0 if success else 1


# =============================================================================
# PUNTO DE ENTRADA
# =============================================================================

if __name__ == '__main__':
    exit_code = main()
    sys.exit(exit_code)
