"""
Diagnóstico de pérdida de datos históricos (S2 + CHIRPS) sin modificar el pipeline principal.

Ejecuta pruebas controladas para identificar por qué el CSV histórico sale con NaN:
1) S2 con máscara actual (mask_s2_sr + add_indices)
2) S2 sin máscara (solo add_indices)
3) S2 con máscara SCL-only (sin cloud probability)
4) CHIRPS con escalas alternativas

Uso:
    python scripts/diagnose_historical_data_loss.py
"""

import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Sequence

import ee
import pandas as pd

# Agregar raíz del proyecto al path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.fetch_gee import (
    initialize_gee,
    geojson_to_ee_geometry,
    prepare_collection,
    mask_s2_sr,
    add_indices,
    mask_scl,
)
from src.data.climate import chirps_daily_timeseries


# -----------------------------------------------------------------------------
# Configuración
# -----------------------------------------------------------------------------
AOI_GEOJSON = "data/raw/aoi.geojson"
START_DATE = "2023-07-01"
END_DATE = "2023-12-31"
CLOUD_PERC = 60
S2_SCALE = 10
CHIRPS_SCALES = [5000, 1000, 500]

S2_INDICES: Sequence[str] = (
    "NDVI", "GNDVI", "EVI", "SAVI", "NDMI", "MSI", "NDWI_McFeeters", "NBR"
)

LOG_DIR = Path("results/logs")
OUT_SUMMARY = Path("results/datasets/diagnostic_historical_data_loss_summary.csv")


# -----------------------------------------------------------------------------
# Logging
# -----------------------------------------------------------------------------
def setup_logging() -> logging.Logger:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = LOG_DIR / f"diagnostic_historical_data_loss_{timestamp}.log"

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        handlers=[logging.FileHandler(log_file), logging.StreamHandler()],
    )
    logger = logging.getLogger(__name__)
    logger.info("Log diagnóstico: %s", log_file)
    return logger


# -----------------------------------------------------------------------------
# Helpers S2
# -----------------------------------------------------------------------------
def s2_timeseries_from_collection(
    col: ee.ImageCollection,
    aoi: ee.Geometry,
    scale: int,
    indices: Sequence[str],
) -> List[Dict]:
    """Replica extracción de series S2 para una colección ya preparada."""

    def _to_feature(img: ee.Image):
        date = img.date().format("YYYY-MM-dd")
        stats = img.select(list(indices)).reduceRegion(
            reducer=ee.Reducer.mean(),
            geometry=aoi,
            scale=scale,
            maxPixels=10_000_000,
        )
        props = {"date": date}
        for name in indices:
            props[name] = stats.get(name)
        return ee.Feature(None, props)

    fc = ee.FeatureCollection(col.map(_to_feature))
    features = fc.getInfo()["features"]

    rows: List[Dict] = []
    for ft in features:
        props = ft["properties"]
        row = {"date": props.get("date")}
        for name in indices:
            row[name] = props.get(name)
        rows.append(row)
    return rows


def mask_scl_only(image: ee.Image) -> ee.Image:
    """Máscara diagnóstica: solo SCL, sin cloud probability."""
    img = ee.Image(image)
    scl_good = mask_scl(img)
    masked = img.updateMask(scl_good)
    masked = ee.Image(masked.copyProperties(img))
    masked = masked.set("system:time_start", img.get("system:time_start"))
    return masked


def summarize_s2(df: pd.DataFrame, label: str, indices: Sequence[str]) -> Dict:
    if df.empty:
        return {
            "test": label,
            "rows": 0,
            "rows_with_any_index": 0,
            "rows_all_indices_nan": 0,
            "non_null_ratio_any_index": 0.0,
        }

    data = df.copy()
    for name in indices:
        data[name] = pd.to_numeric(data[name], errors="coerce")

    any_valid = data[list(indices)].notna().any(axis=1)
    rows = len(data)
    rows_with_any = int(any_valid.sum())

    summary = {
        "test": label,
        "rows": rows,
        "rows_with_any_index": rows_with_any,
        "rows_all_indices_nan": int(rows - rows_with_any),
        "non_null_ratio_any_index": float(rows_with_any / rows) if rows else 0.0,
    }

    for name in indices:
        summary[f"non_null_{name}"] = int(data[name].notna().sum())

    return summary


# -----------------------------------------------------------------------------
# Helpers CHIRPS
# -----------------------------------------------------------------------------
def summarize_chirps(rows: List[Dict], label: str) -> Dict:
    df = pd.DataFrame(rows)
    if df.empty:
        return {
            "test": label,
            "rows": 0,
            "rows_with_precip": 0,
            "rows_precip_nan": 0,
            "non_null_ratio_precip": 0.0,
        }

    df["precipitation_mm"] = pd.to_numeric(df["precipitation_mm"], errors="coerce")
    rows_total = len(df)
    non_null = int(df["precipitation_mm"].notna().sum())
    return {
        "test": label,
        "rows": rows_total,
        "rows_with_precip": non_null,
        "rows_precip_nan": int(rows_total - non_null),
        "non_null_ratio_precip": float(non_null / rows_total) if rows_total else 0.0,
    }


# -----------------------------------------------------------------------------
# Main diagnóstico
# -----------------------------------------------------------------------------
def main() -> None:
    logger = setup_logging()
    logger.info("=== Diagnóstico de pérdida de datos históricos ===")

    initialize_gee()
    aoi = geojson_to_ee_geometry(AOI_GEOJSON)

    raw_col = prepare_collection(
        aoi=aoi,
        start=START_DATE,
        end=END_DATE,
        cloud_perc=CLOUD_PERC,
    )

    results: List[Dict] = []

    # Test 1: pipeline actual (máscara completa + índices)
    logger.info("[TEST 1] S2 pipeline actual: mask_s2_sr + add_indices")
    col_t1 = raw_col.map(mask_s2_sr).map(add_indices)
    df_t1 = pd.DataFrame(s2_timeseries_from_collection(col_t1, aoi, S2_SCALE, S2_INDICES))
    results.append(summarize_s2(df_t1, "S2_current_mask_pipeline", S2_INDICES))

    # Test 2: sin máscara
    logger.info("[TEST 2] S2 sin máscara: add_indices sobre colección cruda")
    col_t2 = raw_col.map(add_indices)
    df_t2 = pd.DataFrame(s2_timeseries_from_collection(col_t2, aoi, S2_SCALE, S2_INDICES))
    results.append(summarize_s2(df_t2, "S2_no_mask", S2_INDICES))

    # Test 3: máscara SCL-only
    logger.info("[TEST 3] S2 máscara SCL-only + add_indices")
    col_t3 = raw_col.map(mask_scl_only).map(add_indices)
    df_t3 = pd.DataFrame(s2_timeseries_from_collection(col_t3, aoi, S2_SCALE, S2_INDICES))
    results.append(summarize_s2(df_t3, "S2_scl_only_mask", S2_INDICES))

    # CHIRPS a distintas escalas
    for scale in CHIRPS_SCALES:
        logger.info("[CHIRPS] Evaluando escala=%sm", scale)
        rows = chirps_daily_timeseries(aoi=aoi, start=START_DATE, end=END_DATE, scale=scale)
        results.append(summarize_chirps(rows, f"CHIRPS_scale_{scale}m"))

    summary_df = pd.DataFrame(results)
    OUT_SUMMARY.parent.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(OUT_SUMMARY, index=False)

    logger.info("=== Resumen diagnóstico ===")
    for _, row in summary_df.iterrows():
        logger.info(row.to_dict())

    logger.info("Resumen guardado en: %s", OUT_SUMMARY)


if __name__ == "__main__":
    main()
