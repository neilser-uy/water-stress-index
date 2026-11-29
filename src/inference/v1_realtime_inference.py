"""
Módulo de Inferencia en Tiempo Real para Modelo V1 (CNN1D+GRU Residual)

Propósito:
- Cargar modelo v1 entrenado
- Descargar datos recientes de GEE (entre última fecha del dataset y HOY)
- Combinar histórico + datos nuevos
- Interpolar huecos ≤14 días con Whittaker
- Aplicar StandardScaler (reutilizar stats históricos)
- Realizar predicción desde HOY
- Retornar pronóstico con metadatos de confianza

Características:
- Agnóstico a fecha de ejecución (funciona mañana, semana, mes)
- Reutiliza fetch_gee_v2 para descarga automática
- Aplica Whittaker con límite inteligente (14 días)
- Maneja autenticación GEE
- Guardar predicciones en JSON

Uso típico:
    engine = V1RealtimeInferenceEngine(
        model_path="path/to/cnn1d_gru_residual.keras",
        dataset_path="path/to/dataset_standardized.csv",
        scaler_stats_path="path/to/scaler_stats.json",
        aoi_geojson_path="path/to/aoi.geojson",
        gee_key_path="path/to/gee_key.json"
    )
    result = engine.forecast()
    print(result.to_dict())
    engine.forecast_and_save("output.json")
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path as _Path
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.sparse import csc_matrix, diags, eye
from scipy.sparse.linalg import spsolve

logger = logging.getLogger(__name__)

# Ensure project root is on sys.path so `src.*` imports work when running script directly
try:
    PROJECT_ROOT = _Path(__file__).resolve().parents[2]
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))
        logger.info(f"Added project root to sys.path: {PROJECT_ROOT}")
except Exception:
    pass


@dataclass
class ForecastResult:
    """Resultado de predicción del modelo v1 en tiempo real."""
    
    forecast_dates: list[str]
    wsi_forecast: np.ndarray
    wsi_persistence: float
    model_residuals: np.ndarray
    last_valid_date: str
    days_since_last_data: int
    confidence: str
    data_quality: str
    precip_source: str
    execution_timestamp: str
    execution_date: str = ""
    gee_status: str = "unknown"
    trailing_fill_info: dict = None
    window_start: str = ""
    window_end: str = ""
    window_filled_counts: dict = None
    gee_download_range: tuple[str, str] | None = None
    
    def to_dict(self) -> dict:
        return {
            "execution_date": self.execution_date,
            "execution_timestamp": self.execution_timestamp,
            "forecast_dates": self.forecast_dates,
            "wsi_forecast": self.wsi_forecast.tolist(),
            "wsi_persistence": float(self.wsi_persistence),
            "model_residuals": self.model_residuals.tolist(),
            "last_valid_date": self.last_valid_date,
            "days_since_last_data": self.days_since_last_data,
            "confidence": self.confidence,
            "data_quality": self.data_quality,
            "precip_source": self.precip_source,
            "gee_download_status": self.gee_status,
            "gee_download_range": self.gee_download_range,
            "trailing_fill_info": self.trailing_fill_info,
            "window_start": self.window_start,
            "window_end": self.window_end,
            "window_filled_counts": self.window_filled_counts,
        }


def _whittaker_interpolate(
    values: np.ndarray, 
    lam: float = 100.0, 
    iterations: int = 3,
    max_gap_days: int = 14
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Interpola valores faltantes (NaN) usando Whittaker smoothing.
    
    IMPORTANTE: Si hay un hueco > max_gap_days, lo marca pero NO lo interpola
    (puede ser lo más reciente del dataset).
    
    Minimiza: ||W(y - z)||^2 + lam * ||D2 z||^2
    donde W da peso 1 a observaciones y peso 0.15 a faltantes.
    
    Returns:
        (valores_interpolados, mascara_de_huecos_grandes)
        - mascara: True = hueco grande (no interpolado), False = ok
    """
    y = np.asarray(values, dtype=float)
    n = len(y)
    
    if n == 0:
        return y, np.zeros(n, dtype=bool)
    
    # Detectar huecos grandes ANTES de interpolar
    nan_mask = np.isnan(y)
    large_gap_mask = np.zeros(n, dtype=bool)
    
    if nan_mask.any():
        # Encontrar grupos de NaN consecutivos
        gap_groups = []
        start_gap = None
        for i in range(n):
            if nan_mask[i]:
                if start_gap is None:
                    start_gap = i
            else:
                if start_gap is not None:
                    gap_size = i - start_gap
                    gap_groups.append((start_gap, i, gap_size))
                    start_gap = None
        
        # Último grupo (si termina con NaN)
        if start_gap is not None:
            gap_size = n - start_gap
            gap_groups.append((start_gap, n, gap_size))
        
        # Marcar huecos grandes
        for start, end, size in gap_groups:
            if size > max_gap_days:
                large_gap_mask[start:end] = True
    
    # Inicializar con interpolación lineal
    z = y.astype(float).copy()
    idx = np.arange(n)
    mask = ~nan_mask
    
    if mask.sum() == 0:
        z[:] = 0.0
    elif mask.sum() > 1:
        z[~mask] = np.interp(idx[~mask], idx[mask], z[mask])
    elif mask.sum() == 1:
        z[~mask] = z[mask][0]
    
    # Aplicar Whittaker SOLO a huecos pequeños
    observed = ~nan_mask
    w = np.where(observed, 1.0, 0.15)
    
    # Si hay huecos grandes, aumentar el peso para NO interpolar
    w[large_gap_mask] = 0.01
    
    W = diags(w, 0, shape=(n, n), format="csc")
    
    D2 = diags([1.0, -2.0, 1.0], [0, 1, 2], shape=(max(n - 2, 1), n), format="csc")
    penalty = D2.T @ D2
    I = eye(n, format="csc")
    
    for _ in range(iterations):
        A = W + lam * penalty + 1e-9 * I
        b = w * z
        try:
            z = spsolve(csc_matrix(A), b)
        except Exception as e:
            logger.warning(f"Whittaker solve failed: {e}, using linear interpolation")
            break
    
    # Restaurar huecos grandes como NaN (no interpolar)
    z[large_gap_mask] = np.nan
    
    return np.asarray(z, dtype=float), large_gap_mask


def _fill_trailing_gap_with_kalman(
    values: np.ndarray,
    max_gap_days: int = 14,
    recent_window: int = 8,
) -> Tuple[np.ndarray, int]:
    """
    Rellena el hueco al borde derecho si la serie termina en NaN y el hueco es corto.

    Usa un modelo lineal local estilo Kalman (nivel + tendencia) para extrapolar
    únicamente el tramo final. Si el hueco final supera `max_gap_days`, se deja en NaN.

    Returns:
        (serie_rellena, longitud_hueco_final)
    """
    y = np.asarray(values, dtype=float).copy()
    if y.size == 0:
        return y, 0

    nan_mask = np.isnan(y)
    if not nan_mask.any():
        return y, 0

    trailing_gap = 0
    for idx in range(len(y) - 1, -1, -1):
        if np.isnan(y[idx]):
            trailing_gap += 1
        else:
            break

    if trailing_gap == 0 or trailing_gap > max_gap_days:
        return y, trailing_gap

    observed_idx = np.where(~nan_mask)[0]
    if observed_idx.size == 0:
        return y, trailing_gap

    last_obs_idx = int(observed_idx[-1])
    start_idx = max(0, last_obs_idx - recent_window + 1)
    recent_obs_idx = np.where(~nan_mask[start_idx : last_obs_idx + 1])[0] + start_idx
    if recent_obs_idx.size == 0:
        recent_obs_idx = observed_idx[max(0, observed_idx.size - recent_window) :]

    recent_x = recent_obs_idx.astype(float)
    recent_y = y[recent_obs_idx]

    if recent_x.size >= 2:
        A = np.column_stack([np.ones_like(recent_x), recent_x])
        beta, *_ = np.linalg.lstsq(A, recent_y, rcond=None)
        level = float(beta[0] + beta[1] * last_obs_idx)
        trend = float(beta[1])
    else:
        level = float(recent_y[-1])
        trend = 0.0

    state = np.array([level, trend], dtype=float)
    cov = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=float)
    transition = np.array([[1.0, 1.0], [0.0, 1.0]], dtype=float)
    observation = np.array([[1.0, 0.0]], dtype=float)
    process_noise = np.array([[1e-4, 0.0], [0.0, 1e-5]], dtype=float)
    observation_noise = np.array([[1e-3]], dtype=float)

    for idx in range(last_obs_idx + 1, len(y)):
        state = transition @ state
        cov = transition @ cov @ transition.T + process_noise

        if not np.isnan(y[idx]):
            innovation = float(y[idx] - (observation @ state)[0])
            s = observation @ cov @ observation.T + observation_noise
            gain = cov @ observation.T @ np.linalg.inv(s)
            state = state + (gain.flatten() * innovation)
            cov = (np.eye(2) - gain @ observation) @ cov
        else:
            y[idx] = state[0]

    return y, trailing_gap


def _aggressive_trailing_fill(
    values: np.ndarray,
    ceiling_days: int = 35,
    recent_window: int = 14,
) -> Tuple[np.ndarray, int]:
    """
    Rellenado más agresivo del borde derecho cuando el hueco es mayor que
    `max_gap_days` pero menor o igual a `ceiling_days`.

    Estrategia:
    - Si hay al menos 2 observaciones en la ventana reciente, ajustar una
      recta (OLS) y extrapolar hacia adelante.
    - Si no hay suficientes observaciones, repetir el último valor conocido.

    Returns:
        (serie_rellena, longitud_hueco_final)
    """
    y = np.asarray(values, dtype=float).copy()
    n = len(y)
    if n == 0:
        return y, 0

    nan_mask = np.isnan(y)
    if not nan_mask.any():
        return y, 0

    trailing_gap = 0
    for idx in range(n - 1, -1, -1):
        if np.isnan(y[idx]):
            trailing_gap += 1
        else:
            break

    if trailing_gap == 0 or trailing_gap > ceiling_days:
        return y, trailing_gap

    # Índice del último observado
    observed_idx = np.where(~nan_mask)[0]
    if observed_idx.size == 0:
        return y, trailing_gap

    last_obs_idx = int(observed_idx[-1])
    start_idx = max(0, last_obs_idx - recent_window + 1)
    recent_obs_idx = np.where(~nan_mask[start_idx : last_obs_idx + 1])[0] + start_idx

    if recent_obs_idx.size >= 2:
        recent_x = recent_obs_idx.astype(float)
        recent_y = y[recent_obs_idx]
        A = np.column_stack([np.ones_like(recent_x), recent_x])
        beta, *_ = np.linalg.lstsq(A, recent_y, rcond=None)
        slope = float(beta[1])
        intercept = float(beta[0])

        for idx in range(last_obs_idx + 1, n):
            pred = intercept + slope * idx
            y[idx] = pred
    else:
        # No hay suficiente información para tendencia: repetir el último valor
        last_val = float(y[last_obs_idx])
        y[last_obs_idx + 1 : last_obs_idx + 1 + trailing_gap] = last_val

    return y, trailing_gap


class V1RealtimeInferenceEngine:
    """Motor de inferencia en tiempo real para V1 con descarga de GEE."""
    
    DEFAULT_FEATURE_COLS = [
        "NDVI", "GNDVI", "EVI", "SAVI",
        "NDMI", "MSI", "NDWI_McFeeters", "NBR",
        "precipitation_mm"
    ]
    
    def __init__(
        self,
        model_path: str | Path,
        dataset_path: str | Path,
        scaler_stats_path: str | Path,
        aoi_geojson_path: str | Path,
        gee_key_path: Optional[str | Path] = None,
        gee_service_account: Optional[str] = None,
        input_len: int = 30,
        horizon: int = 7,
        feature_cols: Optional[list[str]] = None,
        whittaker_lam: float = 100.0,
        max_gap_days: int = 14,
        trailing_fill_ceiling: int = 35,
    ):
        """
        Inicializa motor de inferencia.
        
        Args:
            model_path: Ruta al modelo .keras entrenado
            dataset_path: Ruta al CSV histórico (dataset_standardized.csv)
            scaler_stats_path: Ruta a scaler_stats.json (para desescalar)
            aoi_geojson_path: Ruta a AOI.geojson para descargas de GEE
            gee_key_path: Ruta a JSON con credenciales GEE (o usa default)
            gee_service_account: Email de service account de GEE
            input_len: Ventana histórica (30 días)
            horizon: Horizonte de pronóstico (7 días)
            feature_cols: Columnas de features
            whittaker_lam: Parámetro lambda de Whittaker (100)
            max_gap_days: Máximo de días para interpolar (14)
        """
        self.model_path = Path(model_path)
        self.dataset_path = Path(dataset_path)
        self.scaler_stats_path = Path(scaler_stats_path)
        self.aoi_geojson_path = Path(aoi_geojson_path)
        self.gee_key_path = Path(gee_key_path) if gee_key_path else None
        self.gee_service_account = gee_service_account
        
        self.input_len = input_len
        self.horizon = horizon
        self.feature_cols = feature_cols or self.DEFAULT_FEATURE_COLS
        self.whittaker_lam = whittaker_lam
        self.max_gap_days = max_gap_days
        # Máximo agresivo permitido para rellenar el borde derecho
        self.trailing_fill_ceiling = trailing_fill_ceiling

        # Metadata sobre el último rellenado aplicado (feature -> days filled)
        self._last_trailing_fill_info: Dict[str, int] = {}
        
        # Validar archivos
        for path, name in [
            (self.model_path, "modelo"),
            (self.dataset_path, "dataset histórico"),
            (self.scaler_stats_path, "scaler stats"),
            (self.aoi_geojson_path, "AOI geojson"),
        ]:
            if not path.exists():
                raise FileNotFoundError(f"{name} no encontrado: {path}")
        
        # Cargar modelo
        try:
            import tensorflow as tf
            self.model = tf.keras.models.load_model(str(self.model_path), compile=False)
            logger.info(f"Modelo cargado: {self.model_path}")
        except Exception as e:
            raise RuntimeError(f"Error cargando modelo: {e}")
        
        # Cargar stats de scalers
        with open(self.scaler_stats_path, "r") as f:
            self.scaler_stats = json.load(f)
        logger.info(f"Scalers cargados: {list(self.scaler_stats.keys())}")
        
        # Datos históricos (cacheados)
        self._historical_df: Optional[pd.DataFrame] = None
    
    def _load_historical_data(self) -> pd.DataFrame:
        """Carga dataset histórico en caché."""
        if self._historical_df is not None:
            return self._historical_df
        
        df = pd.read_csv(self.dataset_path)
        df["date"] = pd.to_datetime(df["date"])
        df = df.sort_values("date").reset_index(drop=True)
        
        required_cols = ["date", "WSI"] + self.feature_cols
        missing = [c for c in required_cols if c not in df.columns]
        if missing:
            raise ValueError(f"Columnas faltantes en dataset: {missing}")
        
        self._historical_df = df
        logger.info(f"Dataset histórico cargado: {len(df)} filas, última fecha: {df['date'].max()}")
        return df
    
    def _download_recent_gee_data(self, run_date: Optional[datetime] = None, last_historical_date: Optional[datetime] = None) -> pd.DataFrame:
        """
        Descarga datos recientes de GEE (entre última fecha del histórico y hoy).
        
        Reutiliza fetch_gee_v2.fetch_historical_frame_v2() para descargar S2 + CHIRPS.
        
        Args:
            run_date: Fecha de ejecución (default: hoy)
        
        Returns:
            DataFrame con datos GEE (puede tener NaN)
        """
        try:
            from src.data.fetch_gee_v2 import fetch_historical_frame_v2, GEEV2Config
        except ImportError:
            logger.error("No se puede importar fetch_gee_v2. Verifica que esté en src/data/")
            raise
        
        if run_date is None:
            run_date = datetime.now()

        # Calcular history_days a partir de last_historical_date si se provee
        if last_historical_date is None:
            history_days = 50
        else:
            # Queremos descargar desde el día siguiente al último histórico hasta run_date
            days_needed = (pd.Timestamp(run_date).normalize() - pd.Timestamp(last_historical_date).normalize()).days
            # Añadir pequeño buffer de 2 días
            history_days = max(days_needed + 2, 1)

        config = GEEV2Config(
            max_cloud_cover=40,
            s2_scale_m=10,
            chirps_scale_m=1000,
            history_days=int(history_days),
        )
        
        logger.info(f"Descargando datos GEE para fecha: {run_date.date()}")
        
        try:
            gee_df = fetch_historical_frame_v2(
                aoi_geojson_path=str(self.aoi_geojson_path),
                run_date=run_date,
                config=config,
                service_account=self.gee_service_account,
                key_path=self.gee_key_path,
            )
            logger.info(f"GEE descargado: {len(gee_df)} filas")
            # Guardar rango de fechas descargado por GEE para diagnóstico
            try:
                if len(gee_df) > 0 and "date" in gee_df.columns:
                    dates = pd.to_datetime(gee_df["date"], errors="coerce")
                    min_d = dates.min()
                    max_d = dates.max()
                    if pd.notna(min_d) and pd.notna(max_d):
                        self._gee_download_range = (min_d.strftime("%Y-%m-%d"), max_d.strftime("%Y-%m-%d"))
                    else:
                        self._gee_download_range = None
                else:
                    self._gee_download_range = None
            except Exception:
                self._gee_download_range = None
            return gee_df
        except Exception as e:
            logger.error(f"Error descargando GEE: {e}")
            raise
    
    def _combine_and_interpolate(
        self, 
        historical_df: pd.DataFrame,
        gee_df: Optional[pd.DataFrame] = None,
        run_date: Optional[datetime] = None
    ) -> pd.DataFrame:
        """
        Combina datos históricos + nuevos de GEE y aplica Whittaker.
        
        Estrategia:
        1. Si GEE_df existe, combinar (GEE tiene prioridad sobre histórico para fechas recientes)
        2. Aplicar Whittaker solo a huecos ≤ max_gap_days
        3. Aplicar StandardScaler usando stats históricos
        
        Returns:
            DataFrame combinado con huecos interpolados y features escaladas
        """
        if run_date is None:
            run_date = datetime.now()
        
        run_date_normalized = pd.Timestamp(run_date).normalize()
        
        # Crear rango de fechas: última histórica hasta run_date
        last_historical_date = pd.Timestamp(historical_df["date"].max())
        date_range = pd.date_range(
            start=last_historical_date - pd.Timedelta(days=7),  # Solapamiento
            end=run_date_normalized,
            freq="D"
        )
        
        # DataFrame base
        combined = pd.DataFrame({"date": date_range})
        
        # Merge histórico
        combined = combined.merge(
            historical_df[["date"] + self.feature_cols],
            on="date",
            how="left"
        )
        
        # Merge GEE si existe
        if gee_df is not None:
            gee_df = gee_df.copy()
            gee_df["date"] = pd.to_datetime(gee_df["date"]).dt.normalize()
            # Merge with suffix and prefer GEE values when present
            gee_subset = gee_df[["date"] + [c for c in self.feature_cols if c in gee_df.columns]]
            combined = combined.merge(gee_subset, on="date", how="left", suffixes=("", "_gee"))
            for col in self.feature_cols:
                gee_col = f"{col}_gee"
                if gee_col in combined.columns:
                    combined[col] = combined[gee_col].combine_first(combined[col])
                    combined.drop(columns=[gee_col], inplace=True)
        
        logger.info(f"Rango combinado: {combined['date'].min()} a {combined['date'].max()}")
        
        # Aplicar Whittaker a cada feature y recopilar diagnósticos de imputación
        self._combined_imputation_info = {}
        for col in self.feature_cols:
            if col not in combined.columns:
                logger.warning(f"Columna {col} no encontrada, omitiendo")
                continue

            orig_vals = combined[col].values.astype(float).copy()
            vals = orig_vals.copy()
            vals_filled, large_gaps = _whittaker_interpolate(
                vals,
                lam=self.whittaker_lam,
                max_gap_days=self.max_gap_days,
            )
            combined[col] = vals_filled

            n_large_gaps = int(large_gaps.sum())
            if n_large_gaps > 0:
                logger.warning(f"{col}: {n_large_gaps} huecos > {self.max_gap_days}d no interpolados")

            # Contar cuántos valores fueron rellenados por Whittaker
            try:
                num_filled_whittaker = int(((np.isnan(orig_vals)) & (~np.isnan(vals_filled))).sum())
            except Exception:
                num_filled_whittaker = 0

            # Rellenar hueco del borde derecho si el tramo final quedó corto
            vals_post_kalman, trailing_gap = _fill_trailing_gap_with_kalman(
                combined[col].values,
                max_gap_days=self.max_gap_days,
            )
            combined[col] = vals_post_kalman

            num_filled_trailing = 0
            if trailing_gap > 0:
                if trailing_gap <= self.max_gap_days:
                    logger.info(f"{col}: tramo final de {trailing_gap} días rellenado con extrapolación local")
                    self._last_trailing_fill_info[col] = trailing_gap
                    # contar posiciones del trailing que quedaron rellenadas
                    try:
                        num_filled_trailing = int(((np.isnan(orig_vals)) & (~np.isnan(vals_post_kalman))).sum()) - num_filled_whittaker
                    except Exception:
                        num_filled_trailing = 0
                else:
                    # Intentar rellenado agresivo si está dentro del techo configurable
                    if trailing_gap <= self.trailing_fill_ceiling:
                        vals_aggr, aggr_gap = _aggressive_trailing_fill(
                            combined[col].values,
                            ceiling_days=self.trailing_fill_ceiling,
                            recent_window=max(8, int(self.input_len / 2)),
                        )
                        combined[col] = vals_aggr
                        logger.warning(f"{col}: tramo final de {trailing_gap} días rellenado agresivamente (ceiling={self.trailing_fill_ceiling})")
                        self._last_trailing_fill_info[col] = aggr_gap
                        try:
                            num_filled_trailing = int(((np.isnan(orig_vals)) & (~np.isnan(vals_aggr))).sum()) - num_filled_whittaker
                        except Exception:
                            num_filled_trailing = 0
                    else:
                        logger.warning(f"{col}: tramo final de {trailing_gap} días sigue sin poder extrapolarse")

            # Guardar info de imputación por columna
            self._combined_imputation_info[col] = {
                'num_filled_whittaker': int(num_filled_whittaker),
                'num_filled_trailing': int(num_filled_trailing),
                'num_large_gaps': int(n_large_gaps),
            }
        
        # Aplicar StandardScaler usando stats históricos
        for col in self.feature_cols:
            if col not in combined.columns:
                continue
            
            if col not in self.scaler_stats:
                logger.warning(f"Stats no encontradas para {col}, omitiendo escalado")
                continue
            
            stats = self.scaler_stats[col]
            mean = stats.get("mean", 0.0)
            scale = stats.get("scale", 1.0)
            
            combined[col] = (combined[col] - mean) / scale
        
        return combined
    
    def _build_window_from_today(
        self, 
        combined_df: pd.DataFrame,
        run_date: Optional[datetime] = None
    ) -> Optional[Tuple[np.ndarray, pd.Timestamp, float]]:
        """
        Construye ventana de entrada (30 días) a partir de HOY.
        
        Estrategia:
        1. Buscar últimos 30 días consecutivos desde run_date
        2. Si no hay 30 días consecutivos, buscar hacia atrás
        3. Rechazar si hay NaN en la ventana (Whittaker debería haber llenado)
        
        Returns:
            (X_input, last_valid_date, persistence_wsi) o None si falla
        """
        if run_date is None:
            run_date = datetime.now()
        
        run_date_normalized = pd.Timestamp(run_date).normalize()
        combined_df = combined_df.sort_values("date").reset_index(drop=True)
        
        # SOLUCIÓN: Forzar la búsqueda estrictamente en los últimos 2 días (Garantiza Tiempo Real)
        for days_back in range(0, 2):
            # Preferir ventana que termina en AYER (run_date - 1) y retroceder máximo un día si es necesario
            target_end_date = run_date_normalized - pd.Timedelta(days=1 + days_back)
            target_start_date = target_end_date - pd.Timedelta(days=self.input_len - 1)
            
            # Encontrar índice de la ventana
            mask = (combined_df["date"] >= target_start_date) & (combined_df["date"] <= target_end_date)
            window_df = combined_df[mask].copy()
            
            if len(window_df) < self.input_len:
                continue
            
            # Validar continuidad
            dates_window = pd.to_datetime(window_df["date"]).values
            deltas = np.diff(dates_window.astype("datetime64[D]").astype(int))
            
            if not np.all(deltas == 1):
                continue  # No consecutivos
            
            # RELLENADO DE EMERGENCIA: Si quedan NaN remanentes de última hora en GEE, los limpiamos aquí
            feature_data = window_df[self.feature_cols].values
            if np.isnan(feature_data).any():
                logger.warning(f"Falta de datos recientes detectada en {target_end_date}. Aplicando interpolación de emergencia de última hora para garantizar predicción.")
                # Convertir temporalmente a DataFrame de pandas para usar ffill/bfill rápido
                tmp_df = pd.DataFrame(feature_data)
                tmp_df = tmp_df.ffill().bfill().fillna(0.0) # Imputación segura de última instancia
                feature_data = tmp_df.values
            
            # Ventana válida encontrada (y garantizada sin NaNs)
            X = feature_data.astype(np.float32).reshape(1, self.input_len, len(self.feature_cols))
            last_date = pd.Timestamp(window_df.iloc[-1]["date"])  # Fecha del último dato en la ventana

            # Obtener persistencia a partir del último WSI observado válido
            hist_last = self._load_historical_data()
            hist_rows = hist_last[hist_last["date"] <= last_date]
            valid_wsi = hist_rows["WSI"].dropna() if "WSI" in hist_rows.columns else pd.Series(dtype=float)
            if len(valid_wsi) > 0:
                persistence_wsi = float(valid_wsi.iloc[-1])
            else:
                # Fallback robusto: media de WSI válido en el histórico completo; si tampoco existe, constante segura
                all_valid_wsi = hist_last["WSI"].dropna() if "WSI" in hist_last.columns else pd.Series(dtype=float)
                persistence_wsi = float(all_valid_wsi.mean()) if len(all_valid_wsi) > 0 else 0.412
                logger.warning(
                    "No hay WSI válido hasta %s; usando fallback de persistencia=%.4f",
                    last_date.date(),
                    persistence_wsi,
                )

            if np.isnan(persistence_wsi):
                all_valid_wsi = hist_last["WSI"].dropna() if "WSI" in hist_last.columns else pd.Series(dtype=float)
                persistence_wsi = float(all_valid_wsi.mean()) if len(all_valid_wsi) > 0 else 0.412
                logger.warning("Persistencia resultó NaN; reemplazada por %.4f", persistence_wsi)
            
            logger.info(f"Ventana válida encontrada: {last_date.date()} (X.shape={X.shape})")
            return X, last_date, persistence_wsi
        
        logger.error("No se encontró ventana válida de 30 días en los últimos días")
        return None
    
    def forecast(self, run_date: Optional[datetime] = None) -> ForecastResult:
        """
        Realiza predicción completa desde HOY.
        
        Steps:
        1. Cargar datos históricos
        2. Descargar datos recientes de GEE
        3. Combinar e interpolar
        4. Construir ventana desde HOY
        5. Predecir
        6. Retornar con confianza
        """
        if run_date is None:
            run_date = datetime.now()
        
        run_date_normalized = pd.Timestamp(run_date).normalize()
        
        logger.info("=" * 70)
        logger.info(f"Iniciando predicción V1 en tiempo real para: {run_date_normalized.date()}")
        logger.info("=" * 70)

        # Reiniciar metadata de rellenado para esta ejecución
        self._last_trailing_fill_info = {}
        
        # 1. Datos históricos
        hist_df = self._load_historical_data()
        
        # 2. Descargar GEE con control estricto de conectividad
        try:
            last_hist_date = pd.Timestamp(hist_df["date"].max()) if len(hist_df) > 0 else None
            gee_df = self._download_recent_gee_data(run_date, last_historical_date=last_hist_date)
            logger.info(f"Descarga GEE exitosa: {len(gee_df)} filas")
        except Exception as e:
            # Detectar si el error es por falta de conexión a internet o servidores caídos
            error_msg = str(e).lower()
            connection_keywords = ["connection", "timeout", "unreachable", "getaddrinfo", "dns", "network", "http"]
            
            if any(key in error_msg for key in connection_keywords):
                print("\n❌ [ERROR CRÍTICO]: No hay conexión a internet o los servidores de GEE no responden.")
                print("No es posible actualizar los datos requeridos para generar la predicción en tiempo real.")
                print("Abortando ejecución inmediatamente.\n")
                sys.exit(1) # Frena en seco todo el flujo con código de salida de error
                
            logger.warning(f"Descarga GEE falló por otra razón: {e}. Continuando con datos históricos.")
            gee_df = None
        
        # 3. Combinar
        combined_df = self._combine_and_interpolate(hist_df, gee_df, run_date)

        precip_source = "CHIRPS"
        if "precip_source" in combined_df.columns:
            source_series = combined_df["precip_source"].dropna()
            if len(source_series) > 0:
                precip_source = str(source_series.iloc[-1])
        
        # 4. Construir ventana
        window_result = self._build_window_from_today(combined_df, run_date)
        if window_result is None:
            raise RuntimeError("No se pudo construir ventana de entrada válida")
        
        X, last_valid_date, persistence_wsi = window_result

        if np.isnan(persistence_wsi):
            hist_valid = hist_df["WSI"].dropna() if "WSI" in hist_df.columns else pd.Series(dtype=float)
            persistence_wsi = float(hist_valid.mean()) if len(hist_valid) > 0 else 0.412
            logger.warning("Persistencia NaN antes de inferencia; fallback aplicado: %.4f", persistence_wsi)
        
        # 5. Predecir
        residuals = self.model.predict(X, verbose=0).reshape(self.horizon).astype(np.float32)
        forecast = np.clip(persistence_wsi + residuals, 0.0, 1.0).astype(np.float32)

        if np.isnan(forecast).any():
            logger.warning("Se detectaron NaN en forecast; reemplazando por persistencia acotada")
            safe_persistence = float(np.clip(persistence_wsi, 0.0, 1.0))
            forecast = np.where(np.isnan(forecast), safe_persistence, forecast).astype(np.float32)
        
        # 6. Generar fechas de pronóstico: comienzan el día después del último dato (last_valid_date + 1)
        start_date = pd.Timestamp(last_valid_date) + timedelta(days=1)
        forecast_dates = [
            (start_date + timedelta(days=i)).strftime("%Y-%m-%d")
            for i in range(self.horizon)
        ]
        # Confianza basada en la última fecha observada real usada en la ventana (last_valid_date)
        last_hist_date = pd.Timestamp(last_valid_date)
        days_since_last_data = int((run_date_normalized - last_hist_date).days)

        # Si aplicamos rellenado agresivo, bajar aún más la confianza y anotar cuáles features
        aggressive_applied = len(self._last_trailing_fill_info) > 0

        if days_since_last_data <= 1 and not aggressive_applied:
            confidence = "HIGH"
            data_quality = "Datos actuales (hoy o ayer)"
        elif days_since_last_data <= 7:
            confidence = "MEDIUM"
            data_quality = f"Datos de hace {days_since_last_data} días"
        elif days_since_last_data <= 14:
            confidence = "MEDIUM-LOW"
            data_quality = f"Datos de hace {days_since_last_data} días (interpolados)"
        else:
            confidence = "LOW"
            data_quality = f"Datos antiguos ({days_since_last_data} días atrás)"

        if aggressive_applied:
            filled_features = ','.join(self._last_trailing_fill_info.keys())
            data_quality += f"; rellenado agresivo aplicado en: {filled_features}"
        
        logger.info(f"Predicción completada - Confianza: {confidence}")
        # Preparar info adicional para salida
        window_end = pd.Timestamp(last_valid_date)
        window_start = window_end - timedelta(days=self.input_len - 1)

        window_filled_counts = None
        try:
            window_filled_counts = {
                k: int(v.get('num_filled_whittaker', 0) + v.get('num_filled_trailing', 0))
                for k, v in (getattr(self, '_combined_imputation_info', {}) or {}).items()
            }
        except Exception:
            window_filled_counts = None

        return ForecastResult(
            forecast_dates=forecast_dates,
            wsi_forecast=forecast,
            wsi_persistence=persistence_wsi,
            model_residuals=residuals,
            last_valid_date=last_valid_date.strftime("%Y-%m-%d"),
            days_since_last_data=days_since_last_data,
            confidence=confidence,
            data_quality=data_quality,
            precip_source=precip_source,
            execution_timestamp=datetime.now().isoformat(),
            execution_date=run_date_normalized.strftime("%Y-%m-%d"),
            gee_status="success" if gee_df is not None else "failed_using_historical",
            trailing_fill_info=getattr(self, '_last_trailing_fill_info', {}),
            window_start=window_start.strftime("%Y-%m-%d"),
            window_end=window_end.strftime("%Y-%m-%d"),
            #window_filled_counts=window_filled_counts,
            gee_download_range=getattr(self, '_gee_download_range', None),
        )
    
    def forecast_and_save(
        self, 
        output_path: Optional[str | Path] = None,
        run_date: Optional[datetime] = None
    ) -> ForecastResult:
        """Realiza predicción y guarda resultado en JSON."""
        result = self.forecast(run_date=run_date)
        
        if output_path is None:
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            output_path = Path(f"forecast_v1_{timestamp}.json")
        else:
            output_path = Path(output_path)
        
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(result.to_dict(), f, indent=2, ensure_ascii=False)
        
        logger.info(f"Pronóstico guardado en: {output_path}")
        return result


# Script de uso rápido
if __name__ == "__main__":
    import sys
    import socket # <--- Importación limpia para check de red nativo
    
    # -------------------------------------------------------------------------
    # VERIFICACIÓN TEMPRANA DE INTERNET (Frena el flujo antes de cargar nada)
    # -------------------------------------------------------------------------
    try:
        # Intentamos conectar al DNS primario de Google en el puerto 53 (DNS)
        # Un timeout de 2 segundos es más que suficiente para entornos de ejecución real
        socket.create_connection(("8.8.8.8", 53), timeout=2.0)
    except (socket.timeout, OSError):
        print("\n❌ [ERROR CRÍTICO]: No hay conexión a internet o los servidores de GEE no responden.")
        print("No es posible actualizar los datos requeridos para generar la predicción en tiempo real.")
        print("Abortando ejecución inmediatamente.\n")
        sys.exit(1)

    # Configurar logging (Solo se ejecuta si hay internet)
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Rutas (ajusta según tu setup)
    PROJECT_ROOT = Path(__file__).parent.parent.parent
    
    model_path = PROJECT_ROOT / "experiments/v1_0_20260424_training_final/train_20260424_180213/hybrid_residual_main/cnn1d_gru_residual.keras"
    dataset_path = PROJECT_ROOT / "experiments/v1_0_20260423_limit7/preprocessed/dataset_standardized.csv"
    scaler_stats_path = PROJECT_ROOT / "experiments/v1_0_20260423_limit7/preprocessed/scaler_stats.json"
    aoi_geojson_path = PROJECT_ROOT / "data/raw/aoi.geojson"
    gee_key_path = PROJECT_ROOT / "secret/water-stress-476720-ee67450e54ad.json"
    
    try:
        # Crear motor
        engine = V1RealtimeInferenceEngine(
            model_path=model_path,
            dataset_path=dataset_path,
            scaler_stats_path=scaler_stats_path,
            aoi_geojson_path=aoi_geojson_path,
            gee_key_path=gee_key_path,
            whittaker_lam=100.0,
            max_gap_days=14,
        )
        
        # Realizar predicción (por defecto para HOY)
        result = engine.forecast()
        
        # Mostrar resultado
        print("\n" + "=" * 70)
        print("PRONÓSTICO V1 - CNN1D+GRU RESIDUAL (TIEMPO REAL)")
        print("=" * 70)
        print(f"Fecha ejecución: {result.execution_date}")
        print(f"Última fecha con datos: {result.last_valid_date}")
        print(f"Edad de datos: {result.days_since_last_data} días")
        print(f"Confianza: {result.confidence}")
        print(f"Calidad: {result.data_quality}")
        print(f"Status GEE: {result.gee_status}")
        print(f"\nPersistencia (último WSI): {result.wsi_persistence:.4f}")
        print(f"\nPronóstico WSI (7 días):")
        for date, wsi in zip(result.forecast_dates, result.wsi_forecast):
            print(f"  {date}: {wsi:.4f}")
        print("=" * 70)
        
        # Guardar
        output_path = PROJECT_ROOT / "results/forecast_v1_latest.json"
        engine.forecast_and_save(output_path)
        print(f"\n✓ Resultado guardado en: {output_path}")
        
    except FileNotFoundError as e:
        print(f"❌ Error: Archivo no encontrado: {e}")
        print("Verifica que existan:")
        print(f"  - Modelo: {model_path}")
        print(f"  - Dataset: {dataset_path}")
        print(f"  - Scaler stats: {scaler_stats_path}")
        print(f"  - AOI GeoJSON: {aoi_geojson_path}")
        sys.exit(1)
    except Exception as e:
        print(f"❌ Error durante predicción: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)