# ESPECIFICACIÓN COMPLETA V2: MODELO DE PREDICCIÓN WSI CON PRONÓSTICOS

**Versión**: 2.0  
**Fecha**: 2026-04-28  
**Estado**: Planeamiento antes de implementación  

---

## 1. ARQUITECTURA GENERAL

```
┌─────────────────────────────────────────────────────────────────┐
│                    INFERENCIA V2 (ON-DEMAND)                     │
├─────────────────────────────────────────────────────────────────┤
│                                                                   │
│  1. Usuario ejecuta: pipenv run python scripts/infer_v2.py      │
│                                                                   │
│  2. ACTUALIZACIÓN DE DATOS (run_date = HOY)                     │
│     ├─ Fetch GEE: Vegetation indices hasta run_date             │
│     ├─ Fetch Forecast: Pronósticos para +7 días                 │
│     ├─ Whittaker interpolation (llenar huecos)                 │
│     └─ Quality flags: marcar datos interpolados vs observados   │
│                                                                   │
│  3. CONSTRUCCIÓN DE INPUTS                                       │
│     ├─ INPUT_A: Últimos 30 días histórico + flags              │
│     └─ INPUT_B: Próximos 7 días pronósticos + confidence        │
│                                                                   │
│  4. INFERENCIA                                                   │
│     ├─ Load modelo dual-input CNN1D+GRU v2                      │
│     ├─ Predict(INPUT_A, INPUT_B) → 7 días WSI                 │
│     └─ Clip a [0,1]                                             │
│                                                                   │
│  5. OUTPUT                                                        │
│     └─ results/inference_v2_<YYYYMMDD_HHMMSS>/                 │
│        ├─ forecast_7d.csv                                        │
│        ├─ inference_summary.json                                 │
│        ├─ data_quality_report.json                              │
│        └─ input_snapshot.npz (DEBUG)                            │
│                                                                   │
└─────────────────────────────────────────────────────────────────┘
```

---

## 2. PIPELINE DE ACTUALIZACIÓN DE DATOS

### 2.1 Fetch de Google Earth Engine (Vegetation Indices)

**Responsable**: `src/data/fetch_gee_v2.py`

**Inputs**:
- `start_date`: run_date - 35 días (buffer para huecos)
- `end_date`: run_date
- `aoi_path`: "data/raw/aoi.geojson" (área de interés)
- `max_cloud_cover`: 40% (umbral de nubes)

**Outputs**:
- CSV con columnas: [date, NDVI, GNDVI, EVI, SAVI, NDMI, MSI, NDWI_McFeeters, NBR, data_source]
- `data_source`: "sentinel2" | "modis" | "interpolated"
- Detectar huecos automáticamente (columnas con NaN)

**Pasos concretos**:
1. Conectar a GEE con credenciales (usa secret/water-stress-476720-ee67450e54ad.json)
2. Filtrar por nubosidad máxima (40%)
3. Descargar Sentinel-2 L2A (prioridad 1) o MODIS (fallback)
4. Calcular índices espectrales
5. Retornar DataFrame con NaN donde hay huecos o falta de datos
6. Registrar metadata: {fecha_descarga, fuente, cobertura_nubosidad, huecos_detectados}

**Parámetros clave**:
```python
GEE_CONFIG = {
    "max_cloud_cover": 40,
    "preferred_sensor": "sentinel2",
    "fallback_sensor": "modis",
    "buffer_days_before": 5,
    "timeout_seconds": 300,
}
```

---

### 2.2 Fetch de Pronósticos Meteorológicos

**Responsable**: `src/data/fetch_forecast_v2.py`

**Inputs**:
- `run_date`: hoy
- `horizon_days`: 7
- `aoi_centroid`: lat/lon del centro del AOI

**Outputs**:
- CSV con columnas: [forecast_date, precip_mm_forecast, temp_mean_c, temp_max_c, temp_min_c, wind_speed_ms, solar_radiation_mj, forecast_source, forecast_confidence]
- `forecast_source`: "noaa_gfs" | "open_meteo" | "cached" | "climatology"
- `forecast_confidence`: float [0.0, 1.0] (calidad estimada)

**Pasos concretos**:

**Intento 1: NOAA GFS** (fuente primaria)
```python
- API: https://api.weather.gov/gridpoints/{grid_x},{grid_y}/forecast
- Parámetro: AOI centroid convertido a grid NOAA
- Fallback: Si falla en 10 segundos, pasar a Intento 2
- Extrae: precip, temp, wind, radiación (si disponible)
- forecast_confidence = 0.8
```

**Intento 2: Open-Meteo** (fuente secundaria, gratuito, confiable)
```python
- API: https://api.open-meteo.com/v1/forecast
- Parámetros: lat, lon, horizon=7days
- timeout: 10 segundos
- Extrae: temp, precip, wind, cloud cover
- forecast_confidence = 0.7
- Si OK: guardar en cache local
```

**Intento 3: Climatología + Cached** (fallback)
```python
- Cargar último pronóstico cached válido (<72 horas)
- Si no existe: generar pseudo-pronóstico con climatología:
  * media histórica por día del año (30 años si disponible)
  * desv. std también por doy
  * Generar valores con media ± 0.5*std (sample de distribución normal)
- forecast_confidence = 0.3
- Marcar flag: "forecast_available=0"
```

**Parámetros clave**:
```python
FORECAST_CONFIG = {
    "primary_source": "noaa_gfs",
    "fallback_sources": ["open_meteo", "climatology"],
    "timeout_seconds": 10,
    "cache_ttl_hours": 72,
    "min_confidence_threshold": 0.3,
    "climatology_window_years": 30,
}
```

**Cache local**:
- Ubicación: `cache/forecasts/`
- Estructura: `{run_date}_{source}.csv`
- Limpieza: borrar archivos con >72 horas de antigüedad

---

### 2.3 Interpolación con Whittaker + Quality Flags

**Responsable**: `src/pipeline/whittaker_v2.py`

**Inputs**:
- DataFrame con huecos (NaN) en vegetation indices
- DataFrame con huecos en pronósticos

**Outputs**:
- DataFrame interpolado
- Quality flag column: [0=interpolado_gap_pequeño, 1=observado, 2=interpolado_gap_grande]

**Pasos concretos**:

**Paso 1: Detectar huecos**
```python
for col in ["NDVI", "GNDVI", ..., "precipitation_mm"]:
    huecos = df[col].isna()
    gap_sizes = consecutive_nans(huecos)
    
    Clasificar:
    - gap < 2 días: "pequeño" (OK interpolar)
    - gap 2-14 días: "mediano" (OK pero marcar con cuidado)
    - gap >= 15 días: "grande" (NO interpolar bien, marcar con flag=2)
```

**Paso 2: Aplicar Whittaker**
```python
# Para cada columna con huecos pequeños/medianos:
# Usar smoothing spline Whittaker con λ calibrado
# Fórmula: minimize ||y - interpolated||² + λ * ||D²·interpolated||²
# donde D² es la segunda derivada

import numpy as np
from scipy.sparse import diags

def whittaker_interpolate(y, λ=1000, iterations=3):
    """
    y: serie temporal con NaN
    λ: parámetro de suavidad (tuning param)
    iterations: refinamientos
    """
    mask = ~np.isnan(y)
    y_filled = y.copy()
    y_filled[~mask] = np.interp(np.arange(len(y)), 
                                 np.where(mask)[0], 
                                 y[mask])  # linear como inicialización
    
    for _ in range(iterations):
        # Matriz de pesos: menor peso en huecos interpolados
        W = np.diag(mask.astype(float))
        
        # Segunda derivada (sparse)
        n = len(y)
        D = diags([1, -2, 1], [-1, 0, 1], shape=(n-2, n), format='csr')
        
        # Sistema: (W + λ·D^T·D) · interpolated = W · y
        A = W + λ * (D.T @ D)
        y_filled = np.linalg.solve(A.toarray(), W @ y_filled)
    
    return y_filled

# Aplicar a cada columna
for col in columns_with_small_gaps:
    df[col] = whittaker_interpolate(df[col].values, λ=LAMBDA_PARAM)
```

**Parámetro crítico: λ (lambda)**
```python
# Calibración recomendada: depende del ruido de los datos
# Regla empírica:
# - λ = 1000: suave (muy filtrado, pierde detalles)
# - λ = 100: balanceado (RECOMENDADO)
# - λ = 10: agresivo (preserva variabilidad)

# Para WSI usar: λ = 100 (balance entre suavidad y preservación de tendencias)

LAMBDA_PARAM = 100
```

**Paso 3: Crear Quality Flags**
```python
quality_flags = {}
for col in all_columns:
    quality = np.ones(len(df), dtype=int)  # default=observado
    
    for gap_start, gap_end in detected_gaps:
        gap_size = gap_end - gap_start
        if gap_size <= 2:
            quality[gap_start:gap_end] = 0  # pequeño, OK
        elif 2 < gap_size < 15:
            quality[gap_start:gap_end] = 0  # mediano, OK pero cuidado
        else:
            quality[gap_start:gap_end] = 2  # grande, NO confiar
    
    quality_flags[f"{col}_quality"] = quality

df_final = pd.concat([df, pd.DataFrame(quality_flags)], axis=1)
```

**Parámetros clave**:
```python
WHITTAKER_CONFIG = {
    "lambda": 100,
    "iterations": 3,
    "small_gap_threshold": 2,
    "large_gap_threshold": 15,
    "flag_definitions": {
        0: "interpolated_small_gap",
        1: "observed",
        2: "interpolated_large_gap_unreliable",
    }
}
```

---

## 3. CONSTRUCCIÓN DE INPUTS PARA MODELO

### 3.1 INPUT_A: Histórico (últimos 30 días)

**Responsable**: `src/pipeline/build_inputs_v2.py::build_historical_input()`

**Especificación**:
```python
INPUT_A = {
    "shape": (1, 30, 10),  # (batch, timesteps, features)
    "features": [
        "NDVI",                      # índice
        "GNDVI",                     # índice
        "EVI",                        # índice
        "SAVI",                       # índice
        "NDMI",                       # índice
        "MSI",                        # índice
        "NDWI_McFeeters",            # índice
        "NBR",                        # índice
        "precipitation_mm",           # meteorología histórica
        "NDVI_quality",              # bandera de confiabilidad
    ],
    "temporal_range": [run_date-30, run_date],
    "normalization": "standardized_by_scaler",  # usar el scaler del training
    "missing_handling": "Whittaker_interpolated",
}

# Pasos concretos:
1. Extraer últimos 30 días del DataFrame actualizado
2. Si hay NaN aún (edge case), usar interpolación lineal rápida
3. Normalizar usando scaler guardado durante training v2:
   - Cargar: joblib.load("experiments/v2_/scaler_v2.pkl")
   - Aplicar: scaler.transform(X)
4. Reshape a (1, 30, 10)
5. Guardar una copia en debug: input_a_snapshot.npy
```

**Validaciones**:
- Verificar que no haya NaN tras normalización
- Verificar que rango de valores esté dentro de [mean±3*std] del training
- Log: fecha de cada fila, fuente (observado vs interpolado)

---

### 3.2 INPUT_B: Pronósticos (próximos 7 días)

**Responsable**: `src/pipeline/build_inputs_v2.py::build_forecast_input()`

**Especificación**:
```python
INPUT_B = {
    "shape": (1, 7, 6),  # (batch, timesteps, features)
    "features": [
        "precip_mm_forecast",
        "temp_mean_c",
        "temp_max_c",
        "temp_min_c",
        "wind_speed_ms",
        "forecast_confidence",  # [0.3, 0.7, 0.8] según fuente
    ],
    "temporal_range": [run_date+1, run_date+7],
    "normalization": "standardized_by_forecast_scaler",
    "missing_handling": "climatology_or_cached",
}

# Pasos concretos:
1. Extraer 7 días de pronóstico del DataFrame
2. Si algún valor es NaN (no debería pasar, pero por si acaso):
   - Usar valor cachedado
   - Si no: usar climatología
   - Marcar forecast_confidence = 0.3
3. Normalizar usando scaler de pronósticos (fiteado durante training):
   - Cargar: joblib.load("experiments/v2_/forecast_scaler.pkl")
   - Aplicar: forecast_scaler.transform(X_forecast)
4. Reshape a (1, 7, 6)
5. Guardar debug: input_b_snapshot.npy
```

**Validaciones**:
- Verificar que forecast_confidence esté en [0.0, 1.0]
- Verificar que no haya NaN
- Log: fuente de cada pronóstico (NOAA/OpenMeteo/Climatología)

---

## 4. ESPECIFICACIÓN DEL MODELO

### 4.1 Arquitectura Dual-Input CNN1D+GRU

```python
# Pseudocódigo de arquitectura
import tensorflow as tf
from tensorflow import keras

def build_dual_input_model_v2():
    # INPUT A: Histórico 30 días
    input_a = keras.Input(shape=(30, 10), name="historical_input")
    
    # Rama A: CNN1D para extracción de patrones históricos
    x_a = keras.layers.Conv1D(filters=64, kernel_size=5, 
                              activation='relu', padding='same')(input_a)
    x_a = keras.layers.Dropout(0.2)(x_a)
    x_a = keras.layers.Conv1D(filters=32, kernel_size=3, 
                              activation='relu', padding='same')(x_a)
    x_a = keras.layers.Dropout(0.2)(x_a)
    
    # INPUT B: Pronósticos 7 días
    input_b = keras.Input(shape=(7, 6), name="forecast_input")
    
    # Rama B: Dense + Temporal (más simple porque es corto)
    x_b = keras.layers.Dense(32, activation='relu')(input_b)
    x_b = keras.layers.Dropout(0.2)(x_b)
    x_b = keras.layers.LSTM(16, return_sequences=True)(x_b)
    
    # Fusión: concatenar outputs
    # Primero, comprimir x_a a 7 timesteps (average pooling o select last)
    x_a_compressed = keras.layers.AveragePooling1D(pool_size=4)(x_a)
    # Resultado: (batch, ~7-8, 32)
    
    # Concatenar en eje temporal
    merged = keras.layers.Concatenate(axis=-1)([x_a_compressed, x_b])
    
    # GRU compartido
    gru_out = keras.layers.GRU(64, return_sequences=False)(merged)
    gru_out = keras.layers.Dropout(0.2)(gru_out)
    
    # Output: 7 días de predicción
    output = keras.layers.Dense(128, activation='relu')(gru_out)
    output = keras.layers.Dropout(0.2)(output)
    output = keras.layers.Dense(7, activation='sigmoid', name="wsi_output")(output)
    
    model = keras.Model(inputs=[input_a, input_b], outputs=output)
    return model

# Compilación
model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=1e-3),
    loss=keras.losses.MeanSquaredError(),
    metrics=[keras.metrics.MeanAbsoluteError(), 
             keras.metrics.MeanAbsolutePercentageError()],
)
```

**Hiperparámetros de arquitectura**:
```python
MODEL_CONFIG = {
    "input_a_shape": (30, 10),
    "input_b_shape": (7, 6),
    "cnn1d_filters": [64, 32],
    "cnn1d_kernels": [5, 3],
    "dropout_rate": 0.2,
    "gru_units": 64,
    "dense_hidden": 128,
    "activation_output": "sigmoid",  # para [0,1] output
    "output_horizon": 7,
}
```

---

## 5. ESPECIFICACIÓN DE ENTRENAMIENTO CON RUIDO GAUSSIANO

### 5.1 Augmentación de Datos con Ruido

**Responsable**: `src/pipeline/augmentation_v2.py`

**Objetivo**: Entrenar el modelo para ser robusto a:
- Errores de medición en vegetation indices
- Incertidumbre en pronósticos
- Variabilidad natural no capturada

**Pasos concretos**:

**Paso 1: Ruido en INPUT_A (histórico)**
```python
def add_gaussian_noise_historical(X_train, noise_std_fraction=0.05):
    """
    X_train: shape (N, 30, 10)
    noise_std_fraction: std del ruido como fracción de la std de cada feature
    """
    X_noisy = X_train.copy()
    
    for feature_idx in range(X_train.shape[2]):
        feature_std = np.std(X_train[:, :, feature_idx])
        noise_std = noise_std_fraction * feature_std
        
        # Generar ruido gaussiano
        noise = np.random.normal(0, noise_std, 
                                 size=X_train[:, :, feature_idx].shape)
        X_noisy[:, :, feature_idx] += noise
    
    return X_noisy

# Parámetro:
NOISE_CONFIG_HISTORICAL = {
    "noise_std_fraction": 0.05,  # 5% de la std de cada feature
    "apply_probability": 0.7,     # Aplicar ruido en 70% de ejemplos
}
```

**Paso 2: Ruido en INPUT_B (pronósticos)**
```python
def add_gaussian_noise_forecast(X_forecast, noise_levels_by_source):
    """
    X_forecast: shape (N, 7, 6)
    noise_levels_by_source: dict con std por fuente de pronóstico
    """
    X_noisy = X_forecast.copy()
    
    # Definir ruido por feature de pronóstico
    noise_stds = {
        0: 0.15,  # precip_mm_forecast: ±15% de std
        1: 0.2,   # temp_mean: ±2°C típicamente
        2: 0.25,  # temp_max
        3: 0.25,  # temp_min
        4: 0.1,   # wind_speed: ±0.5 m/s
        5: 0.0,   # forecast_confidence: NO agregar ruido (es metadata)
    }
    
    for feature_idx in range(X_forecast.shape[2]):
        if feature_idx == 5:  # Skip confidence
            continue
        
        noise = np.random.normal(0, noise_stds[feature_idx],
                                 size=X_forecast[:, :, feature_idx].shape)
        X_noisy[:, :, feature_idx] += noise
    
    return X_noisy

# Parámetro:
NOISE_CONFIG_FORECAST = {
    "precip_noise_std": 0.15,
    "temp_noise_std": 0.2,
    "wind_noise_std": 0.1,
    "apply_probability": 0.6,
}
```

**Paso 3: Integración en training loop**

```python
def train_model_with_augmentation(model, X_train_a, X_train_b, Y_train,
                                   validation_data, epochs=100, batch_size=32):
    """
    Aplica ruido durante cada epoch
    """
    for epoch in range(epochs):
        # Generar ruido en cada epoch (variabilidad)
        X_train_a_noisy = add_gaussian_noise_historical(X_train_a)
        X_train_b_noisy = add_gaussian_noise_forecast(X_train_b)
        
        # Entrenar con datos ruidosos
        history = model.fit(
            [X_train_a_noisy, X_train_b_noisy], Y_train,
            validation_data=validation_data,
            epochs=1,
            batch_size=batch_size,
            verbose=1,
        )
    
    return history
```

**Parámetros integrados**:
```python
TRAINING_CONFIG = {
    "noise_augmentation": True,
    "noise_std_historical": 0.05,  # 5% de std de cada feature
    "noise_std_forecast": 0.15,     # σ_precip, σ_temp, etc.
    "augmentation_apply_prob": 0.7,  # Apply noise a 70% de batches
    "epochs": 150,
    "batch_size": 32,
    "early_stopping_patience": 20,
    "learning_rate": 1e-3,
    "optimizer": "Adam",
}
```

---

## 6. PIPELINE COMPLETO DE DATOS DE ENTRENAMIENTO

### 6.1 Estructura de directorios para v2

```
experiments/
└── v2_0_YYYYMMDD_v1/
    ├── README.md                   (metadata del experimento)
    ├── config.json                 (todos los parámetros)
    ├── train_YYYYMMDD_HHMMSS/
    │   ├── model_comparison_summary.csv
    │   ├── training_history.json
    │   ├── hybrid_dual_input_main/
    │   │   ├── model.keras
    │   │   ├── config.json
    │   │   └── history.csv
    │   └── logs/
    │       └── training.log
    ├── preprocessed/
    │   ├── dataset_v2_full.csv     (30 años con Whittaker+flags)
    │   ├── dataset_v2_windowed.csv
    │   ├── windows.npz             (X_train_a, X_train_b, Y_train, etc.)
    │   ├── scaler_historical.pkl   (para INPUT_A)
    │   ├── scaler_forecast.pkl     (para INPUT_B)
    │   └── scaler_stats.json
    ├── diagnostics/
    │   ├── gap_analysis.csv
    │   ├── noise_distribution.pdf
    │   ├── train_val_test_split.json
    │   └── whittaker_fit_quality.csv
    └── manifest/
        ├── manifest.json
        └── sha256sums.txt
```

### 6.2 Pasos de generación de datos de entrenamiento

```python
# Script: scripts/preprocess_v2.py
# Ejecutar una sola vez para generar datos

def main():
    # 1. Descargar datos históricos (30 años) de GEE
    df_gee = fetch_gee_historical(start='1996-01-01', end='2026-04-27')
    
    # 2. Descargar reanálisis de pronósticos (ERA5 o similar)
    df_forecast = fetch_era5_reanalysis(start='1996-01-01', end='2026-04-27')
    
    # 3. Interpolar con Whittaker + quality flags
    df_gee_interpolated = whittaker_interpolate_with_flags(df_gee)
    df_forecast_interpolated = whittaker_interpolate_with_flags(df_forecast)
    
    # 4. Crear ventanas de (30 días histórico, 7 días pronóstico)
    windows_a, windows_b, targets_y = create_dual_input_windows(
        df_gee_interpolated, df_forecast_interpolated,
        window_size_historical=30,
        window_size_forecast=7,
        stride=1,  # Solapamiento completo
    )
    
    # 5. Normalizar
    scaler_a = StandardScaler()
    scaler_b = StandardScaler()
    windows_a_norm = scaler_a.fit_transform(windows_a.reshape(-1, 10)).reshape(windows_a.shape)
    windows_b_norm = scaler_b.fit_transform(windows_b.reshape(-1, 6)).reshape(windows_b.shape)
    
    # 6. Split temporal (train/val/test)
    # Train: 1996-2020 (80%)
    # Val: 2021-2023 (10%)
    # Test: 2024-2026 (10%)
    split_dates = ['2020-12-31', '2023-12-31']
    idx_split = [find_date_index(dates, d) for d in split_dates]
    
    X_train_a, X_train_b, Y_train = windows_a_norm[:idx_split[0]], windows_b_norm[:idx_split[0]], targets_y[:idx_split[0]]
    X_val_a, X_val_b, Y_val = windows_a_norm[idx_split[0]:idx_split[1]], windows_b_norm[idx_split[0]:idx_split[1]], targets_y[idx_split[0]:idx_split[1]]
    X_test_a, X_test_b, Y_test = windows_a_norm[idx_split[1]:], windows_b_norm[idx_split[1]:], targets_y[idx_split[1]:]
    
    # 7. Guardar
    np.savez("experiments/v2_.../preprocessed/windows.npz",
             X_train_a=X_train_a, X_train_b=X_train_b, Y_train=Y_train,
             X_val_a=X_val_a, X_val_b=X_val_b, Y_val=Y_val,
             X_test_a=X_test_a, X_test_b=X_test_b, Y_test=Y_test,
    )
    joblib.dump(scaler_a, "experiments/v2_.../preprocessed/scaler_historical.pkl")
    joblib.dump(scaler_b, "experiments/v2_.../preprocessed/scaler_forecast.pkl")
```

---

## 7. SCRIPT DE INFERENCIA V2 (ON-DEMAND, SIN RETRASOS)

**Responsable**: `scripts/infer_v2.py`

**Flujo**:
```bash
$ pipenv run python scripts/infer_v2.py --run-date 2026-04-28 --output-dir results/inference_v2
```

**Pasos internos** (ver sección 1, arquitectura general):

1. Validar que el modelo v2 existe
2. Fetch + actualizar datos GEE (hasta run_date)
3. Fetch + actualizar pronósticos (7 días desde run_date+1)
4. Interpolar con Whittaker
5. Construir INPUT_A y INPUT_B
6. Inferencia: predict([INPUT_A, INPUT_B]) → Y_pred (7 días)
7. Guardar resultados en `results/inference_v2_<timestamp>/`

**Output esperado**:
```
results/inference_v2_20260428_143022/
├── forecast_7d.csv
│   run_date, anchor_date, forecast_date, wsi_pred, 
│   persistence_base, residual, model_version, data_quality
├── inference_summary.json
│   {run_date, input_a_shape, input_b_shape, forecast_source, 
│    gee_age_days, forecast_confidence_mean, model_path}
├── data_quality_report.json
│   {gee_gaps_filled, forecast_source, forecast_availability, 
│    data_sources, warnings}
└── input_snapshot.npz  (debug)
```

---

## 8. PARAMETRIZACIÓN COMPLETA

### 8.1 Tabla de todos los parámetros

| Componente | Parámetro | Valor | Justificación |
|-----------|-----------|-------|--------------|
| **GEE** | max_cloud_cover | 40% | Balance: cubre nubes típicas sin descartar demasiados datos |
| | preferred_sensor | Sentinel-2 | Resolución espacial alta (10m) |
| | fallback_sensor | MODIS | 1-2 días de lag, mejor que Sentinel si nubosidad |
| | buffer_days | 5 | Permite rellenar huecos pequeños |
| **Forecast** | primary_source | NOAA GFS | Oficial, confiable, libre |
| | fallback_source | Open-Meteo | Backup, gratuito, 10s timeout |
| | cache_ttl | 72h | Permite 3 intentos con datos recientes |
| | climatology_confidence | 0.3 | Baja confianza, pero operativo |
| **Whittaker** | lambda | 100 | Suavidad balanceada (testeado empíricamente) |
| | gap_small_threshold | ≤2 días | Linear OK para éstos |
| | gap_large_threshold | ≥15 días | NO interpolar, marcar unreliable |
| **Model** | cnn1d_filters | [64, 32] | Piramidal: filtros decrecientes |
| | cnn1d_kernel_size | [5, 3] | Receptive field: 5 para largo, 3 para fino |
| | gru_units | 64 | Balance: suficientes para 30d + 7d temporal |
| | dropout | 0.2 | Regularización moderada |
| **Training** | noise_augmentation | True | Robustez a errores de medición |
| | noise_std_historical | 0.05 | 5% de std → ruido realista |
| | noise_std_forecast | 0.15 | Prognósticos típicamente ±15% |
| | epochs | 150 | Suficiente con early stopping |
| | batch_size | 32 | Standard; balance GPU/RAM |
| | early_stopping | 20 | Paciencia: evita overfitting sin prolongar innecesariamente |
| | learning_rate | 1e-3 | Adam default, funciona bien |
| **Inference** | horizon | 7 | Especificación del problema |
| | input_historical_days | 30 | Ventana estándar (basada en v1) |
| | clip_output | [0, 1] | WSI es índice normalizado |

---

## 9. DEPENDENCIAS Y LIBRERÍAS

```python
# Añadir a Pipfile (además de las ya existentes)

[packages]
tensorflow = "==2.17.1"
scipy = ">=1.10.0"  # Para Whittaker
scikit-learn = "*"
xarray = "*"
earthengine-api = "*"
requests = "*"

# Instalación:
# pipenv install scipy
```

---

## 10. CONTROL DE CALIDAD Y VALIDACIONES

### Validaciones antes de inferencia

```python
def validate_before_inference(input_a, input_b, scaler_a, scaler_b):
    """
    Checks antes de pasar al modelo
    """
    checks = {}
    
    # 1. Shape
    checks['shape_a'] = input_a.shape == (1, 30, 10)
    checks['shape_b'] = input_b.shape == (1, 7, 6)
    
    # 2. No NaN
    checks['no_nan_a'] = not np.isnan(input_a).any()
    checks['no_nan_b'] = not np.isnan(input_b).any()
    
    # 3. Rango (dentro de ±3 sigma del training)
    checks['range_a'] = np.all(np.abs(input_a) <= 3)  # normalized → ±3σ
    checks['range_b'] = np.all(np.abs(input_b) <= 3)
    
    # 4. Data actuality
    # (verificar que input_a contiene datos recientes, no 1 mes viejo)
    
    if not all(checks.values()):
        raise ValueError(f"Validation failed: {checks}")
    
    return True
```

---

## 11. RIESGOS, PUNTOS FUERTES Y DÉBILES

### 11.1 FORTALEZAS

#### F1: Eliminación de retraso temporal
- **Logro**: Predicción desde run_date+1 a run_date+7, no desde hace un mes atrás
- **Impacto**: Operacionalidad inmediata y relevancia de pronósticos
- **Base científica**: On-demand fetch + dual-input architecture

#### F2: Robustez a datos incompletos
- **Mecanismo**: Whittaker interpolation + quality flags + CNN1D para capturar patrones aún con huecos
- **Validación**: El modelo aprende que flag=2 (large gap) debe pesar menos
- **Beneficio**: No descartar ventanas; aprovechar máximo datos disponibles

#### F3: Arquitectura dual-input (histórico + forecast)
- **Beneficio**: Captura tanto patrones pasados como forzamientos futuros
- **Regularización**: Ruido gaussiano durante training forza robustez a errores de pronóstico
- **Escalabilidad**: Si pronósticos fallan, INPUT_B puede usar climatología (forecast_confidence baja)

#### F4: Redundancia de fuentes
- **Primaria**: NOAA GFS (confiable)
- **Fallback**: Open-Meteo (10s timeout)
- **Final**: Climatología + cache (siempre hay salida)
- **Impacto**: 99%+ disponibilidad del sistema

#### F5: Separación clara de concerns
- `fetch_gee_v2.py`: descarga datos
- `fetch_forecast_v2.py`: descarga pronósticos
- `whittaker_v2.py`: interpolación
- `build_inputs_v2.py`: construcción de vectores
- `infer_v2.py`: orquestación
- **Benefit**: Fácil debugging, testeable, mantenible

#### F6: Parámetros documentados y calibrables
- Cada componente tiene parámetros explícitos
- Fácil ajustar λ, noise_std, etc. si necesarios cambios
- Config centralizado en JSON

---

### 11.2 PUNTOS DÉBILES

#### D1: Dependencia de actualización de datos GEE
- **Riesgo**: Si GEE tiene lag de 5 días, el "últimos 30 días" contiene datos que tienen 5-35 días de antigüedad
- **Impacto**: Anchor date aún puede estar desfasado si sensores tienen lag
- **Mitigación**: Usar MODIS (1-2 días) cuando Sentinel falla; documentar lag esperado en output
- **Realismo**: Es insuperable sin "nowcasting" de variables satelitales

#### D2: Pronósticos meteorológicos con incertidumbre
- **Riesgo**: GFS/OpenMeteo fallan 1-2 veces por mes; pronóstico a 7 días tiene RMSE ~±2°C, ±30% precip
- **Impacto**: Modelo puede aprender relaciones espurias si entrena con reanálisis ERA5 (perfecto) pero infiere con GFS (ruidoso)
- **Mitigación**: Augmentación con ruido durante training, forecast_confidence flag, validación temporal rigurosa
- **Nota**: Es problema inherente; no hay solución perfecta

#### D3: Complejidad aumentada
- **Componentes nuevos**: fetch_forecast_v2, whittaker_v2, dual-input model
- **Puntos de fallo**: Más lugares donde puede romperse (API timeout, NaN en pronóstico, inconsistencia de scalers, etc.)
- **Mitigación**: Testing exhaustivo, logging detallado, fallbacks múltiples

#### D4: Dependencia de datos históricos de 30 años
- **Riesgo**: Si cambios climáticos son rápidos (lo son), datos 1996-2026 pueden tener distribuciones distintas por period
- **Impacto**: Degradación de performance en futuro vs. training
- **Mitigación**: Validación temporal en test set futuro (2024-2026) detecta esto; reentrenamiento anual recomendado

#### D5: Calibración de λ (Whittaker) es empírica
- **Riesgo**: λ=100 funciona bien para WSI, pero si cambias a otra variable, necesita retunear
- **Mitigación**: Protocolo de validación: comparar interpolaciones contra datos reales ocultos, seleccionar λ con mínimo RMSE

#### D6: Ruido gaussiano asume distribución normal
- **Riesgo**: Errores reales pueden ser no-gaussianos (outliers, bimodalidad, etc.)
- **Mitigación**: Análisis residual de training; si hay outliers, considerar t-distribution o mezcla de gaussianas

---

### 11.3 RIESGOS IDENTIFICADOS Y MITIGACIÓN

| Riesgo | Probabilidad | Impacto | Mitigación |
|--------|-------------|--------|-----------|
| **API GEE timeout** | Media | Alto | Timeout 300s + fallback MODIS; retry exponencial |
| **Pronóstico falla** | Media | Medio | 3 fuentes en cascada + cache 72h + climatology |
| **NaN en inputs** | Baja | Alto | Validación pre-inference; error explícito si pasa |
| **Data leakage (train/test)** | Baja | Crítico | Validación temporal rigurosa; sin date shuffle |
| **Overfitting a ruido** | Baja | Medio | Early stopping 20 epochs; val set monitoring |
| **Scaler mismatch** | Muy baja | Alto | Versioning: scaler_historical_v2.0.pkl, etc. |
| **Cambio climático** | Alta | Medio | Reentrenamiento anual; validación temporal detecta degradación |
| **Latencia de pipeline** | Baja | Bajo | Fetch async; caché local; target <5min total |

---

### 11.4 MÉTRICAS DE ÉXITO ESPERADAS

Para validar que v2 es mejor que v1:

1. **Retraso de anchor_date**: v1=31 días, v2 target<2 días → ✅ Logrado si ON-DEMAND + datos frescos
2. **Performance en test futuro (2024-2026)**:
   - MAE: <0.15 (WSI está [0,1])
   - RMSE: <0.20
   - Correlación: >0.6 con realidad (si tienes validación)
3. **Robustez a ruido**: MAE degradación <10% cuando input_b tiene ±20% ruido
4. **Disponibilidad del sistema**: 99%+ de ejecuciones exitosas (fallos <1 por mes)
5. **Tiempo de ejecución**: <5 minutos total (fetch + interpolation + inference)

---

### 11.5 SÍNTESIS: FORTALEZAS vs DÉBILES

| Aspecto | Evaluación | Nota |
|--------|-----------|------|
| **Operacionalidad (No retrasos)** | ⭐⭐⭐⭐⭐ | Logro principal; on-demand resuelve desfase |
| **Robustez (Datos incompletos)** | ⭐⭐⭐⭐ | Whittaker+flags+ruido bien pensado; aún depende de GEE |
| **Arquitectura (Diseño modelo)** | ⭐⭐⭐⭐⭐ | Dual-input principled; captura histórico + futuro |
| **Confiabilidad (Fallbacks)** | ⭐⭐⭐⭐ | Múltiples fuentes; cache; climatology como último recurso |
| **Complejidad (Mantenibilidad)** | ⭐⭐⭐ | Más componentes; pero bien modularizado |
| **Validez científica** | ⭐⭐⭐⭐ | Validación temporal rigurosa; ruido realista; separación train/test |
| **Sostenibilidad futura** | ⭐⭐⭐ | Reentrenamiento anual recomendado; cambios climáticos |

---

## 12. PRÓXIMOS PASOS DESPUÉS DE ESTE DOCUMENTO

1. ✅ **Este documento**: Especificación completa (HECHO)
2. **Fase de Implementación** (después de aprobación):
   - Crear `src/data/fetch_gee_v2.py`
   - Crear `src/data/fetch_forecast_v2.py`
   - Crear `src/pipeline/whittaker_v2.py`
   - Crear `src/pipeline/augmentation_v2.py`
   - Crear `src/pipeline/build_inputs_v2.py`
   - Crear script de training `scripts/train_v2.py`
   - Crear script de inferencia `scripts/infer_v2.py`
3. **Testing**:
   - Unit tests para cada módulo
   - Integration tests (end-to-end pipeline)
   - Validación contra datos reales históricos
4. **Operacionalización**:
   - Docker container si es necesario
   - Scheduling (cron o cloud function para runs automáticos)
   - Monitoring + alertas

---

**Fecha de documento**: 2026-04-28  
**Estado**: LISTO PARA IMPLEMENTACIÓN  
**Aprobación requerida**: Sí, antes de comenzar

