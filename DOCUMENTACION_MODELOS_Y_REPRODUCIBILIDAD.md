# Documentación Técnica de Modelos y Plan de Reproducibilidad

**Proyecto:** Water Stress Index (WSI) - Predicción Temporal con Deep Learning  
**Fecha:** Mayo 2026  
**Estado:** Modelos en producción (V1 como baseline, V2 experimental)

---

## Tabla de contenidos

1. [Introducción](#introducción)
2. [Modelo V1 - Arquitectura y Funcionamiento](#modelo-v1--arquitectura-y-funcionamiento)
3. [Modelo V2 - Arquitectura Dual-Input](#modelo-v2--arquitectura-dual-input)
4. [Comparación Objetiva de Modelos](#comparación-objetiva-de-modelos)
5. [Requerimientos de Software y Datos](#requerimientos-de-software-y-datos)
6. [Plan Reproducible: Instalación y Ejecución](#plan-reproducible-instalación-y-ejecución)
7. [Procedimientos de Validación y Testing](#procedimientos-de-validación-y-testing)
8. [Despliegue y Operacionalización](#despliegue-y-operacionalización)
9. [Buenas Prácticas y Lecciones Aprendidas](#buenas-prácticas-y-lecciones-aprendidas)
10. [Troubleshooting y Preguntas Frecuentes](#troubleshooting-y-preguntas-frecuentes)

---

## Introducción

Este documento proporciona una descripción técnica exhaustiva de dos modelos de aprendizaje profundo desarrollados para la predicción de Water Stress Index (WSI) en horizontes de 7 días, utilizando observaciones satelitales (Sentinel-2) y datos climáticos (CHIRPS, con fallback a IMERG/ERA5).

**Propósito operativo:** ambos modelos están diseñados para ejecutarse en tiempo real, descargando datos actualizados de Google Earth Engine (GEE) y produciendo pronósticos diarios con metadatos de confianza y trazabilidad de fuentes.

**Decisión de producción:** el Modelo V1 (single-branch residual) es el baseline de producción actual por su estabilidad y menor complejidad operativa. El Modelo V2 (dual-input) permanece como rama experimental debido a su mayor sensibilidad a sincronización de fuentes.

---

## Modelo V1 – Arquitectura y Funcionamiento

### 2.1 Visión general

El Modelo V1 es una arquitectura residual híbrida que combina capas convolucionales 1D y capas GRU (Gated Recurrent Unit) para procesar series temporales multivariadas y predecir residuos sobre una línea base de persistencia.

**Entrada:** Una ventana temporal de 30 días consecutivos, con 9 variables (8 índices espectrales + precipitación).  
**Salida:** Vector de residuos de 7 elementos (1 por día de pronóstico), que se suman a la persistencia para obtener el WSI final.  
**Rango de pronóstico:** 7 días hacia adelante desde el último día de datos disponible.

### 2.2 Flujo de datos y preprocesamiento

#### 2.2.1 Adquisición de datos

El motor de inferencia en tiempo real `src/inference/v1_realtime_inference.py` ejecuta los siguientes pasos secuencialmente:

1. **Carga del dataset histórico:** se lee el archivo `experiments/v1_0_20260423_limit7/preprocessed/dataset_standardized.csv` que contiene:
   - Columna `date`: fecha en formato YYYY-MM-DD
   - Columna `WSI`: Water Stress Index observado (target histórico)
   - 9 columnas de features ya escaladas en entrenamiento

2. **Descarga de GEE:** mediante `src/data/fetch_gee_v2.py`:
   - Se obtienen imágenes Sentinel-2 (RGB, NIR, SWIR) filtradas por cobertura de nubes < 40%
   - Se calculan 8 índices espectrales: NDVI, GNDVI, EVI, SAVI, NDMI, MSI, NDWI_McFeeters, NBR
   - Se obtiene precipitación diaria CHIRPS (o fallback IMERG V07 / ERA5)
   - Ventana temporal: desde 35 días atrás hasta la fecha de ejecución

3. **Fusión de datos:** se combinan observaciones históricas con datos GEE recientes:
   - Se utiliza `combine_first()` para que datos GEE más recientes sobrescriban histórico
   - Se normaliza a una fila por fecha (agregando con media si hubiera múltiples observaciones)

#### 2.2.2 Interpolación y tratamiento de huecos

Antes de construir la ventana de 30 días, se aplican dos estrategias secuenciales:

**Whittaker Smoothing (huecos internos ≤ 14 días):**

```
Minimiza: ||W(y - z)||^2 + lambda * ||D2 z||^2
donde:
  y = serie observada con NaNs
  z = serie suavizada
  W = matriz de pesos (1.0 para observaciones, 0.15 para NaNs)
  D2 = operador de diferencia 2ª (penaliza no-suavidad)
  lambda = 100.0 (default)
```

- Se detectan grupos de NaNs consecutivos
- Si el grupo > 14 días, se marca como "hueco grande" y no se interpola
- Si el grupo ≤ 14 días, se aplica Whittaker sparse optimization (scipy)
- Al finalizar, se restauran huecos grandes como NaN

**Extrapolación del borde derecho:**

Si la serie termina con NaNs (tramo final sin observación):

- Si trailing gap ≤ 14 días: se usa modelo local Kalman-like (nivel + tendencia) sobre últimas observaciones recientes
- Si 14 < trailing gap ≤ 35 días: se aplica extrapolación agresiva (ajuste OLS de recta y proyección hacia adelante)
- Si trailing gap > 35 días: se mantiene como NaN y se notifica baja confianza

#### 2.2.3 Escalado StandardScaler

Se aplica transformación:

```
X_scaled = (X - mean) / scale
```

usando estadísticas guardadas en `experiments/v1_0_20260423_limit7/preprocessed/scaler_stats.json`:

```json
{
  "NDVI": {"mean": 0.456, "scale": 0.123},
  "GNDVI": {"mean": 0.412, "scale": 0.098},
  ...
  "precipitation_mm": {"mean": 5.3, "scale": 8.7}
}
```

**Nota crítica:** estas estadísticas fueron calculadas durante entrenamiento sobre el dataset histórico; reusar exactamente los mismos valores garantiza que el modelo vea distribuciones coherentes en inferencia.

### 2.3 Construcción de la ventana temporal

#### 2.3.1 Búsqueda de 30 días consecutivos válidos

El motor busca de atrás hacia adelante desde la fecha de ejecución:

1. Intenta construir una ventana de 30 días que termine en `run_date - 1` (ayer)
2. Si hay NaN en esa ventana, retrocede 1 día y reintenta
3. Continúa hasta encontrar una ventana válida o agotar búsqueda (60 días hacia atrás)
4. Si no encuentra ventana, genera error y detiene la ejecución

**Validación de continuidad temporal:** se verifica que las fechas sean consecutivas (diferencias de 1 día).

#### 2.3.2 Determinación de persistencia (WSI de anclaje)

Para la última fecha de la ventana válida, se busca el WSI histórico más reciente no nulo:

```python
hist_valid_wsi = hist_df["WSI"].dropna()
if len(hist_valid_wsi) > 0:
    persistence_wsi = hist_valid_wsi.iloc[-1]
else:
    persistence_wsi = 0.412  # fallback (climatología)
```

La persistencia es la línea base: el pronóstico final es `persistencia + residuals`.

### 2.4 Arquitectura de red neuronal

**Capas:**

```
Input (batch_size=1, time_steps=30, features=9)
  ↓
Conv1D(filters=64, kernel_size=3, activation='relu', padding='same')
  ↓
Conv1D(filters=128, kernel_size=3, activation='relu', padding='same')
  ↓
GRU(units=64, return_sequences=True, activation='relu')
  ↓
GRU(units=32, activation='relu')
  ↓
Dense(16, activation='relu')
  ↓
Dense(7)  ← 7 residuals de 7 días
```

**Función de pérdida en entrenamiento:** Mean Absolute Error (MAE)  
**Optimizador:** Adam  
**Recortes en predicción:** `np.clip(persistence + residuals, 0.0, 1.0)` para garantizar WSI ∈ [0,1]

### 2.5 Salida y metadatos

El pronóstico se encapsula en un objeto `ForecastResult` y se serializa a JSON:

```json
{
  "execution_date": "2026-05-04",
  "execution_timestamp": "2026-05-04T12:38:27.723238",
  "forecast_dates": ["2026-05-04", "2026-05-05", ..., "2026-05-10"],
  "wsi_forecast": [0.585, 0.565, ..., 0.587],
  "wsi_persistence": 0.587,
  "model_residuals": [-0.002, -0.023, ..., -0.001],
  "last_valid_date": "2026-05-03",
  "days_since_last_data": 37,
  "confidence": "LOW",
  "data_quality": "Datos antiguos (37 días atrás)",
  "precip_source": "CHIRPS",
  "gee_download_status": "success"
}
```

**Campos clave:**

- `forecast_dates`: fechas para las que se predice WSI (comienzan al día siguiente de `last_valid_date`)
- `wsi_forecast`: predicciones acotadas a [0,1]
- `confidence`: HIGH/MEDIUM/MEDIUM-LOW/LOW según antigüedad de datos y si se aplicó relleno
- `data_quality`: descripción legible de la calidad y si se usó extrapolación
- `precip_source`: "CHIRPS", "IMERG_V07" o "ERA5_DAILY" para auditoría
- `gee_download_status`: "success" o "failed_using_historical"

---

## Modelo V2 – Arquitectura Dual-Input

### 3.1 Visión general

El Modelo V2 extiende V1 con una rama dual que permite integrar un segundo conjunto de entradas (por ejemplo, pronósticos climáticos externos, variables auxiliares, o bandas espectrales adicionales).

**Entrada:** 
- Rama 1 (histórico S2 + precip): ventana de 30 días, 9 features (como V1)
- Rama 2 (entradas auxiliares/forecast): ventana de 30 días, M features adicionales

**Salida:** Residuos de 7 días (igual que V1)

### 3.2 Arquitectura detallada

```
Rama 1 Input (1, 30, 9)           Rama 2 Input (1, 30, M)
  ↓                                   ↓
Conv1D + GRU (32 units)          Conv1D + GRU (32 units)
  ↓                                   ↓
Dense(64)                         Dense(64)
  ↓                                   ↓
   ←────────── Concatenate ─────────→
          (batch, 128)
            ↓
        Dense(64, relu)
            ↓
        Dense(32, relu)
            ↓
        Dense(7)  ← residuals
```

### 3.3 Preprocesamiento V2-específico

**Problema crítico en V2:** ambas ramas deben estar escaladas según sus propios `scaler_stats`, ya que es posible que Rama 1 tenga distribuciones distintas a Rama 2.

- Se requieren dos archivos `scaler_stats_{rama1, rama2}.json` con estadísticas independientes
- El pipeline de preparación en `src/pipeline/build_inputs_v2.py` debe garantizar:
  - Sincronización temporal entre ramas (mismas fechas, misma longitud de ventana)
  - Escalado correcto de cada rama según su scaler
  - Validación de que no hay desalineamientos

### 3.4 Desafíos operacionales de V2

1. **Dependencia de dual ingestión:** si Rama 2 falla en actualización, toda la predicción no se puede generar. V1 no tiene este problema.

2. **Sensibilidad a scalers:** cualquier cambio en distribuciones de Rama 2 requiere reentrenamiento de V2. V1 es más robusto a cambios marginales en distribuciones.

3. **Complejidad de reproducibilidad:** requiere mantener artefactos adicionales:
   - `model_v2.keras`
   - `scaler_stats_rama1.json`, `scaler_stats_rama2.json`
   - Metadata de cómo se preparó Rama 2 (fuente, frecuencia, transformaciones)

### 3.5 Casos de uso donde V2 podría ser superior

- **Disponibilidad de pronósticos meteorológicos:** si se integra pronóstico de temperatura/humedad de corto plazo en Rama 2, V2 podría mejorar ante cambios climáticos abruptos.
- **Multimodalidad de datos:** si se agregan bandas espectrales alternativas (SAR, Thermal) en Rama 2.
- **Transfer learning:** V2 permite finetune de Rama 1 (fija) + entrenamiento de Rama 2 (nueva).

---

## Comparación Objetiva de Modelos

### 4.1 Tabla comparativa

| Aspecto | V1 (Residual Simple) | V2 (Dual-Input) |
|---|---|---|
| **Complejidad de entrada** | 1 rama (30d × 9feat) | 2 ramas (30d × 9feat + 30d × Mfeat) |
| **# parámetros (estimado)** | ~85k | ~200k |
| **Superficie de fallo (scalers)** | 1 `scaler_stats.json` | 2 `scaler_stats_*.json` |
| **Latencia inferencia (CPU)** | ~0.5s | ~1.2s |
| **Disponibilidad datos** | Depende S2 + CHIRPS | Depende S2 + CHIRPS + Rama2 |
| **Robustez ante cambios distribucion** | Alta (menos features sensibles) | Media-Baja (2 ramas = 2x puntos críticos) |
| **Facilidad reproducibilidad** | Alta | Media |
| **Mantenimiento operacional** | Bajo | Medio-Alto |

### 4.2 Análisis de decisión

**V1 como baseline de producción:**

- Estabilidad probada en despliegue en tiempo real
- Menor riesgo de fallos por desalineamiento de fuentes
- Overhead operacional mínimo
- Suficiente precisión para casos de uso con datos observacionales limpios

**V2 para exploración / mejora futura:**

- Justifica inversión si fuentes adicionales (pronósticos, datos multiespectrales) están disponibles y son confiables
- Permite experimentación con arquitecturas más complejas sin afectar V1 en producción
- Caso de estudio para análisis de importancia de features (ablation studies)

---

## Requerimientos de Software y Datos

### 5.1 Requisitos del sistema

**Hardware mínimo:**

```
CPU: x86-64 con instrucciones AVX2 (para TensorFlow optimizado)
RAM: 4 GB (local inference), 16 GB+ (entrenamiento)
GPU: Opcional (NVIDIA con CUDA 11.8+ si se reentrena)
Almacenamiento: 5 GB (modelos + datasets + cache)
Red: conexión a internet (GEE, acceso a APIs)
```

**Sistema operativo:**

- Linux (Ubuntu 20.04 LTS+) - recomendado
- Windows 10/11 con WSL2 - soportado
- macOS 11+ - soportado (sin GPU NVIDIA)

**Software base:**

- Python 3.8 a 3.12 (se usó 3.12 en desarrollo)
- `pip` y `pipenv` para gestión de dependencias

### 5.2 Dependencias Python (core)

```
tensorflow>=2.13.0,<3.0.0
numpy>=1.21.0
pandas>=1.3.0
scipy>=1.7.0
scikit-learn>=1.0.0
google-earth-engine>=0.1.313
google-auth-oauthlib
google-auth-httplib2
google-api-python-client
requests>=2.25.0
Pillow>=8.0.0  (para imágenes si es necesario)
```

**Dependencias opcionales:**

```
rasterio>=1.2.0        (si descargas CHIRPS fuera de GEE)
rioxarray>=0.11.0      (procesamiento de rasters con xarray)
xarray>=0.19.0
matplotlib>=3.3.0      (visualización)
jupyter>=1.0.0         (notebooks)
```

### 5.3 Estructura de directorios requerida

```
water-stress/
├── data/
│   └── raw/
│       └── aoi.geojson                         ← Polygon del área de interés
├── experiments/
│   ├── v1_0_20260423_limit7/
│   │   └── preprocessed/
│   │       ├── dataset_standardized.csv        ← Dataset histórico
│   │       └── scaler_stats.json               ← Estadísticas de escalado
│   ├── v1_0_20260424_training_final/
│   │   └── train_20260424_180213/
│   │       └── hybrid_residual_main/
│   │           └── cnn1d_gru_residual.keras   ← Modelo V1
│   └── v2_0/
│       ├── preprocessed/
│       │   └── scaler_stats*.json              ← Scalers V2
│       └── model_v2.keras                      ← Modelo V2 (si existe)
├── secret/
│   └── water-stress-476720-ee67450e54ad.json  ← GEE Service Account
├── src/
│   ├── inference/
│   │   └── v1_realtime_inference.py            ← Motor de inferencia
│   ├── data/
│   │   ├── fetch_gee_v2.py
│   │   ├── fetch_gee.py
│   │   ├── climate.py
│   │   ├── timeseries.py
│   │   └── forecast.py
│   └── pipeline/
│       ├── preprocess.py
│       └── build_inputs_v2.py
├── results/
│   └── forecast_v1_latest.json                 ← Salida más reciente
├── Pipfile                                     ← Dependencias pipenv
├── README.md
└── DOCUMENTACION_MODELOS_Y_REPRODUCIBILIDAD.md ← Este archivo
```

### 5.4 Credenciales y autenticación GEE

**Pasos para obtener Service Account:**

1. Accede a [Google Cloud Console](https://console.cloud.google.com/)
2. Crea un proyecto nuevo (ej. `water-stress-476720`)
3. Habilita API:
   - Earth Engine API
   - Google Drive API (si descargas rasters)
4. Crea Service Account: IAM → Service Accounts → Create
5. Genera JSON key y descargalo como `secret/water-stress-476720-ee67450e54ad.json`
6. En Earth Engine console, registra el email del service account para acceso

**Registro en Earth Engine:**

```bash
earthengine authenticate
# En GEE console: https://code.earthengine.google.com/
# Register service account email (ej. water-stress-476720@appspot.gserviceaccount.com)
```

### 5.5 Artefactos de datos críticos

**dataset_standardized.csv** (histórico preprocesado):

- 2279 filas (días desde inicio de series)
- Columnas: `date`, `WSI`, `NDVI`, `GNDVI`, `EVI`, `SAVI`, `NDMI`, `MSI`, `NDWI_McFeeters`, `NBR`, `precipitation_mm`
- Valores ya escalados (media=0, std=1 aproximado)
- Última fila: 2026-03-28

**scaler_stats.json** (estadísticas de escalado):

```json
{
  "NDVI": {
    "mean": 0.45621,
    "scale": 0.12384,
    "var": 0.01534,
    "count": 2279
  },
  ...
  "precipitation_mm": {
    "mean": 5.302,
    "scale": 8.712,
    "var": 75.899,
    "count": 2279
  }
}
```

---

## Plan Reproducible: Instalación y Ejecución

### 6.1 Paso 0: Prerrequisitos del entorno

**En Windows (PowerShell como Administrador):**

```powershell
# Verificar Python
python --version
# Debe ser 3.8+

# Instalar pipenv si no lo tienes
pip install pipenv

# Navegar al directorio del proyecto
cd "D:\Neilser\Tesis de Diploma\water-stress"
```

**En Linux/macOS (bash/zsh):**

```bash
# Verificar Python
python3 --version

# Instalar pipenv
pip3 install pipenv

cd ~/projects/water-stress
```

### 6.2 Paso 1: Crear y activar entorno virtual

**Con pipenv (recomendado):**

```bash
# Crear entorno con Python 3.12
pipenv --python 3.12

# Instalar dependencias desde Pipfile
pipenv install --dev

# Activar shell
pipenv shell
```

**Alternativa con venv:**

```bash
# Crear venv
python -m venv venv

# Activar (Windows)
venv\Scripts\activate

# Activar (Linux/macOS)
source venv/bin/activate

# Instalar dependencias
pip install -r requirements.txt
```

### 6.3 Paso 2: Configurar credenciales GEE

**Opción A: Variable de entorno global**

```bash
# Windows (PowerShell)
$env:GOOGLE_APPLICATION_CREDENTIALS="D:\Neilser\Tesis de Diploma\water-stress\secret\water-stress-476720-ee67450e54ad.json"

# Linux/macOS
export GOOGLE_APPLICATION_CREDENTIALS="/home/user/projects/water-stress/secret/water-stress-476720-ee67450e54ad.json"
```

**Opción B: Hardcoded en script (no recomendado para producción)**

```python
# En src/inference/v1_realtime_inference.py, línea ~X:
os.environ['GOOGLE_APPLICATION_CREDENTIALS'] = 'secret/water-stress-476720-ee67450e54ad.json'
```

### 6.4 Paso 3: Verificar estructura de directorios

```bash
# Listar archivos críticos
ls -la experiments/v1_0_20260424_training_final/train_20260424_180213/hybrid_residual_main/
# Debe existir: cnn1d_gru_residual.keras

ls -la experiments/v1_0_20260423_limit7/preprocessed/
# Debe existir: dataset_standardized.csv, scaler_stats.json

ls -la data/raw/
# Debe existir: aoi.geojson

ls -la secret/
# Debe existir: water-stress-476720-ee67450e54ad.json
```

### 6.5 Paso 4: Ejecución de inferencia (prueba rápida)

```bash
# Activar entorno si no está activo
pipenv shell

# Ejecutar inferencia
python src/inference/v1_realtime_inference.py
```

**Salida esperada:**

```
2026-05-04 12:38:09,232 - __main__ - INFO - Modelo cargado: D:\...\cnn1d_gru_residual.keras
2026-05-04 12:38:09,232 - __main__ - INFO - Scalers cargados: ['NDVI', 'GNDVI', ...]
2026-05-04 12:38:09,232 - __main__ - INFO - ======================================================================
2026-05-04 12:38:09,232 - __main__ - INFO - Iniciando predicción V1 en tiempo real para: 2026-05-04
...
2026-05-04 12:38:27,723 - __main__ - INFO - Pronóstico guardado en: D:\...\results\forecast_v1_latest.json

✓ Resultado guardado en: D:\...\results\forecast_v1_latest.json
```

### 6.6 Paso 5: Verificar salida JSON

```bash
# Visualizar resultado
cat results/forecast_v1_latest.json | jq .

# Campos a verificar:
# - "wsi_forecast": debe contener 7 valores numéricos en [0, 1]
# - "confidence": "LOW", "MEDIUM-LOW", "MEDIUM", o "HIGH"
# - "precip_source": "CHIRPS" o alternativa
# - "gee_download_status": "success"
```

---

## Procedimientos de Validación y Testing

### 7.1 Test 1: Validación de archivos de entrada

```python
# test_inputs.py
import pandas as pd
import json
from pathlib import Path

# Verificar dataset histórico
df = pd.read_csv("experiments/v1_0_20260423_limit7/preprocessed/dataset_standardized.csv")
assert df.shape[0] == 2279, f"Dataset debe tener 2279 filas, tiene {df.shape[0]}"
assert "WSI" in df.columns, "Dataset debe tener columna WSI"
print(f"✓ Dataset: {df.shape[0]} filas, última fecha: {df['date'].max()}")

# Verificar scaler_stats
with open("experiments/v1_0_20260423_limit7/preprocessed/scaler_stats.json") as f:
    scaler_stats = json.load(f)
required_features = ['NDVI', 'GNDVI', 'EVI', 'SAVI', 'NDMI', 'MSI', 'NDWI_McFeeters', 'NBR', 'precipitation_mm']
for feat in required_features:
    assert feat in scaler_stats, f"Falta feature {feat} en scaler_stats"
    assert "mean" in scaler_stats[feat] and "scale" in scaler_stats[feat]
print(f"✓ Scaler stats válido para {len(required_features)} features")

# Verificar modelo
import tensorflow as tf
model = tf.keras.models.load_model("experiments/v1_0_20260424_training_final/train_20260424_180213/hybrid_residual_main/cnn1d_gru_residual.keras", compile=False)
print(f"✓ Modelo cargado: input shape {model.input_shape}, output shape {model.output_shape}")
assert model.output_shape[-1] == 7, "Modelo debe producir 7 residuals"

# Verificar AOI
import geopandas as gpd
# gdf = gpd.read_file("data/raw/aoi.geojson")
# print(f"✓ AOI: {len(gdf)} feature(s)")
```

### 7.2 Test 2: Prueba end-to-end con mock (sin GEE)

```python
# test_e2e_mock.py
import numpy as np
import pandas as pd
from src.inference.v1_realtime_inference import (
    _whittaker_interpolate,
    _fill_trailing_gap_with_kalman,
    _aggressive_trailing_fill
)

# Test Whittaker
values = np.array([1.0, 2.0, np.nan, np.nan, np.nan, 5.0])
filled, large_gaps = _whittaker_interpolate(values, max_gap_days=2)
assert not np.isnan(filled[1]) and not np.isnan(filled[2]), "Whittaker debe rellenar gap pequeño"
assert np.isnan(filled[3]), "Whittaker debe dejar NaN en gap grande"
print("✓ Whittaker interpolate working")

# Test Kalman trailing fill
values = np.array([1.0, 1.5, 2.0, 2.5, 3.0, np.nan, np.nan, np.nan])
filled, gap_len = _fill_trailing_gap_with_kalman(values, max_gap_days=5)
assert gap_len == 3, f"Gap debe ser 3, detectado {gap_len}"
assert not np.isnan(filled[-1]), "Kalman debe rellenar trailing gap corto"
print("✓ Kalman fill working")

# Test aggressive fill
values = np.array([1.0, 1.5, 2.0, 2.5] + [np.nan]*20)
filled, gap_len = _aggressive_trailing_fill(values, ceiling_days=25)
assert gap_len == 20, f"Gap debe ser 20"
assert not np.isnan(filled[-1]), "Aggressive fill debe rellenar trailing gap"
print("✓ Aggressive fill working")
```

### 7.3 Test 3: Verificación de output JSON

```python
# test_output_validation.py
import json
from pathlib import Path

forecast_path = Path("results/forecast_v1_latest.json")
assert forecast_path.exists(), f"Resultado no encontrado en {forecast_path}"

with open(forecast_path) as f:
    result = json.load(f)

# Validar estructura
required_fields = [
    "execution_date", "execution_timestamp", "forecast_dates",
    "wsi_forecast", "wsi_persistence", "model_residuals",
    "last_valid_date", "days_since_last_data", "confidence",
    "data_quality", "precip_source", "gee_download_status"
]

for field in required_fields:
    assert field in result, f"Falta campo {field}"

# Validar rangos y tipos
assert len(result["forecast_dates"]) == 7, "Debe haber 7 fechas de pronóstico"
assert len(result["wsi_forecast"]) == 7, "Debe haber 7 valores de pronóstico"
assert all(0.0 <= wsi <= 1.0 for wsi in result["wsi_forecast"]), "WSI debe estar en [0, 1]"
assert result["confidence"] in ["HIGH", "MEDIUM", "MEDIUM-LOW", "LOW"]
assert result["precip_source"] in ["CHIRPS", "IMERG_V07", "ERA5_DAILY"]

print(f"✓ JSON válido")
print(f"  - Ejecución: {result['execution_date']}")
print(f"  - Confianza: {result['confidence']}")
print(f"  - Fuente precip: {result['precip_source']}")
print(f"  - Pronóstico WSI: {[f'{w:.3f}' for w in result['wsi_forecast']]}")
```

---

## Despliegue y Operacionalización

### 8.1 Programación automática (cron / scheduler)

**Linux/macOS (crontab):**

```bash
# Editar crontab
crontab -e

# Agregar línea para ejecutar diariamente a las 13:00 UTC
0 13 * * * cd /home/user/projects/water-stress && pipenv run python src/inference/v1_realtime_inference.py >> logs/inference.log 2>&1

# Verificar
crontab -l
```

**Windows (Task Scheduler):**

1. Abrir Task Scheduler
2. Crear tarea → General:
   - Nombre: `WSI_Inference_Daily`
   - Usuario: tu usuario
3. Disparador: `Nuevo...` → Diario, 13:00
4. Acciones: `Nuevo...` → Programa:
   ```
   Programa: C:\Users\Neiser\.virtualenvs\water-stress-xchqZ29V\Scripts\python.exe
   Argumentos: D:\Neilser\Tesis de Diploma\water-stress\src\inference\v1_realtime_inference.py
   Iniciar en: D:\Neilser\Tesis de Diploma\water-stress\
   ```

### 8.2 Monitoreo y alertas

**Estructura de logs:**

```
logs/
├── inference_2026-05-04.log    ← Log del día
└── inference_all.log           ← Log acumulado
```

**Alertas a generar:**

```python
# En v1_realtime_inference.py, después del forecast:

if result.confidence == "LOW":
    logger.warning(f"ALERT: Confianza baja. Days since last data: {result.days_since_last_data}")
    # Enviar email / webhook
    send_alert(level="WARNING", message=f"WSI forecast confidence LOW")

if "rellenado agresivo" in result.data_quality:
    logger.warning(f"ALERT: Relleno agresivo aplicado en {result.data_quality}")

if result.gee_download_status != "success":
    logger.error(f"ALERT: GEE download falló")
    send_alert(level="ERROR", message="GEE download failed")
```

### 8.3 Versionado de artefactos

Cada ejecución debe guardar:

```
results/
├── forecast_v1_latest.json        ← Más reciente (symlink o sobreescribir)
├── archive/
│   ├── forecast_2026_05_04.json
│   ├── forecast_2026_05_05.json
│   └── ...
└── logs/
    ├── inference_2026_05_04.log
    └── ...
```

### 8.4 Actualización de dataset histórico (manual o automática)

**Opción A: Manual trimestral**

1. Ejecutar `scripts/freeze_experiment.py` para capturar snapshot de datos recientes
2. Actualizar `dataset_standardized.csv` con nuevas observaciones
3. Recomputar y guardar `scaler_stats.json` (si distribuciones cambiaron significativamente)

**Opción B: Automática diaria** (más complejo)

```python
# update_historical.py (sketch)
import pandas as pd
from src.data.fetch_gee_v2 import fetch_historical_frame_v2

# Leer dataset actual
df_hist = pd.read_csv("experiments/v1_0_20260423_limit7/preprocessed/dataset_standardized.csv")
last_date = pd.to_datetime(df_hist["date"].max())

# Descargar últimos 30 días
gee_df = fetch_historical_frame_v2(run_date=pd.Timestamp.now(), ...)

# Combinar (cuidado: deben estar en la misma escala)
df_new = pd.concat([df_hist, gee_df], ignore_index=True).drop_duplicates(subset="date")

# Validar antes de guardar
assert len(df_new) > len(df_hist), "Datos nuevos no se agregaron"

# Actualizar
df_new.to_csv("experiments/v1_0_20260423_limit7/preprocessed/dataset_standardized.csv", index=False)
logger.info(f"Dataset actualizado: {len(df_new)} filas")
```

---

## Buenas Prácticas y Lecciones Aprendidas

### 9.1 Control de calidad de datos

1. **Validación de continuidad temporal:** las ventanas deben ser consecutivas (no puede haber saltos)
2. **Detección de anomalías:** WSI fuera de [0,1], índices espectrales inplausibles (< -1 o > 1)
3. **Trazabilidad de fuente:** siempre registrar si datos vienen de observación o interpolación/extrapolación
4. **Auditoría de scalers:** verificar que `scaler_stats` corresponden al dataset usado en entrenamiento

### 9.2 Mantenimiento de reproducibilidad

- Guardar `run_metadata.json` por cada experimento con:
  - Timestamp, versión código, versión dependencias
  - Rango de datos, parámetros de entrenamiento
  - Métricas de test (MAE, RMSE, etc.)
  - Rutas exactas de artefactos

- Usar control de versión (git) para código:
  ```bash
  git commit -m "v1_realtime_inference: add IMERG fallback for precipitation"
  ```

- Documentar cambios en versiones de modelos:
  ```
  v1.0 (2026-04-24): baseline residual, MAE=0.0829
  v1.1 (2026-05-02): + IMERG fallback, same architecture
  v2.0 (experimental): dual-input, under evaluation
  ```

### 9.3 Lecciones de desarrollo

1. **Whittaker vs extrapolación:** Whittaker es excelente para huecos internos, pero no produce plausibilidad en borde (trailing edge). Combinar con extrapolación agresiva (OLS) es clave.

2. **Dependencia de GEE:** GEE es poderosa pero impredecible en cobertura. Siempre tener fallback y caché.

3. **Importancia de persistencia:** la línea base de persistencia es sorprendentemente difícil de superar; asegúrate de que el modelo realmente aprende más que la persistencia.

4. **Sincronización temporal:** en V2, los desalineamientos entre ramas pueden destruir predicciones. Testeo exhaustivo es mandatorio.

5. **Confianza vs predicción:** es mejor reportar baja confianza que una predicción falsa de alta precisión.

---

## Troubleshooting y Preguntas Frecuentes

### 10.1 Errores comunes y soluciones

**Error: `No se encontró ventana válida de 30 días en los últimos 60 días`**

```
Causa: No hay 30 días consecutivos sin NaN en la serie temporal.
Soluciones:
1. Verificar que dataset histórico contiene datos recientes
2. Comprobar si GEE descargó datos (ver logs "GEE descargado: X filas")
3. Si GEE falló, check credenciales GEE
4. Aumentar max_gap_days (desde 14 a 21) para permitir huecos más grandes
5. Aumentar trailing_fill_ceiling (desde 35 a 50+) para rellenado más agresivo
```

**Error: `'WindowsPath' object has no attribute 'endswith'`**

```
Causa: Path siendo pasado a función que espera string.
Solución: Convertir Path → str antes de pasar a ee.ServiceAccountCredentials
  En fetch_gee.py:
    key_path = str(key_path)
```

**Error: `NameError: name 'logger' is not defined`**

```
Causa: módulo que usa logging pero no importó logging
Solución: Agregar al inicio del archivo
  import logging
  logger = logging.getLogger(__name__)
```

**Error: `CHIRPS timeseries length: 0`**

```
Causa: No hay datos CHIRPS en ventana solicitada a GEE
Soluciones:
1. Verificar AOI es válida (en coordinares geográficas correctas)
2. Verificar que ventana temporal no está en el futuro
3. Revisar si CHIRPS tiene gaps grandes en región/período
4. Cambiar start/end de fetch (agregar 10+ días de buffer)
5. Si persiste, usar fallback (IMERG/ERA5)
```

**Error: `tensorflow model load failed`**

```
Causa: Versión de TF incompatible con modelo .keras
Solución: Verificar versiones
  pip list | grep tensorflow
  # Reinstalar si es necesario
  pip install tensorflow==2.13.0  (o compatible con tu modelo)
```

### 10.2 Preguntas frecuentes

**P: ¿Puedo cambiar el horizonte de pronóstico (7 días) a otro valor?**

```
R: Sí, pero requiere reentrenamiento del modelo. El modelo V1 está entrenado con 7
   salidas (7 residuals). Cambiar a 10 o 14 días requiere:
   1. Nuevas etiquetas de entrenamiento (target para días 1-10 o 1-14)
   2. Cambiar arquitectura: Dense(14) en lugar de Dense(7)
   3. Reentrenar y validar
```

**P: ¿Cómo puedo usar otros índices espectrales (MSI, SAVI, etc.) que V1 no tiene?**

```
R: V1 ya incluye 8 índices: NDVI, GNDVI, EVI, SAVI, NDMI, MSI, NDWI, NBR
   Si quieres agregar más (ej. BNDVI, OSAVI):
   1. Computarlos en src/data/timeseries.py::s2_indices_timeseries
   2. Actualizar scaler_stats.json con nuevas estadísticas
   3. Reentrenar modelo con entrada expandida
   4. V1 actual NO aceptará entradas adicionales sin reentrenamiento
```

**P: ¿Qué pasa si la interpolación no es suficiente y quedan huecos?**

```
R: El motor reporta baja confianza y busca ventana válida hacia atrás. Si no
   encuentra ninguna en 60 días, falla con "No window found".
   
   Opciones:
   1. Aumentar max_gap_days (Whittaker) - riesgoso, puede sobreinterp
   2. Aumentar trailing_fill_ceiling (agresivo) - más extrapolación
   3. Mantener baja confianza y comunicar que datos son viejos/interpolados
   4. Integrar segunda fuente de precipitación (IMERG sin GEE)
```

**P: ¿Cómo reproduzco exactamente el mismo resultado en otro servidor?**

```
R: Pasos:
   1. Usar MISMO Python 3.12, MISMO tensorflow 2.13.0+
   2. Copiar exactamente:
      - dataset_standardized.csv (no actualizar)
      - scaler_stats.json (mismo)
      - cnn1d_gru_residual.keras (mismo)
   3. Correr con MISMA run_date (ej. 2026-05-04)
   4. Resultados deben ser idénticos (diferencia < 1e-6 por FP rounding)
   5. Si cambias dataset/scalers/modelo → resultados serán diferentes
```

**P: ¿Puedo usar V2 en producción?**

```
R: Técnicamente sí, pero NO recomendado por ahora porque:
   - Requiere segunda fuente de entrada (Rama 2) confiable
   - Más puntos de fallo (2 scalers, 2 fuentes, sincronización)
   - Beneficio vs complejidad no claro sin más validación
   
   Recomendación: mantener V1 en producción, usar V2 para research/experimenta.
```

---

## Conclusión

Este documento proporciona una guía completa para entender, reproducir y desplegar los modelos V1 y V2 de predicción de Water Stress Index. 

**Puntos clave:**

- **V1 es el baseline de producción:** simple, robusto, bajo mantenimiento
- **V2 es experimental:** mayor complejidad, requiere validación adicional antes de despliegue
- **Reproducibilidad es crítica:** guardar scaler_stats, versiones, metadatos
- **Monitoreo operacional:** vigilar confianza, auditar fuentes de datos, alertas de anomalías
- **Limitaciones conocidas:** cobertura S2/CHIRPS, antigüedad de datos, sensibilidad a cambios distribucion

Para soporte, consulta los archivos de configuración, logs y artefactos listados en este documento.

---

**Versión:** 1.0  
**Última actualización:** Mayo 2026  
**Autor:** Proyecto Water Stress - Tesis de Diploma
