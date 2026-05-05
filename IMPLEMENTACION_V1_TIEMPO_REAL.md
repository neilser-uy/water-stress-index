# IMPLEMENTACIÓN: V1 EN TIEMPO REAL CON DESCARGA DE GEE

**Status**: ✅ Completada  
**Fecha**: 2026-05-01  
**Archivo**: `src/inference/v1_realtime_inference.py`

---

## RESUMEN DE CAMBIOS

Se reescribió completamente `v1_realtime_inference.py` para implementar un motor de inferencia agnóstico a fecha de ejecución, con descarga automática de Google Earth Engine.

### Antes (Versión Antigua)
```python
# Solo datos históricos
engine = V1InferenceEngine(
    model_path="...",
    dataset_path="...",
    scaler_stats_path="..."
)
result = engine.forecast()
# Predecía desde última fecha del CSV (2026-03-28)
# Sin descarga de GEE
# Huecos ≤2 días: interpolar; >2: rechazar
```

### Después (Nueva Versión)
```python
# Descarga de GEE incluida
engine = V1RealtimeInferenceEngine(
    model_path="...",
    dataset_path="...",
    scaler_stats_path="...",
    aoi_geojson_path="...",        # ← NUEVO
    gee_key_path="...",            # ← NUEVO
    max_gap_days=14,               # ← NUEVO
)
result = engine.forecast(run_date=datetime(2026, 5, 15))
# Predice desde HOY+1 hasta HOY+7 (independiente de fecha ejecución)
# Descarga automática de GEE
# Huecos ≤14 días: interpolar con Whittaker
# Huecos >14 días: marca pero no interpola
```

---

## COMPONENTES IMPLEMENTADOS

### 1. `_whittaker_interpolate()` - Función de Interpolación Mejorada

**Cambios clave:**
```python
def _whittaker_interpolate(
    values: np.ndarray, 
    lam: float = 100.0, 
    iterations: int = 3,
    max_gap_days: int = 14        # ← NUEVO PARÁMETRO
) -> Tuple[np.ndarray, np.ndarray]:
```

**Comportamiento:**
- Si hueco ≤ `max_gap_days`: Interpola con Whittaker
- Si hueco > `max_gap_days`: **NO interpola** (marca como NaN)
- Retorna: `(valores_interpolados, mascara_de_huecos_grandes)`
- **Importante**: Permite huecos al final sin extrapolar

**Reutilización**: Lógica de Whittaker del archivo anterior + mejoría de límite de días

---

### 2. `V1RealtimeInferenceEngine` - Clase Principal

**Métodos principales:**

#### `__init__()` - Inicialización
```python
engine = V1RealtimeInferenceEngine(
    model_path="...",
    dataset_path="...",
    scaler_stats_path="...",
    aoi_geojson_path="...",        # Para descargar de GEE
    gee_key_path="...",            # Credenciales GEE
    gee_service_account="...",     # Email de service account
    input_len=30,                  # Ventana histórica
    horizon=7,                     # Pronóstico 7 días
    max_gap_days=14,               # Límite de interpolación
)
```

#### `_load_historical_data()` - Caché de histórico
- Carga CSV una sola vez (optimización)
- Valida columnas requeridas
- Log de rango de fechas

#### `_download_recent_gee_data()` - Descarga de GEE
**Reutiliza**: `src/data/fetch_gee_v2.fetch_historical_frame_v2()`
```python
# Internamente llamada:
from src.data.fetch_gee_v2 import fetch_historical_frame_v2

gee_df = fetch_historical_frame_v2(
    aoi_geojson_path="...",
    run_date=datetime(2026, 5, 15),
    config=GEEV2Config(
        max_cloud_cover=40,
        history_days=50,  # Última 50 días para cobertura
    ),
    service_account="...",
    key_path="...",
)
```

**Características:**
- Descarga S2 (NDVI, GNDVI, EVI, SAVI, NDMI, MSI, NDWI, NBR)
- Descarga CHIRPS (precipitation_mm)
- Maneja excepciones (si falla, continúa con datos históricos)

#### `_combine_and_interpolate()` - Fusión e Interpolación
**Steps:**
1. Crear rango de fechas: (última histórica - 7 días) a (HOY)
2. Merge histórico
3. Merge GEE (GEE sobrescribe histórico si es más reciente)
4. Aplicar Whittaker con `max_gap_days=14` a cada feature
5. **Aplicar StandardScaler usando stats históricos** (reutiliza `scaler_stats.json`)

```python
for col in self.feature_cols:
    stats = self.scaler_stats[col]  # {"mean": 0.558, "scale": 0.174}
    combined[col] = (combined[col] - stats["mean"]) / stats["scale"]
```

#### `_build_window_from_today()` - Ventana desde HOY
**Cambio fundamental**: NO busca desde última fecha del CSV, busca desde HOY

**Estrategia:**
```
1. Objetivo: ventana de 30 días que termina en/cerca de HOY
2. Iterar días_atrás en [0, 1, 2, ..., 60]
3. Para cada día atrás:
   - target_end_date = HOY - días_atrás
   - target_start_date = target_end_date - 29 días
   - ¿Ventana válida? (30 días consecutivos, sin NaN)
   - Si SÍ → retornar esa ventana
   - Si NO → siguiente iteración
4. Si no encontrada en 60 días → error
```

**Resultado:**
```python
(X, last_valid_date, persistence_wsi)
```
- `X`: (1, 30, 9) - entrada al modelo
- `last_valid_date`: pd.Timestamp (fecha de último dato válido)
- `persistence_wsi`: float (WSI para baseline)

#### `forecast()` - Predicción Completa
**Pipeline:**
```
1. Cargar datos históricos
2. Descargar GEE (try/except, continúa si falla)
3. Combinar e interpolar
4. Construir ventana desde HOY
5. Predecir: model.predict(X) → residuals
6. Aplicar fórmula residual: WSI = last_WSI + residuals
7. Generar fechas: HOY+1 a HOY+7
8. Asignar confianza según edad de datos:
   - HIGH: datos ≤1 día
   - MEDIUM: datos ≤7 días
   - MEDIUM-LOW: datos ≤14 días (interpolados)
   - LOW: datos >14 días
9. Retornar ForecastResult
```

#### `forecast_and_save()` - Guardar Resultado
```python
engine.forecast_and_save(output_path="results/forecast_v1.json")
```

---

## RESULTADO: `ForecastResult`

```json
{
  "execution_date": "2026-05-15",
  "execution_timestamp": "2026-05-15T14:23:45.123456",
  "forecast_dates": ["2026-05-16", "2026-05-17", "2026-05-18", ...],
  "wsi_forecast": [0.407, 0.424, 0.404, ...],
  "wsi_persistence": 0.412,
  "model_residuals": [-0.005, 0.012, -0.008, ...],
  "last_valid_date": "2026-05-15",
  "days_since_last_data": 0,
  "confidence": "HIGH",
  "data_quality": "Datos actuales (hoy o ayer)",
  "gee_download_status": "success"
}
```

---

## REUTILIZACIÓN DE CÓDIGO EXISTENTE

### ✅ De `src/data/fetch_gee_v2.py`
- `fetch_historical_frame_v2()` - Descarga S2 + CHIRPS
- `GEEV2Config` - Configuración de descarga
- `build_gee_window()` - Construcción de ventana temporal

### ✅ De `src/pipeline/preprocess.py`
- `standardize_columns()` - StandardScaler (concepto, pero aquí usamos `scaler_stats.json`)

### ✅ De `experiments/v1_0_20260423_limit7/preprocessed/`
- `scaler_stats.json` - Estadísticas de entrenamiento para desescalar
- `dataset_standardized.csv` - Datos históricos

### ✅ De `experiments/v1_0_20260424_training_final/`
- `cnn1d_gru_residual.keras` - Modelo entrenado

---

## CÓMO USAR

### Instalación de dependencias (primera vez)
```bash
pip install tensorflow scipy scikit-learn pandas numpy google-auth-oauthlib earthengine-api
```

### Opción 1: Uso directo en script
```python
from src.inference.v1_realtime_inference import V1RealtimeInferenceEngine
from datetime import datetime

engine = V1RealtimeInferenceEngine(
    model_path="experiments/v1_0_20260424_training_final/train_20260424_180213/hybrid_residual_main/cnn1d_gru_residual.keras",
    dataset_path="experiments/v1_0_20260423_limit7/preprocessed/dataset_standardized.csv",
    scaler_stats_path="experiments/v1_0_20260423_limit7/preprocessed/scaler_stats.json",
    aoi_geojson_path="data/raw/aoi.geojson",
    gee_key_path="secret/water-stress-476720-ee67450e54ad.json",
)

# Predecir para HOY
result = engine.forecast()

# O para una fecha específica
result = engine.forecast(run_date=datetime(2026, 5, 15))

# Guardar
engine.forecast_and_save("results/forecast_v1.json")

# Ver resultado
print(result.to_dict())
```

### Opción 2: Ejecutar directamente
```bash
cd d:\Neilser\Tesis\ de\ Diploma\water-stress
python src/inference/v1_realtime_inference.py
```

### Opción 3: Schedular con cron (Linux/Mac)
```bash
# Ejecutar diariamente a las 06:00 UTC
0 6 * * * cd /path/to/water-stress && python src/inference/v1_realtime_inference.py
```

### Opción 4: Schedular en Windows (Task Scheduler)
```powershell
# Crear tarea programada
$action = New-ScheduledTaskAction -Execute "python" -Argument "src/inference/v1_realtime_inference.py" -WorkingDirectory "d:\Neilser\Tesis de Diploma\water-stress"
$trigger = New-ScheduledTaskTrigger -Daily -At 06:00
Register-ScheduledTask -Action $action -Trigger $trigger -TaskName "WSI_V1_Forecast"
```

---

## CONFIGURACIÓN DE GEE

### Autenticación (primera vez)
```bash
gcloud auth application-default login
```

### O usar service account
```python
# El código carga automáticamente desde:
engine = V1RealtimeInferenceEngine(
    ...,
    gee_key_path="secret/water-stress-476720-ee67450e54ad.json",
    gee_service_account="water-stress@water-stress-476720.iam.gserviceaccount.com"
)
```

---

## MANEJO DE ERRORES

| Error | Causa | Solución |
|-------|-------|----------|
| `FileNotFoundError: Modelo no encontrado` | Ruta incorrecta | Verificar ruta absoluta |
| `Error cargando modelo` | TensorFlow no instalado | `pip install tensorflow` |
| `Error descargando GEE` | Sin autenticación o cuota | Continúa con datos históricos |
| `No se encontró ventana válida` | Gap >14 días en últimos 60 días | Aumentar `history_days` en GEE config |

---

## DIFERENCIAS CLAVE vs ANTERIOR

| Aspecto | Anterior | Nuevo |
|--------|----------|-------|
| **Descarga de datos** | Ninguna (solo CSV) | Automática de GEE |
| **Predicción desde** | Última fecha del CSV | HOY (agnóstico) |
| **Límite huecos** | ≤2 días | ≤14 días |
| **Huecos al final** | Rechaza ventana | Permite (no interpola final) |
| **Confianza** | 3 niveles | 4 niveles |
| **Clase** | `V1InferenceEngine` | `V1RealtimeInferenceEngine` |
| **Reutilización** | Mínima | Máxima |

---

## PRÓXIMOS PASOS

1. **Prueba local**: Ejecutar con fecha de HOY
2. **Validación GEE**: Verificar que descarga datos correctamente
3. **Scheduling**: Setup cron/Task Scheduler para ejecución diaria
4. **Monitoreo**: Verificar logs de ejecución
5. **Integration**: Conectar con API/Dashboard si existe

---

## NOTAS TÉCNICAS

- **Formato fecha**: YYYY-MM-DD en todos los JSON
- **Zona horaria**: UTC implícito (considera convertir si necesarias locales)
- **Caché**: `_historical_df` se carga una sola vez por instancia
- **Logging**: Configurar nivel con `logging.basicConfig(level=logging.DEBUG)`
- **Memoria**: GEE descarga ≤60 días, manejable incluso con SSD pequeño

---

**Documento creado automáticamente por análisis de implementación**
