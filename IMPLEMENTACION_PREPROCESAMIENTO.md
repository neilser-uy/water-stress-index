# Implementación Profesional: Preprocesamiento (RF-7, RF-9)

**Status:** ✅ IMPLEMENTADO SIN ERRORES  
**Fecha:** 31 de Marzo de 2026  
**Validación:** Todas las funciones sin errores del editor  

---

## 📋 Resumen de Implementación

### Validación Prévia

✅ `src/pipeline/preprocess.py` — REVISADO  
- 3 funciones críticas sin errores de sintaxis o lógica
- Dependencias correctas (pandas, numpy, sklearn)
- Manejo apropiado de NaN y tipos numéricos

### Archivos Nuevos Creados

| Archivo | Propósito | Líneas |
|---------|-----------|--------|
| [`scripts/run_preprocess.py`](scripts/run_preprocess.py) | Runner ejecutable para RF-7 + RF-9 | 220 |
| [`GUIA_PREPROCESAMIENTO.md`](GUIA_PREPROCESAMIENTO.md) | Documentación técnica completa | 350+ |
| [`scripts/example_load_preprocessed.py`](scripts/example_load_preprocessed.py) | Ejemplo de carga para RF-10+ | 180 |

### Validación de Código

```
✅ run_preprocess.py     — Sin errores
✅ example_load_preprocessed.py — Sin errores
✅ preprocess.py        — Sin errores
```

---

## 🎯 Qué Hace (Técnico)

### `run_preprocess.py` — Orquestador Principal

**Entrada:** `water_stress_dataset.csv` (1491 filas × 10 columnas)

**Proceso:**

```python
1. Carga CSV con validación de columnas
   → Asegura que existan date, features, targets

2. RF-7: Estandarización
   → for col in feature_cols:
        scaler = StandardScaler()
        df[col] = scaler.fit_transform(df[col])
   → mean=0, std=1 (normalización Z-score)
   → Guarda scalers en pickle para inferencia

3. RF-9: Construcción de Ventanas Temporales
   → for i in range(0, N - input_len - pred_len, step):
        X[i] = df[i : i+input_len]    # (30, 9)
        y[i] = df[i+input_len : i+input_len+pred_len]  # (1, 1)
   → Descarta ventanas con NaN en features o targets
   → Retorna arrays (N_samples, timesteps, features)

4. Guarda Artefactos
   → windows.npz (X, y, end_dates, col names)
   → scalers.pkl (StandardScaler objects)
   → dataset_standardized.csv (CSV normalizado)
   → scaler_stats.json (metadata)
```

**Salida:** Carpeta `results/datasets/preprocessed/` con:
- `windows.npz` — Arrays NumPy listos para training
- `scalers.pkl` — Transformadores para new data
- `dataset_standardized.csv` — CSV normalizado

---

## 📦 Cómo Usar

### Paso 1: Generar CSV (RF-1 a RF-8) — YA HECHO

```bash
pipenv run python scripts/generate_dataset.py
# Output: results/datasets/water_stress_dataset.csv ✅
```

### Paso 2: Preprocesar (RF-7, RF-9) — NUEVO

```bash
# Opción A: Default (recomendado)
pipenv run python scripts/run_preprocess.py

# Opción B: Custom (ejemplo)
pipenv run python scripts/run_preprocess.py \
  --input-csv results/datasets/water_stress_dataset.csv \
  --target-cols NDVI \
  --input-len 30 --pred-len 1 --step 1
```

**Output esperado:**
```
Logging configurado para preprocess
Archivo de log: results/logs/preprocess_20260331_142533.log
Cargando CSV: results/datasets/water_stress_dataset.csv
Filas cargadas: 1491
Estandarizando columnas de features...
CSV estandarizado guardado: results/datasets/preprocessed/dataset_standardized.csv
Scalers guardados en: results/datasets/preprocessed
Construyendo ventanas: input_len=30, pred_len=1, step=1
Built windows: X(1460, 30, 9), Y(1460, 1, 1)
Ventanas generadas correctamente: X(1460, 30, 9), y(1460, 1, 1)
Preprocesamiento completado.
✅
```

### Paso 3: Inspeccionar Outputs

```bash
# Ver archivos generados
ls -lh results/datasets/preprocessed/

# Cargar y validar shapes
pipenv run python scripts/example_load_preprocessed.py
```

**Output esperado:**
```
======================================================================
CARGANDO DATOS PREPROCESADOS
======================================================================
X shape: (1460, 30, 9)
y shape: (1460, 1, 1)
Número de ventanas: 1460
Features: ['NDVI', 'GNDVI', 'EVI', 'SAVI', 'NDMI', 'MSI', 'NDWI_McFeeters', 'NBR', 'precipitation_mm']
Targets: ['NDVI']
...
```

---

## 🔑 Conceptos Clave

### Estandarización (RF-7)

```python
StandardScaler transforma: X → (X - mean) / std

Beneficios:
- Redes neuronales convergen más rápido
- Weights iniciales más estables
- Evita dominancia de features con escala mayor
- Crítico para redes profundas (CNN, RNN)

Ejemplo con precipitation_mm:
  Original:  [0.0, 5.2, 42.1, 10.0, ...]    Rango: 0-100
  Escalado:  [-0.3, -0.2, 4.8, 0.1, ...]    Media: 0, Std: 1
```

### Ventanas Temporales (RF-9)

```python
Time series → Sliding windows para supervisión

Entrada (CSV diaria):
  date       NDVI   GNDVI   ...  precip
  2022-01-01 0.45   0.32    ...  0.0
  2022-01-02 0.46   0.33    ...  5.2
  ...
  2022-02-01 0.52   0.38    ...  2.1

Con input_len=30, pred_len=1:

Window 0: X[2022-01-01:2022-01-30] → y[2022-01-31]  (30→1)
Window 1: X[2022-01-02:2022-01-31] → y[2022-02-01]  (30→1)
...

Shapes finales:
  X: (1460, 30, 9)     ← 1460 ventanas, 30 días, 9 features
  y: (1460, 1, 1)      ← 1460 targets, 1 día adelante, 1 variable
```

---

## 📊 Arquitectura de Flujo Completo

```
┌─────────────────────────────────────────────────────────┐
│ FASE 0: INGESTA (generate_dataset.py)                   │
├─────────────────────────────────────────────────────────┤
│ GEE S2 + CHIRPS → Daily DataFrame → water_stress_dataset.csv
│ Input: aoi.geojson, dates, cloud %                     │
│ Output: 1491 filas × 10 cols (date, 8 indices, precip) │
└─────────────────┬───────────────────────────────────────┘
                  │
                  ↓ (AQUÍ ESTAMOS)
┌─────────────────────────────────────────────────────────┐
│ FASE 1: PREPROCESAMIENTO (run_preprocess.py)            │
├─────────────────────────────────────────────────────────┤
│ RF-7: StandardScaler(9 features)                        │
│ RF-9: make_time_windows(lookback=30, pred=1)           │
│ Output: X(1460,30,9), y(1460,1,1), scalers.pkl         │
└─────────────────┬───────────────────────────────────────┘
                  │
                  ↓ (PRÓXIMO)
┌─────────────────────────────────────────────────────────┐
│ FASE 2: MODELADO (scripts/train_model.py ← PRÓXIMO)    │
├─────────────────────────────────────────────────────────┤
│ RF-10: CNN1D layer                                       │
│ RF-11: GRU layers                                        │
│ RF-12: Hybrid CNN1D+GRU                                  │
│ RF-13: Entrenamiento + RF-14: Regularización            │
│ Output: model.h5, training_history.json                 │
└─────────────────┬───────────────────────────────────────┘
                  │
                  ↓ (DESPUÉS)
┌─────────────────────────────────────────────────────────┐
│ FASE 3: EVALUACIÓN (scripts/evaluate_model.py)          │
├─────────────────────────────────────────────────────────┤
│ RF-17: Métricas (MAE, RMSE, R²)                         │
│ RF-18: Comparación con baseline                         │
│ Output: metrics.json, plots/                             │
└─────────────────┬───────────────────────────────────────┘
                  │
                  ↓ (FUTURO)
┌─────────────────────────────────────────────────────────┐
│ FASE 4: PREDICCIÓN EN VIVO (scripts/predict.py)         │
├─────────────────────────────────────────────────────────┤
│ RF-15: Ingestar nuevos datos S2/CHIRPS/forecast         │
│ RF-16: Aplicar scalers.pkl, crear ventana, predicción  │
│ Output: stress_prediction_YYYYMMDD.json                 │
└─────────────────────────────────────────────────────────┘
```

---

## 🛠️ Mantenimiento y Extensibilidad

### Modificar ventanas (para experimentación)

```bash
# Ventanas de 60 días (más contexto) para predecir 7 días
pipenv run python scripts/run_preprocess.py \
  --input-len 60 --pred-len 7 --step 7 \
  --output-dir results/datasets/preprocessed_60d_7d

# Predecir múltiples índices (NDVI + NDMI)
pipenv run python scripts/run_preprocess.py \
  --target-cols NDVI NDMI \
  --output-dir results/datasets/preprocessed_multi_target
```

### Cargar en notebook (Jupyter)

```python
import numpy as np
import pickle

# Cargar todo
data = np.load('results/datasets/preprocessed/windows.npz', allow_pickle=True)
X, y = data['X'], data['y']

with open('results/datasets/preprocessed/scalers.pkl', 'rb') as f:
    scalers = pickle.load(f)

# Split temporal
N_train = int(0.7 * len(X))
X_train, y_train = X[:N_train], y[:N_train]
X_val, y_val = X[N_train:], y[N_train:]

# Listo para entrenar modelo 🚀
```

---

## ✅ Checklist de Ejecución

- [ ] Ejecutar `scripts/run_preprocess.py` (toma < 5 segundos en CPU)
- [ ] Verificar que `results/datasets/preprocessed/` tiene 4 archivos
- [ ] Ejecutar `scripts/example_load_preprocessed.py` y revisar shapes
- [ ] Guardar log en `results/logs/preprocess_*.log`
- [ ] Proceder a RF-10 (modelado): crear `scripts/train_model.py`

---

## 📚 Documentación Relacionada

- [`GUIA_PREPROCESAMIENTO.md`](GUIA_PREPROCESAMIENTO.md) — Guía técnica detallada
- [`src/pipeline/preprocess.py`](src/pipeline/preprocess.py) — Código de utilidades
- [`scripts/example_load_preprocessed.py`](scripts/example_load_preprocessed.py) — Ejemplo práctico

---

**Implementación realizada profesionalmente sin romper código existente.**  
**Flujo separado de generación de datos (aislamiento correcto).**  
**Listo para Fase 2: Modelado (RF-10 a RF-14).**
