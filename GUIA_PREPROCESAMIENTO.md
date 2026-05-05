# Flujo de Preprocesamiento (RF-7 y RF-9)

## Resumen Ejecutivo

Este documento describe cómo ejecutar el flujo de **estandarización de variables (RF-7)** y **construcción de ventanas temporales (RF-9)** de forma aislada y profesional.

---

## Arquitectura

```
Fase 0: Generación de Datos (generate_dataset.py)
├── Ingesta S2 + CHIRPS desde GEE
├── Consolidación diaria
├── Interpolación de gaps
└── Output: water_stress_dataset.csv

          ↓

Fase 1: Preprocesamiento (run_preprocess.py) ← NUEVA
├── Cargar CSV histórico
├── RF-7: Estandarizar variables (StandardScaler)
│   └── Guardar scalers para predicción en vivo
├── RF-9: Construir ventanas deslizantes
│   └── X: (samples, 30 timesteps, 9 features)
│   └── y: (samples, 1 prediction timesteps, 1-N targets)
└── Output: windows.npz + scalers.pkl + dataset_standardized.csv

          ↓

Fase 2: Modelado (RF-10 a RF-14) ← PRÓXIMO
├── Cargar windows.npz
├── Entrenar CNN1D+GRU
└── Salvar modelo

          ↓

Fase 3: Predicción/Inferencia ← FUTURO
├── Cargar nuevos datos del último mes
├── Aplicar scalers.pkl guardados
├── Crear ventana de 30 días
└── Pasar al modelo → predicción de estrés
```

---

## Requisitos Previos

1. ✅ `generate_dataset.py` ejecutado exitosamente
   - Archivo generado: `results/datasets/water_stress_dataset.csv`
   - Contiene: date, NDVI, GNDVI, EVI, SAVI, NDMI, MSI, NDWI_McFeeters, NBR, precipitation_mm

2. ✅ Dependencias disponibles (ya en tu `Pipfile`):
   - pandas
   - numpy
   - scikit-learn

---

## Ejecución

### Uso Básico (Recomendado)

```bash
pipenv run python scripts/run_preprocess.py \
  --input-csv results/datasets/water_stress_dataset.csv \
  --target-cols NDVI
```

**Qué hace:**
- Lee `water_stress_dataset.csv`
- Estandariza todas las features (NDVI, GNDVI, EVI, etc.) + precipitation_mm
- Crea ventanas de 30 días (`--input-len 30`)
- Target: predecir NDVI 1 día después (`--pred-len 1`)
- Guarda todo en `results/datasets/preprocessed/`

---

### Uso Avanzado (Personalizado)

```bash
pipenv run python scripts/run_preprocess.py \
  --input-csv results/datasets/water_stress_dataset.csv \
  --output-dir results/datasets/preprocessed_v2 \
  --feature-cols NDVI GNDVI EVI NDMI precipitation_mm \
  --target-cols NDVI NDMI \
  --input-len 60 \
  --pred-len 7 \
  --step 7
```

**Parámetros clave:**
- `--input-len 60`: Usar últimos 60 días para predecir
- `--pred-len 7`: Predecir próximos 7 días
- `--step 7`: Crear ventanas cada 7 días (semanal, reduce overlapping)
- `--target-cols NDVI NDMI`: Predecir múltiples índices

---

### Parámetros Completos

| Parámetro | Default | Descripción |
|-----------|---------|-------------|
| `--input-csv` | `results/datasets/water_stress_dataset.csv` | CSV consolidado de entrada |
| `--output-dir` | `results/datasets/preprocessed` | Directorio de salida |
| `--feature-cols` | Todas (NDVI, GNDVI, ..., precip) | Columnas para X (features) |
| `--target-cols` | `NDVI` | Columnas para y (target) |
| `--input-len` | 30 | Timesteps de ventana entrada (días) |
| `--pred-len` | 1 | Timesteps de horizonte predicción (días) |
| `--step` | 1 | Stride entre ventanas (1=máx overlap, 7=semanal) |

---

## Output (Artefactos Generados)

En `results/datasets/preprocessed/`:

```
preprocessed/
├── dataset_standardized.csv          # CSV con todas las variables estandarizadas
├── windows.npz                       # Arrays X, y, end_dates, col names (formato NumPy)
├── scalers.pkl                       # Objeto pickle con scalers para new data
└── scaler_stats.json                 # Estadísticas (media, std) por variable (legible)
```

### Explicación de cada archivo

**dataset_standardized.csv**
- Mismo CSV de entrada pero con todas las features estandarizadas (media=0, std=1)
- Útil para inspección, debugging, backup

**windows.npz**
- Formato de almacenamiento eficiente (comprimido)
- Contenido:
  - `X`: shape (N_samples, 30, 9) — secuencias de entrada
  - `y`: shape (N_samples, 1, 1) — targets (ajustarse según `--pred-len` y `--target-cols`)
  - `end_dates`: fechas al final de cada ventana X
  - `feature_cols`: nombres de columnas para referencia
  - `target_cols`: idem

**scalers.pkl**
- Objeto Python con StandardScaler entrenado por columna
- **Crítico para predicción en vivo:** al obtener nuevos datos, aplicar estos scalers con `scaler.transform()` antes de pasar al modelo

**scaler_stats.json**
```json
{
  "NDVI": {
    "mean": 0.42,
    "scale": 0.15,
    "var": 0.0225
  },
  "precipitation_mm": {
    "mean": 2.5,
    "scale": 8.3,
    "var": 68.9
  }
}
```
- Útil para documentación, entender qué rango de valores se normalizó

---

## Cómo Usar los Outputs en Modelado (RF-10 a RF-14)

### Cargar windows para entrenamiento

```python
import numpy as np

# Cargar datos preprocesados
data = np.load('results/datasets/preprocessed/windows.npz', allow_pickle=True)
X = data['X']           # (N, 30, 9)
y = data['y']           # (N, 1, 1)
end_dates = data['end_dates']
feature_cols = data['feature_cols']
target_cols = data['target_cols']

print(f"X shape: {X.shape}")  # (N_samples, 30 days, 9 features)
print(f"y shape: {y.shape}")  # (N_samples, 1 pred_day, 1 target)
print(f"Ventanas: {len(X)}")

# Split temporal (train/val/test por fechas, NO aleatorio)
split_train = int(0.7 * len(X))  # 70% = 2022-2024
split_val = int(0.85 * len(X))   # 15% = 2025

X_train, y_train = X[:split_train], y[:split_train]
X_val, y_val = X[split_train:split_val], y[split_train:split_val]
X_test, y_test = X[split_val:], y[split_val:]

print(f"Train: {X_train.shape[0]} | Val: {X_val.shape[0]} | Test: {X_test.shape[0]}")
```

### Cargar scalers para inferencia futura

```python
import pickle
import numpy as np

# Cargar scalers entrenados
with open('results/datasets/preprocessed/scalers.pkl', 'rb') as f:
    scalers = pickle.load(f)

# Cuando obtengas datos nuevos (ej. últimos 30 días):
# new_data shape: (30, 9)
new_data_scaled = new_data.copy()
for i, col in enumerate(feature_cols):
    new_data_scaled[:, i] = scalers[col].transform(
        new_data[:, i].reshape(-1, 1)
    ).ravel()

# Pasar new_data_scaled al modelo entrenado
```

---

## Logging

Cada corrida genera un archivo de log:
```
results/logs/preprocess_YYYYMMDD_HHMMSS.log
```

Ejemplo de contenido:
```
2026-03-31 14:25:33,456 - preprocess_runner - INFO - Logging configurado para preprocess
2026-03-31 14:25:33,458 - preprocess_runner - INFO - Archivo de log: results/logs/preprocess_20260331_142533.log
2026-03-31 14:25:33,500 - preprocess_runner - INFO - Cargando CSV: results/datasets/water_stress_dataset.csv
2026-03-31 14:25:35,120 - preprocess_runner - INFO - Filas cargadas: 1491
2026-03-31 14:25:35,121 - preprocess_runner - INFO - Estandarizando columnas de features...
2026-03-31 14:25:35,180 - preprocess_runner - INFO - CSV estandarizado guardado: results/datasets/preprocessed/dataset_standardized.csv
2026-03-31 14:25:35,185 - preprocess_runner - INFO - Scalers guardados en: results/datasets/preprocessed
2026-03-31 14:25:35,186 - preprocess_runner - INFO - Construyendo ventanas: input_len=30, pred_len=1, step=1
2026-03-31 14:25:35,450 - preprocess_runner - INFO - Built windows: X(1460, 30, 9), Y(1460, 1, 1)
2026-03-31 14:25:35,480 - preprocess_runner - INFO - Ventanas generadas correctamente: X(1460, 30, 9), y(1460, 1, 1)
2026-03-31 14:25:35,481 - preprocess_runner - INFO - Preprocesamiento completado.
```

---

## Validación de Resultados

Después de ejecutar, valida:

```bash
# 1. Verificar output generado
ls -lh results/datasets/preprocessed/

# 2. Inspeccionar dataset estandarizado
head -5 results/datasets/preprocessed/dataset_standardized.csv

# 3. Cargar y revisar shapes
python -c "
import numpy as np
data = np.load('results/datasets/preprocessed/windows.npz', allow_pickle=True)
print('X:', data['X'].shape)
print('y:', data['y'].shape)
print('Samples:', len(data['X']))
print('Timesteps entrada:', data['X'].shape[1])
print('Features:', data['X'].shape[2])
"
```

**Esperado:**
- `X: (N, 30, 9)` donde N ≈ 1460 (días - input_len)
- `y: (N, 1, 1)` (1 pred day, 1 target col)
- CSV estandarizado sin NaN en features (puede haber NaN en targets si hay gaps)

---

## Troubleshooting

### Error: "Column NDVI not found"
- Verifica que CSV tiene esa columna
- Ejecuta primero: `python scripts/generate_dataset.py`

### X.shape[0] es muy pequeño (< 100 samples)
- Revisa gaps en data (NaN en features)
- Intenta aumentar `--input-len` o reducir timesteps

### NaN en y después de ventanas
- Normal si target_col tiene gaps
- Función descarta ventanas con NaN en y; solo toma completas

### ImportError: No module named sklearn
- Asegúrate: `pipenv install`

---

## Próximos Pasos

1. ✅ Ejecutar `scripts/run_preprocess.py` (RF-7, RF-9)
2. ⏳ Cargar `windows.npz` en notebook de entrenamiento (RF-10-14)
3. ⏳ Implementar CNN1D+GRU (RF-10-12)
4. ⏳ Entrenar modelo (RF-13)
5. ⏳ Evaluar y comparar (RF-17, RF-18)

---

## Referencias Técnicas

- **StandardScaler**: Transforma features a media=0, std=1. Mejora convergencia en redes neuronales.
- **Ventanas deslizantes**: Permiten que RNN/CNN aprendan patrones temporales de 30 días.
- **end_dates**: Necesarias para trazar ventanas back a fechas reales en evaluación.
- **scalers.pkl**: Garantiza que predicción en vivo use misma normalización que entrenamiento.

---

**Autor:** Pipeline Water Stress (RF-7, RF-9)  
**Fecha:** 31 Mar 2026  
**Versión:** 1.0
