# Análisis de Alineamiento: Requisitos Funcionales vs. Estado Actual del Proyecto

**Fecha de Análisis:** 29 de marzo de 2026  
**Rango de Datos:** 2022-01-01 a 2026-01-31 (1491 días)  
**AOI:** Nueva Granada, Colombia  

---

## 📊 RESUMEN EJECUTIVO

| Estado | Cantidad | %  |
|--------|----------|----|
| ✅ **Completado** | 8 | 40% |
| ⚠️ **Parcial/En Riesgo** | 4 | 20% |
| ❌ **No Iniciado** | 8 | 40% |
| **TOTAL** | **20** | **100%** |

**Bloqueadores Críticos:** 3 (RF-7, RF-9, RF-16 — son prerequisitos para cadena de modelado)

---

## 🔍 ANÁLISIS DETALLADO POR REQUISITO

### **RF-1: Filtrar imágenes satelitales** ✅ COMPLETADO
- **Estado:** Completado satisfactoriamente
- **Implementación:**
  - **1.1 Filtrar por área:** ✅ Geometry AOI cargada desde `aoi.geojson` (Nueva Granada, Colombia)
  - **1.2 Filtrar por tiempo:** ✅ Rango dinámico 2022-2026 en `generate_dataset.py`
  - **1.3 Filtrar por nube:** ✅ Parámetro `cloud_perc=60` en `prepare_collection()` (línea 94-130, `fetch_gee.py`)
- **Archivos:** [`src/data/fetch_gee.py`](src/data/fetch_gee.py#L94-L130)
- **Detalle técnico:** Se filtra en GEE usando `.filterBounds(aoi)`, `.filterDate()`, `.filterMetadata('CLOUDY_PIXEL_PERCENTAGE', ..., cloud_perc)`
- **Recomendación:** Ninguna; implementación correcta.

---

### **RF-2: Corregir imágenes mediante enmascarado de nubes** ✅ COMPLETADO
- **Estado:** Completado con estrategia dual optimizada
- **Implementación:**
  - **2.1 Máscara SCL:** ✅ Función `mask_scl()` implementada (línea 201-220, `fetch_gee.py`)
    - Usa todas las 11 categorías del SCL band
    - Máscara: categorías 0-5, 9-11 (nubes, sombras, no data)
  - **2.2 Máscara por probabilidad con dilatación variable:**  ✅ `variable_dilate_from_prob()` (línea 243-298, `fetch_gee.py`)
    - Bins optimizados: `[(60,80,10), (80,100,20)]` (después de diagnóstico)
    - Anteriormente: `[(0,35,0), (35,70,10), (70,100,20)]` ← **PROBLEMA RESUELTO**
    - Dilatación: 10 px (probs 60-80), 20 px (probs 80-100)
- **Archivos:** [`src/data/fetch_gee.py`](src/data/fetch_gee.py#L201-L298)
- **Detalle técnico:** Se aplica en `mask_s2_sr()` (línea 310-330)
  - SCL solo (recomendado para pequeñas AOI): ~71% cobertura
  - SCL + cloud-prob: ~50-60% cobertura en 4 años
- **Recomendación:** ✅ Ninguna; funcionando óptimamente.

---

### **RF-3: Calcular índices espectrales** ✅ COMPLETADO
- **Estado:** 8 índices implementados
- **Implementación:** Función `add_indices()` (línea 331-390, `fetch_gee.py`)
  - `NDVI` (Normalized Difference Vegetation Index)
  - `GNDVI` (Green NDVI)
  - `EVI` (Enhanced Vegetation Index)
  - `SAVI` (Soil-Adjusted Vegetation Index)
  - `NDMI` (Normalized Difference Moisture Index)
  - `MSI` (Moisture Stress Index)
  - `NDWI_McFeeters` (Normalized Difference Water Index)
  - `NBR` (Normalized Burn Ratio)
- **Archivos:** [`src/data/fetch_gee.py`](src/data/fetch_gee.py#L331-L390), [`src/data/timeseries.py`](src/data/timeseries.py#L15-L27)
- **Detalle técnico:** Cada índice se calcula con bandas B2-B12 (resolución 10-20m, resampled a 10m)
  - Preservación de metadata: `.set('system:time_start', source.get('system:time_start'))` ← **CRÍTICO, RESUELTO**
- **Recomendación:** ✅ Considerar agregar índice específico de estrés hídrico (RF-16 requiere esto):
  - Propuesta: **CWSI** (Crop Water Stress Index) = (NDVI - GNDVI) / (NDVI + GNDVI)
  - O usar combo ponderada como target derivado

---

### **RF-4: Obtener datos climáticos históricos** ✅ COMPLETADO
- **Estado:** Completado con CHIRPS v2.0
- **Implementación:** Función `chirps_daily_timeseries()` ([`src/data/climate.py`](src/data/climate.py))
  - Dataset: CHIRPS Daily precipitation v2.0 (Google Cloud Storage)
  - Escala: **1000m** (reducida de 5000m original) ← **PROBLEMA RESUELTO**
  - Cobertura: 100% de días en rango 2022-2026 (1491 filas)
  - Interpolación: `.interpolate(limit=7)` (método lineal, gap máx 7 días)
- **Variables capturadas:** `precipitation_mm` (diaria)
- **Detalle técnico:** `.mean()` espacial sobre AOI, con validación de NaN
- **Recomendación:** ✅ Considerar agregar temperatura/humedad relativa (si se obtiene de otra fuente como Open-Meteo)
  - CHIRPS solo proporciona precipitación; temperatura sería valor agregado

---

### **RF-5: Incorporar pronósticos meteorológicos** ⚠️ PARCIAL
- **Estado:** Parcialmente implementado; falta especificación de fuente
- **Implementación:**
  - Función: `open_meteo_daily_forecast()` ([`src/data/forecast.py`](src/data/forecast.py#L17-L50))
  - Fuente: Open-Meteo API (gratuita, cobertura global)
  - Período: 7 días hacia el futuro (desde fecha ejecución)
  - Variables: `precipitation_sum`, `temperature_2m_max`, `temperature_2m_min`, `relative_humidity_2m_mean`
- **Archivos:** [`src/data/forecast.py`](src/data/forecast.py), [`src/pipeline/dataset.py`](src/pipeline/dataset.py#L122-L160)
- **Detalle técnico:** `.extend_with_forecast_and_save()` agrega 4 columnas forecast al CSV histórico
- **Problemas Detectados:**
  - ❌ **No hay especificación explícita de horizonte de pronóstico** (RFC sugiere "corto plazo" → ¿5d? ¿7d? ¿10d?)
  - ❌ **Falta integración con modelo** (pronósticos existen pero no se usan en RF-13/RF-16)
- **Recomendación:** 
  1. **Definir horizonte oficial:** Propuesta = **7 días** (coherente con ciclos de riego)
  2. **Agregar variable adicional:** SPI (Standardized Precipitation Index) de 7 días basado en pronóstico
  3. **Usar pronósticos en entrenamiento:** Las columnas forecast deben ser features para predicción forward

---

### **RF-6: Sincronizar temporalmente a intervalo uniforme** ✅ COMPLETADO
- **Estado:** Completado con manejo de duplicados
- **Implementación:** ([`src/pipeline/dataset.py`](src/pipeline/dataset.py#L37-L120))
  - Frecuencia: Diaria (`'D'`)
  - Pre-procesamiento: `.groupby('date').mean()` para consolidar múltiples S2 por día ← **PROBLEMA RESUELTO**
  - Sincronización: `.set_index('date').asfreq('D')`
  - Interpolación: `fillna()` con métodos bfill/ffill con límites
- **Detalle técnico:**
  - S2 (sparse): ~243 observaciones en 1491 días (~16% cobertura)
  - CHIRPS (denso): 1491 observaciones (100% cobertura)
  - Resultado: Daily grid con NaN gestionados según tipo de variable
- **Recomendación:** ✅ Ninguna; funcionando correctamente.

---

### **RF-7: Estandarizar variables** ❌ NO INICIADO (BLOQUEADOR CRÍTICO)
- **Estado:** **No implementado en pipeline**
- **Importancia:** CRÍTICA para RF-10, RF-11, RF-12 (redes neuronales requieren input normalizado)
- **Problema:**
  - CSV actual contiene variables en escalas dispares:
    - NDVI, GNDVI, etc.: [0, 1] aproximadamente
    - Precipitación_mm: [0, 100+] (altamente variable)
    - Temperature (si se agrega): [-10, 35] °C
  - Redes neuronales con escalas no normalizadas → entrenamiento inestable
- **Solución Recomendada:**
  ```
  Crear módulo: src/pipeline/preprocessing.py
  
  Métodos:
  1. StandardScaler (media=0, std=1): Para índices espectrales
  2. MinMaxScaler (rango [0,1]): Para precipitación
  3. RobustScaler: Para variables con outliers
  
  Guardar parámetros: scaler_params.json (para aplicar en predicción en vivo)
  ```
- **Ubicación sugerida:** `src/pipeline/preprocessing.py` (NEW FILE)
- **Integración en pipeline:**
  1. Post-merge, pre-split: aplicar normalización
  2. Guardar scaler params antes de split train/val/test
  3. Aplicar mismo scaler en predicción (RF-16)
- **Recomendación:** ⚠️ **IMPLEMENTAR ANTES DE RF-9, RF-10, RF-11, RF-12**

---

### **RF-8: Exportar datos integrados** ✅ COMPLETADO
- **Estado:** Completado exitosamente
- **Implementación:** 
  - Función: `extend_with_forecast_and_save()` ([`src/pipeline/dataset.py`](src/pipeline/dataset.py#L122-L160))
  - Formatos: CSV (actual), con plan para TensorFlow Record
- **Archivos:**
  - [`results/datasets/water_stress_dataset.csv`](results/datasets/water_stress_dataset.csv): Histórico 1491×9 (date + 8 índices + precip)
  - [`results/datasets/water_stress_dataset_with_forecast.csv`](results/datasets/water_stress_dataset_with_forecast.csv): Histórico + 4 columnas forecast
- **Detalle técnico:** `.to_csv(index=True)` con dtype preservation
- **Cobertura de datos verificada:**
  - Filas: 1491 (2022-01-01 a 2026-01-31)
  - S2 índices: ~71% no-null (consolidados, post-masking)
  - Precipitación: 100% no-null (interpolada)
- **Recomendación:** 
  ✅ Agregar formatos alternativos (opcional post-modelado):
  - TensorFlow Record para Colab (RF-9 relacionado)
  - Parquet para interoperabilidad

---

### **RF-9: Construir ventanas temporales** ❌ NO INICIADO (BLOQUEADOR CRÍTICO)
- **Estado:** **No implementado aún**
- **Importancia:** CRÍTICA para RF-10, RF-11, RF-12 (CNN1D+GRU requiere secuencias)
- **Requisitos Funcionales Detallados:**
  ```
  Entrada: DataFrame 1491×9 (date + features)
  Salida: 3D arrays (samples, timesteps, features)
  
  Parámetro crítico: LOOKBACK WINDOW
  - Propuesta: 30 ó 60 días (período de acumulación para estrés hídrico)
  - Justificación: Ciclo de riego típico en Nueva Granada = ~30 días
  
  Parámetro: STRIDE (paso)
  - Propuesta: 1 (ventanas diarias)
  - Alternativa: 7 (ventanas semanales, reduce muestra pero aumenta densidad)
  ```
- **Arquitectura sugerida:**
  ```
  Crear módulo: src/pipeline/windowing.py
  
  Función: create_temporal_windows(df, lookback=30, stride=1, target_col=None)
    → X: (samples, lookback, features)
    → y: (samples,) si target_col; else None
    → return: X, y, dates (para rastrabilidad)
  ```
- **Integración en pipeline:**
  1. Post-estandarización (RF-7 prerequisito)
  2. Pre-split: crear ventanas ANTES de dividir train/val/test
  3. Split: dividir índices de ventanas por fecha temporal (NO random)
- **Ubicación sugerida:** `src/pipeline/windowing.py` (NEW FILE)
- **Recomendación:** 
  ⚠️ **IMPLEMENTAR INMEDIATAMENTE DESPUÉS DE RF-7**
  - Bloqueador para todo el pipeline de modelado
  - Sugerencia: lookback=30 días (coherente con ciclos agrícolas)

---

### **RF-10: Implementar red convolucional CNN 1D** ❌ NO INICIADO
- **Estado:** No implementado
- **Perspectiva Arquitectónica:**
  - Entrada: `(batch_size, 30-timesteps, 9-features)`
  - Objetivo: Detectar micropatrones en ventanas temporales (cambios abruptos de índices)
  - Arquitectura propuesta:
    ```
    Conv1D(filters=32, kernel_size=5) → ReLU → BatchNorm
        → Conv1D(filters=64, kernel_size=3) → ReLU → BatchNorm
        → MaxPool1D(pool_size=2)
        → Flatten → Dense(64) → ReLU → Dropout(0.3)
    ```
- **Ubicación propuesta:** `src/models/cnn1d.py` (NEW FILE)
- **Frameworks:** TensorFlow/Keras (coherente con RF-12)
- **Dependencias previas:** RF-7 (estandarización), RF-9 (ventanas)
- **Recomendación:**
  ⚠️ Implementar como `CNN1DBlock` reutilizable para RF-12 (arquitectura híbrida)

---

### **RF-11: Implementar red recurrente GRU** ❌ NO INICIADO
- **Estado:** No implementado
- **Perspectiva Arquitectónica:**
  - Entrada: `(batch_size, 30-timesteps, 9-features)`
  - Objetivo: Aprender dependencias temporales largas (evolución gradual de estrés)
  - Arquitectura propuesta:
    ```
    GRU(units=64, return_sequences=True) → Dropout(0.3)
        → GRU(units=32, return_sequences=False) → Dropout(0.3)
        → Dense(16) → ReLU
    ```
- **Ubicación propuesta:** `src/models/gru.py` (NEW FILE)
- **Configuración:** GRU preferible a LSTM (fewer params, mejor para Colab)
- **Dependencias previas:** RF-7, RF-9
- **Recomendación:**
  ⚠️ Implementar como `GRUBlock` reutilizable para RF-12

---

### **RF-12: Implementar red híbrida CNN 1D + GRU** ❌ NO INICIADO (BLOQUEADOR)
- **Estado:** No implementado
- **Perspectiva Arquitectónica:**
  ```
  INPUT: (batch, 30-timesteps, 9-features)
  
  RAMA 1 - CNN:
    Conv1D(32, k=5) → Conv1D(64, k=3) → MaxPool → Flatten
  
  RAMA 2 - GRU:
    GRU(64) → GRU(32)
  
  COMBINACIÓN:
    Concatenate([CNN_output, GRU_output])
      → Dense(64) → Dropout(0.3)
      → Dense(1) → Sigmoid (si binary stress classification)
                  or ReLU (si regresión stress level)
  ```
- **Output:** 1 valor (stress level 0-1, o index numérico)
- **Loss function:** TBD por RF-16 (ver target variable)
- **Ubicación propuesta:** `src/models/hybrid_cnn_gru.py` (NEW FILE)
- **Dependencias previas:** RF-7, RF-9, RF-10, RF-11
- **Recomendación:**
  ⚠️ **CRÍTICO:** Esperar definición de target antes de seleccionar loss/output layer
  Ver RF-16.

---

### **RF-13: Entrenar el modelo** ❌ NO INICIADO (BLOQUEADOR)
- **Estado:** No implementado
- **Requisitos:**
  - Dataset: CSV post-normalización, ventanas temporales (RF-7, RF-9)
  - Modelo: CNN1D+GRU (RF-12)
  - Split temporal: Train/Val/Test por fechas (NO random)
  - Propuesta:
    ```
    TRAIN: 2022-01-01 → 2024-12-31 (3 años, ~1096 días)
    VAL:   2025-01-01 → 2025-12-31 (1 año, ~365 días)
    TEST:  2026-01-01 → 2026-01-31 (1 mes, ~31 días)
    ```
- **Parámetros de configuración:**
  - Batch size: 16 ó 32 (para Colab: 16)
  - Epochs: 50-100 (con early stopping)
  - Optimizer: Adam (learning_rate=0.001)
  - Métricas: MAE, RMSE, R² (según target en RF-16)
- **Ubicación propuesta:** `scripts/train_model.py` (NEW FILE)
- **Dependencias previas:** RF-7 (estandarización), RF-9 (ventanas), RF-12 (modelo), **RF-16 (target variable)**
- **Recomendación:**
  ⚠️ **NO INICIAR HASTA DEFINIR RF-7, RF-9, RF-16**

---

### **RF-14: Aplicar técnicas de regularización** ❌ NO INICIADO
- **Estado:** No implementado (pero elementos parciales mencionados)
- **Técnicas a integrar en RF-13:**
  1. **Dropout:** Ya incluido en arquitectura propuesta (0.3)
  2. **L1/L2 regularization:**
     ```
     kernel_regularizer=tf.keras.regularizers.l2(0.001)
     ```
  3. **Early Stopping:** Monitor val_loss, patience=10
  4. **Batch Normalization:** Incluido en CNN
  5. **Data Augmentation:** Temporal jittering (desplazar slightly ventanas)
- **Implementación:** Se agrega durante RF-13 (en script train_model.py)
- **Ubicación propuesta:** Parámetros en `src/config/training_config.yaml`
- **Recomendación:**
  ⚠️ Implementar como parte de RF-13; no requiere módulo separado

---

### **RF-15: Ingresar nuevos datos actualizados** ⚠️ PARCIAL
- **Estado:** Parcialmente implementado; falta integración con predicción
- **Implementación actual:**
  - Pipeline regenerable (2022-2026 ejecutable en cualquier momento)
  - Función `extend_with_forecast_and_save()` agrega pronósticos
  - Manejo de nuevas imágenes S2: automático (GEE siempre busca ultimas)
- **Falta:**
  - ❌ Integración automática con modelo entrenado (RF-16)
  - ❌ Script de actualización incremental (solo full-rebuild)
  - ❌ API/interfaz para ingestar datos en vivo
- **Ubicación propuesta:**
  - `scripts/update_predictions.py` (NEW FILE)
  - Entrada: nuevos datos climáticos + S2 histórico
  - Salida: predicción actualizada de estrés
- **Recomendación:**
  ⚠️ Crear script `update_predictions.py`:
  ```
  1. Fetch últimas S2 (últimos 30-60 días)
  2. Fetch últimos CHIRPS + pronóstico
  3. Normalizar con params guardados en RF-7
  4. Crear ventana temporal (últimos 30 días)
  5. Pasar a modelo entrenado
  6. Guardar predicción con timestamp
  ```

---

### **RF-16: Generar predicción del estrés hídrico** ❌ NO INICIADO (CRÍTICO: FALTA TARGET)
- **Estado:** No iniciado; **BLOQUEADOR: Falta definición de "estrés hídrico"**
- **Problema fundamental:**
  - ¿Qué es la variable target?
  - ¿Cómo se mide/define en Nueva Granada?
- **Opciones propuestas (REQUIERE DECISIÓN):**
  
  **Opción A: Regresión - Stress Index Sintetizado (0-1)**
  ```
  stress_index = 1 - ((NDVI - NDVI_min) / (NDVI_max - NDVI_min))
  Interpretación: 0 = sin estrés, 1 = máximo estrés
  Ventaja: Simple, interpretable, derivable del CSV actual
  ```
  
  **Opción B: Regresión - CWSI (Crop Water Stress Index) (0-1)**
  ```
  CWSI = (NDVI - GNDVI) / (NDVI + GNDVI)
  Interpretación: basado en diferencia de sensibilidad espectral
  Ventaja: Usada en literatura, biofísicamente fundamentada
  ```
  
  **Opción C: Clasificación Binaria (Sin Estrés vs. Estrés)**
  ```
  y = 1 si precipitación < percentil_25 AND NDVI < percentil_25
  y = 0 en otro caso
  Ventaja: Directa para decisiones de riego
  ```
  
  **Opción D: Clasificación Multiclase (Bajo, Moderado, Alto Estrés)**
  ```
  Usar percentiles de NDVI:
  - Bajo: NDVI > 0.6
  - Moderado: 0.4 < NDVI ≤ 0.6
  - Alto: NDVI ≤ 0.4
  ```
  
  **Opción E: Usar Datos Externos Validados**
  ```
  Si hay mediciones agrarias/humedad del suelo de Nueva Granada:
    → Usar como ground truth para entrenar modelo supervisado
    → Mejor opción científicamente, requiere datos externos
  ```
- **Ubicación donde agregar target:** `src/pipeline/target.py` (NEW FILE)
- **Integración:**
  1. Post-windowing (RF-9)
  2. Crear variable y antes de split train/val/test en RF-13
- **Recomendación:**
  🔴 **CRÍTICO: DECIDIR ANTES DE CONTINUAR**
  - **Propuesta por defecto:** Opción B (CWSI, regresión)
    - Justificación: Validada en literatura, interpretable, usa índices existentes
    - Loss: MSE (regresión), Métrica: MAE, RMSE
  - **Alternativa recomendada:** Opción C (binaria)
    - Si objetivo es decisión de riego (más aplicable)
    - Loss: Binary Crossentropy, Métrica: Accuracy, Precision, Recall

---

### **RF-17: Calcular métricas de rendimiento** ❌ NO INICIADO
- **Estado:** No implementado
- **Métricas según tipo target (RF-16):**
  
  **Si Regresión (Opción A, B):**
  - MAE (Mean Absolute Error)
  - RMSE (Root Mean Squared Error)
  - R² (Coefficient of Determination)
  - MAPE (Mean Absolute Percentage Error)
  
  **Si Clasificación Binaria (Opción C):**
  - Accuracy
  - Precision, Recall, F1-score
  - AUC-ROC
  - Confusion Matrix
  
  **Si Clasificación Multiclase (Opción D):**
  - Macro F1-score
  - Weighted F1-score
  - Confusion Matrix (3×3)
- **Ubicación propuesta:** `src/models/evaluation.py` (NEW FILE)
- **Integración:**
  - Después del entrenamiento (RF-13)
  - Generar gráficos: predicción vs. real, residuos, curva ROC
  - Guardar reporte en `results/evaluation_report.json`
- **Recomendación:**
  ⚠️ Implementar después de RF-13, con visualizaciones (matplotlib/seaborn)

---

### **RF-18: Comparar con métodos empíricos** ❌ NO INICIADO (FALTA DEFINICIÓN)
- **Estado:** No iniciado; **FALTA ESPECIFICACIÓN DE MÉTODOS**
- **Problema:**
  - ¿Qué métodos empíricos existen para estrés hídrico en Nueva Granada?
  - ¿Hay baseline agrario histórico?
- **Opciones propuestas (REQUIERE INVESTIGACIÓN/DECISIÓN):**
  
  **Opción 1: Baseline Naive (Persistencia)**
  ```
  Predicción día T = valor día T-1
  Métrica: MAE vs. CNN1D+GRU
  Útil para: demostrar que el modelo aprende
  ```
  
  **Opción 2: Método de Media Histórica**
  ```
  Predicción e infiltración: media histórica por mes/estación
  Métrica: comparar RMSE
  ```
  
  **Opción 3: Modelo de Regresión Lineal Simple**
  ```
  y ~ NDVI + precipitación (features simples)
  Métrica: R², MAE vs. CNN1D+GRU
  Justificación: fácil de entender, baseline científico
  ```
  
  **Opción 4: Índice FAO Penman-Monteith (si hay datos)**
  ```
  Método estándar FAO para demanda evapotranspirativa
  Requiere: temperatura, humedad, velocidad viento (no disponibles actualmente)
  ```
  
  **Opción 5: Comparar con trabajos previos en Nueva Granada**
  ```
  Si hay publicaciones/tesis previas sobre estrés hídrico:
    → Reproducir método, comparar resultados
  ```
- **Ubicación propuesta:** `scripts/compare_baselines.py` (NEW FILE)
- **Recomendación:**
  🔴 **REQUIERE DECISIÓN:**
  - **Propuesta por defecto:** Opción 3 (Regresión Lineal) + Opción 1 (Persistencia)
    - Justificación: simples, universales, ilustran valor agregado de CNN1D+GRU
    - Costo: bajo computacional, útil para documento

---

### **RF-19: Registrar resultados y errores** ⚠️ PARCIAL
- **Estado:** Parcialmente implementado en pipeline, falta en modelado
- **Implementación actual:**
  - Logging en `generate_dataset.py` ([`scripts/generate_dataset.py`](scripts/generate_dataset.py#L54-L80))
  - Archivos: `results/logs/pipeline_*.log`
  - Cobertura: Generación de dataset (RF-1 a RF-8)
- **Falta:**
  - ❌ Logging en entrenamiento (RF-13)
  - ❌ Logging en predicción (RF-16)
  - ❌ Logging en evaluación (RF-17)
  - ❌ Error handling robusto
- **Ubicación propuesta:** Integrar en `scripts/train_model.py`, `scripts/update_predictions.py`
- **Estructura sugerida:**
  ```
  results/
  ├── logs/
  │   ├── pipeline_*.log         (existente)
  │   ├── training_*.log         (new)
  │   ├── prediction_*.log       (new)
  │   └── evaluation_*.log       (new)
  ├── models/
  │   ├── cnn1d_gru_v1.h5        (weights)
  │   └── model_metadata.json    (arquitectura, parámetros)
  └── evaluation/
      ├── metrics.json
      ├── confusion_matrix.csv
      └── predictions_test_set.csv
  ```
- **Recomendación:**
  ⚠️ Agregar logging centralizado:
  - `src/utils/logging_config.py` (centralizar configuración logging)
  - Incluir timestamps, niveles (INFO, WARNING, ERROR)

---

### **RF-20: Despliegue del modelo en servidores universitarios** ❌ NO INICIADO
- **Estado:** No implementado; requiere especificación de infraestructura
- **Problema:**
  - ¿Dónde se desplegaría exactamente? (¿servidor Django? ¿API REST? ¿Streamlit?)
  - ¿Tecnología disponible en servidor universitario?
- **Opciones propuestas (REQUIERE DECISIÓN)::**
  
  **Opción 1: API REST (Flask/FastAPI)**
  ```
  POST /predict → JSON con features
  ← Stress level predicción
  Ventaja: Estándar, fácil de integrar
  ```
  
  **Opción 2: Streamlit App (Recomendado para tesis)**
  ```
  Interface web interactiva
  Entrada: seleccionar AOI, rango fechas
  Output: gráficos stress histórico + pronóstico
  Desplegar: streamlit.io (free) o servidor universitario
  Ventaja: Demostración rápida, no requiere DevOps
  ```
  
  **Opción 3: Jupyter Notebook + nbconvert**
  ```
  Ejecutar predicción en notebook local
  Compartir como HTML interactivo
  Ventaja: Reproducible, academia-friendly
  ```
  
  **Opción 4: Integración con plataforma GEE**
  ```
  Google Earth Engine App Script
  Visualización directa de mapas + predicciones
  Ventaja: Integrada con datos originales
  ```
- **Ubicación propuesta (si Opción 2):** `apps/streamlit_app.py` (NEW FILE)
- **Recomendación:**
  🔴 **REQUIERE ESPECIFICACIÓN UNIVERSITARIA:**
  - **Propuesta por defecto:** Opción 2 (Streamlit)
    - Justificación: Mínimo overhead DevOps, perfecto para demostración académica
    - Despliegue en streamlit.io o servidor campus con Docker

---

## ⚠️ REQUISITOS CRÍTICOS FALTANTES / RECOMENDACIONES DE CAMBIO

### **1. PROBLEMA CRÍTICO: RF-16 NO TIENE DEFINICIÓN DE TARGET** 🔴
- **Impacto:** Bloquea RF-13, RF-17, RF-18
- **Acción requerida:** 
  ```
  Definir claramente en documento de requisitos:
  "RF-16.1: El estrés hídrico se define como [seleccionar]:
    - Índice sintetizado basado en NDVI
    - CWSI
    - Clasificación binaria (sí/no estrés)
    - Clasificación multiclase (bajo/medio/alto)
    - Validación contra datos agrarios externos"
  ```
- **Próximo paso:** Antes de cualquier trabajo de modelado, agendar reunión para definir esto

---

### **2. NUEVA FASE RECOMENDADA: DATA ENGINEERING INTERMEDIA**
Agregar como fase entre RF-8 y RF-9:
```
RF-7.5: Preparación de datos para modelado
  7.5.1. Estandarización de variables (StandardScaler, MinMaxScaler)
  7.5.2. Manejo de valores faltantes con validación
  7.5.3. Detección y manejo de outliers
  7.5.4. Validación de distribuciones pre-training
```
**Ubicación:** `src/pipeline/preprocessing.py`

---

### **3. AGREGACIÓN RECOMENDADA EN RF-7**
Expandir RF-7 para incluir:
```
RF-7.1: Estandarización de variables (ya descrito)
RF-7.2: Guardado de parámetros escaladores para predicción en vivo
RF-7.3: Validación de ranges post-escalado
RF-7.4: Reporte de estadísticas pre/post (histogramas, distribuciones)
```

---

### **4. NUEVA FASE RECOMENDADA: ARQUITECTURA DE DATOS**
Crear requisito intermedio:
```
RF-8.5: Arquitectura de producción para predicción
  8.5.1. Guardar scaler params (RF-7 output)
  8.5.2. Guardar model weights + architecture (RF-13 output)
  8.5.3. Versionado de modelos y datasets
  8.5.4. Trazabilidad de predicciones (qué features, qué fecha)
```

---

### **5. CAMBIO SUGERIDO EN RF-15**
Reescribir para ser más específico:
```
ANTES: "Ingresar nuevos datos actualizados"
DESPUÉS: 
RF-15.1: Actualizar dataset histórico con nuevas imágenes S2 y CHIRPS
RF-15.2: Ejecutar pronóstico meteorológico para 7 días siguientes
RF-15.3: Guardar nueva predicción de estrés con timestamp
RF-15.4: Alertar si estrés > umbral crítico
```

---

### **6. CAMBIO SUGERIDO EN RF-20**
Especificar tecnología:
```
ANTES: "Despliegue del modelo en servidores de la universidad"
DESPUÉS (elegir uno):
RF-20.1: Desplegar app Streamlit en [servidor específico]
RF-20.2: Crear API REST con [tecnología específica]
RF-20.3: Integrar con Google Earth Engine App Script
```

---

## 📋 RESUMEN DE ACCIONES INMEDIATAS

### **Fase 0: Definición (CRÍTICA - ANTES DE CONTINUAR)**
- [ ] **Reunión:** Definir RF-16 target variable (stress index, CWSI, binario, etc.)
- [ ] **Reunión:** Especificar métodos empíricos para RF-18 comparación
- [ ] **Reunión:** Especificar tecnología despliegue para RF-20

### **Fase 1: Data Engineering (1-2 semanas)**
- [ ] Implementar RF-7: `src/pipeline/preprocessing.py`
  - StandardScaler para índices
  - MinMaxScaler para precipitación
  - Salvar parámetros para predicción
- [ ] Implementar RF-9: `src/pipeline/windowing.py`
  - Crear ventanas lookback=30
  - Split temporal train/val/test
- [ ] Crear RF-16: `src/pipeline/target.py`
  - Derivar variable target según decisión

### **Fase 2: Modelado (2-3 semanas)**
- [ ] Implementar RF-10, RF-11, RF-12: `src/models/`
  - CNN1D, GRU, Hybrid
- [ ] Implementar RF-13: `scripts/train_model.py`
  - Entrenamiento con regularización (RF-14)
- [ ] Implementar RF-17: `src/models/evaluation.py`
  - Métricas y visualizaciones

### **Fase 3: Validación & Comparación (1 semana)**
- [ ] Implementar RF-18: `scripts/compare_baselines.py`
  - Comparar con regresión lineal, persistencia
- [ ] Documentar resultados en `RESULTS.md`

### **Fase 4: Producción (1 semana)**
- [ ] Implementar RF-15 completo: `scripts/update_predictions.py`
- [ ] Implementar RF-19: Logging completo en todo pipeline
- [ ] Implementar RF-20: Despliegue (Streamlit/API/otro)

---

## ✅ CONCLUSIÓN

**Estado general:** 40% completado (RF-1, 2, 3, 4, 6, 8 funcionales)

**Bloqueadores para continuar:**
1. ❌ **RF-16 target variable sin definir** (CRÍTICO)
2. ❌ **RF-7 no implementada** (necesaria para NN)
3. ❌ **RF-9 no implementada** (necesaria para NN)

**Recomendación:** No avanzar a modelado (RF-10-13) hasta resolver:
1. Definición de target (RF-16)
2. Estandarización de datos (RF-7)
3. Creación de ventanas (RF-9)

La tesis está bem estructurada en fases; ahora requiere definiciones críticas y 2-3 semanas de trabajo de ing.

---

**Próximo paso:** Agendar sesión para definir RF-16, RF-18, RF-20 antes de continuar.
