# Condiciones de Entrenamiento - Revision Previa (transicion v1.0 -> v1.1)

Fecha de actualizacion: 2026-04-23
Estado: EN REVISION METODOLOGICA PRE-ENTRENAMIENTO

## 1. Objetivo del modelo

- Tipo de problema: Regresion supervisada multistep.
- Variable objetivo: `WSI` (Water Stress Index).
- Rango del target: [0, 1].
- Interpretacion del target:
  - 0.00-0.20: estres bajo
  - 0.20-0.50: estres moderado
  - 0.50-0.75: estres alto
  - 0.75-1.00: estres critico

## 2. Dataset base y alcance temporal

- Fuente de entrenamiento: `results/datasets/water_stress_dataset.csv`.
- Frecuencia temporal: diaria.
- Cobertura temporal de referencia: 2020-01-01 a 2026-03-28.
- Area de estudio: AOI definida en `data/raw/aoi.geojson`.

## 3. Definicion del target WSI (revision v1.1)

- Formula global:
  - `WSI_t = alpha * C_P(t) + (1 - alpha) * C_V(t)`

- Regla de consistencia estructural (revision actual):
  - Se mantiene un solo regimen para el target supervisado.
  - No se adopta como target principal la regla `WSI = C_P` en dias sin vegetacion.

- Parametros oficiales:
  - `alpha = 0.40`
  - `1 - alpha = 0.60`

- Componente de precipitacion `C_P(t)`:
  - `p_low = 0.60`
  - `p_high = 0.80`
  - `gamma = 2.0`
  - `delta = 2.0`
  - `deficit_scale = 1.0`
  - `lambda_excess = 0.5`

- Componente de vegetacion `C_V(t)`:
  - `0.45 * (1 - p_NDMI)`
  - `0.30 * p_MSI`
  - `0.25 * (1 - p_NDVI)`

- Percentiles estacionales:
  - Ventana principal por dia del ano: +-7 dias.
  - Ventana fallback por dia del ano: +-14 dias.
  - Muestra minima para percentil: 5 observaciones.

- Acumulado de precipitacion:
  - `P30`: suma movil de 30 dias.

## 4. Regla para faltantes (revision v1.1)

- Politica de huecos cortos/largos (revision actual):
  - Si faltan indices satelitales clave por `g <= 5` dias consecutivos:
    - Reconstruccion por interpolacion temporal lineal de `NDVI`, `NDMI`, `MSI`.
    - Recalculo de `C_V` y luego `WSI` con formula global.
  - Si el hueco es `g > 5`:
    - No reconstruir target para supervision (`missing_long_gap`).

- Trazabilidad obligatoria:
  - Etiqueta por dia: `observed`, `reconstructed_short_gap`, `missing_long_gap`.
  - Reportar cobertura y conteo por etiqueta en cada corrida.

- Sensibilidad minima requerida:
  - Repetir experimento con umbral alternativo `g <= 3`.
  - Mantener `g <= 5` solo si no degrada estabilidad ni consistencia.

## 5. Features oficiales de entrada (X)

- `NDVI`
- `GNDVI`
- `EVI`
- `SAVI`
- `NDMI`
- `MSI`
- `NDWI_McFeeters`
- `NBR`
- `precipitation_mm`

Total features: 9.

## 6. Configuracion oficial de ventanas temporales

- Longitud de entrada (`input_len`): 30 dias.
- Horizonte de prediccion (`pred_len`): 7 dias.
- Paso de ventana (`step`): 1 dia.

Shapes esperados en artefactos:
- `X`: `(N, 30, 9)`
- `y`: `(N, 7, 1)`

## 6.1 Politica oficial anti-leakage en preprocess

Para la revision v1.1 se fija el siguiente orden obligatorio en preprocess:

- Split temporal primero (train/val/test por fecha).
- Imputacion satelital por split usando interpolacion temporal `forward` y `feature_impute_limit=7`.
- Cualquier reconstruccion para target por huecos cortos se realiza dentro de cada split (sin mezclar informacion entre train/val/test).
- Estandarizacion sin leakage: `fit` de scaler solo en train, `transform` en val/test.
- Construccion de ventanas por split (sin mezclar periodos).

## 7. Split temporal oficial

Para preservar causalidad temporal, el split debe ser por fecha y no aleatorio.

Split temporal de referencia (revision actual):
- Train: 2020-01-01 a 2024-01-01
- Validacion: 2024-01-02 a 2025-01-01
- Test: 2025-01-02 a 2026-03-28

Conteos de referencia (corrida congelada 2026-04-11):
- Filas dataset: 2279
- Ventanas totales: 1529
- Split por `end_dates`: train=1151, val=266, test=112

## 8. Artefactos oficiales previos a entrenamiento

Toda corrida final de preprocess para esta revision debe generar:

- `results/datasets/preprocessed/dataset_with_wsi.csv`
- `results/datasets/preprocessed/dataset_standardized.csv`
- `results/datasets/preprocessed/windows.npz`
- `results/datasets/preprocessed/scalers.pkl`
- `results/datasets/preprocessed/scaler_stats.json`

## 9. Condiciones de entrenamiento (infraestructura)

- Entorno de entrenamiento: Google Colab (GPU).
- Entorno de preparacion de datos: local (VS Code).
- Regla de consistencia: los datos usados en Colab deben provenir de los artefactos de la version vigente.

## 10. Criterios de validacion obligatoria antes de entrenar

Antes de iniciar entrenamiento se debe verificar:

- `WSI` dentro de [0,1].
- Shapes correctos de `X` y `y`.
- Numero de muestras suficiente en train/validacion/test.
- Distribucion de `WSI` con variabilidad adecuada (no concentrada en un solo rango).
- Logs sin errores de preprocesamiento.
- Confirmar politica anti-leakage activa en logs (`forward-only` y scaler ajustado solo en train).

## 11. Regla de control de cambios

- Cualquier cambio de formula, parametros, ventanas, features, split o politica de faltantes invalida esta version.
- Si se modifica algun elemento, se debe crear una nueva version (ejemplo: v1.1 o v2.0) y repetir generacion de artefactos.

Nota de transicion:
- Este documento queda como base de transicion para definir `v1.1`.
- La congelacion definitiva de `v1.1` se emite despues de correr y comparar `g<=5` vs `g<=3`.

---

Responsable: Proyecto Water Stress (tesis)
Version: transicion v1.0 -> v1.1
