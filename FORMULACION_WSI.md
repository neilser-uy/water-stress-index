# Formulacion matematica del WSI y percentiles estacionales

## Objetivo

Definir un target continuo `WSI` (Water Stress Index) en el rango `[0, 1]` para entrenamiento supervisado:

- `WSI = 0`: estado hidrico ideal (sin estres relevante)
- `WSI = 1`: estres hidrico severo (por deficit o por exceso)

El indice combina dos fuentes:
1. Forzante climatico por precipitacion (`C_P`)
2. Respuesta de la vegetacion (`C_V`)

---

## Definiciones base

### 1) Percentiles historicos estacionales

Para cada variable `X` y fecha `t`, se calcula un percentil estacional `p_X(t)` en `[0,1]` comparando el valor del dia con su historico estacional.

Implementacion usada:
- Esquema por dia-del-año (DOY)
- Ventana principal: `+-7` dias
- Ventana de respaldo: `+-14` dias si no hay muestra suficiente
- Muestra minima recomendada: `5` observaciones

Interpretacion:
- `p_X(t) cercano a 0`: valor bajo para esa epoca
- `p_X(t) cercano a 1`: valor alto para esa epoca

Esto evita sesgos por estacionalidad (no se compara marzo con agosto sin contexto).

### 2) Acumulado de precipitacion

Se define `P30(t)` como acumulado de precipitacion de los ultimos 30 dias.
Luego se calcula `p_P30(t)` con el mismo enfoque estacional.

---

## Formula general del indice

`WSI_t = alpha * C_P(t) + (1 - alpha) * C_V(t)`

Con `alpha = 0.40`.

- `C_P(t)`: componente de estres por precipitacion (asimetrico)
- `C_V(t)`: componente de estres observado en vegetacion

---

## Componente de precipitacion asimetrico

Se usa una funcion por tramos con zona de confort y penalizacion diferenciada:

- Umbral inferior de confort: `p_low = 0.60`
- Umbral superior de confort: `p_high = 0.80`

Definicion:

- Si `p_P30(t) < p_low`:
  - `C_P(t) = deficit_scale * ((p_low - p_P30(t)) / p_low)^gamma`
- Si `p_low <= p_P30(t) <= p_high`:
  - `C_P(t) = 0`
- Si `p_P30(t) > p_high`:
  - `C_P(t) = lambda_excess * ((p_P30(t) - p_high) / (1 - p_high))^delta`

Parametros recomendados:
- `deficit_scale = 1.0`
- `lambda_excess = 0.5`
- `gamma = 2`
- `delta = 2`

### Justificacion

1. Se incluye `deficit_scale` para estandarizar la expresion de ambos tramos (analoga a `lambda_excess`).
2. `deficit_scale = 1.0` mantiene castigo completo por deficit.
3. `lambda_excess = 0.5` reduce castigo por exceso para reflejar que, en pasto y contexto seco, el deficit suele ser mas danino que exceso moderado.
4. `gamma = 2` y `delta = 2` generan penalizacion convexa:
   - cerca del umbral: penalizacion suave
   - en extremos: penalizacion crece mas rapido
5. La zona `[0.60, 0.80]` define confort hidrico desplazado hacia condiciones mas humedas, coherente con el cultivo y contexto local.

---

## Componente de vegetacion

`C_V(t) = 0.45 * (1 - p_NDMI(t)) + 0.30 * p_MSI(t) + 0.25 * (1 - p_NDVI(t))`

### Justificacion de variables y pesos

1. `NDMI` (0.45): mayor peso por su relacion directa con contenido de agua en vegetacion.
2. `MSI` (0.30): sensible a estres hidrico; valores altos indican mayor estres.
3. `NDVI` (0.25): aporta vigor general, util pero menos especifico de agua que NDMI/MSI.

Signo de cada termino:
- `1 - p_NDMI`: NDMI bajo para su estacionalidad incrementa estres.
- `p_MSI`: MSI alto incrementa estres.
- `1 - p_NDVI`: NDVI bajo incrementa estres.

---

## Mezcla final y su significado

Con `alpha = 0.40`:

`WSI_t = 0.40 * C_P(t) + 0.60 * C_V(t)`

Interpretacion:
- 40% viene del forzante meteorologico (lluvia)
- 60% viene de respuesta biofisica observada

Esto prioriza la senal de vegetacion como evidencia directa del estado del cultivo.

---

## Politica para dias sin observacion satelital (v1.1 pre-entrenamiento)

Para entrenamiento supervisado se adopta un criterio de **regimen unico** para el target:

- La formula objetivo se mantiene igual en todos los dias:
  - `WSI_t = alpha * C_P(t) + (1 - alpha) * C_V(t)`
- No se usa como target principal la regla `WSI_t = C_P(t)` en dias sin vegetacion.

Definiciones operativas:

- `g`: longitud del hueco consecutivo sin observacion satelital util para `NDVI`, `NDMI`, `MSI`.

Reglas:

1. Si `g <= 5` dias (hueco corto):
  - Se reconstruyen `NDVI`, `NDMI`, `MSI` por interpolacion temporal lineal.
  - Se recalculan percentiles (`p_NDVI`, `p_NDMI`, `p_MSI`) y `C_V`.
  - Se calcula `WSI` con la formula general (`C_P + C_V`).

2. Si `g > 5` dias (hueco largo):
  - No se reconstruye `C_V`.
  - El `WSI` se marca como no confiable para supervision (`missing` para entrenamiento).

3. Trazabilidad obligatoria:
  - Cada dia debe quedar etiquetado como:
    - `observed`
    - `reconstructed_short_gap`
    - `missing_long_gap`

4. Sensibilidad metodologica:
  - Se valida robustez repitiendo el pipeline con `g <= 3`.
  - Si resultados son equivalentes, se mantiene `g <= 5` por mayor retencion de datos.
  - Si `g <= 5` introduce inestabilidad relevante, se adopta `g <= 3`.

---

## Rango y consistencia

Todos los componentes se acotan a `[0,1]`, por lo que `WSI` queda en `[0,1]`.

Lectura operativa sugerida:
- `0.00 - 0.20`: estres bajo
- `0.20 - 0.50`: estres moderado
- `0.50 - 0.75`: estres alto
- `0.75 - 1.00`: estres critico

Estos umbrales pueden ajustarse por validacion posterior.

---

## Nota metodologica

Sin mediciones de campo directas, `WSI` se interpreta como un **proxy cuantitativo** de estres hidrico, construido de forma reproducible y justificable con series historicas satelitales y climaticas.

La calibracion fina de parametros (`alpha`, umbrales, pesos) debe documentarse con analisis de sensibilidad y coherencia temporal.

En esta etapa, la prioridad metodologica es estabilizar el target ante faltantes satelitales usando la politica de huecos cortos/largos descrita arriba. El analisis de sensibilidad de `alpha` se realiza despues de validar estabilidad del target.
