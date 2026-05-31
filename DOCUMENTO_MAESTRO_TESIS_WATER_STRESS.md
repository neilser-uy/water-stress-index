# Water Stress Index (WSI): documento maestro de la tesis

## Proposito de este documento

Este archivo resume, de forma integral y argumentada, el proyecto Water Stress Index (WSI) desarrollado en esta tesis. La idea no es solo describir que hace el sistema, sino explicar por que existe, por que esta diseñado asi, que problema cientifico y operativo resuelve, y que justificacion hay detras de cada decision metodologica.

El objetivo es que una persona ajena al proyecto pueda entender el problema, la formulacion teorica, la construccion del dataset, el preprocesamiento, la arquitectura de modelos, la estrategia de inferencia en tiempo real, las decisiones de reproducibilidad y las limitaciones reales del sistema.

---

## 1. Problema que aborda la tesis

El proyecto busca estimar el estado de estres hidrico de una cobertura vegetada a partir de observacion satelital y forzantes climaticos. En terminos practicos, se desea predecir un indice continuo entre 0 y 1 que represente la intensidad del estres hidrico, donde:

- 0 significa un estado hidrico favorable.
- 1 significa estres hidrico severo.

La motivacion de fondo es agricola y ambiental. En zonas donde la disponibilidad de agua varía rapidamente, el monitoreo visual o manual no basta. Se necesita un indicador cuantitativo, reproducible y actualizable que combine dos clases de informacion:

1. Lo que observa la vegetacion desde el espacio.
2. Lo que sugiere el clima reciente, especialmente la precipitacion.

Eso permite construir una estimacion operativa del estres hidrico sin depender exclusivamente de mediciones de campo, que suelen ser costosas, espaciadas o inexistentes.

---

## 2. Idea central del proyecto

La tesis se apoya en una premisa simple, pero potente: el estres hidrico no aparece por una sola causa ni se refleja en una sola variable. Se manifiesta como la interaccion entre el forzante externo (lluvia, acumulados de precipitacion, condiciones atmosfericas) y la respuesta de la cobertura vegetal (indices espectrales sensibles al vigor, agua en la vegetacion y estructura foliar).

Por eso el proyecto no intenta predecir solo una serie meteorologica ni solo un indice espectral. Lo que hace es construir un WSI sintetico que actua como proxy del estado hidrico del sistema.

La logica del proyecto puede resumirse asi:

- La precipitacion indica la presion hidrica potencial sobre el sistema.
- La vegetacion refleja el efecto acumulado de esa presion.
- La combinacion de ambas señales produce un indice mas interpretable y mas estable que cualquiera de ellas por separado.

---

## 3. Fundamento teorico del WSI

### 3.1 El WSI como indice continuo

El WSI se define en el rango [0, 1] para que sea interpretable como escala normalizada de estres.

- 0.00 a 0.20: estres bajo.
- 0.20 a 0.50: estres moderado.
- 0.50 a 0.75: estres alto.
- 0.75 a 1.00: estres critico.

La ventaja de una variable continua frente a una clasificacion dura es que conserva informacion de gradiente. En agricultura y monitoreo ambiental, eso es valioso porque el estres no cambia de forma binaria; evoluciona gradualmente.

### 3.2 Formulacion matematica general

La formulacion consolidada en el proyecto es:

$$
WSI_t = \alpha \cdot C_P(t) + (1 - \alpha) \cdot C_V(t)
$$

donde:

- $C_P(t)$ es el componente asociado a precipitacion.
- $C_V(t)$ es el componente asociado a vegetacion.
- $\alpha = 0.40$.

Este valor no se eligio de forma arbitraria. Responde a una idea metodologica concreta: la vegetacion es la evidencia mas directa del estado del sistema, pero la precipitacion aporta el contexto causal. Por eso se le da mayor peso a la respuesta observada que al forzante meteorologico, sin ignorar este ultimo.

---

## 4. Por que se usan percentiles estacionales

### 4.1 El problema de la estacionalidad

Comparar valores crudos de indices o lluvia entre estaciones distintas puede inducir errores graves. Un NDVI moderado en una epoca seca puede significar algo muy distinto a ese mismo NDVI en epoca lluviosa. Lo mismo ocurre con la precipitacion acumulada.

Por eso el proyecto convierte las variables a percentiles historicos estacionales, de manera que cada observacion se evalua frente a su propio contexto temporal.

### 4.2 Definicion operativa

Para cada variable $X$ y fecha $t$, se calcula un percentil estacional $p_X(t)$ en [0, 1] comparando la observacion con su historial de dias equivalentes del ano.

La implementacion usa:

- Ventana principal por dia del ano de ±7 dias.
- Ventana de respaldo de ±14 dias si faltan muestras.
- Muestra minima recomendada de 5 observaciones.

### 4.3 Por que esta decision es importante

Este enfoque hace que la comparacion sea justa y biologicamente interpretable. En lugar de comparar marzo con agosto como si fueran equivalentes, compara cada dia con el comportamiento tipico de esa epoca. Eso reduce sesgo estacional y mejora la estabilidad del indice.

---

## 5. Componente de precipitacion: logica y justificacion

### 5.1 Variable de entrada

El sistema no usa solo la lluvia del dia, sino un acumulado de 30 dias, denotado como $P30(t)$.

Esto tiene una justificacion fisica clara:

- El estres hidrico no depende solo del ultimo evento de lluvia.
- La disponibilidad de agua en suelo y planta responde a acumulados.
- Un episodio aislado de lluvia puede no revertir un deficit prolongado.

### 5.2 Componente asimetrico

El componente de precipitacion se formula de manera asimetrica, con una zona de confort y penalizaciones distintas para deficit y exceso.

Los parametros usados son:

- $p_{low} = 0.60$
- $p_{high} = 0.80$
- $\gamma = 2$
- $\delta = 2$
- `deficit_scale = 1.0`
- `lambda_excess = 0.5`

La logica es:

- Si la precipitacion acumulada estacional es demasiado baja, el riesgo hidrico sube rapido.
- Si es moderada, se considera una zona de confort.
- Si es excesiva, se penaliza, pero con menor intensidad que el deficit.

### 5.3 Por que el castigo al exceso es menor

En este contexto, el deficit de agua suele ser mas danino que un exceso moderado. La vegetacion tolera mejor ciertos excesos que una ausencia prolongada de agua. Por eso el parametro `lambda_excess` es menor que 1.

### 5.4 Por que la penalizacion es convexa

Usar exponentes 2 en ambos tramos produce una respuesta suave cerca del umbral y mas intensa en los extremos. Esa curvatura es util porque evita saltos artificiales y refleja mejor la naturaleza gradual del estres.

---

## 6. Componente de vegetacion: por que esos indices y esos pesos

### 6.1 Variables elegidas

El proyecto usa indices espectrales derivados de Sentinel-2 que capturan distintas facetas del estado de la cobertura:

- NDVI
- GNDVI
- EVI
- SAVI
- NDMI
- MSI
- NDWI_McFeeters
- NBR

Estas variables no son redundantes en sentido estricto. Algunas capturan vigor general, otras contenido de agua, otras sensibilidad al suelo o al estres estructural.

### 6.2 Formula del componente vegetal

La tesis consolida el componente de vegetacion como:

$$
C_V(t) = 0.45 \cdot (1 - p_{NDMI}(t)) + 0.30 \cdot p_{MSI}(t) + 0.25 \cdot (1 - p_{NDVI}(t))
$$

### 6.3 Justificacion de cada termino

- NDMI recibe el mayor peso porque es uno de los indicadores mas utiles para contenido de agua en vegetacion.
- MSI representa estres hidrico de forma sensible; valores altos suelen asociarse a mayor tension.
- NDVI aporta vigor general, pero es menos especifico para agua que NDMI o MSI.

El signo de los terminos tambien importa:

- Si NDMI baja respecto a lo esperado, el estres sube.
- Si MSI sube respecto a lo esperado, el estres sube.
- Si NDVI cae, se interpreta como debilitamiento de vigor, lo cual tambien aumenta el estres.

### 6.4 Por que no usar una sola variable

Una sola banda o indice puede fallar por ruido atmosferico, saturacion, heterogeneidad espacial o condiciones fenologicas. Mezclar varias señales reduce fragilidad y da una lectura mas robusta del sistema.

---

## 7. Definicion del target para entrenamiento

### 7.1 El target no es un label discreto

El entrenamiento es supervisado, pero el target no es una clase. Es una variable continua. Eso permite que el modelo aprenda gradientes finos de estres, que es mas acorde con la realidad biofisica.

### 7.2 Regla de consistencia metodologica

La version actual del proyecto mantiene un solo regimen de target:

$$
WSI_t = \alpha \cdot C_P(t) + (1 - \alpha) \cdot C_V(t)
$$

No se usa como target principal la regla simplificada `WSI = C_P` en dias sin vegetacion.

### 7.3 Por que esta decision es correcta

Porque evita que el target cambie de naturaleza segun la disponibilidad de datos. Eso seria metodologicamente inconsistente: el modelo no aprenderia una sola funcion, sino dos objetivos distintos. La tesis prefiere sacrificar algunos dias con mala cobertura antes que introducir un target hibrido incoherente.

---

## 8. Dataset: de donde sale y por que se construye asi

### 8.1 Fuente base

El dataset historico principal se almacena en `results/datasets/water_stress_dataset.csv` y su version preprocesada en `results/datasets/preprocessed/`.

La informacion proviene de una combinacion de:

- Observacion satelital Sentinel-2.
- Precipitacion CHIRPS.
- Fallback meteorologico cuando CHIRPS no es suficiente.

### 8.2 Por que integrar GEE

Google Earth Engine permite acceder a series historicas espaciales sin tener que descargar manualmente escenas individuales. Eso hace el pipeline reproducible, automatizable y escalable.

La tesis no usa GEE como adorno tecnico, sino como mecanismo estructural para que la inferencia pueda actualizarse en tiempo real.

### 8.3 Ventana temporal del dataset

El sistema trabaja con una frecuencia diaria. La ventana historica de entrenamiento y prediccion se define en bloques de 30 dias de entrada, con horizonte de 7 dias.

La razon es doble:

- 30 dias capturan una memoria hidrica suficientemente larga para el sistema.
- 7 dias es un horizonte operativo razonable para monitoreo y gestion.

---

## 9. Preprocesamiento: por que es una parte central de la tesis

### 9.1 Estandarizacion

Antes de entrenar, las features se escalan con StandardScaler:

$$
X_{scaled} = \frac{X - \mu}{\sigma}
$$

Esto es necesario porque las variables vienen en escalas distintas y una red neuronal sensitiva a gradientes no debe interpretar una variable con rango alto como mas importante solo por magnitud numerica.

### 9.2 Construccion de ventanas

El aprendizaje usa ventanas deslizantes:

- Entrada: 30 dias.
- Salida: 7 dias.
- Paso: 1 dia.

Eso transforma una serie diaria en un conjunto de muestras supervisadas aptas para aprendizaje profundo.

### 9.3 Politica anti-leakage

Una decision clave de la tesis es evitar fuga de informacion temporal. Por eso el preprocesamiento moderno sigue esta logica:

- Split temporal primero.
- Imputacion por split.
- Scaler ajustado solo en train.
- Ventanas construidas por split sin mezclar periodos.

Esta regla es esencial. Si se ajustara el scaler o la imputacion con datos futuros, el rendimiento aparente seria artificialmente optimista.

### 9.4 Que archivos guarda el pipeline

El preprocesamiento genera artefactos con funciones distintas, y cada uno existe para evitar ambiguedades entre preparacion, entrenamiento e inferencia:

- `dataset_standardized.csv`
- `dataset_with_wsi.csv`
- `windows.npz`
- `scalers.pkl`
- `scaler_stats.json`

Su proposito es el siguiente:

- `dataset_with_wsi.csv`: version consolidada del dataset diario con la variable objetivo `WSI` ya calculada. Es la base interpretativa del experimento.
- `dataset_standardized.csv`: mismo dataset, pero con las features escaladas. Es el insumo directo para modelado y para inferencia coherente.
- `windows.npz`: empaqueta los tensores `X` y `y` ya convertidos a ventanas temporales. Es el artefacto que realmente consume Colab para entrenar.
- `scalers.pkl`: conserva los objetos `StandardScaler` ajustados en train para poder transformar datos nuevos de forma exacta durante inferencia.
- `scaler_stats.json`: resume medias y desviaciones usadas por feature. Es util para auditoria, debugging y reconstruccion rapida de la estandarizacion.

Eso no es solo organizacion de archivos. Es trazabilidad experimental: cualquier corrida posterior puede reconstruirse, auditarse y volver a alimentar el modelo sin reentrenar desde cero.

### 9.5 Necesidad de la estandarizacion

La estandarizacion no se usa por conveniencia, sino por estabilidad numerica y metodologica.

Las features del proyecto viven en escalas muy distintas:

- indices espectrales: tipicamente acotados alrededor de [-1, 1] o [0, 1], segun transformacion,
- precipitacion: puede tomar valores cercanos a 0 o picos mucho mayores,
- componentes derivados: pueden mostrar distribuciones asimetricas.

Si se alimenta una red convolucional o recurrente con magnitudes heterogeneas, el aprendizaje se sesga hacia las variables con mayor escala numerica. La estandarizacion corrige eso y convierte cada feature en una contribucion mas comparable.

En terminos matematicos:

$$
z = \frac{x - \mu_{train}}{\sigma_{train}}
$$

La referencia critica es `train`: la media y desviacion deben calcularse solo con entrenamiento para no filtrar informacion del futuro.

### 9.6 Anti-leakage explicado con mas precision

La politica anti-leakage protege contra tres tipos de fuga:

1. Fuga por escalado: usar estadisticos del conjunto completo haria que train vea distribuciones de test.
2. Fuga por imputacion global: completar huecos con datos del futuro cambia la estructura real del pasado.
3. Fuga por ventanas mezcladas: si una ventana cruza train/val/test, el modelo aprende con contexto futuro al predecir pasado.

Por eso la tesis fija el orden correcto:

1. Separar por fecha.
2. Imputar dentro de cada split.
3. Ajustar el scaler solo con train.
4. Transformar val/test con los parametros de train.
5. Construir ventanas dentro de cada particion.

Ese orden preserva causalidad temporal y evita un error muy comun en series temporales: reportar metricas demasiado buenas porque el pipeline vio el futuro indirectamente.

---

## 10. Tratamiento de huecos y datos faltantes

### 10.1 Por que los huecos importan tanto

En datos satelitales y climaticos, los faltantes son la norma, no la excepcion. Nubes, limites de adquisicion, ruido instrumental y disponibilidad de fuente hacen que el flujo de datos tenga interrupciones.

Si esos huecos no se manejan bien, una red neuronal aprende patrones falsos o directamente no puede inferir.

### 10.2 Estrategia general del proyecto

El sistema aplica tratamiento diferenciado segun la longitud del hueco:

- Huecos cortos: interpolacion suave.
- Huecos medianos: relleno con criterio, pero con advertencia.
- Huecos largos: no se inventa informacion; se marca baja confiabilidad.

### 10.3 Whittaker smoothing

Para huecos internos cortos o moderados se usa Whittaker, que resuelve un problema de suavizado penalizado:

$$
\min_z ||W(y - z)||^2 + \lambda ||D^2 z||^2
$$

donde:

- $y$ es la serie observada.
- $z$ es la serie suavizada.
- $W$ pondera observaciones vs faltantes.
- $D^2$ penaliza curvatura excesiva.
- $\lambda$ controla la suavidad.

### 10.4 Por que Whittaker y no una simple interpolacion lineal

La interpolacion lineal rellena, pero no entiende la suavidad temporal del fenomeno. Whittaker incorpora un criterio regularizado que preserva mejor tendencias y evita zigzags artificiales.

### 10.5 Donde se usa Whittaker en todo el proyecto

Whittaker no se usa como parte interna del modelo neuronal. No forma parte de la arquitectura CNN1D+GRU ni del objetivo de entrenamiento.

Su papel es previo al modelo, en dos puntos concretos:

- en el preprocesamiento, para reconstruir series historicas y generar ventanas de entrenamiento mas limpias;
- en inferencia en tiempo real, para suavizar huecos recientes antes de construir la ventana que consume el modelo.

Esto significa que Whittaker actua sobre la entrada temporal, no sobre la salida del modelo. La red sigue aprendiendo y prediciendo WSI; Whittaker solo se encarga de que la secuencia tenga continuidad suficiente para que el modelo pueda operar.

### 10.6 Politica de borde derecho: que hace exactamente

El borde derecho es el tramo final de la serie, es decir, los dias mas cercanos a la fecha de ejecucion. Aqui el problema no es solo interpolar, sino decidir si se permite una extrapolacion controlada.

La politica implementada en inferencia distingue tres casos:

- hueco trailing hasta 14 dias: se aplica un relleno suave tipo Kalman/local trend, que intenta seguir la dinamica reciente sin inventar una pendiente extrema;
- hueco trailing entre 15 y 35 dias: se activa relleno agresivo/conservador para completar la secuencia y permitir la prediccion, pero dejando constancia explicita en `trailing_fill_info`;
- hueco trailing mayor a 35 dias: no se debe confiar en la ventana y la calidad debe degradarse de forma fuerte.

La idea no es simular verdad, sino evitar que una ventana incompleta rompa la inferencia. Se prioriza continuidad operativa, pero con trazabilidad para que el usuario sepa que el ultimo tramo es extrapolado.

### 10.7 Justificacion de esa politica de borde

El borde derecho es donde la incertidumbre crece mas rapido. A diferencia de un hueco interno, aqui no existe observacion futura disponible para corregir la curva. Por eso la politica no trata el borde como un simple hueco mas.

La justificacion es pragmaticamente metodologica:

- si el hueco es corto, el relleno conserva la forma general;
- si el hueco es mediano, se prefiere una extrapolacion conservadora antes que dejar la ventana inutilizable;
- si el hueco es muy largo, la salida pierde credibilidad y debe reflejarse en la confianza.

Ese equilibrio evita dos extremos igual de malos: rechazar demasiadas inferencias o inventar series demasiado agresivas sin advertencia.

### 10.8 Politica de borde derecho

El borde final de la serie es especialmente delicado. Si la serie termina sin observaciones recientes, no basta con interpolar: eso seria extrapolar. La tesis adopto una politica explicita de trailing fill para evitar entradas incompletas en la inferencia, pero con trazabilidad de cuanta informacion fue inventada.

Esto es importante porque el modelo necesita una ventana completa para operar, pero la decision de llenar el borde no debe quedar oculta.

---

## 11. Arquitectura de inferencia en tiempo real

### 11.1 Idea general

La inferencia actual no depende del ultimo dato almacenado en disco, sino de la fecha real de ejecucion. Eso fue un cambio conceptual muy importante.

El sistema:

1. Descarga datos recientes de GEE.
2. Fusiona con historico.
3. Rellena huecos segun reglas.
4. Busca la ultima ventana valida de 30 dias.
5. Predice 7 dias hacia adelante.

### 11.2 Que pasa cuando faltan dias del satelite y solo queda precipitacion

Este es uno de los puntos mas importantes de la operacion real.

El modelo necesita una ventana de 30 dias con las 9 features. Si faltan varios dias satelitales, la serie de indices espectrales puede quedar incompleta. En ese caso el sistema no elimina automaticamente la inferencia. Primero intenta recuperar continuidad con la informacion disponible:

- si el hueco satelital es corto, usa interpolacion suave;
- si la informacion satelital ya no alcanza para reconstruir con seguridad, la serie se completa con los datos climaticos disponibles, sobre todo precipitacion;
- si aun asi la ventana queda incompleta, se activa la politica de borde para completar la secuencia y, al mismo tiempo, se marca la calidad del dato.

La idea no es decir que la precipitacion sustituye a la vegetacion. No lo hace. Pero la precipitacion ayuda a mantener la serie operativa cuando la observacion satelital falla. Luego la confianza final se ajusta porque el modelo sabe que esa entrada tiene mayor nivel de imputacion.

### 11.3 Por que era necesario

Si el motor usara solo el CSV historico congelado, la prediccion quedaria desfasada. La tesis no busca una prueba offline aislada, sino un mecanismo util en produccion o cuasi-produccion.

### 11.4 Persistencia como baseline

La prediccion final no se basa solo en la red. Usa una persistencia como linea base:

$$
WSI_{forecast} = WSI_{persistence} + residuals_{modelo}
$$

Esta decision se apoya en una idea fisica y estadistica: el estado hidrico tiene inercia. Si el modelo aprende a estimar el cambio respecto al ultimo valor conocido, suele ser mas estable que intentar predecir valores absolutos desde cero.

### 11.5 Por que prediccion residual y no directa

El enfoque residual ayuda a:

- estabilizar entrenamiento,
- preservar continuidad temporal,
- facilitar comparacion con persistencia,
- reducir el impacto de sesgos globales.

---

## 12. Modelo V1: por que fue la base de produccion

### 12.1 Arquitectura general

El modelo V1 combina convoluciones 1D y GRU. Esa mezcla no es caprichosa:

- CNN1D detecta patrones locales y transiciones cortas en la serie.
- GRU captura dependencia temporal de mayor alcance con menos complejidad que una LSTM completa.

La arquitectura aprendida en el proyecto termina siendo una solucion razonable entre capacidad, estabilidad y coste computacional.

### 12.2 Como se entreno el modelo en Colab

La corrida final de entrenamiento se realizo en Google Colab, usando GPU, y partiendo de los artefactos congelados del preprocesamiento local.

La secuencia operativa fue, en esencia, la siguiente:

1. Cargar `windows.npz` y los artefactos asociados generados en el preprocesamiento.
2. Cargar el conjunto de entrenamiento, validacion y test segun el split temporal congelado.
3. Definir la arquitectura `CNN1D + GRU` residual.
4. Entrenar con optimizador Adam y seguimiento de `MAE` y `val_MAE`.
5. Reducir la tasa de aprendizaje durante la corrida cuando la mejora se estabilizo.
6. Evaluar la salida final contra persistencia y guardar artefactos de comparacion.

Los artefactos del experimento confirman esa corrida:

- `run_metadata.json` registra el experimento `train_20260424_180213`.
- `metrics_hybrid_residual.json` guarda `mae_test = 0.0828709304` y `rmse_test = 0.1102033058`.
- `model_comparison_summary.csv` compara el modelo contra persistencia y otras variantes.
- `history_hybrid_residual.csv` muestra un entrenamiento estable con `val_mae` alrededor de 0.08 y descenso posterior del learning rate de `5e-4` a `2.5e-4`.

### 12.3 Que significa el historial de entrenamiento

El historial refleja una convergencia razonablemente estable:

- el error de entrenamiento baja progresivamente,
- el error de validacion se mantiene en un rango cercano,
- el modelo no muestra una separacion dramaticamente creciente entre train y val,
- el ajuste del learning rate sugiere una fase inicial de exploracion y una fase posterior de refinamiento.

Eso es consistente con un modelo que aprende, pero no memoriza en exceso.

### 12.4 Entrada y salida

- Entrada: `(30 dias, 9 features)`.
- Salida: `7 residuos`, uno por dia futuro.

### 12.5 Por que 30 dias de entrada

Treinta dias ofrecen suficiente memoria para capturar acumulacion hidrica, respuesta vegetal y transiciones temporales sin volver el problema demasiado largo o ruidoso.

### 12.6 Por que 7 dias de horizonte

Es un horizonte practico para monitoreo y toma de decisiones. Ademas, a 7 dias el pronostico sigue siendo operativamente util antes de que la incertidumbre aumente demasiado.

### 12.7 Por que V1 y no V2 como produccion

La rama V1 termino siendo la mas robusta. El proyecto demostro que introducir una segunda rama con pronostico exogeno no aportaba la mejora esperada y complicaba mucho la sincronizacion y la escalabilidad operacional.

Los resultados del experimento lo respaldan:

- baseline de persistencia: MAE test 0.0807270109
- V1 residual principal: MAE test 0.0828709304

Esto muestra que V1 es competitivo y estable, aunque no supera al baseline global. Justamente por eso su valor no es el de una mejora estadistica aplastante, sino el de un sistema interpretable, reproducible y operable con una degradacion muy pequena respecto a persistencia.

---

## 13. Modelo V2: por que existe, pero no es el baseline final

### 13.1 Intencion de V2

V2 nacio para probar una idea atractiva: si al historial le agregamos pronosticos meteorologicos, el modelo podria anticipar mejor el comportamiento del WSI.

### 13.2 Problema encontrado

En la practica, esa mejora no fue sustancial. El pronostico agrega complejidad, pero no siempre agrega señal util suficiente. Y con un dataset relativamente pequeno, el modelo puede terminar aprendiendo combinaciones fragiles en lugar de relaciones robustas.

### 13.3 Conclusión metodologica

La tesis no presenta V2 como fracaso trivial, sino como aprendizaje metodologico:

- la complejidad extra no siempre compensa,
- el poder predictivo no depende solo de agregar mas fuentes,
- la calidad de integración importa tanto como la cantidad de variables.

Por eso V1 queda como baseline de produccion y V2 como linea experimental.

---

## 14. Justificacion de la operacion con Google Earth Engine

### 14.1 Por que GEE es central

El proyecto necesita actualizar series con regularidad. GEE es ideal porque:

- centraliza datos satelitales y climaticos,
- evita gestion manual de escenas,
- permite automatizar consultas por fecha y AOI,
- facilita reproducibilidad.

### 14.2 Por que se usan fallbacks meteorologicos

Las fuentes climaticas no siempre devuelven la misma calidad o continuidad. Si CHIRPS no cubre bien un intervalo, el sistema intenta otros proveedores como IMERG o ERA5. Esto no es un lujo: es una necesidad para que la ventana de inferencia no quede rota.

### 14.3 Problema que se resolvio con esta capa

Uno de los retos reales del proyecto fue que una sola fuente de precipitacion no bastaba siempre para cubrir la ventana reciente. Por eso se agrego una logica de fallback y, despues, una trazabilidad muy explicita de que datos fueron observados y cuales fueron rellenados.

---

## 15. Trazabilidad y auditoria de resultados

### 15.1 Por que guardar metadata

La tesis no solo quiere una prediccion; quiere explicar por que esa prediccion existe. Por eso el JSON final incluye metadatos como:

- fecha de ejecucion,
- rango de descarga GEE,
- ultima fecha valida,
- dias desde el ultimo dato,
- fuente de precipitacion,
- confianza,
- conteo de valores rellenados,
- informacion de trailing fill.

### 15.2 Valor cientifico de la trazabilidad

Sin trazabilidad, una prediccion es una cifra aislada. Con trazabilidad, se convierte en un resultado auditable. Eso es especialmente importante en tesis, donde cada decision debe poder justificarse.

### 15.3 Campo `data_quality`

Este campo resume de forma legible el nivel de confianza y si hubo relleno agresivo. Su valor metodologico es enorme porque traduce detalles internos del pipeline en una explicacion util para un lector no tecnico.

### 15.4 Relacion entre calidad de dato y confianza final

La confianza no depende solo de cuan reciente sea la fecha, sino de cuanta imputacion haya en la ventana de entrada.

Por eso el JSON de salida combina dos ideas:

- antiguedad del ultimo dato valido (`days_since_last_data`),
- y nivel de relleno aplicado (`trailing_fill_info`, `window_filled_counts`).

Si la ventana tiene mucha extrapolacion, el sistema puede seguir produciendo una salida numerica, pero la interpretacion operativa debe ser conservadora.

---

## 16. Reproducibilidad

### 16.1 Por que importa

Una tesis no solo debe funcionar una vez. Debe poder volver a ejecutarse y dar una salida coherente bajo las mismas condiciones.

### 16.2 Artefactos clave

Los artefactos que hacen reproducible el proyecto incluyen:

- dataset historico,
- dataset estandarizado,
- `scaler_stats.json`,
- `windows.npz`,
- pesos del modelo,
- configuracion de GEE,
- JSON de inferencia.

### 16.3 Documentacion como parte del sistema

Por eso hay documentos especificos para:

- formulacion matematica,
- implementacion de preprocesamiento,
- inferencia en tiempo real,
- reproducibilidad de modelos,
- recomendacion de produccion.

La documentacion no es decoracion: es parte del control de calidad metodologico.

---

## 17. Lectura de los resultados y del comportamiento del modelo

### 17.1 Importancia de comparar con persistencia

En problemas temporales, la persistencia es un rival duro. Si un modelo no supera claramente esa base, no debe venderse como revolucionario. Debe interpretarse con honestidad.

### 17.2 Lo que enseño el proyecto

El sistema termino demostrando que:

- el WSI puede modelarse de forma continua y operativa,
- los indices espectrales son utiles si se estructuran bien,
- la prediccion residual es una estrategia robusta,
- la integración de GEE es viable para uso diario,
- la complejidad extra no garantiza mejor precision.

### 17.3 Lectura honesta del aporte

El aporte principal no es solo una red neuronal. Es la combinacion de:

- target teoricamente justificado,
- pipeline reproducible,
- inferencia en tiempo real,
- trazabilidad de calidad,
- y una arquitectura que prioriza estabilidad sobre sofisticacion innecesaria.

---

## 18. Limitaciones reales

### 18.1 Dependencia de la calidad de GEE

Si GEE no entrega suficientes observaciones recientes, la inferencia puede depender de rellenos. El modelo sigue funcionando, pero la confianza debe bajar.

### 18.2 Sensibilidad a huecos largos

Mientras mayor sea el hueco, mas se aleja la entrada de los datos realmente observados. Por eso la tesis registra con claridad cuando hay extrapolacion.

### 18.3 Ausencia de medicion directa de campo

Sin validacion de suelo o planta in situ, WSI sigue siendo un proxy. Es una aproximacion altamente util, pero no una medicion fisica directa.

### 18.4 Restricciones de generalizacion

El modelo esta calibrado para un AOI y un regimen de datos concreto. Generalizar a otra region requiere validacion y, probablemente, recalibracion.

---

## 19. Que hace valiosa esta tesis

Esta tesis vale por varias razones a la vez:

1. Convierte un fenomeno complejo en un indice interpretable y continuo.
2. Construye una formula que no ignora ni el clima ni la respuesta vegetal.
3. Resuelve el problema de datos faltantes con una estrategia explicita.
4. Lleva el modelo a una logica de inferencia en tiempo real.
5. Enfrenta la complejidad con criterio, prefiriendo estabilidad y trazabilidad antes que sofisticacion vacia.

Eso es importante porque en proyectos de ciencia aplicada el valor no esta solo en el algoritmo, sino en que la solucion sea util, explicable, reproducible y defendible.

---

## 20. Ruta de lectura del repositorio

Si alguien quiere profundizar en el proyecto, este es el orden mas sensato:

1. `FORMULACION_WSI.md` para entender la definicion matematica del target.
2. `IMPLEMENTACION_PREPROCESAMIENTO.md` para ver como se construyen ventanas, escalado y artefactos.
3. `DOCUMENTACION_MODELOS_Y_REPRODUCIBILIDAD.md` para comprender por que V1 es el baseline.
4. `IMPLEMENTACION_V1_TIEMPO_REAL.md` para ver la inferencia actualizada desde GEE.
5. `RECOMENDACION_V1_PRODUCCION.md` para entender la decision de usar V1 en operacion.

---

## 21. Cierre conceptual

La esencia de esta tesis es simple de decir, pero seria de construir: unificar observacion satelital, clima reciente y modelado temporal en un indice de estres hidrico que sea interpretable, reproducible y util en tiempo real.

El proyecto no busca solo predecir un numero. Busca explicar por que ese numero tiene sentido, de donde sale, que tan confiable es y bajo que condiciones debe interpretarse con cautela.

Ese es el valor academico y tecnico del trabajo: no solo producir un WSI, sino convertir el WSI en una herramienta defendible desde la teoria, desde la implementacion y desde la operacion.

---

## 22. Referencias internas del proyecto

- [FORMULACION_WSI.md](FORMULACION_WSI.md)
- [IMPLEMENTACION_PREPROCESAMIENTO.md](IMPLEMENTACION_PREPROCESAMIENTO.md)
- [IMPLEMENTACION_V1_TIEMPO_REAL.md](IMPLEMENTACION_V1_TIEMPO_REAL.md)
- [DOCUMENTACION_MODELOS_Y_REPRODUCIBILIDAD.md](DOCUMENTACION_MODELOS_Y_REPRODUCIBILIDAD.md)
- [RECOMENDACION_V1_PRODUCCION.md](RECOMENDACION_V1_PRODUCCION.md)
- [src/data/fetch_gee_v2.py](src/data/fetch_gee_v2.py)
- [src/inference/v1_realtime_inference.py](src/inference/v1_realtime_inference.py)
