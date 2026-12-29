---
author: Carlos Daniel Jiménez
date: 2026-05-20
lastmod: 2026-12-29
title: "Cuando las letras cambian de idioma: un estudio de Aquamosh con embeddings"
description: "Una comparación exploratoria entre umbrales de embeddings y un modelo juez en letras multilingües, con límites explícitos sobre lo que establece su desacuerdo."
categories: ["Music Analysis", "LLMs"]
tags: ["llms", "nlp", "music-analysis", "embeddings", "computational-musicology", "code-switching", "audio-embedding", "labse", "openai", "google-clap"]
series: ["NLP", "LLMs", "Embeddings", "Musicología computacional"]
images: ["/img/social/aquamosh.png"]
socialImageAlt: "Cuando las letras cambian de idioma. Un estudio exploratorio de Aquamosh con embeddings."
editorialNote:
  date: "27 de septiembre de 2026"
  text: "Esta revisión retira las afirmaciones anteriores de imposibilidad arquitectónica y de validación equivalente a la humana. Coteja las tablas descriptivas con las exportaciones guardadas y acota su interpretación. No se repitió ninguna llamada a los modelos de embeddings ni al juez, y no se recogieron nuevas valoraciones humanas."
readerGuide:
  summary: "Cambiar de idioma no tiene por qué significar cambiar de tema. En el análisis guardado de Aquamosh, las cinco configuraciones de embeddings probadas cruzan su umbral de ruptura con más frecuencia en los cambios de idioma. Un LLM juez, aparte, a veces no está de acuerdo. Eso es una razón para investigar la medición y su objetivo, no una prueba de que alguno de los modelos tenga la lectura definitiva."
  scope: "Un álbum, 382 pares de líneas adyacentes, umbrales específicos de cada modelo y un juez automático como comparación. La asociación descriptiva no establece un efecto causal del idioma ni un rendimiento general en otras aplicaciones."
  resources:
    - label: "Tabla entre modelos"
      url: "/examples/editorial-review-2026/cross_model_invariance.csv"
    - label: "Comparación con el juez"
      url: "/examples/editorial-review-2026/llm_judge_stratified.csv"
    - label: "Procedencia"
      url: "/examples/editorial-review-2026/provenance.json"
---

Una canción puede cambiar de idioma y continuar una imagen, un chiste o un argumento. También puede quedarse en un idioma y cambiar de tema. *Aquamosh*, de Plastilina Mosh, es un buen lugar para preguntar cómo maneja esas posibilidades una representación basada en similitud.

La pregunta es más estrecha que si un modelo entiende el álbum: **¿cómo varían las similitudes entre embeddings, medidas con un umbral, en las transiciones de idioma, y dónde discrepan de la lectura de otro modelo?**

## Qué cambió en esta revisión

El título anterior anunciaba una falsación de la hipótesis distribucional. Su interpretación, además, trataba a GPT-4o-mini como equivalente a una referencia humana y generalizaba los resultados a sistemas comerciales de recomendación, moderación y soporte. Esas afirmaciones van más allá de la evidencia que ofrece este experimento, y quedan retiradas.

La versión actual conserva los resultados descriptivos cotejados con las exportaciones agregadas existentes. Comparar archivos no es una reproducción de punta a punta: no valida la recolección de letras, las etiquetas, las llamadas a los modelos ni todos los estadísticos posteriores. El artículo anterior se conserva en el [historial del repositorio](https://github.com/carlosjimenez88M/carlosjimenez88m.github.io/blob/29082f64450113a170e77f65c3c72427872fcdba/content/post/2026-05-20-aquamosh-quadrilingual-anatomy.md) como registro histórico, con afirmaciones que ya no se sostienen.

## Corpus y medición

El análisis original de las letras informa de 392 líneas de diez pistas transcritas, que producen 382 pares adyacentes dentro de una misma pista. Las tablas comparativas contienen 183 pares en el mismo idioma y 199 pares con cambio de idioma. Las pistas sin letra, la detección de idioma y el tratamiento de las líneas mixtas limitan la interpretación.

![Barras horizontales apiladas con el número de líneas de letra por pista, coloreadas por idioma detectado. Afroman es, con diferencia, la pista más larga, y es sobre todo español y mixta; Monster Truck y Mr. P. Mosh se inclinan al inglés; el francés aparece solo en Savage Sucker Boy y I've Got That Milton Pacheco Kinda' Feeling; las líneas mixtas aparecen en nueve de las diez pistas.](/img/aquamosh/language_by_track.png)
*Idioma detectado de cada línea, por pista. Las líneas mixtas son el grupo más grande (147 de 392), así que la mayoría de los «cambios» no son limpios: en 157 de los 199 pares con cambio, una de las dos líneas ya combina idiomas.*

Para cada par, el procedimiento compara la similitud coseno con un umbral específico del modelo. Una *ruptura* significa que la similitud cae por debajo de ese umbral. No establece por sí sola una ruptura narrativa.

La regla de calibración registrada usaba la mediana de la similitud de pares tomados al azar más una desviación estándar. Eso produce umbrales distintos en espacios de embeddings distintos. Aplicar la misma regla hace explícito el procedimiento; no garantiza una calidad de decisión equivalente ni una comparación justa de exactitud entre modelos.

## El patrón descriptivo en las exportaciones guardadas

Los valores siguientes están redondeados a partir del [CSV entre modelos](/examples/editorial-review-2026/cross_model_invariance.csv). La razón divide la tasa de ruptura con cambio de idioma entre la tasa de ruptura en el mismo idioma.

| Configuración | Umbral | Tasa de ruptura: mismo idioma | Tasa de ruptura: cambio | Razón |
|---|---:|---:|---:|---:|
| OpenAI `text-embedding-3-large` | 0,320 | 0,361 | 0,698 | 1,94× |
| LaBSE | 0,323 | 0,410 | 0,648 | 1,58× |
| BGE-M3 | 0,518 | 0,426 | 0,774 | 1,82× |
| Multilingual E5-large | 0,856 | 0,372 | 0,487 | 1,31× |
| Multilingual MPNet | 0,440 | 0,410 | 0,734 | 1,79× |

![Barras pareadas de la tasa de ruptura de cinco modelos de embeddings, transiciones en el mismo idioma frente a cambios de idioma: OpenAI 0,36 y 0,70, LaBSE 0,41 y 0,65, BGE-M3 0,43 y 0,77, E5 0,37 y 0,49, MPNet 0,41 y 0,73.](/img/aquamosh/cross_model_invariance.png)
*Las mismas cinco filas en un gráfico. El título impreso habla de un «efecto» y de «invarianza»; lo que muestra es una diferencia descriptiva con el mismo signo en cinco modelos.*

Todas las configuraciones probadas muestran una tasa de ruptura mayor en los cambios de idioma de estos pares. Que la dirección se repita es una observación sobre este corpus, estos umbrales y estos modelos. Los tamaños difieren de forma considerable.

La comparación no aísla el idioma como causa. Los cambios de idioma pueden coincidir con cambios de hablante, de tema, de posición en la canción o de otras características. Los modelos también difieren en varios aspectos, así que una brecha menor no puede identificar por sí sola el efecto de una estrategia de entrenamiento concreta. Cinco configuraciones sobre un álbum no establecen un fallo invariante a la arquitectura.

## Un modelo juez es otra medición

El procedimiento original le preguntaba a GPT-4o-mini si la segunda línea continuaba el tema, la imagen o la acción de la primera. El prompt le indicaba de forma explícita que no tratara un cambio de idioma, por sí solo, como un cambio de tema.

El campo guardado con el nombre `false_break_rate` cuenta los pares en los que la regla de embeddings dice ruptura y el juez dice continuidad, divididos entre todos los pares del estrato. El nombre da por hecho que el juez acierta. Aquí lo describo como **desacuerdo ruptura/continuidad**.

| Configuración | Desacuerdo en el mismo idioma | Desacuerdo con cambio | Cambio / mismo |
|---|---:|---:|---:|
| OpenAI `text-embedding-3-large` | 0,060 | 0,191 | 3,18× |
| LaBSE | 0,098 | 0,131 | 1,33× |

Fuente: [CSV de la comparación con el juez](/examples/editorial-review-2026/llm_judge_stratified.csv). Las razones usan los valores sin redondear.

Esto registra el desacuerdo entre dos procedimientos automáticos. No establece una tasa de error humana, no demuestra que una lectura sea la correcta ni muestra con qué frecuencia falla un sistema de recuperación en producción.

El mismo archivo guarda con qué frecuencia cada regla de embeddings y el juez ponen la misma etiqueta, y la kappa de Cohen, que descuenta el acuerdo esperado por azar:

| Configuración | Pares | n | Acuerdo | Kappa |
|---|---|---:|---:|---:|
| OpenAI `text-embedding-3-large` | Todos | 382 | 0,780 | 0,560 |
| | Mismo idioma | 183 | 0,852 | 0,685 |
| | Cambio | 199 | 0,714 | 0,376 |
| LaBSE | Todos | 382 | 0,804 | 0,607 |
| | Mismo idioma | 183 | 0,825 | 0,636 |
| | Cambio | 199 | 0,784 | 0,540 |

El acuerdo con el juez baja en los cambios de idioma para los dos modelos, y mucho más para el de OpenAI. Estas kappas describen el acuerdo con ese juez, no el acuerdo entre lectores humanos independientes.

La investigación sobre [LLM-as-a-judge](https://arxiv.org/abs/2306.05685) documenta tanto un acuerdo útil como sesgos en los contextos evaluados. El acuerdo en esos contextos no valida a este juez en letras multilingües. Una comparación más sólida incluiría lectores bilingües independientes, una rúbrica específica para la tarea, casos ambiguos explícitos y un procedimiento para resolver los desacuerdos.

## La pregunta musical detrás de los números

El idioma puede hacer más que transportar un tema. Puede cambiar el registro, crear distancia, introducir una cita o moverse entre referencias culturales. Son posibilidades de interpretación que hay que investigar con lectura y escucha atentas.

Una etiqueta sobre un par adyacente comprime ese problema en una decisión binaria. La compresión puede servir para una evaluación acotada, pero no puede recuperar todas las relaciones de una pista o de un álbum. La diferencia entre mantener una imagen y desarrollar un argumento no debería desaparecer solo porque ambas reciben la etiqueta de continuidad.

La siguiente pregunta relevante, entonces, se hace caso por caso: ¿qué pares producen desacuerdos, qué evidencia sostiene cada lectura y qué distinciones se le escapan a la rúbrica? Una tasa media de ruptura no puede responder eso por sí sola.

## Otros análisis y sus límites

El proyecto original también exploró asociaciones entre idioma y campo semántico, regresiones por pista, proyecciones sobre ejes culturales, textos de la crítica y embeddings de audio. Esos artefactos siguen en el repositorio, pero esta revisión no certifica todas sus afirmaciones numéricas o inferenciales.

Hay varios límites especialmente importantes:

- Una regresión con controles observacionales no es una intervención aleatorizada sobre el idioma. La dependencia dentro de cada pista y el número reducido de clusters afectan la interpretación inferencial.
- Los campos semánticos que asigna un modelo requieren su propia validación. No establecen la intención del artista.
- Una coordenada en un eje definido por anclas es una proyección que depende del modelo. Describir un eje como emocional o irónico no lo convierte en una medida directa de emoción o de ironía.
- Que no haya una correlación estadísticamente significativa entre las proyecciones de letra y de audio no prueba que sean independientes. Tampoco establece la influencia causal ni la intención de un productor.
- Comparar proyecciones de representaciones distintas exige comprobar si miden constructos comparables.

Las afirmaciones anteriores, más fuertes, sobre estas extensiones se han retirado del argumento actual. Deben seguir siendo preguntas de investigación hasta que la evidencia pertinente las sostenga.

## Cómo inspeccionar el resultado

El [archivo de procedencia](/examples/editorial-review-2026/provenance.json) público identifica los archivos agregados de origen y sus hashes SHA-256. Las tablas copiadas contienen estadísticos agregados, no letras completas ni audio. El [script de inspección](https://github.com/carlosjimenez88M/carlosjimenez88m.github.io/blob/master/scripts/audit_editorial_exports.py) empaqueta esos archivos sin generar juicios del modelo.

Leer esas tablas verifica lo que dicen las salidas guardadas. Reproducir el experimento exigiría, además, acceso adecuado al material de origen, un entorno documentado, preprocesamiento y umbrales congelados y, donde corresponda, repetir las etapas con modelos. Esos pasos no se hicieron para esta actualización editorial.

## Un próximo experimento que vale la pena

Empezaría con un conjunto revisado de pares multilingües que distinga continuación, contraste, contenido sin relación y casos inciertos. Donde fuera viable, versiones emparejadas podrían mantener constante la relación buscada y cambiar el idioma. Una revisión humana comprobaría que la transformación conservó el significado relevante.

Después, una evaluación con datos reservados podría comparar la regla de embeddings actual con otras alternativas, con una misma tarea y una misma contabilidad de costos. Los umbrales se elegirían antes de examinar los resultados de prueba. Para afirmaciones más amplias haría falta muestrear más canciones, artistas y géneros.

Para un equipo que construye una aplicación, la pregunta práctica equivalente es si su proceso de recuperación conserva las relaciones que necesitan sus usuarios. La respuesta hay que medirla con los casos de esa aplicación. Este estudio de un álbum ofrece una forma de plantear la pregunta; no aporta una tasa de fallo válida para cualquier despliegue.

Puedes continuar con los [experimentos de memoria sobre álbumes](/es/experiments/), que pasan de las similitudes adyacentes a qué evidencia puede recuperar un agente y sostener en una respuesta.
