---
math: true
author: Carlos Daniel Jiménez
date: 2026-02-10
lastmod: 2026-12-29
title: "Ventanas de atención: qué puede decirnos la similitud entre embeddings sobre los Beatles y Pink Floyd"
description: "Una lectura exploratoria de la similitud entre letras: los mismos dos álbumes, dos modelos de embeddings, un umbral que mueve todos los números y los límites de interpretar una métrica como atención."
categories: ["Music Analysis", "LLMs"]
tags: ["llms", "nlp", "music-analysis", "embeddings", "computational-musicology"]
series: ["NLP", "LLMs", "Embeddings", "Musicología computacional"]
editorialNote:
  date: "29 de diciembre de 2026"
  text: "La procedencia de los dos conjuntos de medias está resuelta: vienen de dos configuraciones de modelo y umbral. La inferencia que antes encabezaba el artículo, sobre coherencia temática, sigue retirada. Las cifras se leen de exportaciones guardadas; no hay una nueva ejecución del modelo ni una validación independiente."
readerGuide:
  summary: "¿Puede la similitud repetida entre líneas de una letra revelar una idea sostenida? Este estudio empezó con esa pregunta y dos álbumes. Su lección más útil es sobre la medición: un puntaje de embeddings con umbral necesita validación antes de representar la continuidad narrativa, y más aún la atención de quien escucha."
  scope: "Una comparación exploratoria basada en letras. Las medias dependen del modelo y del umbral, y las líneas no son independientes; no se midió la atención humana ni ningún sistema comercial de recomendación."
  resources:
    - label: "Inspección de archivos y hashes"
      url: "/examples/editorial-review-2026/provenance.json"
    - label: "Experimentos de memoria posteriores"
      url: "/es/experiments/"
---

Un álbum puede volver a una idea con otras palabras, otras voces y otras imágenes. También puede repetir las mismas palabras y cambiar lo que significan. Eso hace de la narrativa musical un terreno interesante para una pregunta de medición: **¿qué nos dice en realidad la similitud entre embeddings de letras?**

El análisis original comparaba las letras de *Abbey Road* y *The Dark Side of the Moon*. Yo esperaba que una representación de temas sostenidos reflejara mi lectura del álbum de Pink Floyd. Esa expectativa es una interpretación por poner a prueba, no una verdad de referencia frente a la cual haya que declarar fallido todo resultado distinto del modelo.

## Corrección y estado actual de la evidencia

El artículo anterior reconocía que un borrador previo contenía cifras inventadas y afirmaba que se habían reemplazado por resultados calculados. Ese reconocimiento sigue siendo parte del registro. La revisión del 27 de septiembre no reconstruye toda la historia del borrador ni certifica todo el análisis anterior.

En ese trabajo circularon dos pares de medias, y parecían una contradicción. Las exportaciones guardadas identifican la configuración que hay detrás de cada uno:

| Configuración | Umbral | The Beatles (403 líneas) | Pink Floyd (208 líneas) |
|---|---:|---:|---:|
| OpenAI `text-embedding-ada-002` | 0,85 | 0,57 | 0,25 |
| Gemini `text-embedding-004` | 0,70 | 0,412 | 0,053 |

El titular anterior usaba la primera fila. El archivo `attention_windows_results.csv` del repositorio contiene la segunda. **Son dos configuraciones de la misma medición, no un error de cálculo.** Ese archivo no tiene columna de modelo ni de umbral, y por eso el par no podía rastrearse solo desde ahí; el barrido de umbrales y las exportaciones de resumen guardadas a su lado aportan las etiquetas que faltan.

Saber de dónde vienen los números no rescata la conclusión que se sacó de ellos. Las afirmaciones inferenciales anteriores no deben citarse como hallazgos validados, y quedan fuera del argumento actual. Las dos filas describen un modelo y una regla aplicados a dos álbumes; ninguna es una estimación de coherencia narrativa.

[Resumen de la inspección y hash de origen de la exportación de Gemini](/examples/editorial-review-2026/provenance.json) · [Script de inspección](https://github.com/carlosjimenez88M/carlosjimenez88m.github.io/blob/master/scripts/audit_editorial_exports.py) · [Artículo anterior en el historial del repositorio](https://github.com/carlosjimenez88M/carlosjimenez88m.github.io/blob/29082f64450113a170e77f65c3c72427872fcdba/content/post/2026-02-10-attention-windows-beatles-floyd.md)

El artículo histórico contiene afirmaciones que ya no se sostienen. Lo enlazo para conservar el rastro de las correcciones.

## Marco teórico: ventanas de atención

Llamé *ventana de atención* al número de líneas siguientes de la letra cuyos embeddings se mantienen por encima de un umbral de similitud respecto a una línea ancla. El nombre no debe interpretarse como una medición de la cognición humana ni de los pesos de atención de un transformer.

### Formulación matemática

Para embeddings de línea normalizados $e_i$, una definición operativa es:

$$W_i(\theta) = \max\{k : \operatorname{sim}(e_i,e_{i+j}) > \theta \text{ para todo }j=1,\ldots,k\}.$$

La ventana es cero cuando la línea siguiente no cumple el criterio o cuando ya no quedan más líneas. No sale de la canción. Hay que registrar el umbral, la normalización, el tratamiento de las líneas repetidas y el operador de comparación, porque afectan el resultado.

Esto es un estadístico de una representación de embeddings y una regla. Establecer que mide continuidad temática requiere evidencia que va más allá de su definición matemática.

## Lo que la pregunta original deja abierto

Hay varias explicaciones plausibles para un desacuerdo entre una lectura atenta y un puntaje de similitud:

- Las letras repetidas pueden hacer que una secuencia basada en similitud persista sin que eso demuestre que se desarrolla un argumento.
- Un tema puede volver a través de imágenes cuyas relaciones exigen un contexto que está fuera de un par adyacente.
- La lectura del crítico puede ser discutible o depender de evidencia ausente en la representación elegida.
- Un modelo, un umbral o una segmentación en particular pueden no ser adecuados para la tarea.
- La continuidad musical puede venir de la armonía, la producción, la interpretación o una transición que las letras no capturan.

Encontrar que dos álbumes reciben medias distintas no resuelve estas alternativas. Un resultado contrario puede poner en duda la interpretación, el instrumento o ambos. Un estudio debe distinguirlos en lugar de dar por correcta la narrativa preferida.

## Por qué importa el umbral

Un umbral alto tiende a acortar las ventanas; uno más bajo tiende a alargarlas. El barrido guardado para `text-embedding-ada-002` muestra cuánto. Cada celda es la ventana media, en líneas, sobre las mismas 403 y 208 líneas:

| Umbral $\theta$ | The Beatles | Pink Floyd |
|---:|---:|---:|
| 0,75 | 9,22 | 8,80 |
| 0,80 | 1,13 | 0,91 |
| 0,85 | 0,57 | 0,25 |
| 0,90 | 0,45 | 0,05 |
| 0,95 | 0,35 | 0,01 |

![Gráfico de líneas de la longitud media de la ventana frente al umbral de similitud de ada-002, de 0,75 a 0,95. Ambos álbumes caen de unas nueve líneas en 0,75 a cerca de una en 0,80 y a menos de 0,6 desde 0,85. La línea de los Beatles se mantiene un poco por encima de la de Pink Floyd, dentro de bandas anchas que se solapan.](/img/attention-windows/fig9_threshold_sensitivity_ada002.png)
*Ventana media por umbral con ada-002. Las bandas son una desviación estándar de los valores por línea, no intervalos de confianza; su parte negativa no tiene sentido, porque una ventana no puede medir menos de cero.*

La media de los Beatles es mayor en los cinco umbrales, pero su tamaño depende de la elección: un paso de 0,05, de 0,75 a 0,80, reduce ambas medias por un factor de ocho o más, y la razón entre álbumes va de casi 1 a más de 30 a medida que la media de Pink Floyd se acerca a cero. Una frase como «2,3 veces más larga» describe $\theta = 0.85$, no los álbumes. La curva describe la sensibilidad del instrumento. Elegir un umbral porque produce una comparación atractiva no es validación independiente.

Un diseño más sólido elegiría la regla de decisión con ejemplos de desarrollo aparte, conservaría un conjunto de evaluación reservado y la compararía con juicios humanos explícitos sobre la relación concreta que se estudia. Esos juicios deberían distinguir recurrencia, contraste, cambio de postura y contenido sin relación. Es razonable que los lectores no coincidan, así que su desacuerdo forma parte del análisis.

Además, los ejemplos por línea comparten canciones y álbumes. Aquí, 403 líneas vienen de 17 canciones y 208 de siete, y algunas canciones pesan mucho por sí solas: con $\theta = 0.85$, *The End* aporta 79 de las 228 líneas que suman las ventanas de los Beatles, y *Eclipse*, 31 de las 52 de Pink Floyd. Cientos de líneas no equivalen a cientos de álbumes independientes. La unidad de inferencia debe corresponder a la afirmación.

## Lo que todavía necesitaría una nueva afirmación numérica

1. Congelar las ediciones de los álbumes, los límites entre canciones, la segmentación de las letras y los conteos en un manifiesto identificable.
2. Guardar dentro de cada exportación el identificador del modelo, las dimensiones de los embeddings, el preprocesamiento, el umbral y la revisión del código, para que ningún archivo dependa de sus vecinos para leerse.
3. Volver a ejecutar los embeddings y recalcular las tablas; las que hay aquí se leen de resultados guardados.
4. Definir y anotar de forma independiente el objeto de interpretación que se busca, con ejemplos ambiguos incluidos.
5. Modelar la dependencia dentro de las canciones y extender el barrido de umbrales a todos los modelos de embeddings, sin sacar las afirmaciones de los álbumes de la muestra.

Estos requisitos siguen pendientes. Esta revisión editorial no afirma que se hayan cumplido, y no introduce nuevos valores p ni estimaciones de exactitud.

## Qué significa esto para la ingeniería

Un puntaje de recuperación sirve para seleccionar candidatos. La pregunta más exigente es si el material seleccionado sostiene la relación que afirma la respuesta final. Una aplicación puede mostrar una fuente relevante y, aun así, atribuirla mal o inferir una progresión que la fuente no establece.

El [piloto de memoria sobre álbumes](/es/post/2026-09-11-langgraph-mlflow-album-memory/), posterior, hace explícito ese problema de evidencia. [La memoria no es contexto](/es/post/2026-09-11-memory-is-not-context/) examina después el uso de recursos y los fallos del verificador que hay detrás de una respuesta. Esos estudios declaran sus propias limitaciones; no validan la inferencia anterior sobre estos dos álbumes.

Aquí no hay base para afirmar de forma universal que los embeddings no pueden representar el significado, que otro método de entrenamiento no puede mejorar la tarea, ni que un servicio comercial de recomendación favorece un estilo musical a causa de esta métrica. Esas afirmaciones requieren otros experimentos.

La pregunta sigue valiendo la pena: ¿cómo puede una representación computacional ayudarnos a examinar una interpretación sin quitarnos la posibilidad de discrepar de ella? El avance empieza por hacer visibles la representación, la evidencia y la incertidumbre.
