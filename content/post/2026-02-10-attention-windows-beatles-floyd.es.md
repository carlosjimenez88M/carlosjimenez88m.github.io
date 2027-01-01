---
math: true
author: Carlos Daniel Jiménez
date: 2026-02-10
lastmod: 2026-12-29
title: "El umbral pone el número: similitud entre embeddings en los Beatles y Pink Floyd"
description: "Una lectura exploratoria de la similitud entre letras: los mismos dos álbumes, dos modelos de embeddings, un umbral que mueve todos los números y los límites de interpretar una métrica como atención."
categories: ["Music Analysis", "LLMs"]
tags: ["llms", "nlp", "music-analysis", "embeddings", "computational-musicology"]
series: ["NLP", "LLMs", "Embeddings", "Musicología computacional"]
editorialNote:
  date: "29 de diciembre de 2026"
  text: "La procedencia de los dos conjuntos de medias está resuelta: vienen de dos configuraciones de modelo y umbral. La inferencia que antes encabezaba el artículo, sobre coherencia temática, sigue retirada. Las cifras se leen de exportaciones guardadas; no hay una nueva ejecución del modelo ni una validación independiente."
images: ["/img/social/threshold-sets-number.png"]
socialImageAlt: "El umbral pone el número: similitud entre embeddings en los Beatles y Pink Floyd"
readerGuide:
  summary: "Con un umbral de 0,75, las ventanas de similitud miden unas nueve líneas en los dos álbumes; con 0,85, menos de una. El umbral decide el tamaño del número y unas pocas canciones ponen buena parte de él. Lo que vale la pena publicar es la curva completa, con esas canciones al lado."
  scope: "Un álbum de los Beatles y uno de Pink Floyd, solo las letras, con cifras leídas de resultados guardados. No se midió la atención de nadie, y la conclusión sobre coherencia temática que encabezaba la versión anterior sigue retirada."
  resources:
    - label: "Inspección de archivos y hashes"
      url: "/examples/editorial-review-2026/provenance.json"
    - label: "Experimentos de memoria posteriores"
      url: "/es/experiments/"
---

Toma las letras de *Abbey Road* y de *The Dark Side of the Moon* y pregunta, línea por línea, cuántas de las que vienen después se le siguen pareciendo. Con un umbral de similitud de 0,75, la respuesta media es de 9,22 líneas para los Beatles y 8,80 para Pink Floyd. Con 0,85, es de 0,57 y 0,25. Las letras son las mismas y el modelo de embeddings también. Solo se movió el umbral.

Yo buscaba otra cosa. Un álbum puede volver a una idea con otras palabras, otras voces y otras imágenes, y esperaba que una medida de temas sostenidos reflejara mi lectura del disco de Pink Floyd. Los números favorecieron a los Beatles, y una versión anterior de este artículo sacó de ahí una conclusión que ya no sostengo. Para explicar por qué, primero hay que ver qué cuenta esta medida.

## Una ventana es una racha de líneas parecidas

Llamé **ventana de atención** al número de líneas siguientes que se mantienen por encima de un umbral de similitud respecto a la línea de partida. Con embeddings de línea normalizados $e_i$, se escribe así:

$$W_i(\theta) = \max\{k : \operatorname{sim}(e_i,e_{i+j}) > \theta \text{ para todo }j=1,\ldots,k\}.$$

La racha se corta en la primera línea que no pasa el umbral y nunca sale de la canción. Si la línea siguiente falla, o si ya no quedan más, la ventana es cero.

El nombre promete demasiado. Aquí no se mide la atención de quien escucha, ni los pesos de atención de un transformer. La fórmula cuenta cuántas líneas seguidas se parecen a la primera, sin enterarse de qué habla la canción, y su resultado depende de decisiones que hay que dejar escritas: el umbral, la normalización, el trato que reciben las líneas repetidas y el operador de comparación.

## De 0,75 a 0,80, las ventanas caen a menos de la octava parte

El barrido guardado para `text-embedding-ada-002` recorre cinco umbrales sobre las mismas 403 líneas de los Beatles y 208 de Pink Floyd. Cada celda es la ventana media, en líneas:

| Umbral $\theta$ | The Beatles | Pink Floyd |
|---:|---:|---:|
| 0,75 | 9,22 | 8,80 |
| 0,80 | 1,13 | 0,91 |
| 0,85 | 0,57 | 0,25 |
| 0,90 | 0,45 | 0,05 |
| 0,95 | 0,35 | 0,01 |

![Gráfico de líneas de la longitud media de la ventana frente al umbral de similitud de ada-002, de 0,75 a 0,95. Ambos álbumes caen de unas nueve líneas en 0,75 a cerca de una en 0,80 y a menos de 0,6 desde 0,85. La línea de los Beatles se mantiene un poco por encima de la de Pink Floyd, dentro de bandas anchas que se solapan.](/img/attention-windows/fig9_threshold_sensitivity_ada002.png)
*Ventana media por umbral con ada-002. Las bandas son una desviación estándar de los valores por línea, no intervalos de confianza. Su parte negativa no tiene sentido, porque una ventana no puede medir menos de cero.*

La media de los Beatles es mayor en los cinco umbrales, y cuánto mayor depende de cuál elijas. Con 0,75, los dos álbumes están casi empatados. Con 0,95, la razón entre ellos pasa de 30, porque la media de Pink Floyd es casi cero. «2,3 veces más larga» es una frase sobre $\theta = 0{,}85$; con otro umbral, los mismos discos dan otra frase.

## Con 0,85, una canción pone un tercio de la suma y otra, más de la mitad

Las 403 líneas de los Beatles vienen de 17 canciones y las 208 de Pink Floyd, de siete. Con $\theta = 0{,}85$, las ventanas de los Beatles suman 228 líneas, y 79 las aporta *The End*. Las de Pink Floyd suman 52, y *Eclipse* pone 31. Hasta la canción que más pesa puede cambiar con el umbral: con 0,75, en *Abbey Road*, es *Come Together*.

Cientos de líneas parecen una muestra grande, pero las de una canción dependen unas de otras, y al final hay un álbum de cada banda. Con tanto peso en tan pocos lugares, de aquí no sale una regla sobre cómo escribe ninguna de las dos bandas.

## La conclusión que retiré

La versión anterior iba más lejos. Tomaba 0,57 contra 0,25 y concluía que los embeddings fallan de forma sistemática al captar la coherencia temática del rock progresivo, y llevaba la idea hasta los servicios que recomiendan música. Esa conclusión está retirada y no debe citarse como hallazgo: esos números describen un modelo y una regla aplicados a dos álbumes, y nunca hubo una comprobación de que midieran coherencia narrativa.

Aquel artículo reconocía además que un borrador previo contenía cifras inventadas, y afirmaba que se habían reemplazado por resultados calculados. Queda dicho también aquí. La revisión del 27 de septiembre no reconstruyó toda la historia de ese borrador ni volvió sobre el análisis completo.

También circularon dos pares de medias que parecían contradecirse. Son dos configuraciones de la misma medición, no un error de cálculo:

| Configuración | Umbral | The Beatles (403 líneas) | Pink Floyd (208 líneas) |
|---|---:|---:|---:|
| OpenAI `text-embedding-ada-002` | 0,85 | 0,57 | 0,25 |
| Gemini `text-embedding-004` | 0,70 | 0,412 | 0,053 |

El titular usaba la primera fila. La segunda está en `attention_windows_results.csv`, un archivo sin columna de modelo ni de umbral, y por eso el par no podía rastrearse solo desde ahí. Las etiquetas que faltaban estaban en los archivos de al lado, el barrido de umbrales y las exportaciones de resumen. Saber de dónde sale cada número arregla la cuenta y deja la conclusión tan retirada como estaba.

Quien quiera seguir el rastro tiene el [resumen de la inspección y el hash de origen de la exportación de Gemini](/examples/editorial-review-2026/provenance.json), el [script de inspección](https://github.com/carlosjimenez88M/carlosjimenez88m.github.io/blob/master/scripts/audit_editorial_exports.py) y el [artículo anterior en el historial del repositorio](https://github.com/carlosjimenez88M/carlosjimenez88m.github.io/blob/29082f64450113a170e77f65c3c72427872fcdba/content/post/2026-02-10-attention-windows-beatles-floyd.md), que conserva las afirmaciones que ya no se sostienen.

## Si el número contradice tu lectura, cualquiera de los dos puede fallar

Yo leía un tema sostenido en Pink Floyd y la medida les dio ventanas más largas a los Beatles. ¿Quién se equivoca? La medida tiene un punto débil: repetir la línea de partida puede mantener abierta la ventana aunque la idea no avance. Además es sorda. Un tema puede seguir en la armonía, o en el paso de una canción a la siguiente, y las letras no registran ninguna de las dos cosas. Y la mía es una lectura, que otro oyente puede discutir.

Dos medias distintas no separan esas posibilidades. Para eso haría falta un estudio diseñado para distinguirlas, que no diera por buena de antemano la lectura preferida.

A un sistema de recuperación le pasa lo mismo: puede encontrar la fuente correcta y concluir algo que esa fuente no dice. El [piloto de memoria sobre álbumes](/es/post/2026-09-11-langgraph-mlflow-album-memory/) trabaja sobre ese problema, y [La memoria no es contexto](/es/post/2026-09-11-memory-is-not-context/) mira qué recursos gasta una respuesta y dónde falla su verificador. Ninguno de los dos valida la inferencia sobre estos discos.

## Publica la curva y, al lado, las canciones que más pesan

Una media que depende de un umbral no debería salir sola. Publica la curva completa, para que se vea cuánto pone la regla, y al lado las canciones que más pesan en ella, para que quien no esté de acuerdo pueda ir a leerlas. Con los embeddings ya calculados, el barrido solo repite comparaciones. Lo que se pierde es el titular: donde cabía «2,3 veces más larga» quedan cinco filas, y las canciones que hay detrás de cada una.

Para decir algo sobre la narrativa falta bastante más, y sigue pendiente. El umbral tendría que elegirse con unos ejemplos y comprobarse con otros. En esa comprobación, varios lectores marcarían, cada uno por su cuenta, si una idea vuelve, contrasta con otra anterior, cambia de postura o no tiene relación con ella. Los casos ambiguos también entran, y donde los lectores no coincidan, ese desacuerdo es parte del resultado. Las líneas de una canción dependen unas de otras, y el análisis tiene que contar con eso. El barrido se repetiría con los demás modelos, y aun así la conclusión llegaría solo hasta los álbumes de la muestra.

Antes de todo eso hay un trabajo menos vistoso. Hay que fijar en un manifiesto las ediciones, los límites entre canciones, el corte de las líneas y los conteos. Hay que volver a calcular los embeddings y las tablas, porque las de aquí se leen de resultados guardados. Y cada archivo tiene que llevar dentro el modelo, las dimensiones, el preprocesamiento, el umbral y la versión del código. Si aquel CSV hubiera traído dos columnas más, los dos pares de medias nunca habrían parecido una contradicción.
