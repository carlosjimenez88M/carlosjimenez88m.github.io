---
author: Carlos Daniel Jiménez
date: 2026-05-20
lastmod: 2026-12-29
title: "Cuando las letras cambian de idioma: un estudio de Aquamosh con embeddings"
description: "En Aquamosh, de Plastilina Mosh, los embeddings de OpenAI ven una ruptura en el 36 % de los pares de líneas de un mismo idioma y en el 70 % si cambia."
categories: ["Music Analysis", "LLMs"]
tags: ["llms", "nlp", "music-analysis", "embeddings", "computational-musicology", "code-switching", "audio-embedding", "labse", "OpenAI", "google-clap"]
series: ["NLP", "LLMs", "Embeddings", "Musicología computacional"]
images: ["/img/social/aquamosh.png"]
socialImageAlt: "Cuando las letras cambian de idioma. Un estudio exploratorio de Aquamosh con embeddings."
editorialNote:
  date: "27 de septiembre de 2026"
  text: "Esta revisión retira las afirmaciones anteriores de imposibilidad arquitectónica y de validación equivalente a la humana. Coteja las tablas descriptivas con las exportaciones guardadas y acota su interpretación. No se repitió ninguna llamada a los modelos de embeddings ni al juez, y no se recogieron nuevas valoraciones humanas."
gist:
  holds: "Las cinco configuraciones de embeddings marcan más rupturas donde la letra cambia de idioma."
  fails: "Que el cambio de idioma sea la causa, o que los embeddings se equivoquen: un modelo juez también marca más rupturas ahí."
  who: "El juez fue GPT-4o-mini. Ningún lector humano ha resuelto los casos en que no coinciden."
  listen:
    - { label: "Aquamosh", url: "https://music.apple.com/us/album/aquamosh/723460360?i=723460722" }
    - { label: "Mr. P. Mosh", url: "https://music.apple.com/us/album/mr-p-mosh/723460360?i=723460842" }
readerGuide:
  summary: "En Aquamosh, las cinco configuraciones de embeddings probadas marcan más rupturas donde la letra cambia de idioma. Un modelo juez, con la instrucción de no contar el idioma por sí solo como cambio de tema, también marca más. Lo que falta leer son los pares en que no coinciden."
  scope: "Un álbum, 382 pares de líneas consecutivas, un umbral para cada modelo y un juez automático, sin lectores humanos. Es una asociación descriptiva: no mide un efecto causal del idioma ni cuánto falla otra aplicación."
  resources:
    - label: "Tabla entre modelos"
      url: "/examples/editorial-review-2026/cross_model_invariance.csv"
    - label: "Comparación con el juez"
      url: "/examples/editorial-review-2026/llm_judge_stratified.csv"
    - label: "Procedencia"
      url: "/examples/editorial-review-2026/provenance.json"
---

Toma dos líneas seguidas de *Aquamosh*, el álbum de Plastilina Mosh, y mira qué tan parecidas las ve un modelo de embeddings. Si las dos están en el mismo idioma, el de OpenAI da por rota la continuidad en el 36 % de los pares. Si el idioma cambia, en el 70 %. Los otros cuatro modelos que se probaron repiten la diferencia, aunque el tamaño de la brecha varía.

Lo primero que uno piensa es que el embedding confunde cambiar de idioma con cambiar de tema. Puede ser. Pero GPT-4o-mini leyó los mismos pares, con la instrucción expresa de no tomar el idioma por sí solo como un cambio de tema, y también encontró más rupturas ahí: 39 % en el mismo idioma y 60 % en los cambios.

Una canción puede pasar de un idioma a otro sin soltar el chiste, y puede quedarse en un solo idioma y ponerse a hablar de otra cosa. Que dos procedimientos tan distintos noten más cortes en los mismos lugares deja abierta la posibilidad de que algunos estén en la letra. Los que solo ve el embedding de OpenAI son menos, y esos se pueden leer uno por uno.

## Los cinco modelos rompen más donde cambia el idioma

El análisis parte de 392 líneas de diez pistas transcritas y empareja cada una con la siguiente de su pista. Salen 382 pares: 183 en los que las dos líneas tienen el mismo idioma detectado y 199 en los que no. Para cada par se calcula la similitud coseno y se compara con un umbral propio del modelo. Si queda por debajo, el par cuenta como una *ruptura*.

La palabra promete más de lo que mide. El umbral es la mediana de la similitud entre pares tomados al azar, más una desviación estándar, así que una ruptura solo quiere decir que las dos no se parecen claramente más que un par cualquiera. Si la historia se cortó o no es otra pregunta.

| Configuración | Umbral | Tasa de ruptura: mismo idioma | Tasa de ruptura: cambio | Razón |
|---|---:|---:|---:|---:|
| OpenAI `text-embedding-3-large` | 0,320 | 0,361 | 0,698 | 1,94× |
| LaBSE | 0,323 | 0,410 | 0,648 | 1,58× |
| BGE-M3 | 0,518 | 0,426 | 0,774 | 1,82× |
| Multilingual E5-large | 0,856 | 0,372 | 0,487 | 1,31× |
| Multilingual MPNet | 0,440 | 0,410 | 0,734 | 1,79× |

Los valores están redondeados a partir del [CSV entre modelos](/examples/editorial-review-2026/cross_model_invariance.csv), y la razón divide la tasa con cambio de idioma entre la del mismo idioma. Va de 1,31 en E5 a 1,94 en OpenAI.

![Barras pareadas de la tasa de ruptura de cinco modelos de embeddings, transiciones en el mismo idioma frente a cambios de idioma: OpenAI 0,36 y 0,70, LaBSE 0,41 y 0,65, BGE-M3 0,43 y 0,77, E5 0,37 y 0,49, MPNet 0,41 y 0,73.](/img/aquamosh/cross_model_invariance.png)
*Las mismas cinco filas en un gráfico. El título impreso habla de un «efecto» y de «invarianza»; lo que se ve es una diferencia descriptiva con el mismo signo en cinco modelos.*

Aplicarles la misma regla a todos deja claro el procedimiento, pero no hace que los umbrales sean igual de buenos, y por eso la tabla no dice qué modelo acierta más. Tampoco explica por qué la brecha de E5 es la más pequeña. Estos modelos difieren en varias cosas a la vez, y el entrenamiento es solo una de ellas.

## La mayoría de los cambios pasa por una línea mezclada

![Barras horizontales apiladas con el número de líneas de letra por pista, coloreadas por idioma detectado. Afroman es, con diferencia, la pista más larga, y es sobre todo español y mixta; Monster Truck y Mr. P. Mosh se inclinan al inglés; el francés aparece solo en Savage Sucker Boy y I've Got That Milton Pacheco Kinda' Feeling; las líneas mixtas aparecen en nueve de las diez pistas.](/img/aquamosh/language_by_track.png)
*Idioma detectado de cada línea, por pista. Las líneas mixtas son el grupo más grande: 147 de 392.*

«Cambio de idioma» hace pensar en una línea en español seguida de otra en inglés. En este álbum eso es poco común: en 157 de los 199 pares con cambio, una de las dos líneas ya combina idiomas. Cuentan como cambio porque el detector les puso etiquetas distintas, y otra manera de tratar las líneas mixtas daría otros grupos.

Además, el idioma puede cambiar al mismo tiempo que cambia quien canta, el tema o la parte de la canción, y la tabla no separa nada de eso. También faltan las pistas sin letra transcrita. La diferencia se repite con los cinco modelos, pero en un solo álbum, y todavía no sabemos de qué depende.

## El juez también encuentra más rupturas ahí

A GPT-4o-mini se le preguntó, par por par, si la segunda línea continuaba el tema, la imagen o la acción de la primera. Sus respuestas se compararon con dos de los cinco modelos, el de OpenAI y LaBSE. Ningún CSV trae las rupturas del juez, pero salen de juntar los dos. El de los cinco modelos da la proporción de pares en que rompe cada embedding. El [archivo de la comparación](/examples/editorial-review-2026/llm_judge_stratified.csv) da la proporción en que rompe solo el embedding, que se resta, y la proporción en que rompe solo el juez, que se suma. El juez queda en 71 de 183 pares en el mismo idioma y 120 de 199 en los cambios, tanto si se parte de las filas de OpenAI como de las de LaBSE.

Entre un grupo y otro, el juez sube 21,5 puntos. OpenAI sube 33,8.

Hay por lo menos dos maneras de entender esa subida del juez. Quizá en *Aquamosh* el tema cambia de verdad más a menudo cuando cambia el idioma, y tanto el juez como los embeddings lo notan. O quizá el juez tampoco logró dejar de lado el idioma, por más que el prompt se lo pidiera. Con lo que hay guardado no se puede elegir entre las dos.

Un modelo juez es otra medición, y necesita el mismo examen que la primera. La investigación sobre [LLM-as-a-judge](https://arxiv.org/abs/2306.05685) encontró un acuerdo útil y también sesgos en las tareas que evaluó, pero eso no valida a este juez con letras multilingües.

## Lo que falta leer son los desacuerdos

El archivo llama `false_break_rate`, tasa de rupturas falsas, a los pares en que el embedding rompe y el juez ve continuidad, divididos entre todos los pares del grupo. Ese nombre da por hecho que el juez acierta. Aquí lo llamo **desacuerdo ruptura/continuidad**:

| Configuración | Desacuerdo en el mismo idioma | Desacuerdo con cambio | Cambio / mismo |
|---|---:|---:|---:|
| OpenAI `text-embedding-3-large` | 0,060 | 0,191 | 3,18× |
| LaBSE | 0,098 | 0,131 | 1,33× |

En OpenAI son 11 pares en el mismo idioma y 38 en los cambios; en LaBSE, 18 y 26. (Las razones de la tabla usan los valores sin redondear.) También existe el desacuerdo contrario, cuando el juez rompe y el embedding no. Comparado con el juez, OpenAI rompe un poco menos en el mismo idioma, 66 veces contra 71, y bastante más en los cambios, 139 contra 120.

El mismo archivo guarda con qué frecuencia coinciden las dos etiquetas y la kappa de Cohen, que descuenta el acuerdo esperado por azar:

| Configuración | Pares | n | Acuerdo | Kappa |
|---|---|---:|---:|---:|
| OpenAI `text-embedding-3-large` | Todos | 382 | 0,780 | 0,560 |
| | Mismo idioma | 183 | 0,852 | 0,685 |
| | Cambio | 199 | 0,714 | 0,376 |
| LaBSE | Todos | 382 | 0,804 | 0,607 |
| | Mismo idioma | 183 | 0,825 | 0,636 |
| | Cambio | 199 | 0,784 | 0,540 |

El acuerdo baja en los cambios de idioma con los dos modelos, y mucho más con el de OpenAI. Es acuerdo con este juez; el que habría entre lectores humanos no se midió.

Un porcentaje no dice qué pasa dentro de esos 38 pares. Tanto el embedding como el juez dejan cada par en un sí o un no, así que una línea que sostiene una imagen recibe la misma etiqueta que otra que desarrolla un argumento. Habría que abrir esos pares y preguntar, en cada uno, qué sostiene la lectura del embedding, qué sostiene la del juez y qué distinción se le escapó a la rúbrica.

## La primera versión afirmaba más de lo que un álbum permite

La primera versión de este post anunciaba que *Aquamosh* falsaba la hipótesis distribucional. Trataba a GPT-4o-mini como equivalente a una referencia humana y extendía los resultados a sistemas comerciales de recomendación, moderación y soporte. Un álbum y un juez automático no alcanzan para eso, y esas afirmaciones quedan retiradas. El texto se conserva en el [historial del repositorio](https://github.com/carlosjimenez88M/carlosjimenez88m.github.io/blob/29082f64450113a170e77f65c3c72427872fcdba/content/post/2026-05-20-aquamosh-quadrilingual-anatomy.md).

El proyecto exploró también asociaciones entre idioma y campo semántico, regresiones por pista, proyecciones sobre ejes culturales, textos de la crítica y embeddings de audio. Esos archivos siguen en el repositorio, pero esta versión no responde por todas sus cifras ni por lo que se concluyó de ellas. Una coordenada en un eje llamado «ironía» no mide la ironía, y que la letra y el audio no muestren una correlación significativa no prueba que sean independientes.

## Dejar quieta la relación y cambiar solo el idioma

Empezaría con un conjunto de pares multilingües revisado por personas, que distinga continuación, contraste, contenido sin relación y casos dudosos. Donde se pueda, cada par tendría dos versiones, una con cambio de idioma y otra sin él, y alguien comprobaría que el sentido sobrevivió a la traducción. Si las rupturas aumentan cuando lo único que cambió fue el idioma, ya se puede hablar de un efecto suyo.

Los mismos pares servirían para examinar al juez: lectores bilingües que trabajen por separado, una rúbrica hecha para esta tarea y una forma acordada de resolver los desacuerdos. Los umbrales se fijarían antes de ver los resultados de prueba, y la regla actual se compararía con otras en la misma tarea y con la misma cuenta de costos. Para decir algo más general harían falta más canciones, más artistas y más géneros.

Sale más caro que llamar a un sexto modelo, porque pide gente que lea bien en más de un idioma y acepte que algunos pares se queden en «dudoso».

Si trabajas en una aplicación multilingüe, la pregunta es la misma con otros textos: ¿tu sistema de recuperación conserva las relaciones que tus usuarios necesitan cuando cambia el idioma? Los fallos tendrás que medirlos con tus casos. Este álbum solo da desacuerdos, y nadie ha resuelto quién tenía razón en cada uno.

## De dónde salen las cifras

El [archivo de procedencia](/examples/editorial-review-2026/provenance.json) identifica los archivos de origen con sus hashes SHA-256, y un [script de inspección](https://github.com/carlosjimenez88M/carlosjimenez88m.github.io/blob/master/scripts/audit_editorial_exports.py) los empaqueta sin pedirle nada nuevo al juez. Las tablas traen estadísticos agregados, sin letras ni audio. Los conteos de líneas mixtas no están ahí: salen de la etiqueta de idioma de cada línea, la columna `lang_v2` de `corpus_lines_v2.parquet`, en el proyecto.

Con eso puedes comprobar que las cifras de este post coinciden con lo que se guardó. Repetir el experimento es otra cosa: necesitarías acceso adecuado a las letras, un entorno documentado, el preprocesamiento y los umbrales congelados, y volver a llamar a los modelos. Para esta revisión no se hizo.

Los [experimentos de memoria sobre álbumes](/es/experiments/) siguen por otro lado: ya no comparan líneas vecinas, sino qué evidencia puede recuperar un agente y sostener en una respuesta.
