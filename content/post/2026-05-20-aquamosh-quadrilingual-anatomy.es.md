---
author: Carlos Daniel Jiménez
date: 2026-05-20
lastmod: 2027-01-01
title: "Plastilina Mosh cambia de idioma a mitad de verso"
description: "En Aquamosh, de Plastilina Mosh, cuatro de cinco modelos de embeddings ven más rupturas donde cambia el idioma, aun sin contar las líneas idénticas."
categories: ["Music Analysis", "LLMs"]
tags: ["llms", "nlp", "music-analysis", "embeddings", "computational-musicology", "code-switching", "audio-embedding", "labse", "OpenAI", "google-clap"]
series: ["NLP", "LLMs", "Embeddings", "Musicología computacional"]
images: ["/img/social/aquamosh.png"]
socialImageAlt: "Plastilina Mosh cambia de idioma a mitad de verso"
editorialNote:
  date: "1 de enero de 2027"
  text: "Esta revisión separa los 44 pares en que las dos líneas son idénticas. Sin ellos la brecha se reduce en los cinco modelos y desaparece en E5, así que «los cinco modelos rompen más» deja de ser el resultado. La revisión del 27 de septiembre de 2026 había retirado las afirmaciones de imposibilidad arquitectónica y de validación equivalente a la humana. En ninguna de las dos se volvió a llamar a un modelo ni se recogieron valoraciones humanas."
gist:
  holds: "Sin contar las líneas idénticas, cuatro de las cinco configuraciones de embeddings marcan más rupturas donde la letra cambia de idioma. E5 no."
  fails: "Que el cambio de idioma sea la causa, o que los embeddings se equivoquen: un modelo juez también marca más rupturas ahí."
  who: "El juez fue GPT-4o-mini. Ningún lector humano ha resuelto los casos en que no coinciden."
  listen:
    - { label: "Aquamosh", url: "https://music.apple.com/us/album/aquamosh/723460360?i=723460722" }
    - { label: "Mr. P. Mosh", url: "https://music.apple.com/us/album/mr-p-mosh/723460360?i=723460842" }
readerGuide:
  summary: "En Aquamosh, cinco modelos de embeddings marcan más rupturas donde la letra cambia de idioma. Una parte viene de las líneas repetidas, que nunca cuentan como ruptura; sin ellas la brecha se reduce en los cinco y desaparece en uno. Un modelo juez, con la instrucción de no contar el idioma por sí solo como cambio de tema, también encuentra más rupturas ahí. Lo que falta leer son los pares en que no coinciden."
  scope: "Un álbum, 382 pares de líneas consecutivas (44 de ellos idénticos), un umbral para cada modelo y un juez automático, sin lectores humanos. Es una asociación descriptiva: no mide un efecto causal del idioma ni cuánto falla otra aplicación."
  resources:
    - label: "Tabla entre modelos"
      url: "/examples/editorial-review-2026/cross_model_invariance.csv"
    - label: "Comparación con el juez"
      url: "/examples/editorial-review-2026/llm_judge_stratified.csv"
    - label: "Procedencia"
      url: "/examples/editorial-review-2026/provenance.json"
---

Toma dos líneas seguidas de *Aquamosh*, el álbum de Plastilina Mosh, y mira qué tan parecidas las ve un modelo de embeddings. (Un embedding convierte un texto en una lista de números, para poder comparar dos textos por lo cerca que quedan sus números.) Si las dos están en el mismo idioma, el de OpenAI da por rota la continuidad en el 36 % de los pares. Si el idioma cambia, en el 70 %.

Una parte de esa brecha tiene una explicación aburrida: las canciones se repiten. En 44 de los 183 pares de un mismo idioma las dos líneas son idénticas, y una línea nunca rompe con su propia copia. Sin esos pares, el 36 % sube a 47 %. Otros tres de los cinco modelos también conservan una diferencia, más pequeña, y en el quinto, E5, desaparece.

De la diferencia que queda, lo primero que uno piensa es que el embedding confunde cambiar de idioma con cambiar de tema. Puede ser. Pero GPT-4o-mini leyó los mismos pares, con la instrucción expresa de no tomar el idioma por sí solo como un cambio de tema, y también encontró más rupturas ahí, aunque con menos diferencia: 51 % en el mismo idioma, sin las líneas idénticas, y 60 % en los cambios.

Una canción puede pasar de un idioma a otro sin soltar el chiste, y puede quedarse en un solo idioma y ponerse a hablar de otra cosa. Que dos procedimientos tan distintos noten más cortes en los mismos lugares deja abierta la posibilidad de que algunos estén en la letra. Los que solo ve el embedding de OpenAI son menos, y esos se pueden leer uno por uno.

## Sin las líneas idénticas, cuatro de los cinco modelos siguen rompiendo más

El análisis parte de 392 líneas de diez pistas transcritas y empareja cada una con la siguiente de su pista. Salen 382 pares: 183 en los que las dos líneas tienen el mismo idioma detectado y 199 en los que no. Para cada par se calcula la similitud coseno, que mide qué tan cerca están las dos listas de números, y se compara con un umbral propio del modelo. Si queda por debajo, el par cuenta como una *ruptura*.

La palabra promete más de lo que mide. El umbral es la mediana de la similitud entre pares tomados al azar, más una desviación estándar, así que una ruptura solo quiere decir que las dos no se parecen claramente más que un par cualquiera. Si la historia se cortó o no es otra pregunta.

| Tasa de ruptura | Mismo idioma, todos | Mismo idioma, sin líneas idénticas | Cambio de idioma | Razón sin líneas idénticas |
|---|---:|---:|---:|---:|
| OpenAI `text-embedding-3-large` | 0,361 | 0,475 | 0,698 | 1,47× |
| LaBSE | 0,410 | 0,540 | 0,648 | 1,20× |
| BGE-M3 | 0,426 | 0,561 | 0,774 | 1,38× |
| Multilingual E5-large | 0,372 | 0,489 | 0,487 | 1,00× |
| Multilingual MPNet | 0,410 | 0,540 | 0,734 | 1,36× |

La primera y la tercera columna están redondeadas a partir del [CSV entre modelos](/examples/editorial-review-2026/cross_model_invariance.csv), que también trae los umbrales, de 0,320 en OpenAI a 0,856 en E5. La segunda deja fuera los 44 pares de líneas idénticas. Todos caen del lado del mismo idioma, porque el detector le pone la misma etiqueta a la misma línea. Contando todos los pares, la razón entre los cambios y el mismo idioma iba de 1,31 en E5 a 1,94 en OpenAI, y eso era lo que yo había publicado. Sin las líneas idénticas va de 1,00 a 1,47.

{{< figure class="wide" link="/img/aquamosh/break-rates-es.svg" src="/img/aquamosh/break-rates-es.svg" alt="Tasa de ruptura de cinco modelos de embeddings: pares del mismo idioma, con las líneas idénticas y sin ellas, frente a los cambios de idioma. E5 queda en 49 % en los dos grupos al quitar las líneas idénticas; OpenAI pasa de 47 % a 70 %." caption="Quitar las líneas idénticas acerca la tasa del mismo idioma a la de los cambios en los cinco modelos. En E5 se juntan." >}}

Aplicarles la misma regla a todos deja claro el procedimiento, pero no hace que los umbrales sean igual de buenos, y por eso la tabla no dice qué modelo acierta más. Tampoco explica por qué E5 pierde toda la brecha. Estos modelos difieren en varias cosas a la vez, y el entrenamiento es solo una de ellas.

## La mayoría de los cambios pasa por una línea mezclada

{{< figure class="wide" link="/img/aquamosh/language-by-track-es.svg" src="/img/aquamosh/language-by-track-es.svg" alt="Número de líneas de letra por pista según el idioma detectado. Afroman es, con diferencia, la pista más larga, sobre todo en español y mezclada; Monster Truck y Mr. P. Mosh se inclinan al inglés; el francés aparece solo en dos pistas; hay líneas mezcladas en nueve de las diez." caption="Idioma detectado de cada línea, por pista. Las líneas mezcladas son el grupo más grande: 147 de 392." >}}

«Cambio de idioma» hace pensar en una línea en español seguida de otra en inglés. En este álbum eso es poco común. En 157 de los 199 pares con cambio, al menos una de las dos líneas ya combina idiomas, según el detector. En otros 22, una de las líneas no tiene un idioma que haya podido identificar. Solo 20 pasan de un idioma claro a otro. Del otro lado ocurre algo parecido: en 65 de los 183 pares del mismo idioma, lo que comparten las dos líneas es la etiqueta «mezclada». Otra manera de tratar esas líneas daría otros grupos.

Además, el idioma puede cambiar al mismo tiempo que cambia quien canta, el tema o la parte de la canción, y la tabla no separa nada de eso. También faltan dos de las doce pistas del álbum, que no tenían letra transcrita.

Hay un indicio sobre el origen de la diferencia. Si se cuenta una sola vez cada línea distinta de una canción y se comparan todas entre sí, sean vecinas o no, OpenAI rompe en el 60 % cuando comparten idioma y en el 74 % cuando no; E5, en el 59 % y el 74 %. Así que al menos una parte aparece también entre líneas que no van seguidas, y puede que hable más de las líneas mismas que de un hilo que se corta. Sigue siendo un solo álbum.

## El juez también encuentra más rupturas ahí

A GPT-4o-mini se le preguntó, par por par, si la segunda línea continuaba el tema, la imagen o la acción de la primera. Sus respuestas se compararon con dos de los cinco modelos, el de OpenAI y LaBSE. Ningún CSV trae las rupturas del juez, pero salen de juntar los dos. El de los cinco modelos da la proporción de pares en que rompe cada embedding. El [archivo de la comparación](/examples/editorial-review-2026/llm_judge_stratified.csv) da la proporción en que rompe solo el embedding, que se resta, y la proporción en que rompe solo el juez, que se suma. El juez queda en 71 de 183 pares en el mismo idioma y 120 de 199 en los cambios, tanto si se parte de las filas de OpenAI como de las de LaBSE.

Entre un grupo y otro, el juez sube 21,5 puntos. OpenAI sube 33,8. Las líneas idénticas también pesan en el juez. Nunca rompe en ellas, y los embeddings tampoco. Sin ellas, rompe en 71 de 139 pares del mismo idioma, el 51 %, y su diferencia baja de 21,5 puntos a 9. La de OpenAI baja a 22. Visto así, el juez respalda menos de la mitad de la brecha de OpenAI.

Hay por lo menos dos maneras de entender esa subida del juez. Quizá en *Aquamosh* el tema cambia de verdad más a menudo cuando cambia el idioma, y tanto el juez como los embeddings lo notan. O quizá el juez tampoco logró dejar de lado el idioma, por más que el prompt se lo pidiera. Con lo que hay guardado no se puede elegir entre las dos.

Un modelo juez es otra medición, y necesita el mismo examen que la primera. La investigación sobre [LLM-as-a-judge](https://arxiv.org/abs/2306.05685) encontró un acuerdo útil y también sesgos en las tareas que evaluó, pero eso no valida a este juez con letras multilingües.

## Lo que falta leer son los desacuerdos

El archivo llama `false_break_rate`, tasa de rupturas falsas, a los pares en que el embedding rompe y el juez ve continuidad, divididos entre todos los pares del grupo. Ese nombre da por hecho que el juez acierta. Aquí lo llamo **desacuerdo ruptura/continuidad**:

| Configuración | Desacuerdo en el mismo idioma | Desacuerdo con cambio | Cambio / mismo |
|---|---:|---:|---:|
| OpenAI `text-embedding-3-large` | 0,060 | 0,191 | 3,18× |
| LaBSE | 0,098 | 0,131 | 1,33× |

En OpenAI son 11 pares en el mismo idioma y 38 en los cambios; en LaBSE, 18 y 26. (Las razones de la tabla usan los valores sin redondear.) Ninguno puede ser un par de líneas idénticas, porque ahí el embedding no rompe. Sobre los 139 pares del mismo idioma que no son idénticos, el desacuerdo es de 0,079 en OpenAI, con lo que su razón baja a 2,4, y de 0,129 en LaBSE, prácticamente el mismo que en los cambios.

También existe el desacuerdo contrario, cuando el juez rompe y el embedding no. Comparado con el juez, OpenAI rompe un poco menos en el mismo idioma, 66 veces contra 71, y bastante más en los cambios, 139 contra 120.

El mismo archivo guarda con qué frecuencia coinciden las dos etiquetas y la kappa de Cohen, que descuenta el acuerdo esperado por azar:

| Configuración | Pares | n | Acuerdo | Kappa |
|---|---|---:|---:|---:|
| OpenAI `text-embedding-3-large` | Todos | 382 | 0,780 | 0,560 |
| | Mismo idioma | 183 | 0,852 | 0,685 |
| | Cambio | 199 | 0,714 | 0,376 |
| LaBSE | Todos | 382 | 0,804 | 0,607 |
| | Mismo idioma | 183 | 0,825 | 0,636 |
| | Cambio | 199 | 0,784 | 0,540 |

El acuerdo baja en los cambios de idioma con los dos modelos, y mucho más con el de OpenAI. En los 44 pares idénticos los dos dicen que el hilo sigue, y eso infla las filas del mismo idioma. Sin ellos, el acuerdo de OpenAI ahí es del 81 %, todavía por encima del 71 % de los cambios; el de LaBSE es del 77 %, un poco por debajo de su 78 % en los cambios, así que ahí no hay caída. Es acuerdo con este juez; el que habría entre lectores humanos no se midió.

Un porcentaje no dice qué pasa dentro de esos 38 pares. Tanto el embedding como el juez dejan cada par en un sí o un no, así que una línea que sostiene una imagen recibe la misma etiqueta que otra que desarrolla un argumento. Habría que abrir esos pares y preguntar, en cada uno, qué sostiene la lectura del embedding, qué sostiene la del juez y qué distinción se le escapó a la rúbrica.

## La primera versión afirmaba más de lo que un álbum permite

La primera versión de este post anunciaba que *Aquamosh* refutaba la hipótesis distribucional, la idea de que las palabras que aparecen en contextos parecidos tienen significados parecidos. Trataba a GPT-4o-mini como equivalente a una referencia humana y extendía los resultados a sistemas comerciales de recomendación, moderación y soporte. Un álbum y un juez automático no alcanzan para eso, y esas afirmaciones quedan retiradas. El texto se conserva en el [historial del repositorio](https://github.com/carlosjimenez88M/carlosjimenez88m.github.io/blob/29082f64450113a170e77f65c3c72427872fcdba/content/post/2026-05-20-aquamosh-quadrilingual-anatomy.md).

El proyecto exploró también asociaciones entre idioma y campo semántico, regresiones por pista, proyecciones sobre ejes culturales, textos de la crítica y embeddings de audio. Esos archivos siguen en el repositorio, pero esta versión no responde por todas sus cifras ni por lo que se concluyó de ellas. Una coordenada en un eje llamado «ironía» no mide la ironía, y que la letra y el audio no muestren una correlación significativa no prueba que sean independientes.

## Dejar quieta la relación y cambiar solo el idioma

Empezaría con un conjunto de pares multilingües revisado por personas, que distinga continuación, contraste, contenido sin relación y casos dudosos. Donde se pueda, cada par tendría dos versiones, una con cambio de idioma y otra sin él, y alguien comprobaría que el sentido sobrevivió a la traducción. Si las rupturas aumentan cuando lo único que cambió fue el idioma, ya se puede hablar de un efecto suyo.

Los mismos pares servirían para examinar al juez: lectores bilingües que trabajen por separado, una rúbrica hecha para esta tarea y una forma acordada de resolver los desacuerdos. Los umbrales se fijarían antes de ver los resultados de prueba, y la regla actual se compararía con otras en la misma tarea y con la misma cuenta de costos. Para decir algo más general harían falta más canciones, más artistas y más géneros.

*Aquamosh* daría pocos pares limpios para eso. Solo 20 de sus 199 cambios pasan de un idioma claro a otro, y 157 tienen una línea mezclada al menos de un lado. Plastilina Mosh cambia muchas veces de idioma dentro de la línea, y una medida que compara líneas enteras no lo ve pasar.

Lo que el álbum sí deja son 38 cambios de idioma en los que el embedding de OpenAI da el hilo por roto y el juez dice que sigue. Son pocos y se pueden leer uno por uno, si lees bien en más de un idioma y aceptas que algunos se queden en «dudoso». Nadie los ha leído todavía, así que no puedo decirte quién tenía razón.

## De dónde salen las cifras

El [archivo de procedencia](/examples/editorial-review-2026/provenance.json) identifica los archivos de origen con sus hashes SHA-256, y un [script de inspección](https://github.com/carlosjimenez88M/carlosjimenez88m.github.io/blob/master/scripts/audit_editorial_exports.py) los empaqueta sin pedirle nada nuevo al juez. Las tablas traen estadísticos agregados, sin letras ni audio. Los conteos del juez sin las líneas idénticas salen de un archivo par por par que no se publica porque contiene las letras. Los conteos de líneas mezcladas tampoco están en las tablas: salen de la etiqueta de idioma de cada línea, la columna `lang_v2` de `corpus_lines_v2.parquet`, en el proyecto. Lo que deja fuera las líneas idénticas, y la comparación de todas las líneas dentro de cada pista, se calculó el 1 de enero de 2027 con los vectores guardados en [la carpeta del proyecto](https://github.com/carlosjimenez88M/carlosjimenez88m.github.io/tree/master/tidytuesday/aquamosh-analysis/data/embeddings) y los mismos umbrales. Dos líneas cuentan como idénticas cuando sus vectores son iguales en los cinco modelos, salvo diferencias de alrededor de 0,0001 por coordenada en los de OpenAI. En la comparación dentro de cada pista, una línea repetida cuenta una sola vez, y quedan 1.418 pares del mismo idioma y 1.842 con cambio. Si se cuentan todas las repeticiones y solo se quitan los pares de líneas idénticas, E5 baja al 47 % y el 59 %, y OpenAI queda en el 62 % y el 74 %. La brecha sigue ahí.

Con eso puedes comprobar que las cifras de este post coinciden con lo que se guardó. Repetir el experimento es otra cosa: necesitarías acceso adecuado a las letras, un entorno documentado, el preprocesamiento y los umbrales congelados, y volver a llamar a los modelos. Para esta revisión no se hizo.

Los [experimentos de memoria sobre álbumes](/es/experiments/) siguen por otro lado: ya no comparan líneas vecinas, sino qué evidencia puede recuperar un agente y sostener en una respuesta.
