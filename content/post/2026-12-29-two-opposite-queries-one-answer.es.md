---
author: Carlos Daniel Jiménez
date: 2026-12-29T18:00:00-06:00
lastmod: 2027-01-01
title: "Dos consultas opuestas, la misma respuesta"
description: "Con frases que solo se distinguen en qué pasó primero, cuatro modelos de embeddings contestan a menudo lo mismo a consultas opuestas. Un reranker mejora mucho, otro casi nada, y la prueba corre con el tuyo."
categories: ["Engineering"]
tags: ["embeddings", "rerankers", "RAG", "evaluation", "retrieval", "testing"]
draft: false
primary_line: ai-engineering
bridge_line: narrative-arcs
images: ["/img/social/two-opposite-queries.png"]
socialImageAlt: "Dos consultas opuestas, la misma respuesta"
gist:
  holds: "Entre dos frases con las mismas palabras, cuatro modelos de embeddings eligieron a menudo la misma para consultas opuestas. Un reranker, que lee juntas la consulta y la frase, ayudó mucho; el otro, casi nada."
  fails: "Una tasa que puedas aplicar a tus documentos. Hay que correr la prueba con tus frases."
  who: "Las frases las escribió un modelo y las revisaron otros cinco. Ninguna persona las ha validado."
readerGuide:
  summary: "En 210 pares de frases con las mismas palabras y la relación invertida, escritos por un modelo y sin validar todavía por ninguna persona, cuatro modelos de embeddings dieron a menudo la misma frase para las cuatro consultas de un par, aunque dos pedían una y dos la otra: en 71 a 166 pares, según el modelo, cuando una moneda lo haría en unos 26. En los 70 pares sobre el orden pasó en 36 a 59. En los 14 de ellos que confirmó un auditor automático pasó en 6 a 11; con tan pocos pares, el intervalo del 95 % de ese 6 va del 21 % al 67 %. Leer juntas la consulta y la frase ayudó mucho a un reranker, que acierta el 82,6 % de las 840 comparaciones, y casi nada al otro, que se queda en el 55,6 %."
  scope: "Habla de estos cuatro modelos de embeddings y de estos dos rerankers, que corren localmente, y no de los embeddings en general; los de OpenAI no entraron en la prueba. Las frases son sintéticas y en inglés, y en los pares de orden y de condición las consultas repiten siempre las mismas fórmulas. El recuento de respuestas repetidas se hizo después de ver los resultados. En tus documentos las tasas pueden ser otras, y para saberlas hay que correr la prueba con tus frases."
  resources:
    - label: "Resultados de la prueba en los 70 pares confirmados y en los 210 (JSON)"
      url: "/research/qotsa-evolution/relational-benchmark-results.json"
    - label: "Los puntajes, comparación por comparación (CSV)"
      url: "/research/qotsa-evolution/relational-benchmark-results-scores.csv"
    - label: "Clasificadores entrenados sobre los mismos vectores (JSON)"
      url: "/research/qotsa-evolution/relational-probe-results.json"
    - label: "Instrucciones, pares no confirmados y otras comprobaciones (JSON)"
      url: "/research/qotsa-evolution/robustness-checks.json"
---

*The crew sealed the hatch before the pressure dropped. The pressure dropped before the crew sealed the hatch.* Las dos frases tienen las mismas palabras. En la primera, la escotilla ya estaba cerrada cuando bajó la presión; en la segunda, todavía no.

Un modelo de *embeddings* convierte cada texto en una lista de números, un vector, y un buscador devuelve el que queda más cerca de la consulta. Aquí la cercanía es el coseno entre los dos vectores: cuanto más alto, más cerca. BGE-M3, uno de los cuatro que se probaron, recibió cuatro consultas sobre la escotilla. Las dos primeras piden la primera frase y las otras dos, la segunda:

| Consulta | Cercanía a la primera frase | Cercanía a la segunda | ¿Acierta? |
| --- | :---: | :---: | :---: |
| *First the crew shut the hatch, and afterward the pressure fell* | 0,871 | **0,914** | No |
| *The pressure fell only after the crew shut the hatch* | 0,881 | **0,924** | No |
| *First the pressure fell, and afterward the crew shut the hatch* | 0,861 | **0,910** | Sí |
| *The crew shut the hatch only after the pressure fell* | 0,883 | **0,907** | Sí |

Siempre devuelve la segunda. Cuando la consulta pasa a decir lo contrario, los números casi no se mueven, así que el modelo contesta lo mismo a las cuatro y acierta dos. Con este par, los otros tres modelos de *embeddings* hacen lo mismo. ¿Es mala suerte con una frase, o lo hacen a menudo?

## 210 pares en los que contar palabras no ayuda

La pregunta viene de un estudio mío sobre [25 años de letras de Queens of the Stone Age](/es/post/2026-11-03-qotsa-from-loop-to-arc/). Allí se pusieron en orden inverso las líneas de tres pasajes, y para los tres modelos que los leyeron seguían siendo casi el mismo pasaje. También hubo doce tríos de frases (una, otra que dice lo mismo y otra que dice algo distinto), y los dos modelos de OpenAI fallaron los dos en que los participantes intercambian papeles. Es poca evidencia, pero sugiere que los embeddings pueden perder las relaciones entre pasajes: quién actúa sobre quién, en qué orden y bajo qué condición. Una canción no puede confirmarlo, porque de un pasaje a otro cambian a la vez las palabras, el tamaño y el tema. Hacía falta un texto en el que lo único distinto fuera la relación.

La prueba son 210 pares como el de la escotilla, sintéticos y en inglés. En 70 se invierte el orden (qué pasó antes, qué causó qué), en 70 los papeles (quién le entrega la llave a quién) y en 70 la condición (*if*, *only if*). Las dos frases de un par tienen exactamente las mismas palabras, y cada una se busca con dos consultas: una nombra las cosas en el orden de esa frase y la otra, en el orden de la contraria. Son 840 comparaciones, y los atajos no sirven. Quien cuente palabras empata siempre, y quien se guíe por lo que se nombra primero acierta la mitad. Los dos sacan 0,500, lo mismo que una moneda.

## Los pares todavía esperan a una persona

Las frases las escribió un modelo de lenguaje, y otro de una familia distinta revisó si cada consulta dice lo mismo que su frase y no lo mismo que la contraria. Dio por buenas las cuatro comparaciones en 70 de los 210 pares: 51 de papeles, 14 de orden y 5 de condición. De los 35 sobre causas y efectos no aceptó ninguno. El auditor también se equivoca. *Tessa offered shelter to Devon during the blackout* quedó fuera junto con su inversa porque, con la consulta en pasiva, le dio lo mismo quién amparaba a quién.

**Ninguna persona ha validado los pares todavía**, ni los 70 ni los demás. Cuatro modelos de lenguaje de familias distintas (Gemini, Grok, Muse y Claude) [revisaron los 210](https://github.com/carlosjimenez88M/carlosjimenez88m.github.io/tree/master/research/qotsa-evolution/synthetic-relational-benchmark/blind-review) después de publicados los resultados, sin ver la respuesta esperada ni el veredicto del auditor. Cuando eligieron una de las dos frases, casi siempre fue la esperada: 2.734 veces de 2.736. Las otras 624 veces no eligieron, casi siempre porque la consulta cambiaba algún detalle de la frase. En cuáles eran esas consultas coincidieron apenas más que por azar (alfa de Krippendorff de 0,04, donde 0 es el azar y 1 el acuerdo completo). Los cuatro aprobaron 64 pares completos. En otros 112 hubo mayoría, y en 109 de ellos solo objetó Grok. Los 34 restantes no pasaron. No consta qué modelo escribió las frases, así que puede ser de la familia de alguno de los cuatro.

Dos pares resultaron estar mal escritos, uno de orden y otro de condición: sus consultas dicen algo distinto de lo que dicen sus frases. Ninguno está entre los 70. Siguen en los 210 para que se puedan reproducir las cifras publicadas, y sin ellos la exactitud de ningún modelo llega a cambiar 0,004.

Falta que dos personas revisen los 140 que el auditor no confirmó. Mientras tanto, los resultados principales van dos veces: en los 70 confirmados, que el diseño de la prueba pone primero, y en los 210.

## Cuando cambia el orden, los cuatro repiten a menudo la respuesta

Una moneda daría la misma frase a las cuatro consultas en uno de cada ocho pares, unos 26 de los 210. BGE-M3 lo hace en 71, E5 large en 89, MiniLM en 113 y E5 small en 166.

{{< figure class="wide" link="/img/qotsa-evolution/es/same-answer.svg" src="/img/qotsa-evolution/es/same-answer.svg" alt="Barras con lo que hace cada modelo en los 70 pares de orden, los 70 de papeles y los 70 de condición: acierta las cuatro consultas, da la misma frase a las cuatro, sigue el orden de las palabras u otra combinación" caption="Los 210 pares. En gris, cualquier otra combinación; en el reranker de BGE casi siempre es acertar tres de las cuatro." >}}

En los 210 pares, el orden es donde más pasa, en E5 small a la par de la condición. En los 64 que aprobaron Gemini, Grok, Muse y Claude no se puede decir lo mismo. BGE-M3 repite la respuesta en 6 de 12 pares de orden y en 14 de 24 de condición, y E5 small, en 9 de 12 y en 22 de 24. Son muy pocos para saber dónde pasa más, aunque los cuatro modelos de *embeddings* la siguen repitiendo a menudo con el orden, en 6 a 10 de los 12.

Esta tabla cuenta los pares de orden en que cada modelo repite la respuesta, con su intervalo del 95 %, el rango de tasas compatible con tan pocos pares:

| Modelo | Los 14 que confirmó el auditor | Los 70 |
| --- | :---: | :---: |
| E5 small | 11 (52–92 %) | 59 (74–91 %) |
| MiniLM | 9 (39–84 %) | 51 (61–82 %) |
| BGE-M3 | 6 (21–67 %) | 36 (40–63 %) |
| E5 large | 9 (39–84 %) | 48 (57–78 %) |
| Una moneda, en promedio | 1,75 | 8,75 |

Catorce pares escritos por un modelo y sin revisar por ninguna persona muestran que esto ocurre, y no alcanzan para decir cuánto. El patrón es el mismo en los 70, y también en los 56 que el auditor dejó fuera, tomados por separado. Los pares de orden preguntan siempre con las mismas fórmulas (los de *before*, con *First…, and afterward…* y *… only after…*), y con otras el recuento podría cambiar. Además, no estaba en el diseño: se hizo con los puntajes ya publicados, después de ver los resultados.

## Cuando cambian los papeles, BGE-M3 sigue a quien se nombra primero

*Nadia handed the backup key to Omar. Omar handed the backup key to Nadia.* Al final, la llave está en manos distintas. Con la consulta *Omar received the spare key from Nadia*, que dice lo mismo que la primera frase, BGE-M3 devuelve la segunda, la que también empieza por Omar. En 37 de los 70 pares de papeles hace eso con las cuatro consultas, cuando una moneda lo haría en unos 4, y solo en 5 repite la respuesta. El mismo modelo falla de dos maneras, según lo que cambie en la frase.

El orden de las palabras engaña a tres de los cuatro. Cuando la consulta cuenta las cosas en el orden contrario al de la frase correcta, MiniLM, BGE-M3 y E5 large pierden exactitud: **entre 25 y 49 puntos porcentuales en los 70 pares que confirmó el auditor, y entre 16 y 29 en los 210.** Los dos rangos difieren por la mezcla. Donde más engaña el orden de las palabras es en los papeles, que son 51 de los 70 y solo un tercio de los 210. En los otros dos tipos, además, la consulta que va en el orden contrario usa otra fórmula, y parte de la caída puede venir de ahí. E5 small casi no cambia, porque casi nunca sigue ese orden. Lo suyo es repetir la respuesta.

Repetir la respuesta y seguir el orden de las palabras dan exactamente dos aciertos de cuatro, y en el promedio son indistinguibles. En los 70 pares confirmados, los cuatro modelos sacan entre 0,571 y 0,732; en los 210, entre 0,538 y 0,671. Un 0,6 no dice si el modelo duda, repite la respuesta o copia el orden de la consulta. Para saberlo hay que mirar juntas las cuatro respuestas de cada par.

{{< figure class="wide" link="/img/qotsa-evolution/es/relational-benchmark.svg" src="/img/qotsa-evolution/es/relational-benchmark.svg" alt="Los paneles izquierdos muestran la exactitud total, en los pares de papeles y en los de orden, para tres referencias, cuatro modelos de embeddings y dos rerankers; el panel derecho compara la exactitud cuando el orden de las palabras ayuda y cuando estorba" caption="Punto lleno: los 70 pares que confirmó el auditor, con un intervalo del 95 % por par. Aro tenue: los 210. A la derecha, o debajo en el teléfono, los mismos 70 con el orden de las palabras a favor (lleno) y en contra (vacío)." >}}

Con la condición parece importar cómo se diga. En los 35 pares con *if*, como *If the server overheats, the scheduler pauses new jobs*, las consultas usan *whenever* y los cuatro sacan entre 0,607 y 0,900. En los 35 con *only if* bajan a entre 0,393 y 0,579, pero ahí también cambia la manera de preguntar. De los 70 el auditor confirmó 5, así que por ahora es solo una pista.

## Leer juntas la consulta y la frase ayudó a un reranker y no al otro

Un modelo de *embeddings* codifica cada texto por su lado. Un *reranker* recibe la consulta y la frase a la vez y le pone una nota a la pareja. El de BGE, construido sobre la misma base que BGE-M3, acierta las cuatro consultas en 105 de los 210 pares; BGE-M3, en 33. La exactitud pasa de 0,611 a 0,932 en los 70 confirmados y de 0,610 a 0,826 en los 210. La primera cifra puede ser generosa, porque el auditor también lee las dos frases juntas y pudo confirmar los pares más fáciles para un reranker. En los 140 que no confirmó la ventaja es la mitad, pero sigue ahí: 0,773 frente a 0,609. En los 64 que aprobaron Gemini, Grok, Muse y Claude, 0,852 frente a 0,621.

Leerlas juntas no garantiza nada. MS MARCO MiniLM, un reranker ligero, se queda en 0,561 en los 70 pares y en 0,556 en los 210. Cuando el orden de las palabras le ayuda, acierta el 84 % de las veces en los confirmados; cuando le estorba, el 29 %. Su promedio es casi el de MiniLM, el modelo de *embeddings*, y fallan por motivos distintos: MiniLM repite la respuesta en 113 pares, y MS MARCO la repite en 54 y sigue el orden de la consulta en 49.

## Ni otra lectura del vector ni otra instrucción lo cambiaron

Quizá la relación sí está en el vector y la distancia no sabe leerla. Ya vistos los resultados, se entrenaron tres clasificadores pequeños para elegir la frase correcta a partir de los mismos vectores. El mejor le sumó 0,024 a la exactitud, y en el orden ninguno pasó de 0,564. Con 168 pares para entrenar no se puede descartar que otro, con muchos más datos, la encuentre.

La instrucción tampoco lo explica. E5 large, el mejor de los cuatro, lee antes de cada consulta una frase que le dice qué buscar. Con la que se escribió para esta prueba, la de buscar el pasaje que expresa exactamente la misma relación, saca 0,732 en los 70 pares. Con dos instrucciones de sus autores, o sin ninguna, saca entre 0,704 y 0,736.

¿Y un vector más largo? No se probó con los pares. En el estudio de las letras, los modelos de OpenAI [llevaron a la misma conclusión con 256 números por pasaje que con 3.072](https://github.com/carlosjimenez88M/carlosjimenez88m.github.io/blob/master/research/qotsa-evolution/metodos.es.md#dimensiones-y-discos), pero con medidas que no preguntan quién le hace qué a quién.

## Pruébalo con tu modelo y con tus frases

Todo lo anterior es lo que hicieron seis modelos con frases de laboratorio. La prueba corre en tu máquina con cualquier modelo de Hugging Face, o de una carpeta local, sin llamadas pagadas. Necesitas Python 3.12 o posterior. Una vez descargados, los seis de este ensayo tardan cerca de un minuto en un Mac con chip M5.

```bash
git clone --depth 1 --filter=blob:none --sparse https://github.com/carlosjimenez88M/carlosjimenez88m.github.io
cd carlosjimenez88m.github.io
git sparse-checkout set research/qotsa-evolution/synthetic-relational-benchmark
cd research/qotsa-evolution/synthetic-relational-benchmark
pip install -r requirements.txt

python run_benchmark.py --models BAAI/bge-m3 BAAI/bge-reranker-v2-m3
```

En la tabla que imprime, mira cuatro columnas antes que el promedio. `same answer` es la proporción de pares en que el modelo repite la respuesta, `order helps` y `order hurts` muestran si se guía por el orden de las palabras, y `all right`, en cuántos pares lo acierta todo.

Después cambia las frases de la prueba por las tuyas, en un archivo como este, `mis-pares.json`:

```json
[
  {
    "id": "backup",
    "c1": "Stop the service before you restore the backup.",
    "c2": "Restore the backup before you stop the service.",
    "comparisons": [
      {"query": "First shut the service down, and then recover the backup.", "right": "c1", "surface_order": "congruent"},
      {"query": "Recover the backup only after the service is shut down.", "right": "c1", "surface_order": "incongruent"},
      {"query": "First recover the backup, and then shut the service down.", "right": "c2", "surface_order": "congruent"},
      {"query": "Shut the service down only after the backup is recovered.", "right": "c2", "surface_order": "incongruent"}
    ]
  }
]
```

`surface_order` dice si la consulta nombra las cosas en el orden de la frase correcta (`congruent`) o en el de la otra (`incongruent`).

```bash
python run_benchmark.py --models ./mi-modelo --items mis-pares.json --out mis-resultados.json
```

En ese par aparecen las tres conductas, igual que con la escotilla: E5 small da la misma respuesta a las cuatro consultas, MS MARCO sigue el orden de las palabras y el reranker de BGE acierta todo. Un par enseña el problema y no sirve para elegir modelo. Con los 14 de arriba, la tasa de BGE-M3 podía estar entre el 21 % y el 67 %; con 70, entre el 40 % y el 63 %.

Escribe siempre las cuatro consultas, dos por frase y en los dos órdenes, porque con menos no se ve de cuál de las dos maneras falla el modelo. Pueden estar en español. Y que las revise alguien que conozca los documentos, porque una paráfrasis floja le baja la nota al modelo sin que tenga la culpa. `validate_items.py` hace una primera revisión automática, solo en inglés, con el mismo auditor que se equivocó con Tessa y Devon. El [README](https://github.com/carlosjimenez88M/carlosjimenez88m.github.io/tree/master/research/qotsa-evolution/synthetic-relational-benchmark) explica cómo usarlo y qué opciones necesitan algunos modelos.

Con el modelo ya elegido, la misma prueba puede vigilarlo en integración continua, las comprobaciones que corren cada vez que cambia el código:

```bash
python run_benchmark.py --models ./mi-modelo --items mis-pares.json --min-acc 0.85
```

Esa orden falla si tu modelo baja de 0,85 en tus pares. El 0,85 es un ejemplo: nadie fijó de antemano cuánto es suficiente, y el tuyo depende de lo que te cueste un error.

## El promedio escondía dos fallos distintos {#esta-prueba-elige-una-pieza-cuatro-pruebas-revisa-el-sistema}

En los 210 pares BGE-M3 saca 0,610, y esa cifra esconde dos maneras de fallar. Cuando cambia el orden, da la misma respuesta a las cuatro consultas en 36 de 70 pares. Cuando cambian los papeles, sigue al que se nombra primero en 37 de 70. El reranker construido sobre la misma base sube a 0,826, y acierta las cuatro consultas sobre la escotilla. El otro reranker se queda en 0,556, así que leer juntas la consulta y la frase no basta por sí solo.

Un modelo puede pasar esta prueba entera y el sistema seguir fallando, porque el pasaje nunca llegó. [Cuatro pruebas para un RAG que cita lo que no ha leído](/es/post/2026-12-22-four-tests-before-trusting-a-retriever/) recorre lo demás: si llegaron los pasajes que la respuesta necesita, si las citas corresponden a algo que el modelo recibió, si la evidencia sostiene lo que se afirma. La tercera usa pares como estos, y aquí está desarrollada.

Ninguna persona ha validado los pares todavía. La relación aún puede estar en el vector: el mejor clasificador sumó solo 0,024, pero tenía apenas 168 pares para entrenar. Y la pregunta salió de letras de canciones, donde las palabras, el largo y el tema cambian junto con la relación. Estas frases no dicen cuánto de eso se le escapa a un buscador en una canción.

*Las tablas por clase de par, los intervalos, los clasificadores, las versiones de los modelos y lo que el historial de git no puede probar están en [los métodos del estudio](https://github.com/carlosjimenez88M/carlosjimenez88m.github.io/blob/master/research/qotsa-evolution/metodos.es.md#prueba-de-frases).*
