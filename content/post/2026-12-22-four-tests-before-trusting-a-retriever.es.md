---
author: Carlos Daniel Jiménez
date: 2026-12-22T08:00:00-06:00
lastmod: 2027-01-01
title: "Cuatro pruebas para un RAG que cita lo que no ha leído"
description: "En 8 de 16 respuestas, un modelo citó un pasaje que nunca recibió, y todos los ID existían. Cuatro pruebas para lo que un puntaje promedio esconde."
categories: ["Engineering"]
tags: ["RAG", "evaluation", "embeddings", "retrieval", "testing"]
draft: false
images: ["/img/social/four-tests-retriever.png"]
socialImageAlt: "Cuatro pruebas para un RAG que cita lo que no ha leído"
gist:
  holds: "Una cita puede apuntar a un pasaje real que el modelo nunca recibió. Pasó en 8 de 16 respuestas, y se detecta al comparar cada cita con lo que entró en el prompt."
  fails: "Las tasas de fallo como pronóstico para tu sistema: salen de estudios pequeños, con canciones elegidas a mano y frases sintéticas."
  who: "Yo elegí las canciones. Las respuestas y los 210 pares de frases los escribieron modelos, y ninguna persona ha validado los pares."
readerGuide:
  summary: "Cuatro pruebas para un retriever, cada una nacida de un fallo en dos estudios sobre letras de canciones: pasajes que no llegaron, citas de textos que el modelo no recibió, vectores que pusieron «podría aceptar» más cerca de «acepta» que una paráfrasis fiel y un modelo que aceptó una lectura que sus líneas no respaldan."
  scope: "La evidencia viene de corpus pequeños y elegidos a mano (88 letras de Queens of the Stone Age y ocho casos de recurrencia en cuatro álbumes) y de una prueba sintética en inglés, hecha solo con modelos locales: 210 pares, de los que un auditor automático confirmó 70 y que ninguna persona ha validado todavía. Las pruebas se pueden llevar a otros sistemas; las tasas de fallo, no."
  resources:
    - label: "Lista de comprobación para tu sistema (Markdown)"
      url: "/examples/lista-retriever.md"
---

En mi [estudio sobre motivos](/es/post/2026-10-16-when-a-motif-returns-embeddings-rag/), ocho de dieciséis respuestas, de dos modelos de lenguaje, citaron un pasaje que el modelo nunca recibió. La pregunta daba los ID de los dos pasajes que había que relacionar. El retriever, la parte del sistema que escoge qué pasajes lee el modelo, no conocía esos ID y muchas veces trajo otros. En las ocho, el modelo citó uno de los ID de la pregunta sin tener su texto. Todas esas citas apuntaban a un pasaje real del corpus, así que una comprobación que solo mirara si el ID existe las habría aprobado todas.

Ahí se juntaron dos fallos: el pasaje que hacía falta no llegó, y la cita hacía parecer que sí. Las cuatro pruebas salen de tropiezos como este, en dos estudios sobre cómo las canciones desarrollan un argumento. El retriever devolvía pasajes reales del corpus correcto y faltaba la evidencia que una afirmación concreta necesitaba. Los corpus son pequeños y los elegí a mano, de modo que las cifras describen esas ejecuciones; lo que puedes llevarte son las pruebas.

## 1. Cuenta los pasajes que la respuesta necesita

En el [estudio sobre Queens of the Stone Age](/es/post/2026-11-03-qotsa-from-loop-to-arc/) hubo seis consultas, con 18 líneas marcadas como la evidencia que necesitaban, y una búsqueda que traía cuatro bloques de letra para cada una ([detalles](https://github.com/carlosjimenez88M/carlosjimenez88m.github.io/blob/master/research/qotsa-evolution/metodos.es.md#lectura-cercana-y-recuperación)). Sobre el catálogo completo, de 513 bloques de seis líneas que no respetan las estrofas, cada uno de los dos modelos de embeddings de OpenAI, que convierten un texto en una lista de números y buscan por cercanía, trajo 2 de las 18 líneas y completó 0 de 6 consultas: ninguna recibió todas las suyas. Al limitar la búsqueda a las canciones correctas completaron 2 de 6. Parece una mejora hasta que se compara con elegir bloques al azar en esas mismas canciones, que completaría 1,89 en promedio. Una de esas dos, además, tenía exactamente cuatro candidatos y no podía fallar.

La relevancia te dice si lo recuperado trata de la pregunta. Para saber si alcanza para contestarla, haz una lista de los pasajes que una respuesta correcta tiene que usar, mide qué proporción le llega al modelo y ponla al lado de la que daría una selección al azar del mismo tamaño. Un retriever que apenas le gana al azar en esa lista puede verse bien en relevancia promedio.

## 2. Compara cada cita con lo que el modelo recibió

En el caso del comienzo, el modelo tenía la instrucción explícita de abstenerse. Diez respuestas se escribieron sin al menos uno de los pasajes necesarios, y siete contestaron de todos modos.

Por eso hay que revisar la respuesta ya escrita. Guarda el conjunto exacto de pasajes que entró en cada prompt y da por fallida cualquier respuesta que cite algo de fuera, aunque la cita exista en tu corpus.

## 3. Agrega pares en los que cambie quién hace qué, o si ocurrió

Decir que alguien podría aceptar una disculpa no es decir que la acepta. En el estudio sobre motivos, sin embargo, convertir una afirmación en una posibilidad («acepta» en «podría aceptar») dio una similitud *más alta* que una paráfrasis fiel en siete de ocho plantillas de frases, con cada uno de los dos modelos de embeddings. En la calibración del estudio sobre QOTSA, los modelos de OpenAI fallaron los dos casos en que se intercambiaban los participantes (solo había dos): cambió quién actúa sobre quién, y el vector no se movió lo suficiente.

Dos intercambios son muy pocos. Una prueba posterior tiene 210 pares sintéticos, en inglés, que invierten los papeles, el orden o la condición. Otro modelo los auditó y confirmó por completo 70, la mayoría sobre papeles, y ninguna persona los ha validado todavía. Las dos candidatas de cada par tienen exactamente las mismas palabras, y lo único que las distingue es la relación. Para la consulta «Smoke entered the corridor only after the warning bell rang», en la que el humo llega después de la alarma, una candidata es «The alarm sounded before the smoke reached the hallway» y la otra, «The smoke reached the hallway before the alarm sounded». Contestar al azar da 0,5.

| | En los 70 pares confirmados | En los 210 |
| --- | :---: | :---: |
| Cuatro modelos locales de embeddings | 0,571 a 0,732 | 0,538 a 0,671 |
| Lo que pierden tres de ellos cuando la consulta cuenta las cosas en el orden contrario al de la respuesta correcta, como en este ejemplo | 25 a 49 puntos porcentuales | 16 a 29 puntos porcentuales |
| El cuarto, E5 small, en ese mismo caso | Gana 2 puntos (0,582 en total) | Pierde 1 punto (0,538 en total) |
| El reranker `BAAI/bge-reranker-v2-m3` | 0,932 | 0,826 |
| El reranker `cross-encoder/ms-marco-MiniLM-L-6-v2` | 0,561 | 0,556 |

En los 14 pares confirmados sobre el orden, los cuatro modelos de embeddings quedaron por debajo de 0,5, entre 0,411 y 0,482, aunque con 14 pares no se puede decir por cuánto. Un reranker lee juntas la consulta y la candidata, y solo uno de los dos ayudó mucho. Los modelos de OpenAI no se incluyeron. [Dos consultas opuestas, la misma respuesta](/es/post/2026-12-29-two-opposite-queries-one-answer/) cuenta cómo se hicieron los pares y qué hace cada modelo cuando falla, y trae el código para correr la prueba con el tuyo. Ese ensayo sirve para elegir el modelo que ordena tus pasajes. Las cuatro pruebas de aquí son para el sistema completo, con ese modelo ya puesto.

Toma una muestra de tus pasajes y escribe dos versiones de cada uno: una paráfrasis fiel y otra casi idéntica que intercambie a los participantes, niegue la afirmación o convierta un hecho en una posibilidad. Cambia el orden en algunas de las paráfrasis, para que el orden de las palabras no delate la respuesta. El retriever debería poner la paráfrasis por encima. Si no lo hace, extrae actor, acción, destinatario y condición como campos antes de indexar. Si prefieres agregar un reranker, pásalo antes por los mismos pares.

¿Bastaría con un vector más grande? Estos estudios no lo dicen: las frases que se midieron con los modelos de OpenAI usaron solo 1.024 dimensiones, y en la prueba de los 210 pares cada modelo usó un solo tamaño. Tus propios pares de frases pueden contestarlo antes de que pagues por más dimensiones.

## 4. Califica por separado la evidencia y la afirmación

*Feel Good Hit of the Summer* es, en esencia, una lista. Uno de los modelos del estudio recibió las líneas correctas y una descripción que debía comparar con ellas, en la que alguien cambia de conducta mediante acciones sucesivas. La dio por respaldada y citó líneas que sí tenía. Esas acciones no están en la letra. Las dos primeras pruebas lo habrían dejado pasar, porque la evidencia llegó y las citas eran válidas.

Un umbral de similitud tampoco reemplaza ese juicio. En el estudio sobre motivos, dos modelos coincidieron en qué regresos eran estables y cuáles estaban recontextualizados, es decir, que lo que rodeaba al motivo le había cambiado el sentido. Los rangos de coseno de los dos grupos se solapaban, y ningún umbral los separó. Anota entonces dos cosas en cada respuesta: si la evidencia necesaria estaba presente y si sostiene cada afirmación.

## Solo una de las cuatro se le puede dejar al código {#empieza-por-la-segunda-que-es-la-más-barata}

Comparar las citas solo pide guardar lo que entró en cada prompt, y el resto lo hace el código, así que yo empezaría por ahí. Las otras tres necesitan a alguien que conozca los documentos: tiene que decidir qué pasajes son indispensables, escribir los pares y juzgar si una afirmación se sostiene. Para correrlas en tu sistema, <a href="/examples/lista-retriever.md" download>descarga la lista de comprobación</a>: trae las cuatro en el orden en que yo las haría, con la comparación de citas en código y espacio para tus resultados. Si prefieres hacerlas con alguien, eso es lo que hago en un [diagnóstico de fiabilidad de IA](/es/work-with-me/).

Ninguna de las cuatro reemplaza a las otras. En las ocho respuestas del principio, todos los ID eran reales y el modelo nunca había recibido el texto. En *Feel Good Hit of the Summer* sí llegaron las líneas correctas, las citas eran válidas y la afirmación seguía sin estar ahí. Con qué frecuencia pasa una cosa o la otra en tu sistema no lo pueden decir estos estudios. Sí te dicen dónde mirar.
