---
layout: front
description: "Carlos Daniel Jiménez busca la idea que sostiene una canción y prueba si la IA la encuentra. Ensayos, código y datos abiertos."
featured: 2026-12-29-mana-first-tell-then-ask
home:
  title: "Busco la idea que sostiene una canción y pruebo si la IA la encuentra."
  who: "Soy Carlos Daniel Jiménez, ingeniero de software de IA, y vivo entre Suecia y El Salvador. Estudio cómo avanzan las ideas en letras y novelas, con embeddings y RAG. Lo que a esas herramientas se les escapa en una canción me dice qué probar en un sistema de IA. [Más sobre mí](/es/about/)"
  start: "Lee el estudio sobre Maná"
  figure:
    title: "Pon la canción al revés: los verbos lo notan, la distancia no"
    pastLabel: "pasado"
    forwardLabel: "órdenes, ruegos, futuros"
    panels: ["Como se canta", "Al revés"]
    ends: ["principio", "final"]
    past: [0.267, 0.212, 0.138, 0.160, 0.094]
    forward: [0.126, 0.170, 0.198, 0.201, 0.275]
    alts:
      - "Del primer quinto de la letra al último, los verbos en pasado bajan del 27 % al 9 %; las órdenes, ruegos y futuros suben del 13 % al 28 %."
      - "Las mismas letras leídas al revés: el pasado sube del 9 % al 27 %, y las órdenes, ruegos y futuros bajan del 28 % al 13 %."
    rule: "Distancia entre estrofas: la misma en los dos sentidos, por definición."
    caption: "Proporción de verbos, por quintos de la letra. Promedio de 94 letras de Maná; los verbos los marcó un programa y nadie los ha revisado. En el pop el pasado también cae, y en 42 de 88 canciones es igual en los dos extremos."
  resultsTitle: "Lo que los números captaron y lo que se les escapó"
  results:
    - value: "100 % → 51 %"
      origin: "120 letras, en español y en inglés"
      text: "de las cinco vecinas más cercanas de cada canción compartían su idioma, antes y después de quitar la media de cada idioma (E5 large; azar: 51 %). El mapa no mostró si la amenaza estaba afuera o en la mente. Eso hubo que preguntarlo."
      link: "Pregunta antes de creerle al mapa"
      essay: 2026-12-29-ask-the-embedding-before-the-map
    - value: "36 de 70"
      origin: "70 pares de frases sobre qué pasó primero"
      text: "veces, BGE-M3 devolvió la misma frase para dos búsquedas opuestas; por azar serían unas 9. Las frases de cada par tienen las mismas palabras en otro orden. Son sintéticas, están en inglés y nadie las ha validado todavía."
      link: "Dos consultas opuestas, la misma respuesta"
      essay: 2026-12-29-two-opposite-queries-one-answer
    - value: "8 de 16"
      origin: "RAG con ocho canciones"
      text: "respuestas citaron un pasaje que el modelo nunca recibió. La similitud había elegido otros, pero la pregunta nombraba el ID de ese. El ID era real, así que comprobar que existe no lo habría detectado."
      link: "Cuando vuelve el motivo"
      essay: 2026-10-16-when-a-motif-returns-embeddings-rag
  latestTitle: "Últimos ensayos"
  contactTitle: "Escríbeme"
  contactText: "Sobre un ensayo, [una charla](/es/speaking/) o [un sistema que quieras poner a prueba](/es/work-with-me/)."
  email: "Enviar un correo"
---
