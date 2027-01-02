---
layout: front
description: "Carlos Daniel Jiménez busca la idea que sostiene una canción y prueba si la IA la encuentra. Ensayos, código y datos abiertos."
featured: 2026-12-29-mana-first-tell-then-ask
home:
  title: "Busco la idea que sostiene una canción y pruebo si la IA la encuentra."
  who: "Soy Carlos Daniel Jiménez, ingeniero de software de IA, y vivo entre Suecia y El Salvador. Uso embeddings, que convierten un texto en un punto de un mapa donde lo parecido queda cerca, para estudiar canciones y novelas. Lo que ese mapa no ve en una letra me dice [qué revisar cuando una IA busca en documentos](/es/work-with-me/) para responder. [Más sobre mí](/es/about/)"
  start: "Lee el estudio sobre Maná"
  figure:
    title: "Pon 94 canciones al revés: los verbos lo notan, la distancia no"
    pastLabel: "pasado"
    forwardLabel: "órdenes, ruegos, futuros"
    panels: ["Como se canta", "Al revés"]
    ends: ["principio", "final"]
    past: [0.267, 0.212, 0.138, 0.160, 0.094]
    forward: [0.126, 0.170, 0.198, 0.201, 0.275]
    alts:
      - "Del primer quinto de la letra al último, los verbos en pasado bajan del 27 % al 9 %; las órdenes, ruegos y futuros suben del 13 % al 28 %."
      - "Las mismas letras leídas al revés: el pasado sube del 9 % al 27 %, y las órdenes, ruegos y futuros bajan del 28 % al 13 %."
    rule: "Distancia entre estrofas: la misma en los dos sentidos, por definición."
    caption: "Proporción de verbos, por quintos de la letra. Promedio de 94 letras de Maná; los verbos los marcó un programa y nadie los ha revisado. Un promedio no es una canción: en 42 de 88 el pasado es igual en los dos extremos, y las órdenes y ruegos no suben en los discos de 2011 y 2015."
  resultsTitle: "Lo que los números captaron y lo que se les escapó"
  results:
    - value: "100 % → 51 %"
      origin: "120 letras, en español y en inglés"
      text: "de las canciones más cercanas en el mapa estaban en el mismo idioma. Buscábamos dónde pone cada canción la amenaza, y el mapa ordenaba por lengua. Al descontar el idioma, la cifra bajó a lo que daría el azar, y la amenaza siguió sin verse hasta que preguntamos por ella."
      link: "Pregúntale al embedding antes de creerle al mapa"
      essay: 2026-12-29-ask-the-embedding-before-the-map
    - value: "36 de 70"
      origin: "70 pares de frases sobre qué pasó primero"
      text: "veces, un modelo de búsqueda dio la misma frase a cuatro preguntas, aunque dos pedían «A antes que B» y dos, «B antes que A». Una moneda repetiría unas 9. Son frases en inglés escritas para la prueba, y ninguna persona las ha validado todavía."
      link: "Dos consultas opuestas, la misma respuesta"
      essay: 2026-12-29-two-opposite-queries-one-answer
    - value: "8 de 16"
      origin: "Ocho canciones, una IA que busca y responde"
      text: "respuestas citaron un pasaje que el modelo nunca había leído. La cita era real, porque la pregunta nombraba ese pasaje. Comprobar solo que existe no lo habría detectado."
      link: "Cuando vuelve el motivo"
      essay: 2026-10-16-when-a-motif-returns-embeddings-rag
  latestTitle: "Últimos ensayos"
  contactTitle: "Escríbeme"
  contactText: "Sobre un ensayo, [una charla](/es/speaking/) o [un sistema que quieras poner a prueba](/es/work-with-me/)."
  email: "Enviar un correo"
---
