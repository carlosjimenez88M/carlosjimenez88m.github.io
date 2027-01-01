---
layout: front
description: "Carlos Daniel Jiménez, ingeniero de software de IA, pone a prueba la IA con canciones y con su propio código, para ver dónde pierde el hilo. Ensayos, charlas y datos."
featured: 2026-12-22-four-tests-before-trusting-a-retriever
home:
  title: "Pongo a prueba la IA con canciones y con mi propio código, para ver dónde pierde el hilo."
  who: "Soy Carlos Daniel Jiménez, ingeniero de software de IA en el Gobierno de El Salvador. Antes lideré en Globant la unidad de diseño e ingeniería de software con IA. [Más sobre mí](/es/about/)"
  audience: "Si tu equipo usa RAG o agentes, aquí tienes pruebas para encontrar dónde falla tu sistema. También puedo [revisarlo contigo](/es/work-with-me/)."
  start: "Empieza por cuatro pruebas"
  figure:
    title: "Dos búsquedas opuestas, y la IA devuelve la misma frase"
    queries:
      - { label: "Se busca", text: "Primero la tripulación cerró la escotilla y después bajó la presión.", verdict: "Falla", right: false }
      - { label: "Se busca lo contrario", text: "Primero bajó la presión y después la tripulación cerró la escotilla.", verdict: "Acierta", right: true }
    answerLabel: "El modelo BGE-M3 devuelve las dos veces"
    answer: "La presión bajó antes de que la tripulación cerrara la escotilla."
    caption: "36 de 70 pares sintéticos, sin validación humana (azar: ~9). Prueba en inglés, frases traducidas."
    link: "Lee la prueba"
    essay: 2026-12-29-two-opposite-queries-one-answer
  resultsTitle: "Tres resultados"
  results:
    - value: "8 de 16"
      origin: "Experimento con letras de canciones"
      text: "respuestas con pasajes elegidos por similitud citaron otro cuyo texto el modelo nunca recibió. La pregunta le daba el ID y el ID era real, así que comprobar que existe no lo habría detectado."
      link: "Cuando vuelve el motivo"
      essay: 2026-10-16-when-a-motif-returns-embeddings-rag
    - value: "20,40 % → 107,01 %"
      origin: "Proyecto propio, con precios de vivienda"
      text: "fue el error medio de un mismo modelo con los datos preparados como en el entrenamiento, y como los preparaba su API. Nada lanzaba un error. Ya está corregido."
      link: "MLOps, parte 3"
      essay: anatomia-pipeline-mlops-parte-3
    - value: "35 % → 17 %"
      origin: "Estudio de 88 letras"
      text: "de las líneas de una letra típica de Queens of the Stone Age repite otra, del primer disco al último. Para verlo bastó con contar; los embeddings añadieron poco."
      link: "Cuando el estribillo desaparece"
      essay: 2026-11-03-qotsa-from-loop-to-arc
  topicsTitle: "Puedo hablar de"
  topics:
    - { title: "Cuatro pruebas antes de confiar en un retriever", anchor: "cuatro-pruebas-antes-de-confiar-en-un-retriever" }
    - { title: "El mismo modelo, cinco veces el error", anchor: "el-mismo-modelo-cinco-veces-el-error" }
    - { title: "Léelo al revés: una métrica que no distingue el principio del final", anchor: "léelo-al-revés" }
  givenTitle: "Charlas que he dado, con material abierto"
  latestTitle: "Últimos ensayos"
  latestText: "Todos los ensayos están en español y en inglés."
  contactTitle: "Escríbeme"
  contactText: "Para invitarme a una charla, comentar un ensayo o contarme un proyecto."
  email: "Enviar un correo"
---
