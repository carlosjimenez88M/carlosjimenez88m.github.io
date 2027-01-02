---
title: "Trabaja conmigo"
layout: "work"
hideMeta: true
ShowToc: false
description: "Reviso asistentes y agentes que contestan con tus documentos: qué respuestas tienen respaldo, cuáles no y si agregar memoria o un reranker las mejora."
heroTitle: "Compruebo si tu IA recibió los pasajes que cita y si de verdad la respaldan."
heroLead: "Leo una por una las respuestas de asistentes y agentes que contestan con tus documentos (RAG), para que decidas si abrirlos a más gente o cambiarles algo."
contactUrl: "mailto:danieljimenez88m@gmail.com?subject=Una%20respuesta%20de%20la%20que%20desconf%C3%ADo&body=Qu%C3%A9%20hace%20el%20asistente%3A%0D%0A%0D%0ALa%20respuesta%20de%20la%20que%20desconf%C3%ADo%20%28sin%20nombres%20ni%20datos%20sensibles%29%3A%0D%0A%0D%0AQu%C3%A9%20tengo%20que%20decidir%2C%20y%20cu%C3%A1ndo%3A%0D%0A"
background: "Trabajo para el Gobierno de El Salvador, donde diseñé la arquitectura de un asistente para ciudadanos. Ya está lanzado y lo mejoramos de forma continua con los comentarios de sus usuarios. No tengo autorización para dar cifras. En Globant lideré el equipo de cinco que construyó Decomposer, un sistema multiagente para migrar bases de datos: el preprocesamiento pasó de unos seis meses a una semana. Antes fui Machine Learning Tech Lead en Mercado Libre y consultor del Banco Interamericano de Desarrollo. Vivo entre Suecia y El Salvador, y aparte de mi empleo acepto encargos de consultoría."
proofTitle: "Dos fallos que salieron en mis propios estudios"
proof:
  - title: "Ocho respuestas con citas que parecían correctas"
    text: "En un estudio de letras de canciones, 8 de 16 respuestas citaron un pasaje que el modelo no recibió: la pregunta le daba el ID, pero no el texto. Comprobar si el ID existía las habría aprobado todas. Esa tasa no predice la tuya."
    link_label: "Leer el estudio"
    link: "/es/post/2026-10-16-when-a-motif-returns-embeddings-rag/"
  - title: "Citas válidas para algo que el texto no dice"
    text: "Un modelo recibió las líneas correctas de una canción y aceptó una descripción con acciones que no están en la letra. Las líneas que citó eran reales. Comparar citas no detecta eso: hay que leer. Es un solo caso."
    link_label: "Ver la cuarta prueba"
    link: "/es/post/2026-12-22-four-tests-before-trusting-a-retriever/"
services:
  - title: "Diagnóstico de fiabilidad antes de abrir tu asistente a más gente"
    situation: "Un ejemplo inventado: el asistente dice que la garantía dura 24 meses y cita la cláusula 8. La cláusula existe, pero al modelo le llegó la 3. Es una de las [cuatro cosas que compruebo](/es/post/2026-12-22-four-tests-before-trusting-a-retriever/). El [informe de muestra](/es/sample-report/), sobre un estudio mío, solo mira qué recibió el modelo; el tuyo incluye mi lectura de cada respuesta."
    deliverables:
      - "Respuesta por respuesta, qué pasajes faltaron y qué afirmaciones no se sostienen."
      - "Una prueba de si tu buscador confunde «puede cancelar» con «cancela»."
      - "Un informe con lo que resolvería antes de abrirlo, o por qué los casos no alcanzan para decidir, y 60 minutos para repasarlo con tu equipo."
    scope: "Un flujo, hasta 30 casos, en español o en inglés. Calculo unas dos semanas. Alguien de tu equipo anota las respuestas correctas y los pasajes que las sostienen. Necesito los pasajes que recibió el modelo. Si no los guardas, escríbeme igual: registrarlos es el primer paso."
  - title: "Comparación antes de adoptar un cambio"
    situation: "Quieres agregar memoria, un reranker u otro modelo. En [un estudio mío](/es/post/2026-09-11-memory-is-not-context/), una memoria adaptativa y una búsqueda simple empataron: un modelo aceptó 18 de 20 respuestas de cada una, y dejó pasar errores de ambas. La memoria gastó, en promedio, 3,8 veces los tokens."
    deliverables:
      - "Aciertos, tokens y tiempo de las dos versiones con las mismas preguntas, y dónde solo una acierta."
      - "Una recomendación: cambiar, no cambiar o «con estos datos no se sabe»."
    scope: "Las dos versiones ya deben funcionar, aunque la nueva sea un prototipo. Tu equipo anota las respuestas correctas. Plazo y número de preguntas se acuerdan antes."
faq:
  - question: "¿Cuánto cuesta?"
    answer: "Depende de cuántos casos o versiones haya y de si ya guardas los pasajes que recibe el modelo. Lo acordamos antes de empezar. Implementar los arreglos va aparte."
  - question: "¿Qué se puede concluir con 30 casos?"
    answer: "Qué fallos aparecen y dónde nacen, no con qué frecuencia. Ni 30 aciertos en 30 casos al azar descartan una tasa de fallo del 9 % (95 % de confianza). Si los casos se eligen a mano, dicen todavía menos."
  - question: "¿Qué pasa con mis datos?"
    answer: "Firmamos un acuerdo de tratamiento de datos antes del primer archivo. Solo los leo yo, no los envío a ningún modelo externo sin tu autorización escrita y borro mis copias en los 30 días siguientes a la entrega. El detalle está en [Cómo trato tus datos](/es/data-handling/). En Yale construí un sistema que transcribía consultas médicas sin que el audio saliera del consultorio."
contactTitle: "Mándame una respuesta de la que desconfíes"
contactText: "Algo así: «Le preguntamos al asistente si las vacaciones se acumulan. Dijo que sí y citó la política de viajes. En marzo decidimos si lo abrimos a toda la empresa». Quita nombres y datos sensibles. Te diré si puedo ayudarte."
---

Los resultados de esta página salen de experimentos que publiqué aquí y de mis empleos, no de clientes de consultoría. Para empezar sin mí, [descarga la lista de comprobación](/examples/lista-retriever.md).
