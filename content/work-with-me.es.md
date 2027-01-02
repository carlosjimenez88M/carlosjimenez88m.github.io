---
title: "Trabaja conmigo"
layout: "work"
hideMeta: true
ShowToc: false
description: "Reviso asistentes y agentes que contestan con tus documentos: qué respuestas tienen respaldo, cuáles fallan y si agregar memoria o un reranker las mejora."
heroTitle: "Compruebo si tu IA recibió los documentos que cita, y si dicen lo que ella afirma."
heroLead: "Leo una por una las respuestas de asistentes y agentes que contestan con tus documentos (RAG). Te muestro cuáles fallan y qué resolver primero."
contactUrl: "mailto:danieljimenez88m@gmail.com?subject=Ingenier%C3%ADa%20de%20IA%20%E2%80%94%20primera%20conversaci%C3%B3n&body=Sistema%2Fflujo%3A%0A%0AProblema%2Fejemplo%3A%0A%0ADecisi%C3%B3n%2Fobjetivo%3A%0A"
background: "Trabajo para el Gobierno de El Salvador en un asistente ciudadano: una beta 1 funcional, evaluada con comentarios de usuarios. No estoy autorizado a dar cifras. En Globant lideré el equipo de cinco que construyó Decomposer, un sistema multiagente para migrar bases de datos: el preprocesamiento pasó de unos seis meses a semanas. Antes fui Machine Learning Tech Lead en Mercado Libre."
proofTitle: "Dos fallos que encontré en mis propios sistemas"
proof:
  - title: "Ocho citas que parecían correctas"
    text: "En un estudio con letras de canciones, 8 de 16 respuestas citaron un pasaje que el modelo no recibió. La pregunta le daba el ID, pero no el texto. Comprobar si el ID existía las habría aprobado todas. Esa tasa no predice la tuya."
    link_label: "Ver las citas"
    link: "/es/post/2026-12-22-four-tests-before-trusting-a-retriever/"
  - title: "El error no estaba en el modelo"
    text: "En un proyecto educativo, el error medio del mismo modelo pasó del 20,40 % al 107,01 % porque mi API preparaba los datos de otra forma. Ningún mensaje lo avisó. Ya está corregido."
    link_label: "Ver el error"
    link: "/es/post/anatomia-pipeline-mlops-parte-3/"
services:
  - title: "Diagnóstico antes de abrir tu asistente a más gente"
    situation: "Un ejemplo inventado: el asistente dice que la garantía dura 24 meses y cita la cláusula 8. La cláusula existe, pero al modelo le llegó la 3. Busco ese fallo con [cuatro pruebas](/es/post/2026-12-22-four-tests-before-trusting-a-retriever/); aquí hay [un informe de muestra](/es/sample-report/) con un estudio mío."
    deliverables:
      - "Cada respuesta, revisada por mí: qué pasajes recibió el modelo, cuáles le faltaron y si sostienen lo que afirma."
      - "Una prueba de si tu buscador confunde «puede cancelar» con «cancela» y trae la cláusula equivocada."
      - "Un informe con lo que resolvería antes de abrirlo, o por qué estos casos no alcanzan para decidir, y 60 minutos con tu equipo."
    scope: "Un flujo, hasta 30 casos, unas dos semanas. Necesito los pasajes que recibió el modelo y a alguien de tu equipo que anote la respuesta correcta."
  - title: "Comparación antes de un cambio"
    situation: "Quieres agregar memoria, un reranker u otro modelo. En [un estudio mío](/es/post/2026-09-11-memory-is-not-context/), una memoria adaptativa y una búsqueda simple empataron: un modelo aceptó 18 de 20 respuestas de cada una, y dejó pasar errores de ambas. La memoria gastó, en promedio, 3,8 veces los tokens."
    deliverables:
      - "Aciertos, tokens y tiempo de las dos versiones ante las mismas preguntas, y los casos en que solo una acierta."
      - "Una recomendación: cambiar, no cambiar o «con estos datos no se sabe»."
    scope: "Las dos versiones deben poder ejecutarse, y tu equipo anota las respuestas correctas. Acordamos el plazo antes de empezar."
faq:
  - question: "¿Cuánto cuesta?"
    answer: "Cotizo cada proyecto y acordamos el precio antes de empezar. Necesito saber cuántos casos o versiones hay y si guardas los pasajes que recibe el modelo."
  - question: "¿Qué se puede concluir con 30 casos?"
    answer: "Qué fallos aparecen y dónde nacen, no una tasa exacta. Aunque 30 casos al azar salieran bien, el sistema aún podría fallar cerca del 10 % de las veces (con un 95 % de confianza). Con casos elegidos por difíciles, ni eso se sabe."
  - question: "¿Qué pasa con mis datos?"
    answer: "Antes de ver material acordamos los casos, el acceso y si algún modelo externo puede procesarlo. En Yale construí un sistema que transcribía consultas médicas sin que el audio saliera del consultorio."
  - question: "¿También lo arreglas?"
    answer: "No en estos dos servicios. Si después quieres que lo implemente, lo acordamos aparte."
contactTitle: "Mándame una respuesta de la que desconfíes"
contactText: "Algo así: «Le preguntamos al asistente si las vacaciones se acumulan. Dijo que sí y citó la política de viajes. El mes que viene decidimos si lo abrimos a toda la empresa». Quita nombres y datos sensibles. Te diré si puedo ayudarte y qué necesitaría ver."
---

Los resultados de esta página salen de mis estudios y empleos, no de clientes de consultoría. Para empezar sin mí, [descarga la lista de comprobación](/examples/lista-retriever.md).
