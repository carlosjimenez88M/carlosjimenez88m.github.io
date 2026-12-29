---
author: Carlos Daniel Jiménez
date: 2026-12-22T08:00:00-06:00
title: "Cuatro pruebas antes de confiar en un retriever"
description: "Cuatro comprobaciones, sacadas de dos estudios sobre letras de canciones, que detectan fallos de recuperación que un puntaje promedio de relevancia no está hecho para mostrar."
categories: ["Engineering"]
tags: ["RAG", "evaluation", "embeddings", "retrieval", "testing"]
draft: false
readerGuide:
  summary: "Una lista breve de comprobaciones derivada de dos estudios publicados. Cada prueba nombra el fallo que detecta, la evidencia que la respalda y cómo aplicarla en tu propio sistema."
  scope: "La evidencia viene de corpus de letras pequeños y seleccionados: 88 letras de Queens of the Stone Age y ocho casos de recurrencia en cuatro álbumes. Las pruebas se pueden trasladar a otros sistemas; las tasas de fallo, no."
---

Le preguntaron a un modelo por dos pasajes que no había recibido y respondió de todos modos. En mi [estudio sobre motivos](/es/post/2026-10-16-when-a-motif-returns-embeddings-rag/), la pregunta nombraba los ID de los dos pasajes necesarios. En ocho de dieciséis respuestas con recuperación densa, la respuesta citó un ID cuyo texto nunca le llegó al modelo. Todas las citas apuntaban a un pasaje real del corpus, así que una comprobación que solo confirmara que los ID existen las habría aprobado todas.

Ese es el patrón detrás de las cuatro pruebas que siguen. Cada una nace de un fallo que observé mientras estudiaba cómo las canciones desarrollan un argumento. En los dos estudios, el retriever devolvió pasajes reales del corpus correcto, pero faltaba la evidencia específica que una afirmación necesitaba. Los corpus son pequeños y los elegí a mano, así que los números describen esas ejecuciones. Lo que se puede llevar a otros sistemas son las pruebas.

## 1. Mide la cobertura de la evidencia que una afirmación necesita

Los puntajes de relevancia te dicen si los pasajes recuperados tratan de la pregunta. No te dicen si llegaron los pasajes de los que depende una respuesta correcta.

**Lo que vi.** En el [estudio sobre Queens of the Stone Age](/es/post/2026-11-03-qotsa-from-loop-to-arc/) escribí seis consultas con pasajes ancla designados y recuperé cuatro pasajes por consulta. Sobre el catálogo completo de 513 pasajes, los dos modelos de embeddings de OpenAI completaron 0 de 6 tareas y encontraron 2 de 18 pasajes necesarios. Al limitar la búsqueda a las canciones correctas, completaron 2 de 6, frente a las 1,89 que se esperan de una selección aleatoria, y una de esas dos tenía exactamente cuatro candidatos, así que estaba completa por construcción.

**Cómo aplicarla.** Para cada pregunta de prueba, haz una lista de los pasajes que una respuesta correcta tiene que usar. Reporta qué proporción de esos pasajes le llega al modelo y compárala con un baseline aleatorio del mismo tamaño. Un retriever que apenas supera al azar en la evidencia necesaria puede verse bien en relevancia promedio.

## 2. Compara las citas con lo que el modelo recibió de verdad

**Lo que vi.** El caso del comienzo: la mitad de las respuestas de la condición densa citó el ID de un pasaje que nunca se le entregó al modelo. De las diez respuestas a las que les faltaba al menos un pasaje necesario, siete dieron de todos modos una respuesta sustantiva, pese a una instrucción explícita de abstenerse.

**Cómo aplicarla.** Registra el conjunto exacto de pasajes de cada prompt. Da por fallida cualquier respuesta que cite algo fuera de ese conjunto, aunque la cita exista en tu corpus. Una instrucción de abstenerse no es una garantía, así que la comprobación tiene que ejecutarse después de la generación.

## 3. Agrega pares que cambien quién hace qué, y si ocurrió

Los embeddings son buenos con el tema y malos con los roles y la modalidad. Tu conjunto de evaluación debería contener las distinciones que les importan a tus usuarios.

**Lo que vi.** En los tripletes de calibración del estudio sobre QOTSA, los modelos de embeddings de OpenAI fallaron los dos casos de intercambio de participantes (solo había dos): intercambiar quién actúa sobre quién no movió el vector lo suficiente. Una prueba sintética posterior de 210 ítems en inglés (840 comparaciones) con roles, orden y condición invertidos, exactas mismas palabras y paráfrasis equilibradas en orden dio entre 0,538 y 0,671 a cuatro bi-encoders locales (cerca del azar en el orden; cuando la paráfrasis invertía el orden superficial, tres de ellos perdieron entre 16 y 29 puntos y el cuarto, E5 small, uno), 0,826 a `BAAI/bge-reranker-v2-m3` y 0,556 a `cross-encoder/ms-marco-MiniLM-L-6-v2`. En el estudio sobre motivos, reemplazar una afirmación por una posibilidad («podría aceptar» en lugar de «aceptó») obtuvo una similitud *más alta* que una paráfrasis fiel en siete de ocho plantillas, con cada encoder. Los tripletes de OpenAI se hicieron solo con 1.024 dimensiones, así que no dicen si un vector más grande lo haría mejor. En el estudio sobre QOTSA sí comparé tamaños, pero con medidas de trayectoria de estrofas: cuánto repite cada estrofa a las anteriores, si las estrofas distantes quedan más lejos que las vecinas (una medida simétrica) y si eso identifica las canciones que tienen un arco. Ahí, 256 dimensiones se comportaron como 3.072.

**Cómo aplicarla.** Para una muestra de pasajes, escribe una paráfrasis fiel y una versión con un cambio mínimo que intercambie a los participantes, niegue la afirmación o convierta un hecho en una posibilidad. Un retriever utilizable ubica la paráfrasis por encima de la versión alterada. Si no lo hace, extrae actor, acción, destinatario y condición como campos antes de indexar, en lugar de esperar que un vector más grande los conserve.

## 4. Separa «la evidencia llegó» de «la afirmación se sostiene»

Que la recuperación funcione es necesario, no suficiente. Un modelo puede recibir las líneas correctas y aun así ir más allá de lo que dicen.

**Lo que vi.** Un lector del estudio sobre QOTSA recibió las líneas correctas de *Feel Good Hit of the Summer*, una canción que es, en esencia, una lista. Aun así describió acciones sucesivas y un cambio de conducta que la letra no contiene. Sus citas eran válidas. En el estudio sobre motivos, ningún umbral de coseno separó los regresos que los dos lectores llamaron estables de los que llamaron transformados: los rangos de similitud se solapaban.

**Cómo aplicarla.** Puntúa dos cosas por separado en cada respuesta: si la evidencia necesaria estaba presente y si esa evidencia respalda cada afirmación. No dejes que un umbral de similitud reemplace el segundo juicio.

## Lo que esto no te dice

Estas pruebas vienen de letras de canciones, no de tus documentos, así que las tasas de fallo de arriba no dicen nada sobre la frecuencia con que ocurren en tu sistema. Te dicen dónde mirar.

Si tu sistema cita pasajes que no puedes rastrear, este es el tipo de comprobación que hago en un [diagnóstico de fiabilidad de IA](/es/work-with-me/).
