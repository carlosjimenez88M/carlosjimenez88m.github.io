---
title: "Métodos y correcciones"
description: "Criterios de evidencia, limitaciones y un registro fechado de correcciones de The Probability Engine."
layout: "page"
hideMeta: true
ShowToc: false
---

Esta publicación reúne interpretación y experimentos. Una lectura musical es un argumento que hay que sostener; el puntaje de un modelo es una medición cuyo significado hay que comprobar. Esta página deja registro de cómo leer la evidencia y de dónde han cambiado las afirmaciones publicadas.

## Cómo leer la evidencia

- **Resultado medido:** identifica el corpus, la configuración, la comparación y la salida guardada. Repetir las corridas de un modelo no crea nuevos álbumes ni preguntas independientes.
- **Juicio de un modelo:** un modelo juez aporta otra valoración que también puede equivocarse. Coincidir con él no es validación humana.
- **Interpretación:** una explicación sobre la narrativa, la emoción o la intención debe poder distinguirse de la representación numérica con la que se exploró.
- **Alcance:** un análisis basado en letras no observa la armonía, el timbre, la interpretación ni lo que ocurre en la mente de quien escucha. Un corpus pequeño y seleccionado no puede establecer una limitación universal de una arquitectura.
- **Reproducción:** revisar un resultado guardado, recalcular sus agregados y volver a ejecutar el modelo son acciones distintas. Las instrucciones de cada experimento indican cuál es posible y cuándo hay costos de API.

El [índice de experimentos](/es/experiments/) enlaza los materiales disponibles y el estado actual de la evidencia. Cuando una afirmación numérica no se puede conciliar con sus artefactos, debe quedar sin resolver en lugar de presentarse como resultado.

## 22 de diciembre de 2026: arquitectura de IA, entrenamiento e inferencia

El [artículo](/es/post/2026-04-05-ai-architecture-training-inference/) presentaba como hechos las cifras de la migración de Midjourney a TPU y decía que el caso «zanjó el debate». Esas cifras vienen de reportes de prensa, atribuidos primero a The Information, y ni Midjourney ni Google las han confirmado. El artículo ahora las atribuye como reportadas y retira los detalles que no se pudieron rastrear hasta una fuente primaria: una recuperación de la inversión en 11 días, cero tiempo de inactividad, una mejora de 4,7× en precio-rendimiento y una reducción de energía del 67 %. La afirmación sobre el precio de alquiler de las H100 ahora cita sus fuentes y señala el repunte parcial de las tarifas a finales de 2025 y comienzos de 2026. Los montos en dólares de esa página ya no se muestran como fórmulas matemáticas.

## 5 de octubre de 2026: una explicación estadística de la suerte

El [primer ensayo, ampliado](/es/post/statistical-luck-reference/), nombra el problema de la clase de referencia, distingue la fragilidad modal de la rareza probabilística y ubica el desacuerdo entre las explicaciones de la suerte basadas en la modalidad y las basadas en el control. Añade un reanálisis descriptivo de la tabla pública de admisiones de Berkeley: cambiar la composición declarada de los departamentos cambia la comparación de −14,16 a +4,26 puntos porcentuales (mujeres menos hombres). Es un cambio de estimando, no una estimación causal de la discriminación ni de la suerte.

La serie ahora especifica el diseño de lotes repetidos que hace falta para estimar la heterogeneidad del entorno, y distingue la fiabilidad en la población de la atribución del logro de una persona. Los ensayos posteriores añaden las interpretaciones de pass@k con un conjunto finito y con intentos nuevos, la exposición a los benchmarks y la selección adaptativa, y una propuesta de evaluación factorial de políticas de agentes con una repetición válida del entorno. El protocolo de agentes propuesto no se ha ejecutado; no se afirma ningún resultado con modelos alojados ni validación humana.

El paquete del estudio contiene el alcance de la lectura de fuentes, las doce filas agregadas públicas, los cálculos exactos y el registro actualizado de la revisión crítica. Las URL públicas ya no llevan la fecha como prefijo; las originales redirigen a los mismos ensayos. El primer boletín se envió antes de esta ampliación. Su edición archivada en línea se puede corregir; los mensajes ya entregados a los suscriptores conservan su contenido original. No se envió un segundo correo por esta revisión.

## 27 de septiembre de 2026: ventanas de atención

El [artículo revisado](/es/post/2026-02-10-attention-windows-beatles-floyd/) (ahora titulado «El umbral pone el número») reemplaza la afirmación del título sobre la carga cognitiva por una pregunta sobre la similitud de embeddings. Retira las afirmaciones de imposibilidad estructural, de falla universal de los embeddings y de efectos en sistemas comerciales de recomendación, que no se probaron.

El artículo anterior reconocía que un borrador previo contenía cifras inventadas y afirmaba que se habían reemplazado. Ese reconocimiento se conserva aquí y en el artículo; esta revisión no reconstruye de forma independiente la historia de ese borrador.

Una inspección directa del archivo existente `attention_windows_results.csv` encontró medias de aproximadamente 0,412 en 403 filas de The Beatles y 0,053 en 208 filas de Pink Floyd. El titular anterior reportaba 0,57 y 0,25. La exportación no tiene suficientes metadatos de la corrida para atribuir esa diferencia a un umbral o una versión en particular. Por eso la inferencia principal anterior queda retirada hasta conciliar las cifras. Esta inspección del archivo no es un experimento nuevo con embeddings ni una réplica científica.

El artículo revisado enlaza un resumen con el SHA-256 del archivo inspeccionado y el cálculo. Siguen pendientes las corridas de los modelos, la evaluación humana y un análisis inferencial conciliado.

## 27 de septiembre de 2026: Aquamosh

El [artículo revisado](/es/post/2026-05-20-aquamosh-quadrilingual-anatomy/) limita la afirmación a asociaciones en el álbum y las configuraciones estudiadas. Conserva las tasas descriptivas de ruptura de las exportaciones existentes e identifica al juez de la comparación como GPT-4o-mini, no como una referencia equivalente a un ser humano.

La revisión retira las afirmaciones de que los resultados refutan la hipótesis distribucional, establecen una imposibilidad arquitectónica o cuantifican fallas en Spotify, en moderación o en sistemas de soporte. Esos sistemas no se probaron. Las correlaciones no significativas de la extensión de audio ya no se interpretan como prueba de independencia ni de la intención de los productores.

Las tablas agregadas se cotejaron con los archivos existentes y se empaquetaron con hashes para que se puedan revisar. No se volvieron a ejecutar los embeddings ni las llamadas al juez, y no se recogieron nuevas valoraciones humanas. Los análisis extensos anteriores permanecen en el historial del repositorio; son registros históricos, no la interpretación actual.

## Sugiere una corrección

[Envía una corrección por correo](mailto:danieljimenez88m@gmail.com?subject=Research%20correction) con el artículo, la afirmación o la figura, y la evidencia que quieres que examine. Distingue, por favor, una falla de reproducción de una interpretación distinta; ambas pueden ser útiles, pero requieren comprobaciones diferentes.
