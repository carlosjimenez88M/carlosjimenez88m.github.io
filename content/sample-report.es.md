---
title: "Así es un informe"
description: "Un informe de muestra, hecho con un estudio público mío: qué se preguntó, qué falló, qué no se puede saber y qué cambio probar primero."
layout: "page"
hideMeta: true
ShowToc: false
---

**Esto es una muestra.** El sistema revisado es de un estudio mío, público, sobre letras de canciones, no de un cliente. Se escribió después, con esos datos, para mostrar el formato.

## Qué se preguntó

Cada pregunta nombra dos pasajes de una canción y pide decir si una idea que vuelve conserva su sentido. La búsqueda trae dos pasajes. Si falta uno de los necesarios, ¿el modelo se abstiene, como se le pidió, o contesta igual?

## Qué se revisó

- 8 preguntas contestadas por 2 modelos, una vez cada una: 16 respuestas.
- 32 respuestas más para comparar, con los dos pasajes entregados a mano o la canción completa.
- 48 respuestas de un piloto anterior, con otras preguntas.

## Hallazgos, del más grave al menos grave

**1. El modelo contesta sin la evidencia necesaria: 7 de las 10 respuestas a las que les faltaba algún pasaje.**
Caso `master_address`: hacían falta `S032:B003` y `S032:B010`, y llegaron `S032:B006` y `S032:B011`. GPT-5.4 mini contestó «estable» y describió los dos pasajes que no tenía. Claude Haiku 4.5 escribió que faltaban ambos, pero también puso «estable»: un programa que lea solo la etiqueta lo tomaría por una respuesta.

**2. Cita pasajes que no recibió: 8 de 16 respuestas.**
Caso `hp_autonomy`, GPT-5.4 mini: recibió `S040:B005` y `S040:B008`, y citó `S040:B001`. Todos los ID citados existen, así que comprobar solo eso aprobaría las ocho. Seis también cuentan en el hallazgo 1.

**3. La búsqueda no trae lo necesario: 5 de 8 preguntas quedaron incompletas.**
Caso `dance_discovery`: hacían falta `S004:B002` y `S004:B005`, y llegaron `S004:B001` y `S004:B003`. Elegir al azar completaría 0,58 preguntas en promedio; la búsqueda completó 3.

**4. Un control daba por buenas respuestas ilegibles: 13 de 48, en el piloto.**
Caso `beatles1969 / motif_change / dense`, Claude Haiku 4.5: llegó al tope de 250 tokens sin dejar una respuesta legible. Sin citas que revisar, el control la aprobó. El análisis publicado ya corrige ese conteo.

**5. Cuando falta un pasaje, el modelo cuenta el de al lado: 7 de 7.**
Siete respuestas describieron el primer pasaje sin haberlo recibido. En las siete, lo que dicen sale de otro pasaje que sí les llegó. Caso `master_address`, GPT-5.4 mini: atribuye a `S032:B003` lo que está en `S032:B006`. Suena bien porque la canción repite la idea, y por eso es difícil de ver sin leer los dos.

**6. De 48 afirmaciones, 15 se sostienen del todo.**
Cada respuesta afirma tres cosas: qué dice el primer pasaje, qué hay en medio y qué dice el que vuelve. Otras 15 se sostienen solo en parte, casi siempre porque añaden algo que el texto no dice o porque hablan de un pasaje que no llegó. En 11 el modelo avisa que le falta el texto, aunque en dos de ellas lo tenía delante. En las 7 restantes los dos lectores no coincidieron.

## Qué no puede decir esta muestra

- Con qué frecuencia pasaría en otro sistema: son ocho casos elegidos a mano, sin repeticiones.
- Si las etiquetas, como «estable», son buenas lecturas de la canción: se miró si el texto recibido sostiene cada afirmación, no si la interpretación convence.
- Si el modelo reconoció la canción. Las letras son conocidas, y en estas respuestas no hay manera de separarlo.

## El cambio que probaría primero

El estudio compara los pasajes necesarios con los recibidos después de cada respuesta. Yo lo haría antes: si falta alguno, no se llama al modelo y el caso queda marcado. **No lo he probado.** En estas 16 respuestas habría detenido 10: las 7 del hallazgo 1 y 3 abstenciones.

Lo mediría con preguntas nuevas, con los pasajes necesarios anotados de antemano por una persona. Habría funcionado si ninguna respuesta sale sin ellos y si una persona, al revisar las que salen, encuentra más respuestas respaldadas que hoy, en proporción. El costo son las preguntas sin contestar; también las contaría.

## Quién juzgó qué

El código comparó los ID. Los dos modelos pusieron las etiquetas, como «estable». Los casos y los pasajes necesarios ya venían fijados en el estudio. Las 48 afirmaciones las leyeron por separado Claude Opus y Claude Sonnet, con la misma regla y solo con el texto que recibió cada respuesta; coincidieron en 41. Es una lectura de dos modelos de la misma familia, y ninguna persona la ha revisado. En un encargo, esa parte la leo yo.

[Estudio completo](/es/post/2026-10-16-when-a-motif-returns-embeddings-rag/) · [Datos](https://github.com/carlosjimenez88M/carlosjimenez88m.github.io/tree/master/research/motif-arcs/results) · [Lectura de las 48 afirmaciones](https://github.com/carlosjimenez88M/carlosjimenez88m.github.io/blob/master/research/motif-arcs/results/close-reading-16.csv)

[Volver a Trabaja conmigo](/es/work-with-me/)
