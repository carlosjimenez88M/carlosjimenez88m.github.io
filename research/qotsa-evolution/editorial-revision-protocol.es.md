# Revisión: explicar cambios entre álbumes

Esta revisión se formula después de la ejecución del catálogo y de leer la primera versión del artículo. Es una exploración adicional del mismo corpus, no una evaluación reservada ni una hipótesis prerregistrada. No modifica las letras, vectores o respuestas originales y no requiere nuevas llamadas API.

## Pregunta y unidades

¿Qué cambia entre las ocho publicaciones en la presencia de asuntos y en la relación que una voz establece con ellos? Se distinguen tres unidades: una canción para los recuentos; un álbum para su composición temática; y un par de pasajes para justificar una diferencia de postura. Una diferencia entre dos canciones no se eleva automáticamente a descripción del álbum.

La idea de maduración se somete a tres preguntas, sin sumarlas en una puntuación: si se reconocen límites de la acción, si se consideran consecuencias y si se revisa el valor atribuido a algo. La existencia de esos mecanismos en fechas tempranas y los contraejemplos posteriores son parte del examen.

## Comparaciones

Se examinan las siete transiciones adyacentes. Las nueve categorías de la rúbrica y los rasgos se cuentan por lector con denominadores válidos; se preservan los desacuerdos. Una variación de 7–11 puntos puede corresponder a una sola letra, dada la extensión de los discos.

Para buscar ejemplos con el embedding, `album_bridges.py` ordena todos los pares entre cada dos álbumes vecinos. Calcula rangos en ambos sentidos y promedia sus inversos entre small, large y E5 a 1.024 dimensiones. No promedia vectores ni cosenos de familias diferentes. El primer par de cada transición se lee también cuando muestra continuidad y no evolución. Los ejemplos alternativos se identifican como selección interpretativa adicional.

## Criterio de interpretación

Cada comparación debe establecer qué comparten los pasajes y qué cambia exactamente: quién habla o se dirige a quién, qué desea, qué afirma, qué promete, qué conoce, qué rechaza y qué resultado está acreditado. Se distinguen una declaración, un deseo, una condición y un acontecimiento relatado. No se atribuye una misma identidad narrativa a textos distintos.

La contralectura es obligatoria: debe explicar una ambigüedad real del pasaje, no ser una fórmula de cautela. Una observación cuenta como continuidad si la relación persiste, aunque el vocabulario cambie. Si el análisis no permite decidir entre dos interpretaciones, la figura debe conservar esa alternativa.

## Visualización

Los recuentos y los esquemas interpretativos tienen diseños y leyendas diferentes. Los primeros muestran lector, denominador y publicación observada; los segundos muestran paráfrasis e IDs de fuente. Se evitan flujos ficticios de canciones entre discos, valores anuales interpolados y ejes geométricos llamados madurez. La documentación de métodos se conserva en una lectura separada para que la investigación musical organice el artículo.

## Antecedentes consultados para esta revisión

- [Hühn: Event and Eventfulness](https://www-archiv.fdm.uni-hamburg.de/lhn/node/39.html): distinguir cambio representado y relevancia interpretada.
- [Alberhasky y Durkee, 2024](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0303188): estructura léxica narrativa en letras; no equivale a demostrar un giro en una canción particular.
- [SemEval 2026, definición de similitud narrativa](https://narrative-similarity-task.github.io/): separar asunto, curso de acción y resultado. La tarea usa resúmenes narrativos; no se trasladan sus métricas a este corpus de letras.
- [COGNAC, SemEval 2026](https://aclanthology.org/2026.semeval-1.290/): comparación por componentes y examen de desacuerdos. Este estudio no implementa ni evalúa su sistema.
