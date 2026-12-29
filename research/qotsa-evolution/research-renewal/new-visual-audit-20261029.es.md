# Auditoría visual nueva: evolución de los subtemas por álbum

Esta lectura se hizo sobre el artículo y los datos guardados, sin consultar las revisiones independientes anteriores. No se hicieron llamadas API ni se cambiaron las anotaciones originales.

## Problema de comprensión

El artículo muestra con detalle unas relaciones locales, pero el lector que llegó preguntando por ocho álbumes puede confundir los casos elegidos del atlas con un panorama del catálogo. Los mapas narrativos permiten explicar operaciones, pero no muestran cuántas letras de cada disco recibieron cada categoría ni cuánto dependen esos recuentos del lector automático. El censo completo ya existía y estaba relegado a métodos.

La figura nueva permite volver del caso al conjunto sin fingir que las anotaciones son descubrimientos del embedding. Tiene seis paneles con los mismos ocho discos y el mismo eje porcentual. Las filas son publicaciones observadas; no se dibujan trayectorias continuas por años en los que no hay disco.

## Convenciones y procedencia

- Entrada: `results/subtopic-analysis.json`, 88 letras, dos lectores, seis subtemas. Se verifica que cada P+U+A=N, y que intersección ≤ presente de cada lector ≤ unión.
- Gris: proporción de canciones marcadas presentes por ambos hasta proporción marcada por al menos uno. No es intervalo de confianza, probabilidad de verdad ni error de muestreo. No incluye ambiguos como presentes.
- Círculo azul: OpenAI mini; cuadrado naranja: Claude Haiku. Se separan verticalmente para que un porcentaje coincidente siga mostrando ambos símbolos.
- Cifra: canciones en intersección–unión / N del álbum. La igualdad de porcentajes no implica coincidencia de las mismas canciones.
- Instrumentales excluidos del denominador lírico. Una canción cambia el porcentaje entre 7,1 y 11,1 puntos, por lo que se conservan los N.
- Se rotula que son marcas de los modelos previas a la auditoría semántica; su consenso puede conservar errores compartidos. Las categorías proceden de la rúbrica exploratoria, no de BERTopic ni del encoder.

## Cifras que ayudan al artículo

1. **Amparo y protección (ST02):** ambos lectores marcan 4/9 canciones en 2017 y 1/10 en 2023. La unión pasa de 6/9 a 1/10. Esto describe un cambio en las detecciones bajo la regla; no demuestra que la banda se haya vuelto menos cuidadosa ni que el cuidado nazca en 2017. River in the Road ya proporciona un antecedente en 2007.
2. **Credibilidad, secreto y promesa (ST04):** coincidencias en 2/10 en 1998, 8/11 en 2007, 8/10 en 2013 y 7/10 en 2023. La categoría mantiene presencia alta en varios discos posteriores, sin un ascenso monótono. La evidencia de caso debe separar guardar un secreto, pedir una mentira y retirar confianza: no son la misma postura.
3. **Rastros (ST03):** en 2023 mini detecta 1/10 y Haiku 7/10; intersección–unión es 1–7/10. El censo no resuelve un aumento histórico aunque Emotion Sickness ofrezca un caso específico sobre el perfume. En 2013 la discrepancia es 3/10 frente a 8/10 y la banda 2–9/10. Un gráfico que promediara los lectores ocultaría precisamente la dificultad de definir y reconocer una huella.
4. **Retención (ST01):** ambos coinciden en 7/9 canciones de 2017, frente a 3/10 de 2023; la unión en este último es 7/10. No se debe describir 2017 como un estadio de cuidado que hubiese reemplazado la posesión. De hecho las cuatro canciones marcadas por ambos como amparo en 2017 también reciben por ambos ST01: Fortress, Head Like a Haunted House, Hideaway y Villains of Circumstance. Este solapamiento de etiquetas es diagnóstico para lectura, no prueba validada de que todas contengan coerción.
5. **Intervención interna (ST06):** el aumento automático de mini 3/9→6/10 y Haiku 6/9→9/10 no resistió la auditoría de apoyo. Esta encontró tres casos claros por disco; incluir todas las fronteras da 5/9 y 6/10. La figura mantiene los resultados originales y añade una advertencia dentro del panel. No sustituye cifras por una recodificación silenciosa.

## Redacción sugerida para integrar

> Al devolver los casos al catálogo aparece una diferencia que el relato de maduración tiende a borrar. En 2017, los dos lectores detectan amparo en cuatro de nueve letras; en 2023, en una de diez. Pero la retención también reúne a ambos en siete de nueve letras de 2017. Ese disco no representa una sustitución simple de posesión por cuidado. Las relaciones pueden coexistir, y sus condiciones deben leerse en cada pasaje. En cambio, la pregunta por la credibilidad conserva un núcleo amplio en 2007, 2013 y 2023. Cambiar de asunto y cambiar la manera de tramitarlo son procesos distintos.

Esta formulación debe mantener visible que los recuentos son juicios de modelos. No hay validación de todo el censo; el acuerdo no basta para certificar la relación textual. El contraste de ST06 es especialmente útil para mostrar por qué una curva atractiva se retiró después de revisar sus apoyos.

## Entregables y comprobación

- Script: `research-renewal/new_visuals_20261029.py`.
- Figuras: `specialist_figures/revision-subtopics-by-album.svg` y versión `-mobile.svg`.
- Manifiesto: `research-renewal/new-visual-manifest-20261029.json`, con hashes de las dos fuentes y controles de texto.
- QA: `/private/tmp/qotsa-revision-20261029-qa/`, PNG completo y cortes móviles de 400 píxeles.
- Ejecutado con `.research-cache/fear-lyrics/.venv/bin/python research/qotsa-evolution/research-renewal/new_visuals_20261029.py`. Dos figuras, 140 textos por figura, cero desbordamientos detectados. Inspección visual de escritorio y corte móvil realizada. No se alteraron post ni métodos.

## Segunda revisión: alcance de las etiquetas del atlas

La revisión independiente detectó un problema real de alcance: «Desarrollo no establecido» podía leerse como juicio sobre toda la canción, cuando la categoría congelada se refiere únicamente al resultado del foco elegido. Se corrigió **solo `temporal_atlas()`** de `renewal_figures.py` mediante rótulos editoriales específicos:

- Go With the Flow: «Valor deseado; resultado abierto».
- Suture Up Your Future: «Descarte de la foto pendiente».
- Emotion Sickness: «Eliminación del perfume pendiente».

Las categorías y el JSON del atlas se conservan sin alteración: SHA-256 `d53510d41ce903257ead57b497b836e60a381e7583026363968455dbfa5d5361`. El pie ahora describe tarjetas y focos de contraste; explicita que una operación pendiente no niega cambios afirmados en otros niveles de la letra. No se atribuyen conexiones gráficas inexistentes.

Se regeneraron únicamente `renewal-temporal-atlas.svg` y `renewal-temporal-atlas-mobile.svg`; sus registros individuales en captions/manifest se actualizaron, preservando los de todas las demás figuras. QA en `/private/tmp/qotsa-revision-20261029-qa/atlas/`: 91 y 83 objetos de texto comprobados, respectivamente, cero desbordamientos. Se inspeccionaron el tramo de álbumes posteriores de escritorio y el final de la variante móvil a 400 píxeles. Las tres etiquetas son específicas y legibles.
