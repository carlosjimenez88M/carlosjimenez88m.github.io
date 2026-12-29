# Cuánto cambia la dirección al reformular la pregunta

Análisis descriptivo posterior de las seis comparaciones fijadas y de las cinco representaciones. No se seleccionan únicamente las naves o Fortress. Se comparan los vectores normalizados de contraste `B−A` de las redacciones I y II dentro de un mismo encoder. No se comparan coordenadas de encoders distintos.

## Coseno entre direcciones

| Caso | small | large | E5 | TF–IDF unigramas | TF–IDF uni/bigramas |
| --- | ---: | ---: | ---: | ---: | ---: |
| Un-Reborn Again | 0,402 | 0,308 | 0,529 | 0,127 | 0,064 |
| I Sat by the Ocean | 0,317 | 0,208 | 0,529 | -0,034 | -0,059 |
| Fortress | 0,656 | 0,643 | 0,668 | 0,326 | 0,226 |
| Feel Good Hit of the Summer | 0,420 | 0,366 | 0,559 | 0,255 | 0,165 |
| Sick, Sick, Sick | 0,417 | 0,455 | 0,585 | 0,307 | 0,260 |
| Villains of Circumstance | 0,340 | 0,373 | 0,467 | -0,020 | -0,024 |

## Ángulo entre direcciones, en grados

| Caso | small | large | E5 | TF–IDF unigramas | TF–IDF uni/bigramas |
| --- | ---: | ---: | ---: | ---: | ---: |
| Un-Reborn Again | 66,3 | 72,0 | 58,0 | 82,7 | 86,3 |
| I Sat by the Ocean | 71,5 | 78,0 | 58,0 | 92,0 | 93,4 |
| Fortress | 49,0 | 49,9 | 48,1 | 71,0 | 76,9 |
| Feel Good Hit of the Summer | 65,2 | 68,5 | 56,0 | 75,2 | 80,5 |
| Sick, Sick, Sick | 65,3 | 62,9 | 54,2 | 72,1 | 75,0 |
| Villains of Circumstance | 70,1 | 68,1 | 62,1 | 91,1 | 91,4 |

## Lectura admisible

Las direcciones densas conservan orientación positiva entre sí, con cosenos entre 0,208 y 0,668. Fortress muestra la mayor alineación entre las dos formulaciones en los tres encoders densos; las naves quedan cerca del extremo de menor alineación en small y large. No es apropiado convertir ese orden en una clasificación de dificultad o calidad literaria: los seis contrastes tienen contenido y alcance distintos.

En las referencias léxicas, las dos formulaciones de naves y de compromiso tienen direcciones casi ortogonales y ligeramente opuestas. Esto describe cómo cambian los términos en aquellas representaciones; no convierte una descripción en contradicción de la otra. Una dirección de contraste compara dos diferencias, no solo la similitud de dos frases.

El resultado importante para el artículo es metodológico: dos preguntas destinadas a expresar una diferencia próxima no tienen por qué definir el mismo eje vectorial. La coincidencia de signo en las ventanas es una sensibilidad favorable a esa variación de formulación; no es una réplica independiente ni acredita un eje narrativo universal. Las direcciones fueron elegidas mediante descripciones externas al encoder.

La segunda redacción no es una traducción matemática de la primera ni una especificación final completamente ciega: sus alcances se reconciliaron antes de ejecutar. El ángulo mide geometría; no mide la equivalencia de significado de las descripciones, su fiabilidad o cuánto entiende el modelo. No deben proponerse umbrales como 0,5=fiable ni calcular porcentajes de acierto a partir de estos treinta ángulos.

Para una figura, mostrar toda la matriz con escala de coseno de −1 a +1 y separar referencias léxicas de encoders densos; si se limita a tres encoders en el cuerpo, dejar las cinco columnas en métodos. Acompañar cualquier ejemplo de naves con la matriz completa para evitar seleccionar únicamente el ángulo más llamativo.

## Comprobación de la figura pedagógica

Revisada `specialist-measurement-walkthrough.svg` y su script. Los seis puntos coinciden con las coordenadas de CP02/large/redacción I; los márgenes y cosenos mostrados corresponden a los resultados guardados. El eje vertical normalizado es proporcional a B−A por un factor positivo fijo en esta base, por lo que su signo ordena correctamente la preferencia entre perfiles. La flecha 1→3→6 cambia la entrada, no reconstruye una trayectoria temporal.

Texto recomendado bajo la figura: «Para cada tamaño, el retorno tiene un margen B−A mayor que el primer anclaje. Con tres y seis líneas ese margen sigue siendo negativo: A conserva la mayor afinidad». Esto evita confundir cercanía entre ventanas, afinidad B aislada y preferencia relativa.

La figura muestra una proyección exacta para las dos afinidades, pero no preserva todas las distancias entre ventanas ni representa dimensiones internas nombradas por el modelo. El residuo fuera del plano no puede llamarse ruido, pérdida de significado o varianza semántica no explicada.
