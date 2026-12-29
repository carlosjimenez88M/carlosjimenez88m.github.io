---
author: Carlos Daniel Jiménez
date: 2026-11-03T00:00:00-06:00
lastmod: 2026-12-29
title: "Más dimensiones, el mismo punto ciego: lo que los embeddings no ven en 25 años de Queens of the Stone Age"
description: "Ocho variantes de embeddings detectan cuándo una letra deja de repetirse. Ninguna detecta la relación entre pasajes que construye un argumento: quién le hace qué a quién, en qué orden y con qué condición. Añadir dimensiones no lo arregla. Queens of the Stone Age es el banco de pruebas."
categories: ["Engineering", "Music Analysis"]
tags: ["embeddings", "RAG", "evaluation", "lyrics", "narrative", "PCA", "OpenAI"]
draft: false
images: ["/img/social/qotsa-loop-to-arc.png"]
socialImageAlt: "Más dimensiones, el mismo punto ciego: lo que los embeddings no ven en 25 años de Queens of the Stone Age."
readerGuide:
  summary: "Los embeddings captan de qué trata un texto y si repite material. Pierden la relación entre pasajes: quién actúa sobre quién, en qué orden y con qué condición. Aumentar la dimensión no ayudó en ninguna de las cuatro medidas en las que comparé tamaños. El caso de estudio son 88 letras de Queens of the Stone Age, leídas por dos lectores LLM y seis representaciones del texto."
  scope: "Ocho discos de estudio (1998–2023), 88 letras, 513 estrofas. Dos lectores automáticos (gpt-5.4-mini, claude-haiku-4-5), seis representaciones del texto, los modelos de embeddings de OpenAI con cuatro dimensiones cada uno y lecturas cercanas de canciones seleccionadas. Exploratorio; solo letras, sin audio; todavía sin anotación humana."
  resources:
    - label: "Arcos por disco, mecanismos y controles (JSON)"
      url: "/research/qotsa-evolution/arc-development.json"
    - label: "Trayectorias de estrofas, PCA y comparación de embeddings (JSON)"
      url: "/research/qotsa-evolution/arc-trajectories.json"
    - label: "Series temporales de temas y subtemas (JSON)"
      url: "/research/qotsa-evolution/topics-timeline.json"
---

> **En resumen, ordenado por cuánto confío en cada hallazgo**
> - **Sólido:** todos los embeddings que probé (6 representaciones, 8 variantes de dimensión de OpenAI) detectan que las letras tardías dejan de volver a estrofas anteriores. Eso es, sobre todo, el estribillo que desaparece.
> - **Sólido, y negativo:** sí ven que las letras se alejan de su comienzo, pero lo ven en todas las épocas, y ninguno distingue las canciones en que los lectores ven un argumento. En esas medidas, 256 dimensiones ven lo mismo que 3.072.
> - **Pista fuerte:** los temas de la banda apenas se mueven en 25 años; lo que se mueve es cómo los trata. Las canciones con arco pasan de 2 de 34 a 11 de 29.
> - **Exploratorio:** de los doce arcos en cuyo asunto coinciden los dos lectores, sumando todos los periodos, la mitad están abiertos: ofertas y promesas que la letra nunca resuelve.

Los embeddings son buenos para decirte de qué trata un texto. También son buenos para notar cuándo un texto se repite. Lo que pierden es la relación entre dos pasajes: quién le hace qué a quién, en qué orden y con qué condición. Darle más dimensiones al vector no le ayudó a encontrar las canciones que dependen de esa relación.

No me propuse demostrar eso. Me propuse responder una pregunta de música. Escuchando a Queens of the Stone Age de corrido, tuve la impresión de que sus canciones pasan de girar a avanzar. «Feel Good Hit of the Summer» (2000) es una lista de sustancias que da vueltas como un riff, sin un antes ni un después. En «Fortress» (2017), una imagen cambia de dueño: primero la fortaleza es la defensa del otro; después la voz ofrece la suya, por si aquella cae. La canción deja de describir un estado y empieza a proponer un trato.

Comprobar esa impresión en **88 letras de ocho discos de estudio** terminó siendo una prueba de las herramientas. La parte sobre las herramientas es la que importa si construyes sistemas de recuperación o memoria para agentes.

## Los instrumentos

Usé tres, cada uno con su propio punto ciego.

**Dos lectores automáticos.** `gpt-5.4-mini` y `claude-haiku-4-5` (Mini y Haiku) leyeron cada letra sin título, artista ni año. Asignaron **temas** amplios con una rúbrica fijada de antemano y después seis **subtemas** más finos, definidos tras explorar el corpus, cada uno con un **mecanismo** y un **desarrollo**: se mantiene, se intenta, cambia o se revalora.

Los lectores discrepan a menudo: sobre si una canción «tiene arco», κ = 0,34. (κ mide el acuerdo más allá del azar: 0 es azar, 1 es perfecto.) Los muestro por separado y solo acepto un cambio cuando ambos se mueven en la misma dirección.

**Seis representaciones vectoriales** de cada estrofa: los dos modelos de embeddings más recientes de OpenAI, `text-embedding-3-small` y `-large`; tres modelos abiertos que corrí en local (E5 large, E5 small, MiniLM); y una referencia puramente léxica, TF–IDF. Si una pauta aparece en las seis, no depende de un modelo concreto. Si aparece también en TF–IDF, probablemente sea cuestión de palabras más que de sentido.

**La lectura cercana** de unas pocas canciones. Todo es exploratorio: elegí los periodos (1998–2002, 2005–2007, 2013–2023) después de ver la serie. Los límites están en una tabla cerca del final.

## Lo que ven los vectores: el bucle desaparece

{{< figure class="wide" link="/img/qotsa-evolution/es/form-by-album.svg" src="/img/qotsa-evolution/es/form-by-album.svg" alt="Palabras por letra y fracción de líneas repetidas en cada disco; la mediana de palabras sube y la repetición baja, con un repunte en Villains" caption="Cada punto es una letra. La mediana de palabras sube de 132 en el debut a 243 en Villains; la repetición baja de 0,36 a 0,17, con un repunte en 2017." >}}

En los tres primeros discos, más de un tercio de las líneas cantadas repite otra línea. Es la herencia del desert rock: la voz es un instrumento rítmico más y el estribillo es un mantra. Desde *Lullabies to Paralyze*, la repetición baja y los versos cargan con la exposición. *Villains*, hecho con el productor Mark Ronson y construido sobre el groove, recupera la repetición mientras sus letras son las más largas: la música recupera el bucle y las palabras siguen argumentando.

{{< figure class="wide" link="/img/qotsa-evolution/es/novelty-profile.svg" src="/img/qotsa-evolution/es/novelty-profile.svg" alt="Seis paneles, uno por representación, muestran que la novedad de las estrofas baja a lo largo de la canción; en los discos tempranos es donde más cae en el último cuarto" caption="Novedad: cuánto se aleja cada estrofa de la más parecida de las anteriores. Un valor bajo significa que la estrofa vuelve sobre algo ya cantado." >}}

Contar líneas es una medida tosca, así que les pregunté a los vectores. La **novedad** de una estrofa es su distancia a la estrofa anterior más parecida de la misma canción; poca novedad significa que vuelve a algo ya cantado. La novedad baja a medida que avanza cualquier canción. En los discos de 1998–2002 cae mucho más en el último cuarto: el final vuelve a lo ya dicho y **el bucle se cierra**. En los discos tardíos, las estrofas finales siguen trayendo algo nuevo.

Las seis representaciones coinciden, canción por canción (correlaciones de 0,77 a 0,97), TF–IDF incluida. Es el resultado más sólido del estudio, y es modesto: lo que miden los vectores es, sobre todo, **el abandono del estribillo**.

## Lo que se les escapa a los vectores: la dirección

Si las canciones tardías dejan de volver, ¿van hacia algún lado? Tracé el recorrido de cada letra por sus estrofas y medí su **deriva**: si las estrofas se alejan más entre sí cuanto más separadas están en la canción. Comparé cada canción con versiones barajadas de sí misma. Una canción con dirección debería alejarse de su comienzo más que sus copias barajadas.

{{< figure class="wide" link="/img/qotsa-evolution/es/trajectory-pca.svg" src="/img/qotsa-evolution/es/trajectory-pca.svg" alt="Recorridos de estrofas en un plano PCA para tres periodos, todos desde el origen, con seis canciones destacadas" caption="E5 large. Todas las trayectorias parten del origen (punto vacío) y terminan en el punto lleno. El plano retiene solo el 8 % de la variación: es una vista, no la medida." >}}

| Medida | Qué pregunta | Cambio de 1998–2002 a 2013–2023 |
| --- | --- | --- |
| Novedad | ¿Cada estrofa trae material nuevo? | Sube en las 6 representaciones |
| Recurrencia | ¿Una estrofa vuelve a otra anterior? | Baja en 5 de 6 |
| Deriva | ¿La canción se aleja de forma sostenida de su comienzo? | No cambia en ninguna (p entre 0,07 y 0,78) |
| Canciones donde ambos lectores ven un arco | ¿Tienen más deriva que el resto? | No, en ninguna dirección consistente |

Los valores p salen de pruebas de permutación: se barajan miles de veces las etiquetas de periodo y se cuenta con qué frecuencia el azar por sí solo produce una diferencia tan grande como la real.

La tabla me sorprendió. La deriva no aumenta con los años porque **siempre estuvo ahí**. En todas las épocas, entre dos tercios y nueve de cada diez letras se alejan de su comienzo más de lo que lo harían por azar. Lo que desaparece es el regreso.

El plano de PCA lo deja ver. «Feel Good Hit of the Summer» termina casi donde empezó: el bucle en estado puro. Pero «Regular John», que abre el primer disco, se aleja casi tanto como «Fortress» o «I Sat by the Ocean». Todas zigzaguean. Para un vector, alejarse no es lo mismo que argumentar.

## Más dimensiones, el mismo punto ciego

Quedaba una sospecha: quizá 1.024 números sean pocos para conservar la relación entre pasajes. Así que envié las mismas 513 estrofas a los dos modelos de embeddings más recientes de OpenAI a dimensión completa (1.536 en small, 3.072 en large) y después recorté los vectores a 512 y 256. Costó un tercio de centavo.

{{< figure class="wide" link="/img/qotsa-evolution/es/openai-dimensions.svg" src="/img/qotsa-evolution/es/openai-dimensions.svg" alt="Diagrama de puntos con las diferencias de novedad, recurrencia y deriva para text-embedding-3-small y -large a 256, 512, 1024 y la dimensión nativa" caption="Cada fila es un modelo a una dimensión. Punto lleno: diferencia con p < 0,05. Punto vacío: sin diferencia detectable." >}}

La respuesta es clara. En las ocho variantes, la novedad sube, la recurrencia baja y la deriva no cambia. Ninguna variante separa las canciones en que los lectores ven un arco (p entre 0,38 y 0,91). Con 256 dimensiones, el modelo grande ordena las canciones por novedad casi exactamente igual que con 3.072 (ρ = 0,95, una correlación de rangos).

Para estas cuatro medidas, la dimensión no es el cuello de botella. No repetí en otros tamaños los controles de intercambio de papeles que describo más abajo: solo se hicieron a 1.024 dimensiones. Mi lectura es que lo que falta es una representación que registre quién le hace qué a quién, y en qué orden.

{{< figure class="wide" link="/img/qotsa-evolution/es/catalogue-pca-centroids.svg" src="/img/qotsa-evolution/es/catalogue-pca-centroids.svg" alt="Seis paneles sitúan el centro de las estrofas de cada disco en las dos primeras componentes principales del catálogo, unidos en orden de publicación" caption="Cada punto es el centro de las estrofas de un disco. Óxido, violeta y verde: periodos temprano, medio y tardío." >}}

A escala de catálogo, los discos que se publicaron con más años de diferencia quedan un poco más lejos entre sí en los cinco modelos neuronales (ρ entre 0,26 y 0,34): no es concluyente con ocho discos, y TF–IDF no lo ve. Un detalle se repite: *In Times New Roman...* (2023) es el disco más cercano a *Era Vulgaris*, *...Like Clockwork* y *Villains* en casi todas las representaciones.

## Dos canciones de cerca

La brecha se ve mejor en dos casos. En seis canciones tomé un pasaje temprano y otro tardío. Comparé cada uno con dos descripciones escritas de antemano: A, la posición inicial, y B, la transformación.

{{< figure class="wide" link="/img/qotsa-evolution/es/arc-endpoints.svg" src="/img/qotsa-evolution/es/arc-endpoints.svg" alt="Seis paneles muestran los márgenes temprano y tardío entre dos descripciones de cada canción con ventanas de una, tres y seis líneas" caption="OpenAI large. Círculo vacío: pasaje temprano. Punto lleno: pasaje tardío. A la derecha del cero: más cerca de la transformación (B)." >}}

**«Fortress».** Los dos pasajes caen a lados opuestos del cero en las dieciocho configuraciones densas. Parece una victoria. Pero TF–IDF también los separa, y los modelos de OpenAI fallaron los dos casos de control en que solo se intercambian los papeles. El vector nota que el pasaje tardío es distinto. No hay evidencia de que note quién protege a quién.

**«I Sat by the Ocean».** Dos barcos pasan en silencio. La imagen vuelve dos veces cerca del final y justo después llega la colisión. Con una línea de contexto, los tres modelos densos ven el paso de la distancia a la colisión. Con seis líneas, no lo ve ninguno. La ventana más amplia incluye también los retornos de la imagen de la distancia, y el vector los promedia con la colisión. La colisión significa algo *porque* sigue a la distancia. Ese orden es justo lo que destruye el promedio. Tampoco registra este arco ninguno de los dos lectores del catálogo: su rúbrica no tiene un lugar para una imagen que cambia de sentido.

## Lo que ven los lectores: más arcos, la mitad abiertos

{{< figure class="wide" link="/img/qotsa-evolution/es/arcs-by-album.svg" src="/img/qotsa-evolution/es/arcs-by-album.svg" alt="Porcentaje de letras con arco por disco y lector, en aumento en los discos tardíos, con una comparación por tercios de longitud de la letra" caption="Un arco es un subtema que, dentro de la canción, se intenta, cambia o se revalora en lugar de mantenerse." >}}

Donde los vectores no ven dirección, los lectores ven más arcos en los discos tardíos: ambos coinciden en un arco en 2 de 34 letras de 1998–2002 y en 11 de 29 de 2013–2023, con *Villains* en 5 de 9. Si barajo los periodos solo entre letras del mismo tercio de longitud, el aumento sigue siendo mayor de lo que daría el azar (p = 0,002 en Mini, 0,027 en Haiku). Pero los tercios son gruesos, y el aumento vive sobre todo en las letras largas: cuando la longitud y la repetición entran en un modelo como valores continuos, del aumento de Haiku no queda casi nada (su razón de odds por década pasa de 1,8 a 1,1). El arco llega con la forma que le deja espacio, y con 88 canciones no se pueden separar las dos cosas.

Una salvedad incómoda: con la primera rúbrica, fijada antes de leer, Mini reproduce el aumento (p = 0,013) y Haiku no. Trato la tendencia como una pista fuerte, no como un hecho.

{{< figure class="wide" link="/img/qotsa-evolution/es/arc-swimlane.svg" src="/img/qotsa-evolution/es/arc-swimlane.svg" alt="Matriz de subtemas por disco con las catorce letras en que ambos lectores ven un arco; señala arcos abiertos, cambios afirmados y desacuerdos sobre el tipo" caption="Círculo vacío: arco abierto (una oferta o un intento). Lleno: un cambio que la letra da por ocurrido. Medio círculo: los lectores coinciden en el subtema, pero no en el tipo de desarrollo." >}}

¿Qué clase de arco es? En doce letras los dos lectores coinciden también en el subtema, y **la mitad son arcos abiertos**: algo se ofrece, se promete o se intenta, y la letra nunca dice si ocurre. «Villains of Circumstance» promete volver, y no vuelve. Son seis letras. Otras cuatro dan un cambio por hecho, y aun así a medias: en «Emotion Sickness» la fiebre cede, pero nada dice qué la hizo ceder. En las dos restantes, «Battery Acid» y «Made to Parade», los lectores discrepan en si el cambio se intenta o ya ocurrió.

«Fortress» no está en la matriz. Haiku ve en ella tres arcos abiertos (una oferta de refugio, una promesa, un intento de retener); Mini ve las mismas posiciones, pero quietas. La canción cuyo cambio me parece más claro es la que divide a los lectores. Una oferta condicional puede leerse como una posición o como un movimiento. Eso no es un fallo; es la manera en que estas letras construyen sus arcos.

## Lo que la banda cambia y lo que conserva

{{< figure class="wide" link="/img/qotsa-evolution/es/topics-timeline.svg" src="/img/qotsa-evolution/es/topics-timeline.svg" alt="Ocho temas y seis subtemas, disco por disco, sobre un eje de años reales; las filas de los temas son casi planas mientras suben el amparo ofrecido, la credibilidad y los rastros" caption="Cada fila es una serie temporal. Verde: temas de la rúbrica fijada antes de leer. Óxido: subtemas, colgados del tema con el que más coinciden. La franja sombreada muestra el desacuerdo entre los dos lectores." >}}

Los temas apenas se mueven. **Deseo y apego** aparece en alrededor del 60 % de las letras en ambos extremos del recorrido; **poder y control** se mantiene por encima de la mitad casi todo el tiempo. Los subtemas sí se mueven, y miden lo que una letra hace con su tema:

- El **amparo ofrecido** pasa de casi no existir (4 % de media entre los lectores) al 29 %, con un pico en *Villains*.
- La **credibilidad y la promesa** pasan del 50 % al 79 %.
- Los **rastros del vínculo** pasan del 24 % al 43 %.

{{< figure class="wide" link="/img/qotsa-evolution/es/mechanism-shift.svg" src="/img/qotsa-evolution/es/mechanism-shift.svg" alt="Diagrama de mancuernas por lector que muestra cómo cambia, entre los discos tempranos y los tardíos, la proporción de mecanismos concretos dentro de credibilidad, rastros y remedio" caption="Contorno: 1998–2002. Relleno: 2013–2023." >}}

Dentro de esos subtemas, los mecanismos se desplazan:

- **La credibilidad pasa de la apariencia a la confianza.** La duda sobre qué es real cae aproximadamente a la mitad; crecen las promesas, las acusaciones y la confianza que se retira. La pregunta pasa a ser *a quién se le puede creer*.
- **Los rastros se borran** en lugar de conservarse: la fotografía de «Suture Up Your Future», el perfume de «Emotion Sickness». Esto lo ve sobre todo Haiku; Mini detecta pocos rastros.
- **El remedio fallido permanece.** De «Better Living Through Chemistry» a «Straight Jacket Fitting», intervenir sobre un estado interno no funciona o cobra un precio. (El *número* de remedios no es fiable: una revisión línea por línea de 2017 y 2023 invierte el signo de la diferencia según cómo se cuenten los casos dudosos.)

## Qué significa esto si construyes RAG o memoria para agentes

Cada punto se apoya en un resultado de los anteriores. Ninguna de las soluciones se ha probado aquí.

- **Los estribillos dominan la geometría.** La novedad de las estrofas sigue a la repetición literal (ρ de −0,59 a −0,75). Los chunks repetidos van a copar los resultados de recuperación. Elimina las secciones duplicadas antes de indexar y divide por sección, no por longitud fija.
- **Las ventanas más amplias pueden borrar el orden.** La colisión de los barcos se ve con una línea y desaparece con seis en los tres modelos densos. Guarda unidades pequeñas con su posición y trae las vecinas de forma explícita.
- **No des por hecho que los papeles sobreviven al vector.** Los modelos de OpenAI fallaron los dos controles de intercambio de participantes. Eran solo dos, así que esto es una advertencia y no una tasa de fallo. TF–IDF también separó los dos pasajes de «Fortress». Si tu memoria debe saber quién le prometió qué a quién, extrae actor, acción, destinatario y condición como campos antes de indexar.
- **Prueba los retrievers con los pasajes que necesita una afirmación.** Con cuatro pasajes por consulta, la búsqueda en todo el catálogo completó 0 de 6 tareas y encontró 2 de los 18 pasajes requeridos. Restringida a las canciones correctas, completó 2 de 6, más o menos lo que da elegir al azar (1,89), y una de esas dos tenía solo cuatro candidatos, así que no podía fallar. Mide la cobertura de la evidencia requerida frente a una referencia aleatoria y añade pares con los participantes intercambiados a tu conjunto de evaluación.
- **Separa «la evidencia llegó» de «la afirmación se sostiene».** Un lector que recibió las líneas correctas de «Feel Good Hit of the Summer» aceptó, aun así, acciones sucesivas y un cambio de conducta en lo que es una lista. Las citas válidas no frenaron una afirmación sin respaldo.
- **No cuentes con más dimensiones.** 256 se comportó como 3.072 en las cuatro medidas que comparé: novedad, recurrencia, deriva y distinguir las canciones con arco. Los controles de papeles no formaron parte de esa comparación.

## Los límites y qué los corregiría

| Limitación | Por qué importa | Cómo corregirla |
| --- | --- | --- |
| n pequeña: 8 discos, 88 letras, 513 estrofas | Las tendencias por disco descansan en 9 a 14 canciones cada una; la deriva del catálogo tiene ocho puntos | Más artistas o discografías completas; reportar la incertidumbre por disco |
| Dos lectores LLM pequeños (κ de 0,25–0,56 por subtema, 0,34 en «tiene arco»), usados como referencia sin validación humana | Los conteos de arcos pueden reflejar a los lectores y no a las letras | Anotación humana de un subconjunto, además de lectores más grandes (plan más abajo) |
| Rúbrica de subtemas y periodos definidos a posteriori | Jardín de senderos que se bifurcan: el contraste pudo elegirse porque se veía bien | Prerregistrar hipótesis, periodos y métricas antes de tener datos nuevos |
| Periodo, longitud y repetición se mueven juntos | Las letras tardías son más largas y menos repetitivas, así que los efectos de época y de forma se confunden (las razones de odds se reducen al entrar la longitud) | Emparejar letras por longitud y repetición, o sumar otras bandas donde varíen por separado |
| Las estrofas son bloques tipográficos, no secciones musicales verificadas | Un «regreso» puede ser un artefacto del formato del texto; los estribillos no están etiquetados | Etiquetas de sección de fuentes que marquen verso y estribillo, comprobadas de oído |
| La primera rúbrica replica el aumento de arcos en un solo lector | La tendencia depende de cómo se haga la pregunta | La misma comprobación con anotadores humanos y lectores más grandes |
| Voces mezcladas y solo texto | Algunas pistas tempranas las cantan Nick Oliveri o Mark Lanegan; solo 11 de 90 pistas tienen documentada la voz principal; sin audio ni interpretación vocal | Metadatos de créditos por pista; análisis alineado con el audio |

## Un plan de validación barato para la próxima ronda

1. **Anotación humana.** Dos anotadores, idealmente tres, etiquetan las 14 letras de la matriz más «Fortress». Trabajan sin conocer el disco, el año ni las salidas de los modelos. Cada uno etiqueta subtema, desarrollo y mecanismo y, para cada sección, actor, acción, destinatario, condición y desenlace.
2. **Acuerdo.** κ de Cohen para dos anotadores, α de Krippendorff si son tres, con intervalos bootstrap. Reportar el acuerdo humano–humano junto al acuerdo humano–modelo. Si los humanos también quedan cerca de κ = 0,34, la pregunta está mal planteada, y no es solo problema de los modelos.
3. **Prerregistro.** Antes de ver etiquetas nuevas, congelar hipótesis (por ejemplo: al menos la mitad de los arcos acordados están abiertos; los discos tardíos tienen más arcos a igual longitud), periodos, métricas y código de análisis, con hashes, como este proyecto ya hace con sus sondas.
4. **Lectores más grandes.** Volver a pasar la rúbrica de subtemas por las 88 letras con modelos más grandes disponibles en las mismas cuentas, y comprobar si κ sube y si coinciden mejor con las etiquetas humanas. Los modelos y un tope de costo se fijarán y publicarán antes de esa ejecución.
5. **Prueba del retriever.** Convertir los controles de intercambio de participantes y las tareas de pasajes requeridos en un benchmark pequeño para la división por secciones y la extracción estructurada. Ese benchmark aún no se ha construido; aquí no se reporta ningún resultado.

Todavía no he medido cuánto tarda la anotación por letra. Un piloto cronometrado con dos letras fijará ese presupuesto antes de reclutar anotadores.

## Lo que me llevo

**Sobre la banda.** Las obsesiones se quedan; cambian los términos. QOTSA canta sobre desear y dominar durante veinticinco años, pero pasa de dudar del mundo a negociar con alguien. Las canciones tardías no *cuentan* más; **negocian** más, y sus ofertas a menudo quedan abiertas. Antes de cambiar lo que dicen, las letras cambian la manera de decirlo: el bucle cede el paso a la estrofa.

**Sobre las herramientas.** Tres pruebas distintas fallan en el mismo sitio. La deriva no separa las canciones con arco, ni siquiera con 3.072 dimensiones. En dos controles de intercambio de papeles, los vectores no conservaron quién actúa sobre quién. La colisión de los barcos se disuelve en cuanto la ventana incluye la distancia que le da sentido. Un vector resume un texto; un arco es una relación entre dos momentos de ese texto, con un actor, un destinatario y una condición. Esa coincidencia es lo que me gustaría que un ingeniero se llevara de un estudio sobre una banda de rock.

<details>
<summary><strong>Registro del experimento y límites prácticos</strong></summary>

**Corpus.** Ocho discos de estudio, de *Queens of the Stone Age* (1998) a *In Times New Roman...* (2023): 90 pistas, 88 con letra. Las transcripciones proceden de LRCLIB, con alternativas de Genius guardadas para comprobar la sensibilidad. Cada letra se divide en sus estrofas tipográficas: 513 bloques, entre 2 y 12 por canción. Las letras, los vectores y las respuestas sin procesar de los proveedores permanecen en una caché privada; los archivos públicos contienen solo identificadores, métricas derivadas, etiquetas y coordenadas de baja dimensión.

**Lectores.** `gpt-5.4-mini` y `claude-haiku-4-5-20251001`, sin título, artista ni año. La primera rúbrica (ocho temas más etiquetas de arco) se fijó antes de cualquier lectura del catálogo; la rúbrica de seis subtemas, con campos de mecanismo y desarrollo, se escribió después de explorar el corpus. La κ de Cohen para la presencia de subtemas va de 0,25 a 0,56; para «tiene arco», 0,34. Cuando los dos lectores marcan el mismo subtema (139 pares), coinciden en su desarrollo en 106, casi siempre «se mantiene» en ambos. Cada subtema se cuelga del tema con el mayor lift de coocurrencia dentro de la misma canción y el mismo lector; esa jerarquía es descriptiva, no una taxonomía validada.

**Pruebas de arco.** Una letra tiene arco si al menos un subtema presente se intenta, se reporta como cambiado o se revalora. Las comparaciones entre periodos usan pruebas de permutación: las etiquetas de periodo se barajan 20.000 veces dentro de tercios de número de palabras, y p es la proporción de barajados que producen una diferencia al menos tan grande como la observada. Resultados: p = 0,002 (Mini), 0,027 (Haiku), 0,003 (ambos). En modelos logísticos con el logaritmo del número de palabras y la repetición como covariables continuas, la razón de odds por década baja de 3,7 a 2,4 en Mini y de 1,8 a 1,1 en Haiku: periodo, longitud y repetición están entrelazados en este corpus. Con la primera rúbrica, fijada de antemano, Mini pasa de 22 de 34 a 27 de 29 letras con movimiento (p = 0,013) y Haiku, de 9 de 34 a 7 de 29.

**Representaciones.** OpenAI `text-embedding-3-small` y `-large` a 1.024 dimensiones (octubre de 2026) y a dimensión nativa (3 de noviembre de 2026; 21.822 tokens por modelo, USD 0,0033 en total), más prefijos Matryoshka de 256 y 512 (las primeras d componentes, renormalizadas). El prefijo de 1.024 coincide con los vectores pedidos a 1.024 en octubre (coseno mediano 1,000, mínimo 0,997). Modelos locales: `multilingual-e5-large-instruct` (con una instrucción sobre situación, postura y acción), `multilingual-e5-small` y `paraphrase-multilingual-MiniLM-L12-v2` (con la ventana ampliada a 256 tokens para no truncar ninguna estrofa). TF–IDF usa unigramas y bigramas ajustados sobre los 513 bloques.

**Medidas de trayectoria** (distancia = 1 − coseno). *Novedad*: distancia de cada estrofa a la anterior más parecida, dividida por la distancia media entre pares de la canción. *Recurrencia*: proporción de estrofas cuya anterior más cercana está a menos de la mitad de esa media. *Deriva*: correlación de rangos entre la separación de las estrofas y su distancia, como percentil frente a todas las reordenaciones de las mismas estrofas (exhaustivo hasta seis estrofas; 2.000 órdenes al azar por encima). Las comparaciones entre periodos permutan etiquetas dentro de tercios de número de estrofas. La novedad sube en las seis representaciones, con p desde menos de 0,001 hasta 0,015; la recurrencia baja en cinco de seis con p < 0,05; la deriva no cambia (p de 0,07 a 0,78). En las ocho variantes de dimensión de OpenAI, la novedad sube (p de 0,0001 a 0,025), la recurrencia baja (p ≤ 0,023) y la deriva no cambia (p de 0,24 a 0,73); canciones con arco frente al resto, p de Mann–Whitney de 0,38 a 0,91. Por canción, la novedad a 256 dimensiones y a dimensión completa correlaciona en 0,95 (large) y 0,97 (small). Descarté una «razón de regreso» entre la primera y la última estrofa porque las estrofas repetidas encogen su denominador e invierten su lectura (correlación con la repetición literal de +0,37 a +0,70). La distancia entre discos frente a los años que los separan usa las 40.320 permutaciones de las ocho etiquetas de disco; en los modelos neuronales, ρ va de 0,26 a 0,34 con p entre 0,07 y 0,12. En la mayoría de los modelos, los discos de 2002 y 2005 son vecinos más cercanos mutuos.

**PCA.** Dos vistas, solo para orientar: una PCA del catálogo sobre todos los bloques, promediada por disco (las dos primeras componentes retienen entre el 2 % y el 10 % de la varianza), y una PCA dentro de la canción sobre la desviación de cada bloque respecto de la media de su canción, con los recorridos trasladados para que partan del origen (8 % en E5 large). Todas las pruebas usan las dimensiones completas; los signos de las componentes son arbitrarios.

**Sonda de lectura cercana.** Seis canciones, dos anclajes fijos en cada una, ventanas de una, tres y seis líneas, dos conjuntos de descripciones redactados por separado y luego conciliados, tres encoders densos y dos referencias TF–IDF, todo congelado antes de calcular los vectores. El borrado de líneas y la inversión del orden sirvieron de controles. Doce tripletas de calibración ajenas a QOTSA, fijadas antes de su primera ejecución (alcance de la negación, intercambio de participantes, tiempo verbal, posibilidad frente a afirmación, promesa frente a cumplimiento, valoración condicional), probaron la sensibilidad a quién hace qué: la paráfrasis que conserva el sentido ganó en 9 de 12 con small, 7 de 12 con large y 3 de 12 con TF–IDF, y los modelos de OpenAI fallaron las dos tripletas de intercambio de participantes. El análisis de varianza anterior se descartó: su pico en tres líneas venía casi por completo de «Fortress».

**Comprobación de recuperación.** Seis consultas anteriores con pasajes ancla designados, ordenados por coseno, con hasta cuatro pasajes cada una. Sobre el catálogo completo (513 pasajes), los dos modelos de OpenAI completaron 0 de 6 tareas y recuperaron 2 de 18 anclas. Restringidos a las canciones relevantes, completaron 2 de 6, frente a un valor esperado de 1,89 con selección al azar; una de esas tareas tenía exactamente cuatro candidatos, así que se completaba por construcción. Una auditoría aparte de los lectores encontró a uno que añadía acciones sucesivas a la lista de «Feel Good Hit of the Summer» mientras citaba líneas válidas.

**Costo.** El estudio completo, incluidas las fases anteriores de lectura y embeddings, suma USD 3,61 en cargos estimados de los proveedores, por debajo de un tope de USD 5.

</details>
