# Qué cambia cuando vuelve una imagen: arcos, embeddings y subtemas en Queens of the Stone Age

En *I Sat by the Ocean*, la voz compara a los dos participantes con naves que pasan en silencio. Cerca del cierre vuelve dos veces a esa imagen. Entre esas repeticiones y la última aparición de las naves, el texto elimina la posibilidad de esconderse. Entonces aparece la colisión. En el orden de la letra, pasar de largo y chocar quedan casi juntos. La comparación tardía vuelve amenazante la cercanía y conserva la distancia como parte del conflicto. Las referencias L012, L027, L029, L030 y L032 permiten seguir esa secuencia. [Anclajes y ventanas del caso](research-renewal/context-probe-source-guide.es.json)

Esa convivencia plantea un problema de lectura. Si una descripción resume lo más repetido, puede conservar la distancia y perder lo que introduce la colisión. Entre discos se pierde otro tipo de detalle. Bajo las etiquetas de amparo y retención, *Fortress* y *Hideaway* quedan juntas. La primera abre un refugio bajo condición. La segunda hace convivir la cercanía con captura y deuda. La semejanza permite encontrarlas. La diferencia está en cómo se dispone de la cercanía y quién puede ponerle condiciones.

Sigo ese problema a dos escalas. En seis canciones comparo dos pasajes por caso y pruebo qué ocurre cuando amplío sus ventanas. En las **88 letras de ocho álbumes** publicados entre 1998 y 2023, examino qué se gana y qué se pierde al contar seis subtemas. La pregunta que conecta ambas escalas es qué podemos afirmar sobre **la función de un motivo** cuando la medida registra semejanza, repetición o presencia.

## Qué cambia dentro de la canción

Llamo **arco** a una relación defendible entre pasajes ordenados. Sigo qué retorna, quién actúa sobre quién o sobre qué, y qué estado atribuye la letra a esa acción. Una oferta modifica lo que está disponible para el destinatario. Acceder al refugio o quedar a salvo exigirían otros pasajes. Una promesa puede mantenerse abierta hasta el final y esa insistencia puede organizar toda la letra.

## De un pasaje a dos afinidades

Para las naves, el perfil **A** describe un paso sin encuentro y **B**, una colisión figurada. Elegí un anclaje temprano y otro tardío y representé cada uno en ventanas de **una, tres y seis líneas**. Cada modelo vuelve a codificar la ventana completa en cada condición. Con seis líneas, la ventana temprana tiene **40 palabras** y la tardía **45**. La tardía incluye las dos repeticiones de la distancia y termina en la colisión. En este caso, cambiar de ventana modifica la cantidad de texto, el lugar que ocupa el anclaje y qué usos de la imagen entran en el vector. [Composición de las ventanas](research-renewal/context-probe-source-guide.es.json)

El coseno mide la cercanía del pasaje a cada descripción. El **margen** m = cos(B) − cos(A) indica cuál queda más cerca. El **desplazamiento** Δm = m(tardío) − m(temprano) mide cuánto cambia ese margen entre los dos pasajes. Si baja más el coseno con A que el coseno con B, Δm puede ser positivo incluso cuando bajan los dos cosenos. En las ventanas de seis líneas, con small y la primera redacción bajan los dos cosenos: de **0,339 a 0,294** para distancia y de **0,197 a 0,193** para colisión. En large, con las mismas ventanas y redacción, baja distancia de **0,403 a 0,375** y sube colisión de **0,280 a 0,308**. Los dos márgenes avanzan hacia B por razones distintas.

Fijamos los anclajes y dos redacciones de los perfiles antes de calcular los vectores. Las redacciones se reconciliaron para mantener un alcance comparable. Usé dos modelos de OpenAI, E5 y dos referencias TF–IDF, una con unigramas y otra con unigramas y bigramas. Los cosenos se interpretan dentro del espacio de cada modelo. Las referencias permiten comprobar qué parte de un patrón también aparece con coincidencias de vocabulario. [Contrato y representaciones](metodos.html#contrato-de-la-prueba-nueva)

![Del pasaje a dos afinidades y de las afinidades al margen.](research-renewal/specialist_figures/specialist-measurement-walkthrough.svg)

*En este ejemplo, A es distancia y B, colisión. Lee primero cada margen y luego compara temprano y tardío dentro de la misma ventana.*

## Tres formas de cambiar y tres controles de persistencia

![Márgenes temprano y tardío para los seis casos y las tres ventanas.](research-renewal/specialist_figures/arc-endpoints.svg)

*La gráfica muestra large con la primera redacción. El círculo vacío marca el pasaje temprano y el punto lleno, el tardío. La línea une esas dos observaciones. El cero separa qué perfil queda más cerca. Cada fila vuelve a medir los mismos anclajes con otro contexto.*

**Colisión con retorno de la distancia.** En *I Sat by the Ocean*, las seis combinaciones de encoder denso y redacción cruzan de A a B con una línea. Con seis líneas, ninguna cruza de A a B. Cinco conservan un desplazamiento positivo. E5 con la primera redacción favorece B en ambos pasajes y su margen cae **0,0017**. En large, primera redacción, los márgenes con seis líneas son **−0,123** al principio y **−0,067** en el retorno. A queda más cerca en ambos, pero el margen se desplaza **+0,056**. La ventana tardía contiene dos retornos del paso distante y una aparición de la colisión. Al retirar esta última, el margen pierde más afinidad relativa con B que al quitar cualquiera de las otras cinco líneas, en las seis combinaciones densas. En large con la primera redacción, quitar cualquiera de los dos retornos de la distancia hace **subir** el margen alrededor de **0,020**. Quitar la colisión lo hace **bajar 0,024**. Cada eliminación retira nueve palabras. En estos tres casos, la cantidad de palabras retirada es la misma, mientras la posición y el contenido varían. En esta comparación, retirar una repetición favorece el perfil de colisión y retirar la colisión favorece el de distancia.

**Una función se añade a otra.** En *Un-Reborn Again*, el primer pasaje ya contiene una renovación bloqueada. Después aparece el ahogo colectivo y persiste el bloqueo. Δm es positivo en las **18** combinaciones densas de modelo, redacción y ventana. Con la primera redacción, A sigue ganando al final en las nueve configuraciones. La segunda redacción cambia varios ganadores. La dirección del desplazamiento se mantiene bajo estos perfiles, mientras la etiqueta final depende de cómo se formule la comparación.

**Reasignación de la protección.** En *Fortress*, las defensas tempranas pertenecen al destinatario. La voz ofrece después su propia fortaleza si caen las defensas ajenas. Los dos pasajes quedan en lados opuestos del cero en las **18** configuraciones densas. Los seis pares de encoder y redacción muestran su mayor desplazamiento con tres líneas. TF–IDF también separa los perfiles con tres y seis líneas. Además, los dos modelos de OpenAI fallaron ambos controles sintéticos de inversión de participantes. En la canción cambian juntos el posesor, las palabras y la condición. Para aislar una señal habría que variar una de ellas manteniendo fijas las demás.

Las persistencias ponen a prueba la lectura de las pendientes. En *Villains of Circumstance*, la promesa sigue siendo el perfil más próximo en las 18 condiciones densas. En *Sick, Sick, Sick*, small con la segunda redacción y seis líneas cruza a **+0,002**, aunque la lectura sigue encontrando mandato y negativa. En *Feel Good Hit of the Summer*, una entrada idéntica en las dos posiciones puede favorecer ligeramente el perfil de acción sucesiva. Cinco pares de ventanas de los tres controles tienen texto temprano y tardío idéntico, así que su Δm es cero por construcción. Con seis líneas, los seis casos tienen entradas distintas. Esa ventana permite comparar las persistencias sin la igualdad forzada de los textos. [Resultados y controles](metodos.html#eliminacion-de-lineas-y-control-de-orden)

La figura permite seguir un ejemplo. La tabla comprueba qué se repite cuando cambian el encoder y las descripciones. En cada celda, el denominador son tres encoders densos por dos redacciones. Se cuenta el cruce de A al principio a B al final.

| Caso | 1 línea | 3 líneas | 6 líneas |
| --- | ---: | ---: | ---: |
| *Un-Reborn Again* | 3/6 | 1/6 | 3/6 |
| *I Sat by the Ocean* | 6/6 | 1/6 | 0/6 |
| *Fortress* | 6/6 | 6/6 | 6/6 |
| *Feel Good Hit of the Summer* | 0/6 | 0/6 | 0/6 |
| *Sick, Sick, Sick* | 0/6 | 0/6 | 1/6 |
| *Villains of Circumstance* | 0/6 | 0/6 | 0/6 |

En *Un-Reborn Again*, el número de cruces baja y luego vuelve a subir, aunque el desplazamiento sea positivo en todas las condiciones. En *Sick, Sick, Sick*, un cruce aparece precisamente donde la lectura encuentra persistencia. Cada configuración vuelve a medir el mismo par de pasajes. La tabla comprueba sensibilidad a decisiones de medición dentro de estos casos. [Resultados por ventana y perfiles](research-renewal/context-probe-results.json)

## De dónde sale el pico de varianza

La figura anterior mide un desplazamiento **dentro de cada canción**. La varianza toma esos seis desplazamientos y mide cuánto se dispersan **entre canciones** en una misma ventana. Para calcularla, saco la media, elevo al cuadrado la distancia de cada caso a esa media y promedio los seis cuadrados.

![Varianza por ventana, contribuciones por canción y efecto de omitir Fortress.](research-renewal/specialist_figures/arc-variance-decomposition.svg)

*Cada contribución se calcula alrededor de la media de los seis casos. La varianza al retirar un caso usa una media nueva y divide entre cinco.*

En **large, primera redacción**, al pasar de una a tres líneas, *Fortress* sube de **+0,110 a +0,303** y las naves bajan de **+0,209 a +0,024**. El promedio de los tres casos de cambio cae de **+0,151 a +0,125** mientras la varianza sube. La ventana de tres líneas separa más las respuestas de los casos, aunque el grupo de cambios se mueva menos en promedio.

| Líneas | Varianza con seis canciones | Varianza sin *Fortress* | Fracción entre las medias de los dos grupos |
| --- | ---: | ---: | ---: |
| 1 | 0,00661 | **0,00764** | 87 % |
| 3 | **0,01156** | 0,00032 | 31 % |
| 6 | 0,00890 | 0,00268 | 65 % |

La última columna compara las medias de los tres casos de cambio y las tres persistencias. Con tres líneas, el **69 %** restante se origina dentro de los grupos. Parte del 87 % a una línea se debe a que los tres controles tienen Δm igual a cero por identidad de entrada. La descomposición describe cómo se construye el pico en este conjunto de casos.

Con tres líneas, *Fortress* aporta **81,4 %** de la suma original de distancias cuadradas. Está en **+0,303** frente a una media de **+0,065**. Al quitarla, la media baja a **+0,018** y la varianza cae de **0,01156 a 0,00032**. Con una línea, *Fortress* está cerca de la media y retirarla aumenta la varianza. El cambio depende de dónde está la canción en cada ventana y de cómo se vuelve a centrar el grupo.

Retirar *Fortress* mueve el máximo de tres a una línea en los dos encoders de OpenAI y las dos referencias léxicas, con ambas redacciones. En E5, la varianza del panel completo baja al ampliar el contexto. Si se quitan las naves, ambas redacciones alcanzan el máximo a tres líneas. La prueba de omisión muestra qué caso cambia la forma de cada curva. [Cálculo y sensibilidad](metodos.html#varianza-del-cambio-de-margen)

Hay otra decisión que mueve la curva. El margen bruto proyecta el cambio del vector sobre B − A. Si dos descripciones están más separadas, ese eje es más largo y puede amplificar el margen. Volví a medir sobre un eje de longitud uno para cada caso. En large, primera redacción, la varianza de tres líneas sigue cayendo al quitar *Fortress*, de **0,01186 a 0,00037**. Pero con el panel completo cambian los máximos de dos configuraciones: small con la segunda redacción pasa de tres a una línea y E5 con la primera pasa de una a tres. Igualar la longitud del eje controla un factor de escala. Cada canción sigue teniendo su propio par de hipótesis. [Proyección y descomposición](metodos.html#normalizacion-del-eje-y-descomposicion)

[Explorar los seis casos, modelos y ventanas](research-renewal/narrative-explorer.html)

## Qué subtemas cambian entre discos

La varianza mostró que una sola canción puede dominar un resumen. Al pasar a los álbumes cambia la unidad de análisis: aquí cada letra cuenta una vez por subtema. La pregunta es si una diferencia entre discos sobrevive a cambiar de lector o a revisar qué casos entran en la categoría. Dos lectores automáticos evaluaron las **88 letras** con una rúbrica de seis subtemas formulada después de explorar el corpus. Cada lector podía marcar varios por canción y dejar un juicio ambiguo. El denominador por disco son sus letras elegibles. En el gráfico, el extremo inferior cuenta las canciones marcadas por ambos lectores y el superior cuenta las marcadas por al menos uno. La distancia entre los extremos cuenta letras marcadas por exactamente un lector. Los álbumes se ordenan por publicación y ocupan el mismo espacio en el eje. Haiku marca más canciones que Mini en los seis subtemas, de modo que promediar ambos oculta una diferencia sistemática.

![Los seis subtemas por álbum con series por lector, coincidencia y unión.](research-renewal/specialist_figures/subtopics-timeline.svg)

*Lee primero el denominador de cada disco. Luego compara las series y el ancho de la franja. Dos recuentos iguales pueden corresponder a canciones distintas.*

**Amparo y retención.** En *Villains*, los lectores coinciden en retención en **7 de 9** letras y en amparo en **4 de 9**. Los cuatro acuerdos de amparo son también acuerdos de retención. En el último disco, ambos lectores marcan la misma letra de diez para amparo. El mínimo de 2017, **4 de 9**, supera incluso el máximo de cualquier otro álbum con estas anotaciones. El siguiente máximo es **3 de 10** en 2013. Al abrir las letras, los dos lectores llaman «refugio disponible» a lo que ofrece *Fortress*. En *Hideaway*, ambos citan L018, pero Mini lee una interposición protectora y Haiku ve protección con deuda o captura. La cercanía al lenguaje de presa y la deuda explícita en L032–033 sostienen esa segunda lectura. *Fortress* también incluye un pasaje que prescribe sobreponerse, así que la oferta de refugio convive con una exigencia. El acuerdo en la etiqueta agrega lecturas que se separan al preguntar cómo se ofrece el amparo. [Lecturas y contraevidencia](results/subtopic-close-readings.es.json)

**Rastros y credibilidad.** En 2023, Mini marca rastros en **1 de 10** letras y Haiku en **7 de 10**. El perfume de *Emotion Sickness* permite localizar una huella y una tarea pendiente en una letra. Para extender esa lectura al álbum haría falta revisar los pasajes que un lector incluye y el otro deja fuera. En credibilidad, secreto y promesa hay coincidencia en **2 de 10** letras del debut y **7 de 10** del último disco. Incluso la unión del debut, **6 de 10**, queda por debajo de la coincidencia del último. Si se incluyen los juicios ambiguos, la unión del debut sube a **9 de 10** y la coincidencia del último a **8 de 10**. Los rangos de detección se solapan, aunque cada lector siga marcando más letras en 2023 que en el debut. En amparo, el pico de 2017 persiste aun incluyendo los ambiguos. Estos dos contrastes tienen distinta estabilidad bajo la misma prueba. [Sensibilidad por disco y subtema](research-renewal/subtopic-sensitivity.json)

**El yo como precio.** En *I'm Designer*, la voz declara que dejará de repetirse y luego repite la declaración. La repetición hace que su anuncio de cambio forme parte de la autopresentación que la letra pone en cuestión. En *Made to Parade*, una primera persona evoca unas cadenas ya cortadas y juzga la recompensa por los años entregados. Se afirma una ruptura figurada, mientras el pasaje siguiente vuelve a plantear la dependencia respecto de un tú. Las dos letras permiten comparar cómo se valora el intercambio y dónde sigue operando después de una declaración. El orden dentro de cada canción sostiene esa lectura. [Atlas de lecturas](metodos.html#el-atlas-como-material-de-consulta)

**Qué hace una voz con una huella.** En *In My Head*, volver a escuchar una grabación sostiene una presencia. En *Suture Up Your Future*, la voz afirma que enterró una carga y luego ordena descartar una fotografía. El acto cumplido y el mandato pendiente tienen objetos distintos. En *Emotion Sickness*, retirar el perfume sigue siendo una tarea incluso cuando la voz ya declara una partida.

![Práctica, mandato y tarea pendiente en tres letras sobre la huella de un vínculo.](research-renewal/specialist_figures/specialist-traces-and-outcomes.svg)

*El orden de los pasajes permite distinguir una práctica que sostiene la presencia, un mandato de descarte y una tarea que queda pendiente.*

![Coocurrencias entre los seis subtemas y diferencias entre lectores.](research-renewal/specialist_figures/subtopics-pairs.svg)

*Compara los cocientes impresos para ambos lectores. El numerador cuenta las letras con ambas etiquetas y el denominador las que tienen al menos una.*

Credibilidad y remedio muestran la mayor diferencia en ese cociente. Mini marca ambas en **14 de 56** canciones que tienen al menos una etiqueta y Haiku en **45 de 80**. Si se repartieran las etiquetas de forma independiente dentro de cada álbum, conservando las frecuencias de cada lector, esperaríamos **13,79** y **44,19** coincidencias respectivamente. La diferencia entre lectores casi se reproduce con sus tasas de etiquetado por álbum. Es una referencia descriptiva y depende de los mismos registros.

Una coincidencia entre etiquetas permite localizar pasajes para comparar. En *Obscenery*, los dos lectores coinciden incluso en el tipo de remedio rechazado, pero citan líneas distintas. La auditoría sitúa el apoyo más directo en L027–028 y L031, donde se discuten la autoayuda y el origen del dolor. Parte del apoyo citado por Haiku remite a imágenes sexuales. La coincidencia temática orienta la búsqueda y la interpretación todavía depende de volver a las direcciones citadas. [Coocurrencia por álbum](research-renewal/subtopic-sensitivity.json) · [Lecturas y evidencia](results/subtopic-close-readings.es.json)

[Explorar subtemas, álbumes, canciones y pasajes de apoyo](research-renewal/specialist_figures/subtopics-explorer.html)

## La auditoría de remedios cambia el signo

Ambos lectores marcaron más letras sobre remedios en 2023 que en 2017. Elegí esos dos discos después de ver el aumento y revisé las 19 letras con una condición: tenía que poder identificar una **intervención sobre un estado**, aunque la voz solo la pidiera, la propusiera o la rechazara. Con esa regla quedaron **3 de 9** apoyos claros en 2017 y **3 de 10** en 2023, una diferencia de **−3,3 puntos porcentuales**. Si se incluyen todas las fronteras, se pasa de **5 de 9 a 6 de 10**, una diferencia de **+4,4 puntos**. Tres de las cinco coincidencias de los lectores en 2023 quedaron en frontera.

![Recuento de remedios según dos lectores y dos reglas de adjudicación.](research-renewal/specialist_figures/remedy-audit.svg)

*La auditoría cubre 2017 y 2023. Los casos claros y de frontera permiten comprobar el efecto de cambiar la regla de recuento.*

En *Emotion Sickness*, la fiebre cede. La letra permite señalar la transición, pero deja sin especificar la intervención que la habría provocado. En *Obscenery*, en cambio, la voz nombra la autoayuda y niega su eficacia. La categoría incluye esa intervención discutida bajo el criterio estricto. Comparar estas dos letras del mismo disco aclara la regla: una intervención puede contar aunque fracase o se rechace, y una mejoría puede quedar en frontera si falta la acción que la conecta al cambio. [Auditoría por letra](results/subtopic-method-audit.es.json)

## Qué tendría que recuperar una búsqueda

Para defender el giro de las naves hacen falta el pasaje que lo introduce y aquel cuya imagen modifica. Repetí seis consultas con anclajes definidos y un presupuesto de cuatro pasajes por consulta. Mantuve fijo el ranking por similitud y cambié el conjunto de candidatos.

| Candidatos | Small, tareas completas | Large, tareas completas |
| --- | ---: | ---: |
| Canciones de referencia, 4 a 16 pasajes por consulta | 2 de 6 | 2 de 6 |
| Catálogo, 513 pasajes de 88 canciones | 0 de 6 | 0 de 6 |

Para las naves, ambos modelos recuperan los dos anclajes dentro de la canción. En el catálogo, los dos modelos recuperan un pasaje de la canción, pero quedan fuera ambos anclajes. El bloque que repite la imagen de distancia cerca del cierre tampoco era obligatorio para completar la consulta. Recuperar ambos anclajes habría cubierto la prueba fijada. El argumento de coexistencia requiere además esas repeticiones.

En todo el catálogo, cada modelo recupera **2 de 18** anclajes en total. Al calcular primero la fracción de cada consulta y luego promediar, la cobertura es **8,33 %**, frente a **0,78 %** con cuatro pasajes elegidos uniformemente. En las canciones indicadas, ese mismo sorteo completaría **1,89 de 6** tareas en promedio, cerca de las dos observadas. Una de esas dos tareas tenía cuatro candidatos y cuatro plazas, así que completarla estaba garantizado. La restricción hace mucho del trabajo y ninguna consulta queda completa al ampliar la búsqueda. La prueba reutiliza consultas conocidas y mide pasajes designados. Otros pasajes pueden ser pertinentes para preguntas distintas. [Método de recuperación](metodos.html#busqueda-restringida-y-busqueda-en-el-catalogo)

Hay un segundo fallo posible después de encontrar el pasaje. Con ventanas ya fijadas, un lector aceptó acciones sucesivas y cambio de conducta para *Feel Good Hit of the Summer*, donde el pasaje sostenía una enumeración. La dirección de la cita era válida y la acción añadida seguía sin respaldo. Conviene por eso evaluar por separado si llegaron los pasajes y si lo afirmado se puede defender con ellos. [Lectura condicionada](metodos.html#lectura-condicionada-y-langgraph)

## Qué se puede sostener

En *Fortress*, lo que retorna es la imagen de la fortaleza. Primero figura la defensa del destinatario. Después, la voz ofrece **otra** fortaleza, la propia, si cae la primera. La oferta mantiene abierto el desenlace. Ese contraste es estable bajo las condiciones probadas y también aparece con una representación léxica. En las naves, por el contrario, el pasaje de la colisión retiene palabras y relaciones del paso distante. El contexto que ayuda a distinguir las dos fortalezas puede hacer que en las naves domine de nuevo la distancia. De ahí la diferencia entre medir cuánta separación produce una ventana y comprobar qué relación permite reconocer.

En el catálogo, el pico de **detecciones** de amparo en *Villains* resiste comparar coincidencia y unión de estos dos lectores. Dentro del mismo disco, esas marcas reúnen la oferta de *Fortress* y la captura de *Hideaway*. La auditoría de remedios muestra otro límite: el recuento entre 2017 y 2023 cambia de signo al cambiar cómo se trata la evidencia de frontera. Para establecer una evolución de funciones haría falta aplicar a cada álbum la misma distinción entre quién actúa, qué ofrece o impone y qué llega a ocurrir.

En las naves, la colisión tiene sentido en relación con el paso distante. La búsqueda de catálogo dejó fuera los dos anclajes de ese ejemplo. Esa ausencia da una prueba concreta para el siguiente diseño: primero comprobar si se recuperan los pasajes que sostienen y complican la lectura, y después si la explicación conserva la relación entre ellos.
