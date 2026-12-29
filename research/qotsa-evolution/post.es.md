# Del bucle al arco: lo que cambia, y lo que no, en las letras de Queens of the Stone Age

Hay canciones que no van a ninguna parte, y está bien que así sea. *Feel Good Hit of the Summer* (2000) es una lista de sustancias que vuelve una y otra vez sobre sí misma, sin un antes ni un después. Funciona como funciona un riff: sostiene el pulso, no cuenta nada. Diecisiete años después, en *Fortress*, una imagen cambia de dueño a mitad de la letra. Primero la fortaleza es la defensa del otro; después la voz ofrece la suya, por si aquella cae. La canción deja de describir un estado y empieza a proponer un trato.

Escuchando el catálogo de corrido tuve la impresión de que ese contraste no era una anécdota, sino un desplazamiento lento: de canciones que giran a canciones que avanzan. Este ensayo intenta comprobarlo en las **88 letras de los ocho discos de estudio**, de 1998 a 2023. Usé dos lectores automáticos, seis maneras distintas de convertir texto en vectores y la lectura cercana de un puñado de canciones.

La impresión resultó cierta solo en parte. Las obsesiones de la banda apenas se mueven en veinticinco años. Lo que cambia es la forma: las letras abandonan el estribillo que cierra el círculo, y eso lo detectan todos los modelos que probé. Lo que **ningún modelo detecta** es hacia dónde va una canción cuando deja de volver. Esa dirección, la de alguien que ofrece algo a alguien con condiciones, solo aparece cuando alguien lee. Y casi siempre queda abierta.

## Cómo leí el catálogo

Trabajé con tres instrumentos, cada uno con su propia ceguera.

**Dos lectores automáticos**, `gpt-5.4-mini` y `claude-haiku-4-5` (en adelante, Mini y Haiku), leyeron cada letra sin título, artista ni año. Lo hicieron dos veces. En la primera pasada asignaron **temas** amplios, de una rúbrica fijada antes de leer nada. En la segunda evaluaron seis **subtemas** más finos, definidos después de explorar el corpus. Para cada subtema anotaron también su **mecanismo** y su **desarrollo** dentro de la canción: si se mantiene, se intenta, cambia o se revalora. Los dos lectores discrepan a menudo: el acuerdo sobre si una canción «tiene arco» es apenas κ = 0,34. Por eso los muestro siempre por separado y solo doy por bueno un cambio cuando ambos se mueven en la misma dirección.

**Seis representaciones vectoriales** de cada estrofa:

- los dos modelos de embeddings más recientes de OpenAI, `text-embedding-3-small` y `text-embedding-3-large`, a 1.024 dimensiones y también a su dimensión completa (1.536 y 3.072);
- tres modelos abiertos que corrí en local (E5 large, E5 small y MiniLM);
- una referencia puramente léxica (TF–IDF).

Si una pauta aparece en todas, no depende de un modelo concreto. Si aparece también en TF–IDF, probablemente sea cuestión de palabras más que de sentido.

**La lectura cercana** de unas pocas canciones, para saber qué hay detrás de cada número.

Todo es exploratorio. Los periodos que uso (1998–2002, 2005–2007, 2013–2023) los elegí después de ver la serie, y la rúbrica de subtemas se escribió después de explorar el corpus. [Rúbricas, controles y modelos](metodos.html#arcos-por-disco-desarrollo-y-mecanismo)

## Lo que no cambia

![Ocho temas y seis subtemas, disco por disco, sobre un eje de años reales.](research-renewal/specialist_figures/topics-timeline.svg)

*Cada fila es una serie temporal. Verde: temas de la rúbrica fijada antes de leer. Óxido: subtemas, colgados del tema con el que más coinciden. La franja muestra el desacuerdo entre los dos lectores.*

Lo primero que muestra la línea de tiempo es una constancia. **Deseo y apego** aparece en alrededor del 60 % de las letras al principio y al final del recorrido. **Poder y control** está casi siempre por encima de la mitad. QOTSA canta sobre querer y sobre dominar en 1998 y sigue haciéndolo en 2023. Si la pregunta fuera «¿de qué hablan?», la respuesta casi no cambiaría en veinticinco años.

Las filas que se mueven son las de los subtemas. Esas no miden de qué habla una letra, sino qué hace con su tema:

- El **amparo ofrecido** prácticamente no existe en los primeros discos (4 % de media entre los dos lectores) y llega al 29 % en los tardíos, con un pico en *Villains*.
- La **credibilidad y la promesa** pasan del 50 % al 79 %.
- Los **rastros del vínculo**, del 24 % al 43 %.

Los tres cuelgan de temas que no se mueven (el deseo, la pérdida, la alienación). La banda no cambia de obsesiones. Cambia la manera de habitarlas.

## La forma: del mantra a la estrofa

![Palabras por letra y fracción de líneas repetidas en cada disco.](research-renewal/specialist_figures/form-by-album.svg)

*Cada punto es una letra. La mediana de palabras pasa de 132 en el debut a 243 en* Villains*; la repetición baja de 0,36 a 0,17, con un repunte en 2017.*

En los tres primeros discos, más de un tercio de las líneas cantadas repite otra línea de la misma canción. Es la herencia del *desert rock* del que salió la banda: la voz es un instrumento rítmico más y el estribillo se parece más a un mantra que a una conclusión. Desde *Lullabies to Paralyze* la repetición baja y los versos empiezan a cargar exposición.

*Villains* es una excepción reveladora. Es el disco producido con Mark Ronson, construido sobre el *groove*: la repetición regresa y las letras alcanzan su mayor longitud. La música recupera el bucle mientras la letra sigue argumentando.

![Novedad de cada estrofa a lo largo de la canción, por periodo, en seis representaciones.](research-renewal/specialist_figures/novelty-profile.svg)

*Novedad: cuánto se aleja cada estrofa de la más parecida de las anteriores. Un valor bajo significa que la estrofa vuelve sobre algo ya cantado.*

La repetición de líneas es una medida tosca, así que pregunté lo mismo a los vectores: cuánto material nuevo trae cada estrofa respecto de las anteriores. En todas las épocas la novedad baja a medida que avanza la canción, lo cual es natural porque hay más material previo con el que parecerse. Pero en los discos de 1998–2002 cae mucho más en el último cuarto: el final vuelve a lo ya dicho y **el bucle se cierra**. En los discos tardíos, las estrofas finales siguen trayendo algo nuevo.

La pauta aparece en las **seis representaciones**, con p entre menos de 0,001 y 0,015. Las canciones que un modelo considera novedosas son también las que consideran novedosas los demás (correlaciones entre 0,77 y 0,97). Aparece incluso en TF–IDF, y está muy correlacionada con la repetición literal de líneas. Es el resultado más sólido del estudio, y conviene leerlo con sus límites: lo que miden los vectores es, sobre todo, **el abandono del estribillo**.

## Lo que el vector ve, y lo que no

Si las canciones tardías ya no vuelven, ¿avanzan hacia algún lado? Para responder tracé el recorrido de cada letra por sus estrofas y medí una **deriva**: si la distancia entre dos estrofas crece cuanto más separadas están en la canción. La comparé con todas las reordenaciones posibles de esas mismas estrofas. Una canción con dirección debería alejarse de su comienzo más que cualquier versión barajada de sí misma.

![Recorridos de estrofas en un plano PCA, por periodo, con seis canciones destacadas.](research-renewal/specialist_figures/trajectory-pca.svg)

*E5 large. Todas las trayectorias parten del origen (punto vacío) y terminan en el punto lleno. El plano retiene solo el 8 % de la variación: es una vista, no la medida.*

| Medida | Qué pregunta | ¿Cambia entre 1998–2002 y 2013–2023? |
| --- | --- | --- |
| Novedad de cada estrofa | ¿Trae material nuevo? | Sube en las 6 representaciones |
| Recurrencia | ¿Vuelve a una estrofa anterior? | Baja en 5 de 6 |
| Deriva | ¿Se aleja progresivamente de su comienzo? | No cambia en ninguna (p entre 0,07 y 0,78) |
| Canciones donde ambos lectores ven arco | ¿Tienen más deriva que las demás? | No, en ninguna dirección consistente |

La tabla me sorprendió. La deriva no aumenta con los años porque **siempre estuvo ahí**: en todas las épocas, entre dos tercios y nueve de cada diez letras se alejan de su comienzo más de lo que lo haría un orden al azar. Lo que desaparece es el regreso. Y las canciones en que los dos lectores ven un arco no tienen, para ningún modelo, una geometría distinta de las demás.

El plano de PCA lo deja ver con cierta claridad. *Feel Good Hit of the Summer* termina prácticamente donde empezó: es el bucle en estado puro. Pero *Regular John*, la canción que abre el primer disco, se aleja de su comienzo casi tanto como *Fortress* o *I Sat by the Ocean*, y todas lo hacen en zigzag. Tal como el vector entiende la distancia, alejarse no es lo mismo que argumentar.

Quedaba una sospecha razonable: que el problema fuera de resolución. Si se comprime un texto en 1.024 números, quizá la relación entre pasajes se pierda por el camino. Para comprobarlo pedí a OpenAI los mismos 513 bloques con sus dos modelos de embeddings más recientes a dimensión completa (1.536 en small, 3.072 en large) y los recorté después a 512 y 256. Costó tres décimas de centavo.

![Novedad, recurrencia y deriva según el modelo de OpenAI y la dimensión.](research-renewal/specialist_figures/openai-dimensions.svg)

*Cada fila es un modelo a una dimensión. Punto relleno: diferencia con p < 0,05. Punto vacío: sin diferencia detectable.*

La respuesta es nítida. En las ocho variantes, la novedad sube y la recurrencia baja en los discos tardíos, y la deriva no cambia. Ninguna variante distingue las canciones en que los lectores ven un arco (p entre 0,38 y 0,91). Con 256 dimensiones, el modelo grande ordena las canciones por novedad casi igual que con 3.072 (ρ = 0,95). La dimensión no es el cuello de botella: el modelo grande, a resolución completa, ve exactamente lo mismo que el pequeño recortado. Lo que falta no es detalle en el vector, sino una representación que guarde quién hace qué a quién y en qué orden.

![Centros de cada disco en el plano principal del catálogo, para seis representaciones.](research-renewal/specialist_figures/catalogue-pca-centroids.svg)

*Cada punto es el centro de las estrofas de un disco. Óxido, violeta y verde: periodos temprano, medio y tardío.*

A escala de catálogo pasa algo parecido. En los cinco modelos neuronales, la distancia entre dos discos crece levemente con los años que los separan (ρ entre 0,26 y 0,34). Con solo ocho discos, ninguno de esos valores es concluyente, y TF–IDF no ve nada: la deriva, si existe, es de sentido y no de vocabulario. Cada modelo dibuja un recorrido distinto. Hay, eso sí, un detalle que se repite. *In Times New Roman* (2023) resulta el disco más cercano a *Era Vulgaris*, *…Like Clockwork* y *Villains* en casi todas las representaciones, como si el último disco fuera el centro de gravedad de la etapa tardía. En la mayoría de los modelos, los discos de 2002 y 2005 son además vecinos mutuos.

## Lo que leen los lectores: más arcos, casi todos abiertos

![Porcentaje de letras con arco por disco y lector, y comparación a igual longitud.](research-renewal/specialist_figures/arcs-by-album.svg)

*Un arco es un subtema que dentro de la canción se intenta, cambia o se revalora, en lugar de mantenerse.*

Donde los vectores no ven dirección, los lectores sí ven más arcos en los discos tardíos. En 1998–2002, Mini y Haiku coinciden en ver un arco en 2 de 34 letras; en 2013–2023, en 11 de 29. *Villains* es el pico: 5 de 9. El aumento resiste la comparación entre letras de igual longitud, aunque se concentra en las letras largas. Dicho de otro modo, el arco aparece junto con la forma que le deja espacio, y con 88 canciones no se pueden separar las dos cosas.

Debo una aclaración incómoda. La primera rúbrica, fijada antes de leer el catálogo, también pedía etiquetas de arco. Con ella, Mini reproduce el aumento (de 22 de 34 a 27 de 29 letras con algún movimiento; p = 0,013), pero Haiku no lo ve. La tendencia depende, en parte, del lector y de cómo se le pregunte. Por eso la sostengo como una pista fuerte, no como un hecho.

![Las catorce letras en que ambos lectores ven un arco, por subtema y disco.](research-renewal/specialist_figures/arc-swimlane.svg)

*Círculo vacío: arco abierto (una oferta o un intento). Lleno: un cambio que la letra da por ocurrido. Medio círculo: los lectores coinciden en el subtema, pero no en el tipo de desarrollo.*

Lo más interesante es qué clase de arco es. De las doce letras en que ambos lectores coinciden también en el subtema, **la mitad son arcos abiertos**: algo se ofrece, se promete o se intenta, y la letra no dice si ocurre. *Villains of Circumstance* promete volver, pero no vuelve. *Head Like a Haunted House* y *Fairweather Friends* ofrecen amparo sin desenlace. Solo cuatro letras dan el cambio por ocurrido, y suele ser un cambio a medias: en *Emotion Sickness* la fiebre cede, pero nada dice qué la hizo ceder.

*Fortress* no está en la matriz, y su ausencia dice mucho. Haiku ve en ella tres arcos abiertos (una oferta de refugio, una promesa y una retención); Mini ve las mismas posiciones, pero quietas. La canción cuyo cambio de dueño me parece más claro es justo la que divide a los lectores. Una oferta condicional puede leerse como posición fija o como movimiento, según se mire la condición o lo que se ofrece. No lo tomo como un fallo de medición: es la manera en que estas letras construyen el arco.

## Los temas cambian de mecanismo

![Proporción de cada mecanismo dentro de su subtema en los discos tempranos y tardíos.](research-renewal/specialist_figures/mechanism-shift.svg)

*Contorno: 1998–2002. Relleno: 2013–2023.*

Si la frecuencia de los temas apenas cambia, ¿qué cambia dentro de ellos? Los mecanismos dan una respuesta concreta.

- **La credibilidad pasa de la apariencia a la confianza.** En los primeros discos domina la duda sobre qué es real y qué es máscara. En los tardíos esa duda cae aproximadamente a la mitad, y crecen la promesa, la acusación y la retirada de confianza. La pregunta deja de ser *qué es verdad* y pasa a ser *a quién se le puede creer*.
- **Los rastros se borran.** Las huellas de un vínculo pasan de conservarse o reescucharse a descartarse: la fotografía de *Suture Up Your Future*, el perfume de *Emotion Sickness*. Este giro lo ve sobre todo Haiku; Mini detecta pocos rastros.
- **El remedio fallido no cambia.** De *Better Living Through Chemistry* a *Straight Jacket Fitting*, intervenir sobre el estado interno no funciona o cobra un precio. Es la constante del catálogo, y gracias a ella se ve el cambio: lo que se transforma no es la desconfianza hacia la cura, sino a quién se le pide. Conviene una cautela: el *número* de remedios por disco no es fiable, porque cambia de signo según cómo se cuenten los casos dudosos ([auditoría](results/subtopic-method-audit.es.json)).

## Dos canciones bajo la lupa

La distancia entre lo que miden los modelos y lo que hace una letra se ve mejor en dos casos que en ochenta y ocho. En seis canciones elegí un pasaje temprano y otro tardío y los comparé con dos descripciones redactadas de antemano: A, la posición inicial, y B, la transformación. [Contrato y representaciones](metodos.html#contrato-de-la-prueba-nueva)

![Márgenes temprano y tardío para los seis casos y las tres ventanas.](research-renewal/specialist_figures/arc-endpoints.svg)

*OpenAI large. Círculo vacío: pasaje temprano. Punto lleno: pasaje tardío. A la derecha del cero queda más cerca la transformación.*

En ***Fortress***, los dos pasajes caen a lados opuestos del cero en las dieciocho configuraciones densas. Parece una victoria, pero TF–IDF también los separa, y los modelos de OpenAI fallaron los controles en que se intercambia quién actúa sobre quién. El vector nota que el pasaje tardío es otro. No hay evidencia de que note quién protege a quién.

En ***I Sat by the Ocean***, dos naves pasan en silencio. La imagen vuelve dos veces cerca del cierre y justo después llega la colisión. Con una sola línea de contexto, las tres representaciones densas ven el paso de la distancia al choque, con las dos redacciones de las descripciones. Con seis líneas no lo ve ninguna, porque la ventana incluye también los retornos de la distancia y el vector los promedia con el choque. La colisión significa algo *porque* sigue a la distancia; esa relación de orden es justo lo que se pierde al promediar. Ninguno de los dos lectores del catálogo registra este arco, porque la rúbrica no tiene un lugar para una imagen que cambia de sentido.

[Explorar los seis casos, modelos y ventanas](research-renewal/narrative-explorer.html)

## Lo que me llevo

**Las obsesiones no cambian, cambia el trato.** Durante veinticinco años, QOTSA canta sobre desear y dominar. Lo que se desplaza es el modo: de dudar del mundo a negociar con alguien, de guardar los rastros a borrarlos, de reclamar a ofrecer amparo. Es un cambio de verbos más que de sustantivos.

**Lo más sólido es la forma, no el sentido.** El abandono del bucle aparece en seis representaciones distintas, en todas las dimensiones de los modelos de OpenAI y también en el recuento literal de líneas. Las primeras canciones vuelven al estribillo como vuelve un riff; las tardías siguen trayendo material hasta el final. Me parece significativo que la conclusión más robusta sea formal. Antes de cambiar lo que dicen, las letras cambian la manera de decirlo: se hacen discursivas.

**El arco que aparece es abierto.** Cuando los lectores ven movimiento, casi siempre es una oferta o una promesa sin desenlace. La letra se detiene en el ofrecimiento. Por eso no diría que las canciones tardías *cuentan* más; diría que **negocian** más, porque ponen en escena a alguien que propone un trato a otro, con condiciones. Que el remedio falle siempre hace que el gesto pese más: si la cura no funciona, lo que queda es pedir, ofrecer y prometer.

**Lo que se escapa a las máquinas es la relación entre pasajes.** Tres pruebas distintas fallan en el mismo sitio:

- la deriva de las estrofas no distingue las canciones con arco, ni siquiera con el modelo más grande de OpenAI a 3.072 dimensiones;
- los vectores no saben quién protege a quién;
- la colisión de las naves se disuelve en cuanto la ventana incluye la distancia que le da sentido.

Un vector resume un texto, pero un arco es una relación entre dos momentos de ese texto, con un actor, un destinatario y una condición. Esa coincidencia de fallos es, para mí, el hallazgo metodológico del estudio. Para seguir, haría falta otra representación: segmentar cada letra en verso, estribillo y puente; extraer en cada sección quién actúa, sobre quién, con qué modalidad y con qué desenlace; y validar el resultado con una lectura humana de las catorce letras de la matriz y de *Fortress*.

**Límites.** Los lectores automáticos son dos modelos pequeños que se ponen poco de acuerdo. La rúbrica de subtemas y los periodos se fijaron después de mirar los datos, y la rúbrica previa solo replica el aumento de arcos en uno de los dos lectores. En los primeros discos, varias pistas las cantan Nick Oliveri o Mark Lanegan, así que un disco mezcla voces; solo 11 de las 90 pistas tienen documentada la voz principal. Y trabajé con transcripciones, sin la música, sin la interpretación vocal y sin marcas de sección.

[Explorar subtemas, álbumes, canciones y pasajes](research-renewal/specialist_figures/subtopics-explorer.html) · [Métodos y comprobaciones](metodos.html) · [Arcos por disco](research-renewal/arc-development.json) · [Trayectorias y PCA](research-renewal/arc-trajectories.json) · [Temas y subtemas](research-renewal/topics-timeline.json)
