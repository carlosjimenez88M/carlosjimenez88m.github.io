# Del bucle al arco: cómo cambian los temas de Queens of the Stone Age entre 1998 y 2023

En *Feel Good Hit of the Summer* (2000), la letra es una lista de sustancias que vuelve una y otra vez sin avanzar. No hay un antes y un después. La repetición funciona como un riff: sostiene el pulso, no cuenta nada. Diecisiete años más tarde, en *Fortress*, una misma imagen cambia de dueño. Primero la fortaleza es la defensa del otro. Después la voz ofrece la suya, si esa defensa cae. La letra deja de describir un estado y pasa a proponer un trato.

Este ensayo examina si ese contraste entre dos canciones refleja un cambio en todo el catálogo. Analizo las **88 letras de los ocho discos de estudio** publicados entre 1998 y 2023 con tres preguntas: cómo cambia la forma de la letra, cuántas canciones desarrollan un arco y qué hace ese arco. Los datos sostienen una tesis con límites claros. QOTSA pasa **del bucle al arco**, pero se trata de un **arco abierto**: algo se ofrece, se promete o se intenta, y la letra casi nunca dice si se cumple. A la vez, los temas se desplazan **de dudar del mundo a negociar con alguien**.

## Cómo se leyó el catálogo

Dos lectores automáticos leyeron cada letra sin título, artista ni año: `gpt-5.4-mini` (en adelante, **Mini**) y `claude-haiku-4-5` (**Haiku**). Para seis subtemas, cada lector indicó si estaban presentes, con qué **mecanismo** aparecían y qué **desarrollo** tenían dentro de la canción. El desarrollo podía tomar estos valores:

- **mantenido**: la posición se sostiene o se repite;
- **intentado**: algo se busca, se ofrece o se promete sin desenlace establecido;
- **cambio reportado**: la letra afirma que algo cambió;
- **revaloración**: una imagen o condición cambia de valor entre dos puntos de la letra.

Llamo **arco** a cualquier subtema presente cuyo desarrollo no es «mantenido».

Los dos lectores discrepan bastante. El acuerdo sobre si una canción tiene arco es κ = 0,34, y por subtema va de 0,25 a 0,56. Por eso las figuras muestran siempre a los dos lectores por separado, junto con la franja entre «lo marcan ambos» y «lo marca al menos uno». Solo afirmo un cambio cuando los dos lectores se mueven en la misma dirección. Hay otras dos limitaciones. La rúbrica se escribió después de explorar el corpus, y los tres periodos que uso (1998–2002, 2005–2007 y 2013–2023) los elegí después de ver la serie. Es un análisis exploratorio, no una confirmación. [Rúbrica, controles y modelos](metodos.html#arcos-por-disco-desarrollo-y-mecanismo)

## La forma cambia primero

![Palabras por letra y fracción de líneas repetidas en cada disco.](research-renewal/specialist_figures/form-by-album.svg)

*Cada punto es una letra. La mediana de palabras pasa de 132 en el debut a 243 en* Villains *y 218 en* In Times New Roman*. La fracción de líneas repetidas baja de 0,36 a 0,17, con un repunte en 2017.*

Antes que los temas cambia la arquitectura de la letra. En los tres primeros discos, más de un tercio de las líneas cantadas repite otra línea de la misma canción. Es la poética del *desert rock* del que salió la banda: la voz funciona como otro instrumento rítmico y el estribillo se parece más a un mantra que a una conclusión. Desde *Lullabies to Paralyze* las letras repiten menos y los versos empiezan a cargar exposición. La longitud crece de forma gradual hasta 2013 y da un salto en *Villains*.

*Villains* es la excepción que aclara la regla. Es el disco producido con Mark Ronson, orientado al *groove*: la repetición vuelve (0,29) y las letras alcanzan su máxima longitud. La música recupera el bucle mientras la letra sigue argumentando. Este dato importa más adelante, porque *Villains* es también el disco con más arcos.

## Más canciones con arco

![Porcentaje de letras con arco por disco y lector, y comparación a igual longitud.](research-renewal/specialist_figures/arcs-by-album.svg)

*Izquierda: cada lector por separado. La franja gris va de las canciones en que ambos ven un arco a las que ve al menos uno. Derecha: la misma comparación dentro de cada tercio de longitud.*

Los dos lectores describen el mismo recorrido, cada uno desde su propio nivel:

| Periodo | Mini | Haiku | Ambos |
| --- | ---: | ---: | ---: |
| 1998–2002 | 2 de 34 | 10 de 34 | 2 de 34 |
| 2005–2007 | 2 de 25 | 11 de 25 | 1 de 25 |
| 2013–2023 | 12 de 29 | 18 de 29 | 11 de 29 |

El máximo está en *Villains*: Mini ve arco en 5 de 9 letras, Haiku en 7 de 9, y ambos coinciden en las mismas 5. En 2023 la proporción baja (4 de 10 para cada lector).

La objeción obvia es la longitud: una letra más larga tiene más espacio para que algo cambie. Para comprobarlo, repartí las letras en tercios por número de palabras y permuté el periodo **dentro** de cada tercio. El aumento resiste: p = 0,002 para Mini, 0,027 para Haiku y 0,003 cuando exijo que coincidan ambos. El panel derecho muestra dónde ocurre. Entre las letras largas, los discos tardíos tienen arco en 10 de 17 (Mini) y 12 de 17 (Haiku). En 1998–2002 solo hay 4 letras largas, y tienen 0 arcos (Mini) y 1 arco (Haiku). Entre las letras cortas, en cambio, los discos tardíos no muestran un aumento claro: 1 de 6 y 2 de 6.

Una regresión que incluye la longitud y la repetición como variables continuas debilita la tendencia por década, sobre todo en Haiku. No interpreto esto como que el arco sea un artefacto de la longitud. Interpreto que **el arco y la forma discursiva cambian juntos**, y que con 88 canciones no se pueden separar. La letra larga y poco repetida es la condición para que aparezca el arco, aunque no lo garantiza. Las canciones más repetitivas tienen menos arcos en ambos lectores: 7 frente a 9 en Mini y 16 frente a 23 en Haiku, comparando la mitad más repetitiva con la menos repetitiva.

## Qué tipo de arco: ofrecer sin cerrar

![Las catorce letras en que ambos lectores ven un arco, por subtema y disco.](research-renewal/specialist_figures/arc-swimlane.svg)

*Círculo vacío: ambos lectores marcan un intento u oferta. Círculo lleno: ambos ven un cambio afirmado o una revaloración. Medio círculo: coinciden en el subtema pero no en el tipo.*

Ambos lectores ven arco en 14 letras, y en 12 coinciden también en el subtema. La mitad de esas 12 son **arcos abiertos**: los dos lectores marcan «intentado». Solo cuatro tienen un cambio que la propia letra da por ocurrido. El arco característico de QOTSA consiste en abrir una posibilidad, no en resolverla.

Leída en orden, la matriz traza una secuencia:

- **2000**: el primer arco compartido es *Better Living Through Chemistry*, una alteración química del estado interno que se intenta sin desenlace.
- **2007 y 2013**: los arcos pasan por los **rastros** de un vínculo: en *The Vampyre of Time and Memory* ambos lectores ven un cambio reportado sobre lo que queda de alguien, y en *Battery Acid* coinciden en el subtema pero no en el tipo.
- **2013 y 2017**: aparece el **amparo ofrecido**: *Fairweather Friends*, *Head Like a Haunted House* y *Villains of Circumstance*. En esta última, lo que se sostiene es la promesa de volver, no el regreso.
- **2023**: los arcos vuelven al **remedio**: *Made to Parade*, *Straight Jacket Fitting* y *Emotion Sickness*, donde la fiebre cede sin que la letra nombre qué la hizo ceder.

*Fortress* no figura en la matriz, y su ausencia es reveladora. Haiku marca en ella tres arcos intentados: una oferta de refugio, una promesa y una retención. Mini marca los mismos subtemas como mantenidos. La canción cuyo cambio de dueño es más claro en una lectura cercana es justo la que divide a los lectores automáticos. Una oferta condicional, en la que la voz ofrece su defensa solo si cae la del otro, se puede leer como posición fija o como movimiento, según se mire la condición o lo ofrecido. Esa ambigüedad no es un error de medición: es la forma en que estas letras construyen el arco.

## Los temas cambian de mecanismo

![Los seis subtemas por álbum con series por lector, coincidencia y unión.](research-renewal/specialist_figures/subtopics-timeline.svg)

*Porcentaje de letras en que cada lector marca el subtema. El extremo inferior de la franja cuenta las letras marcadas por ambos y el superior las marcadas por al menos uno.*

Contar subtemas por disco muestra un cambio en la frecuencia. El cambio más interesante, sin embargo, está en el **modo** en que aparece cada tema.

**El amparo aparece tarde.** Mini no lo marca en ninguna de las 34 letras de 1998–2002 y lo marca en 7 de las 29 letras de 2013–2023. Haiku pasa de 3 a 10 en los mismos periodos. Es el contraste más robusto del catálogo: resiste la permutación dentro de cada tercio de longitud (p = 0,001 y 0,004). En *Villains*, ambos lectores marcan amparo en 4 de 9 letras, más que la unión de los dos lectores en cualquier otro disco. Las marcas de amparo reúnen, eso sí, ofertas muy distintas: el refugio condicional de *Fortress* y la protección con deuda y captura de *Hideaway*.

![Proporción de cada mecanismo dentro de su subtema en los discos tempranos y tardíos.](research-renewal/specialist_figures/mechanism-shift.svg)

*Contorno: 1998–2002. Relleno: 2013–2023. Los cocientes indican cuántas etiquetas del subtema usan ese mecanismo.*

**La credibilidad pasa de la apariencia a la confianza.** Tras *Rated R*, más letras tratan sobre qué se puede creer. Para Mini, el salto resiste el ajuste por longitud y repetición (razón de odds 4,9; intervalo 1,3–17,8). En Haiku, en cambio, lo explican la longitud y la repetición. Lo que cambia en ambos lectores es el mecanismo. En los primeros discos domina la duda sobre la verdad o la apariencia: qué es real, qué es una máscara. En los tardíos esa duda cae aproximadamente a la mitad y ganan peso la promesa, la acusación y la retirada de confianza. Haiku pasa de 3 de 23 a 13 de 26 etiquetas de ese tipo. La pregunta deja de ser *qué es verdad* y pasa a ser *a quién se le puede creer*.

**Los rastros se borran.** Haiku ve en los primeros discos sobre todo huellas que se conservan o se vuelven a escuchar (8 de 12). En los tardíos dominan las que se borran o se descartan (11 de 18): la fotografía de *Suture Up Your Future*, el perfume de *Emotion Sickness*. Mini detecta muy pocos rastros, así que este giro descansa en un solo lector.

**El remedio fallido no cambia.** En los dos periodos y en los dos lectores, el remedio rechazado, fallido o costoso es el mecanismo más frecuente, o empata en primer lugar (Mini, 1998–2002). De *Better Living Through Chemistry* a *Straight Jacket Fitting*, intervenir sobre el estado interno no funciona o cobra un precio. Esta constante es lo que permite ver el cambio. Lo que se transforma es a quién se dirige la letra, no la desconfianza hacia la cura.

![Recuento de remedios según dos lectores y dos reglas de adjudicación.](research-renewal/specialist_figures/remedy-audit.svg)

*Auditoría de las 19 letras de 2017 y 2023. Según cómo se cuenten los casos de frontera, la diferencia entre los dos discos cambia de signo.*

Esa constancia no autoriza a hablar de un aumento de los remedios. Los dos lectores marcan más remedios en 2023 que en 2017, pero al revisar las 19 letras con una regla explícita resultan 3 de 9 frente a 3 de 10 apoyos claros. Si se suman los casos de frontera, son 5 de 9 frente a 6 de 10. La diferencia cambia de signo según la regla. Lo que se puede afirmar es el mecanismo, no la frecuencia. [Auditoría por letra](results/subtopic-method-audit.es.json)

## Dentro de la canción: lo que ve un vector y lo que no

Los lectores dicen *cuántos* arcos hay y *de qué tipo*. Para ver *qué le hace* un arco a una imagen hay que bajar a pasajes concretos. Elegí seis canciones y en cada una dos pasajes, uno temprano y uno tardío. Los representé con tres *encoders* densos (OpenAI small y large, E5) y dos referencias léxicas TF–IDF, en ventanas de una, tres y seis líneas. Cada pasaje se compara con dos descripciones redactadas de antemano: A, la posición inicial, y B, la transformación. El margen cos(B) − cos(A) indica cuál de las dos queda más cerca. [Contrato y representaciones](metodos.html#contrato-de-la-prueba-nueva)

![Márgenes temprano y tardío para los seis casos y las tres ventanas.](research-renewal/specialist_figures/arc-endpoints.svg)

*OpenAI large, primera redacción. Círculo vacío: pasaje temprano. Punto lleno: pasaje tardío. A la derecha del cero queda más cerca la transformación.*

**En *Fortress*, la señal es nítida pero puede ser solo de vocabulario.** Los dos pasajes caen a lados opuestos del cero en las 18 configuraciones densas. Sin embargo, TF–IDF también los separa con tres y seis líneas, y los *encoders* de OpenAI fallaron los dos controles sintéticos en que se intercambia quién actúa sobre quién. En la canción cambian a la vez el dueño de la fortaleza, las palabras y la condición. El vector registra que el pasaje tardío es otro. No hay evidencia de que registre *quién* protege a *quién*.

**En *I Sat by the Ocean*, el contexto borra el giro.** La imagen de dos naves que pasan en silencio vuelve dos veces cerca del cierre, y justo después aparece la colisión. Con una línea, las seis combinaciones de *encoder* y redacción ven el paso de la distancia a la colisión. Con seis líneas, ninguna lo ve, porque la ventana tardía contiene también los dos retornos de la distancia. Cuando quito la línea de la colisión, el margen se mueve hacia la distancia; cuando quito un retorno, se mueve hacia la colisión. La colisión significa algo *porque* sigue a la distancia, y un vector de la ventana completa promedia las dos cosas. Ninguno de los dos lectores del catálogo registra este arco: la rúbrica no tiene un subtema para la refiguración de una imagen. Los arcos que cuenta el catálogo son arcos *dentro de la taxonomía*.

[Explorar los seis casos, modelos y ventanas](research-renewal/narrative-explorer.html)

La búsqueda semántica falla en el mismo punto. Repetí seis consultas que pedían recuperar los pasajes que sostienen cada lectura, con cuatro pasajes por consulta. Restringida a las canciones de referencia, completó 2 de 6 tareas, lo mismo que una selección al azar. Sobre el catálogo completo (513 pasajes), no completó ninguna. Un sistema de preguntas sobre letras que recupere pasajes por parecido temático traerá «el tema» y perderá el pasaje que lo transforma. [Recuperación y referencia aleatoria](metodos.html#busqueda-restringida-y-busqueda-en-el-catalogo)

## Qué se puede sostener

**QOTSA pasa del bucle al arco, y el arco necesita espacio.** Las letras de los primeros discos sostienen posiciones: reclaman, consumen y dudan, y la repetición hace el trabajo que en otras canciones hace la trama. A partir de *…Like Clockwork*, y sobre todo en *Villains*, más letras ponen algo en movimiento dentro de la canción. El cambio llega junto con letras más largas y menos repetitivas, y con 88 canciones no se pueden separar las dos cosas. Es probable que no deban separarse: el arco no es un tema que se añade a la forma, sino algo que la forma permite.

**El arco es abierto.** La mitad de los arcos en que coinciden ambos lectores son ofertas, promesas o intentos sin desenlace. *Fortress* ofrece refugio si cae la defensa del otro, *Villains of Circumstance* promete volver y *Emotion Sickness* deja pendiente retirar el perfume aunque la fiebre ya cedió. La letra se detiene en el ofrecimiento. Por eso la historia de QOTSA no es la de canciones que «cuentan más»: es la de canciones que **negocian más**, porque escenifican a alguien que propone un trato a otro, con condiciones.

**El objeto se desplaza del mundo al vínculo.** La duda sobre la apariencia cede ante la pregunta por la confianza, aparece la oferta de amparo y los rastros pasan de conservarse a borrarse. Detrás está la única constante del catálogo: el remedio no funciona. Si la cura falla siempre, lo que cambia con los años es a quién se le pide, y qué se ofrece a cambio.

**Lo que los instrumentos pueden ver.** Los lectores automáticos detectan *que* los arcos se vuelven más frecuentes y *de qué tipo* son, pero discrepan justo donde la oferta es condicional. Los vectores registran desplazamientos de vocabulario y posición, no roles. Ni lectores ni vectores captan el arco de una imagen que cambia de sentido por su contexto. Para estudiar la evolución de los arcos hace falta otra representación:

- segmentar cada letra en verso, estribillo y puente, en lugar de usar ventanas de líneas;
- extraer por sección quién actúa, sobre quién, con qué modalidad (ofrecer, prometer, afirmar) y con qué desenlace;
- validar esa extracción con una adjudicación humana de las 14 letras de la matriz y de *Fortress*.

**Límites.**

- **Lectores**: son dos modelos pequeños con un acuerdo modesto.
- **Diseño post hoc**: la rúbrica y los periodos se fijaron después de mirar los datos.
- **Autoría**: en los primeros discos, varias pistas las cantan Nick Oliveri o Mark Lanegan, y solo 11 de las 90 pistas tienen la voz principal documentada, así que el álbum mezcla voces.
- **Texto sin música**: las transcripciones no marcan secciones ni interpretación vocal.

[Explorar subtemas, álbumes, canciones y pasajes de apoyo](research-renewal/specialist_figures/subtopics-explorer.html) · [Métodos y comprobaciones](metodos.html) · [Resultados del análisis de arcos](research-renewal/arc-development.json)
