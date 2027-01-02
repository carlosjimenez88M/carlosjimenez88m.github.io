---
author: Carlos Daniel Jiménez
date: 2026-10-16T00:00:00-06:00
title: "Cuando vuelve el motivo, ¿vuelve también su significado?"
description: "De ocho pasajes que regresan en los Beatles, Metallica y Maluma, el par que dos modelos de embeddings ven más parecido contiene una promesa y su rechazo."
categories: ["Music Analysis", "Engineering"]
tags: ["embeddings", "music", "lyrics", "narrative", "RAG", "LangGraph", "evaluation"]
draft: false
images: ["/img/social/motif-returns.png"]
socialImageAlt: "Cuando vuelve el motivo, ¿vuelve también su significado? The Beatles, Metallica y Maluma con Farina."
gist:
  holds: "Que dos pasajes se parezcan no dice si el motivo conserva su sentido: una promesa y su rechazo son el par más parecido de los ocho."
  fails: "Las cuentas como reglas generales: son ocho casos elegidos a mano, y las fallas son de esta configuración."
  who: "Un modelo de OpenAI y otro de Anthropic leyeron los pasajes. Nadie más ha validado sus etiquetas."
  listen:
    - { label: "Puesto Pa' Ti", url: "https://music.apple.com/us/album/puesto-pa-ti-feat-farina/1461912465?i=1461912747" }
    - { label: "And I Love Her", url: "https://music.apple.com/us/album/and-i-love-her/1441164416?i=1441164421" }
    - { label: "Welcome Home (Sanitarium)", url: "https://music.apple.com/us/album/welcome-home-sanitarium/1275600311?i=1275600556" }
readerGuide:
  summary: "En «Puesto Pa’ Ti», una promesa y su rechazo son el par de pasajes más parecido de los ocho que se compararon. Este ensayo lee ocho retornos en The Beatles, Metallica y Maluma para ver cuándo un motivo trae de vuelta su significado, y luego prueba qué puede ver de eso un sistema que recupera pasajes por similitud y se los entrega a un modelo."
  scope: "Ocho retornos elegidos a mano en cuatro álbumes (54 pistas, 53 con letra), dos tamaños de embeddings de OpenAI y un modelo lector de OpenAI y otro de Anthropic. Se lee la letra, no la música. Las tasas de fallo son de esta configuración, y las etiquetas de los modelos no son una medida de exactitud."
  resources:
    - label: "Explora los ocho retornos y su evidencia (en inglés)"
      url: "/research/motif-arcs/returns.html"
    - label: "Revisa la convergencia, la divergencia y los controles de frases (en inglés)"
      url: "/research/motif-arcs/convergence.html"
---

Alguien promete cambiar. Unos pasajes después, la persona a quien se lo promete le contesta que eso ya no basta. Un modelo de embeddings compara los dos pasajes y los encuentra muy parecidos. De los ocho pares que se compararon para este ensayo, ninguno tiene una similitud tan alta como esa promesa y su rechazo.

La canción es «Puesto Pa’ Ti», de Maluma con Farina. Quise leerla junto a una declaración de amor que persiste en The Beatles y una orden que regresa después de una protesta en Metallica. En las tres algo vuelve y lo reconocemos por sus palabras. La pregunta es si vuelve también su significado, y si un sistema que busca pasajes por parecido podría darse cuenta cuando no.

Seguir un disco en su orden tiene ese atractivo: algo que llega más tarde puede devolvernos a lo que creíamos haber entendido. El peligro de encargárselo a un modelo es que cuente, con mucha fluidez, una reconciliación donde solo hay una promesa. Aquí pasó algo parecido: con otros dos pasajes de la canción, los dos modelos oyeron a una sola persona que intentaba reconciliarse, donde había dos discutiendo.

## Para decir que algo cambió, hay que decir qué

En el [estudio anterior sobre canciones que hablan del miedo](/es/post/2026-10-11-fear-songs-embeddings/) seguí lo que las canciones temen y protegen de una década a otra. Aquí me quedo dentro de la canción. Saber que un motivo es de amor o de control dice qué buscar, pero no qué está haciendo cuando vuelve: si tranquiliza, suplica, amenaza, se justifica o discute.

Al principio dejé demasiado suelta la pregunta de qué es lo que cambia. Puede ser el compromiso de quien habla, el propósito de lo que dice o lo que entiende quien lee después de oír otra voz. Peter Hühn, al discutir [qué cuenta como un evento](https://www-archiv.fdm.uni-hamburg.de/lhn/node/39.html) en un relato, separa los cambios del mundo representado de la importancia que se les da al interpretarlos. Con esa distinción en la mano, querer salir no es haber salido, y recordar una pérdida no la hace ocurrir en ese momento. En cada retorno miro entonces cuatro cosas: las palabras, qué hacen ahí, quién las dice y qué se supo o qué pasó que pudiera cambiarles la fuerza. Las palabras no tienen que ser idénticas. Una fórmula puede volver negada, y sigue siendo un retorno.

Los pasajes salen de las ediciones originales de cuatro discos: [13 pistas de *A Hard Day’s Night*](https://www.thebeatles.com/hard-days-night-0), [17 de *Abbey Road*](https://www.thebeatles.com/abbey-road), [ocho de *Master of Puppets*](https://www.metallica.com/releases/albums/master-of-puppets-album.html) y [16 de *11:11*](https://music.apple.com/us/album/11-11/1461912465). Son 54 pistas y 53 letras, porque «Orion» es instrumental. Las letras están partidas en 369 bloques ordenados de hasta seis líneas, 363 de ellos únicos. Se quitaron las líneas de una sola palabra y los rótulos de sección, así que puede faltar algún gancho breve; cuando más abajo digo «todos los bloques», me refiero a ese texto procesado.

Los ocho retornos los elegí después de una primera lectura, para que mostraran mecanismos distintos, y contar cuántos cambian describiría sobre todo mi selección. También es letra leída y no escuchada. [Elizabeth Margulis](https://collaborate.princeton.edu/en/publications/repetition/) estudia cómo un sonido que se repite puede percibirse de otra manera, y nada de eso se mide aquí.

Además de mi lectura hay otras dos, la de un modelo de OpenAI y la de uno de Anthropic, que clasifican cada retorno. Las etiquetas que más aparecen son *estable* y *recontextualizado*, que quiere decir que lo que rodea al motivo le cambió el sentido. Las uso para discutir con mi lectura, no para decidirla.

## En The Beatles, dos retornos persisten y dos vuelven con algo más

«And I Love Her» resiste mi deseo de encontrar un drama, y por eso empiezo por ella. La voz ofrece afecto y recibe ternura; después afirma que el vínculo durará, y la declaración regresa junto a imágenes del cielo nocturno. Entre una aparición y la otra no hay pérdida, ni separación, ni reconciliación. La permanencia es algo que afirma quien canta, no un resultado que la canción haya demostrado, y viene con una condición, que es seguir cerca de la persona amada. Repetir la declaración ya hace algo: puede tranquilizar al otro o sostener la confianza de quien habla. Pero llamarlo giro explicaría menos que aceptar su constancia. Los dos lectores lo clasifican como estable, tanto si reciben solo los dos bloques del retorno como si reciben todos.

{{< figure class="wide" link="/img/motif-arcs/es/returns-beatles.svg" src="/img/motif-arcs/es/returns-beatles.svg" alt="Cuatro lecturas cercanas de The Beatles muestran una seguridad estable, el reconocimiento del amor, la incertidumbre sobre el futuro y un cambio en la valoración de no tener destino" caption="Interpretaciones del autor, con identificadores de la fuente. Cada fila señala la primera aparición, el contexto pertinente y el retorno elegido. El contexto puede estar dentro de uno de los bloques objetivo. Las columnas no representan tres acontecimientos sucesivos." >}}

En «I’m Happy Just to Dance with You», al principio basta con bailar, y la voz pone límites a la intimidad física. Cerca del final, la frase que vuelve viene acompañada del amor. Debo tener cuidado con llamarlo descubrimiento, porque el comienzo ya lo anticipa; el final lo reconoce de forma explícita. Los límites siguen en pie y el baile conserva casi todo lo que se le permitía ser, solo que ahora es también la ocasión en que alguien admite lo que siente. Los dos lectores lo llaman recontextualizado, con los dos bloques o con todos.

«Something» me hizo retirar una lectura que quería defender. La [letra](https://www.thebeatles.com/something) afirma un deseo de quedarse y más adelante admite que no sabe si el amor crecerá. Al principio describí esa duda como un matiz al compromiso que regresa. Pero el compromiso hablaba del presente, y nunca había prometido conocer el futuro. Se puede querer quedarse hoy sin saber qué pasará después, y la canción dice las dos cosas sin que una corrija a la otra. Con todos los bloques, los dos lectores lo llaman estable. Su voto no zanja la interpretación, aunque sí me dio una razón para desconfiar de mi entusiasmo por encontrar un giro.

El cambio más claro de los cuatro está en «You Never Give Me Your Money». La frase «nowhere to go» aparece primero entre dinero agotado y trabajo perdido. En el bloque siguiente la acompaña una descripción positiva de esa misma condición. No hace falta que las circunstancias sean otras: no tener a dónde ir puede ser un futuro cerrado y puede ser estar libre de obligaciones. La escena de partida tienta como explicación, pero cuando vuelve la frase la canción todavía no ha llegado a ella; tampoco es seguro que el montaje cuente la vida de una sola persona. Los dos lectores lo llaman recontextualizado con cualquiera de los tres contextos que recibieron.

## En Metallica, la orden vuelve después de la queja y sigue siendo una orden

En «Master of Puppets», la fuerza que domina habla con órdenes y alardes. Más adelante, una voz dependiente le reclama la promesa que recibió. Después de esa protesta regresa la declaración de control. La postura del amo no ha cambiado; lo que ha cambiado es que ya oímos una queja desde adentro de la relación.

Una plantilla narrativa conocida haría de esa protesta el comienzo de una emancipación. La letra no me da ese resultado. La orden sobrevive al reclamo, y la repetición puede transmitir lo que es seguir atrapado después de haber reconocido el engaño.

Este caso fue también el que más puso a prueba mi planteamiento. Hubo dos pasadas sobre los ocho retornos. En la primera, el lector podía tomar como objetivo otra aparición del motivo, y los dos proveedores llamaron recontextualizado a este retorno cuando tuvieron todos los bloques. En la segunda, los dos pasajes quedaron fijados, y con los mismos bloques a la vista ambos lo llamaron estable. Entre una y otra cambiaron a la vez la definición del objetivo y las instrucciones para vincular los pasajes y para abstenerse, así que no se puede saber cuál de esos cambios pesó. La diferencia, sin embargo, se entiende. Si la pregunta es por el amo, sigue donde estaba. Si es por la relación, ahora hay una objeción dentro de ella. Salvo donde lo digo, las etiquetas de este texto son de la segunda pasada.

{{< figure class="wide" link="/img/motif-arcs/es/returns-metallica.svg" src="/img/motif-arcs/es/returns-metallica.svg" alt="Master of Puppets sitúa la protesta de una voz dependiente entre mandatos que vuelven; Sanitarium sitúa una súplica repetida dentro de un conflicto entre encierro y cuidado" caption="El par objetivo se mantiene separado del material que lo rodea. En Sanitarium, la imaginería violenta más explícita aparece después del retorno elegido; no es un puente causal anterior." >}}

«Welcome Home (Sanitarium)» enfrenta el cuidado con la coerción. La súplica de que dejen en paz a quien habla está rodeada de encierro, juicios intrusivos, promesas institucionales de tranquilidad y resistencia colectiva, y en ese entorno puede sonar más desafiante cuando vuelve. Un paso limpio de la pasividad a la acción sería demasiado cómodo, porque la ira ya está al comienzo y la imagen violenta más explícita solo aparece después del retorno.

Con todos los bloques, los dos lectores lo llaman recontextualizado y discrepan en si las dos súplicas son de la misma voz. Parte de su prosa se defiende peor que su etiqueta. Una lectura con menos contexto acepta como un juicio exacto lo que la institución dice de sí misma, y otras funden la voz de quien está encerrado con la del grupo.

## En «Puesto Pa’ Ti», la promesa vuelve con un no adentro

«HP» me sirve de control contra las ganas de ver cambios en todas partes. El narrador describe varias veces a una mujer que no busca novio después de una traición. Hay tensión ahí, porque el esfuerzo por olvidar todavía se organiza alrededor de que el ex la vea, pero nada muestra que su preferencia se revierta. La oferta directa del observador llega después del estribillo elegido. Puedo preguntar qué tiene que ver su propio interés con la manera en que cuenta la autonomía de ella. No puedo deducir que ella acepte. Los dos lectores lo dejan como estable, con los dos bloques del retorno o con todos.

{{< figure class="wide" link="/img/motif-arcs/es/returns-maluma.svg" src="/img/motif-arcs/es/returns-maluma.svg" alt="HP distingue la autonomía declarada de una mujer de la oferta de un observador; Puesto Pa Ti sitúa una respuesta negada después de una promesa y un recuerdo de abandono" caption="El retorno de Puesto Pa’ Ti es el caso más claro de la selección de una fórmula recurrente discutida por otro rol. En HP, la oferta final del narrador no demuestra que la mujer cambie su preferencia." >}}

En «Puesto Pa’ Ti» sí hay una respuesta. Una voz se disculpa y promete cambiar de hábitos y comprometerse. La parte herida recuerda el abandono, discute que la disculpa alcance y contesta la fórmula con su versión negada. La promesa se reconoce cuando vuelve, y ahora forma parte de una disputa sobre si ofrecer algo da derecho a la reconciliación.

Un puntaje de sentimiento podría decir que un pasaje es más negativo que el otro. No diría que ahora habla otra persona, ni que esa persona puede negarse. Si alguna de las dos cambia de opinión, queda abierto. Lo que la canción sí muestra son dos roles enfrentados. El bloque que vuelve mezcla además la negativa con el compromiso original, de modo que ni siquiera una etiqueta de voz por bloque alcanza para describirlo. Con todos los bloques, los dos lectores lo llaman recontextualizado y se lo atribuyen a un rol distinto del que hizo la promesa.

Así que hay al menos tres maneras de volver cambiado. En la canción del dinero cambia cuánto vale una condición; en la del amo, lo que sabemos de una orden que sigue igual; en el dúo, contesta otra persona. Y en «And I Love Her» y «HP» la postura persiste, que también es una respuesta que un método tiene que poder dar. ¿Cuánto de esto se ve sin leer?

## Una etiqueta de tema no dice qué hace el motivo

Lo primero que se le puede pedir a un modelo es que diga de qué trata cada canción. En un piloto anterior, los dos proveedores anotaron las canciones de los cuatro discos con una lista fija de motivos. La figura cuenta un motivo una vez por canción, siempre que la anotación cite pasajes que existen.

{{< figure class="wide" link="/img/motif-arcs/es/convergence-theme-overlap.svg" src="/img/motif-arcs/es/convergence-theme-overlap.svg" alt="Para cada álbum y motivo, el gráfico separa las canciones elegidas por ambos lectores de las elegidas solo por uno, con la intersección sobre la unión" caption="Una selección compartida exige el mismo motivo en la misma canción. Jaccard divide esa intersección por las canciones elegidas por cualquiera de los dos lectores. Los denominadores por álbum son 13, 17, siete canciones con letra y 16. Que un motivo no se elija no demuestra que esté ausente." >}}

A grandes rasgos, los dos ven lo mismo. OpenAI elige el control en las siete canciones con letra de *Master of Puppets* y Anthropic en seis; el vínculo aparece en 13 y nueve pistas de *A Hard Day’s Night*, y en 14 y nueve de *11:11*. De cerca se separan. La autonomía está en tres pistas de *Abbey Road* para un proveedor y en doce para el otro. Y unos totales parecidos pueden esconder canciones distintas: en *A Hard Day’s Night* OpenAI elige el control en una canción y Anthropic en dos, y no comparten ninguna. En *Abbey Road*, las diez y las seis selecciones del vínculo se reducen a cuatro canciones en común, de doce que eligió alguno de los dos.

Coincidir en la canción y en el motivo tampoco basta. De los 54 pares canción–motivo que ambos eligieron, solo 36 reciben el mismo papel. En *11:11* los dos señalan el control con frecuencia, pero OpenAI lo trata sobre todo como un medio o como algo ambivalente, y Anthropic, por lo general como un obstáculo. Promediarlos daría una figura más limpia y taparía justo lo que quiero saber, que es qué hace el motivo.

## La similitud conserva las palabras mientras la afirmación cambia

La otra opción es no preguntar por el tema y medir el parecido. Un embedding representa un pasaje como un vector, y la similitud coseno compara las direcciones de dos vectores: un valor más alto significa que están más cerca en la geometría de ese modelo. Los ocho pares se compararon con `text-embedding-3-small` y `text-embedding-3-large`, los dos con 1.024 dimensiones.

{{< figure class="wide" link="/img/motif-arcs/es/convergence-endpoints.svg" src="/img/motif-arcs/es/convergence-endpoints.svg" alt="Los cosenos de los ocho pares objetivo con ambos encoders aparecen junto a los mecanismos interpretativos propuestos y los identificadores de la fuente" caption="Los casos no están ordenados por calidad narrativa. Puesto Pa’ Ti tiene la mayor similitud entre pares objetivo en ambos encoders y contiene una respuesta negada. Los puntajes absolutos de encoders distintos no están calibrados entre sí." >}}

El par más cercano es el mismo en los dos modelos, y es el de Maluma y Farina: **0,896** en small y **0,885** en large. Eso no prueba que el modelo no entienda la negación, porque buena parte de la formulación se repite y el bloque que vuelve trae el rechazo mezclado con la disculpa. Sí muestra que un vecino muy cercano puede ser la respuesta que discute el primer pasaje.

¿Y si fuera la distancia la que delata el cambio? Con todos los bloques, los dos lectores coinciden en cuatro retornos estables y cuatro recontextualizados. En small, los estables van de 0,619 a 0,855 y los recontextualizados de 0,388 a 0,896; en large, de 0,690 a 0,848 y de 0,380 a 0,885. Unos rangos quedan dentro de los otros, y ningún umbral de coseno, en ninguna de las dos direcciones, separa los dos grupos. Son ocho casos escogidos, así que no es un benchmark, pero en ninguno de los dos modelos la distancia avisa de forma consistente que algo cambió.

{{< figure class="wide" link="/img/motif-arcs/es/convergence-trajectories.svg" src="/img/motif-arcs/es/convergence-trajectories.svg" alt="Ocho trayectorias comparan bloques sucesivos con una primera aparición fija en ambos encoders; los anillos identifican el par objetivo elegido" caption="Cada canción tiene una referencia fija, cuya similitud consigo misma es uno. Las zonas grises quedan fuera del intervalo elegido y conservan la ubicación del contexto posterior. Las curvas muestran ecos semánticos, no arcos emocionales ni puntajes de acuerdo." >}}

La figura fija la primera aparición y mide cuánto se le parece cada bloque que viene después. En «Puesto Pa’ Ti», la curva vuelve a subir en el bloque que contiene la negativa. En «Master of Puppets» hay un pico intermedio, un eco fuera del par elegido. En «You Never Give Me Your Money» el retorno queda más lejos, y ahí la lectura encuentra un cambio de valoración. La curva sirve para decidir qué pasajes abrir. Para saber quién manda y quién reclama hay que leer.

También sirve para encontrar parientes entre discos. Si se promedian los cuatro bloques únicos de «And I Love Her» y se comparan con el mejor bloque de cada pista de *Abbey Road*, la primera es «Something» con los dos modelos (0,651 y 0,678), aunque con esa regla las pistas con más bloques tienen más oportunidades. Una canción está acreditada a [Lennon–McCartney](https://www.thebeatles.com/and-i-love-her) y la otra a [George Harrison](https://www.thebeatles.com/something), así que el parecido es entre dos textos y no cuenta la vida emocional de un compositor.

### Una posibilidad puede quedar más cerca que una paráfrasis

Los bloques mezclan voces. Para mirar la negación por separado hacen falta frases más simples, y trabajos como [SemAntoNeg](https://aclanthology.org/2022.blackboxnlp-1.20/) ya plantean ese problema: distinguir una reformulación de un cambio de significado por negación o por antónimos. Escribí cuatro situaciones en inglés y español. Antes de obtener los vectores fijé para cada una una afirmación de partida, una paráfrasis, una negación y cambios de participante, tiempo, modalidad y tema, 56 frases en total. «Elena quiere quedarse en esta ciudad este año», por ejemplo, se compara con su negación y con otra manera de decir lo mismo. Negarlo no afirma que Elena quiera irse.

{{< figure class="wide" link="/img/motif-arcs/es/convergence-controlled-negation.svg" src="/img/motif-arcs/es/convergence-controlled-negation.svg" alt="Ocho plantillas bilingües comparan el coseno de la paráfrasis y el de la negación con la afirmación de partida, en small y large, con sus márgenes pareados" caption="El margen es el coseno de la paráfrasis menos el de la negación. Small tiene tres márgenes negativos entre ocho plantillas, uno de ellos casi un empate; large no tiene ninguno. Son cuatro situaciones escritas por el autor y traducidas a dos idiomas. No se ajustó ningún umbral y los conteos no estiman una exactitud general." >}}

En small, la negación queda más cerca de la afirmación que la paráfrasis en tres de las ocho plantillas: un caso casi empatado sobre quedarse y las dos versiones de un permiso para salir. En large no ocurre en ninguna. Es una ventaja de large con este criterio y estas frases, en las que la negación cambia menos palabras que la paráfrasis y las traducciones comparten situación.

Con la posibilidad ocurre en los dos modelos. En siete de las ocho plantillas de cada modelo, decir que algo *puede* ser queda más cerca de la afirmación que repetirla con otras palabras. Que alguien pueda aceptar una disculpa no demuestra que la haya aceptado. Es la distinción que pierde una lectura apresurada cuando convierte una promesa en reconciliación. Las 56 frases, con sus contrastes, están en el [explorador de convergencia y divergencia](/research/motif-arcs/convergence.html) (en inglés).

### El promedio de una canción olvida el orden

Hay una pérdida anterior a todas estas comparaciones. Si se promedian los vectores de los bloques de una canción, el resultado es el mismo al derecho y al revés. Es una propiedad del promedio (mean pooling) y no quiere decir que el modelo ignore el orden de las palabras dentro de un pasaje. Pero a ese promedio ya no se le puede preguntar qué pasó entre una aparición y la otra. Un mapa en dos dimensiones pierde por otro lado: las dos primeras componentes principales conservan el 15,4 % y el 17,3 % de la varianza.

{{< figure class="wide" link="/img/motif-arcs/es/pca-variance.svg" src="/img/motif-arcs/es/pca-variance.svg" alt="Varianza explicada acumulada de las primeras componentes principales en los dos modelos de embeddings" caption="Las dos primeras componentes principales conservan el 15,4 % y el 17,3 % de la varianza. Una imagen de dimensión reducida es una vista parcial; sus ejes no representan automáticamente un argumento." >}}

## El modelo puede citar lo que no ha leído

Si la similitud propone los pasajes, falta ver qué hace con ellos un modelo de lenguaje. En la generación aumentada por recuperación (RAG), el modelo recibe pasajes de la fuente para contestar con ellos. En este experimento, por cada retorno, cada proveedor recibió uno de tres contextos: los dos bloques que eligió una búsqueda densa dentro de la canción, los dos bloques del retorno, escogidos a mano, o todos los bloques. La pregunta nombraba siempre los identificadores de los dos pasajes que había que comparar, aunque su texto no hubiera llegado, y las instrucciones pedían abstenerse si faltaba la evidencia.

{{< figure class="wide" link="/img/motif-arcs/es/targeted-langgraph-workflow.svg" src="/img/motif-arcs/es/targeted-langgraph-workflow.svg" alt="El flujo de LangGraph ejecutado recupera candidatos de la letra, aplica una política de evidencia, vincula los pasajes objetivo, interpreta y comprueba los identificadores citados antes de una comparación separada" caption="La implementación registra los identificadores expuestos y las comprobaciones de la fuente. Comparar una cita con los identificadores suministrados confirma que su texto estuvo a disposición del modelo. No establece que el texto respalde la interpretación." >}}

Es un flujo acotado, en el sentido de la [documentación de LangGraph](https://docs.langchain.com/oss/python/langgraph/workflows-agents): los pasos están prescritos, y lo que aporta es una traza donde se puede ver qué texto recibió cada respuesta. Lo que compara es el acceso a la evidencia. No prueba el orden, que es lo que estudian [ChronoRAG](https://arxiv.org/abs/2508.18748) y [NAREOR](https://arxiv.org/abs/2104.06669). Aquí los bloques van siempre en el orden de la fuente, y entre un contexto y otro cambian a la vez cuánto texto llega y cuál, así que tampoco aísla el efecto de un pasaje intermedio.

{{< figure class="wide" link="/img/motif-arcs/es/return-evidence-exposure.svg" src="/img/motif-arcs/es/return-evidence-exposure.svg" alt="Ocho mapas de exposición por canción comparan los dos primeros bloques recuperados, los extremos seleccionados y todos los bloques conservados" caption="La búsqueda densa de dos bloques conserva ambos objetivos en tres de ocho casos. Los anillos dorados vacíos señalan un objetivo cuyo texto no se suministró. Las otras políticas conservan sus objetivos por construcción." >}}

La búsqueda, hecha con los vectores de small, conservó los dos pasajes en tres de los ocho casos. Lo que pasó en los demás está en la primera fila:

| Política de evidencia | Ambos objetivos suministrados, casos | Respuestas que citan un ID no expuesto | Respuestas que pasan las comprobaciones del ID citado y de vinculación de objetivos |
| --- | ---: | ---: | ---: |
| Dos bloques densos | 3/8 | 8/16 | 7/16 |
| Extremos seleccionados | 8/8 por diseño | 0/16 | 16/16 |
| Todos los bloques conservados de la canción | 8/8 por diseño | 0/16 | 16/16 |

**Ocho de las dieciséis** respuestas con búsqueda densa citan un identificador cuyo texto nunca recibieron. A diez les faltaba al menos uno de los dos pasajes, y siete de esas diez dieron de todos modos una relación, pese a la instrucción de abstenerse. De las tres que se abstuvieron, dos también citaron material que no tenían.

La pregunta traía los identificadores, así que una respuesta podía copiarlos. ¿De dónde salió la interpretación que los acompañaba? Pudo ser memoria, inferencia o un patrón familiar, y esta ejecución no permite saberlo. Lo que se ve es que pedir la abstención no alcanzó, y que una comprobación que solo mirara si el identificador existe en el corpus habría dado por buenas esas citas. Con los otros dos contextos no ocurre ninguna vez, y en ellos los pasajes llegan por diseño. La tasa es de esta configuración, no de RAG en general: son 48 celdas con 42 entradas distintas, un tope de 1.000 tokens por respuesta y ninguna repetición planificada para medir cuánto varían.

### Con dos bloques recuperados, dos voces se volvieron una

En la primera pasada, con solo dos bloques similares de «Puesto Pa’ Ti», los dos proveedores fundieron la negativa y la súplica en una sola voz que avanzaba hacia la reconciliación. Coincidieron, y borraron el desacuerdo de la canción. Un resumen así puede conservar todo el vocabulario del amor y el perdón y perder de vista quién puede aceptar.

{{< figure class="wide" link="/img/motif-arcs/es/targeted-rag-comparison.svg" src="/img/motif-arcs/es/targeted-rag-comparison.svg" alt="Comparación de ocho por seis de las etiquetas de relación y de voz sin procesar, con tres políticas de contexto y dos proveedores; los contratos de fuente fallidos aparecen con borde rojo" caption="Los marcos rojos conservan la respuesta tal como salió y señalan que falló la comprobación de citas o de vinculación de objetivos. Las etiquetas estable, recontextualizado y voz distinta responden a aspectos diferentes de la lectura; el acuerdo no es un puntaje de exactitud." >}}

En la segunda pasada, ir de los dos bloques del retorno a la canción completa deja iguales **14 de las 16** etiquetas de relación. Las dos que cambian son de «Puesto Pa’ Ti»: OpenAI pasa de estable a recontextualizado, y Anthropic, de contraste de voces a recontextualizado. En varias de las otras canciones, como la del baile, los bloques de seis líneas ya traían la diferencia. Más contexto solo cambió la etiqueta de la relación en la canción donde dos personas discuten.

### Dos lectores pueden dar el mismo veredicto por razones distintas

{{< figure class="wide" link="/img/motif-arcs/es/convergence-agreement.svg" src="/img/motif-arcs/es/convergence-agreement.svg" alt="El acuerdo entre proveedores se compara por relación, voz y categoría del suceso: de siete a ocho, de ocho a siete y de tres a dos casos coincidentes" caption="Cada conteo se refiere a etiquetas de los proveedores que coinciden entre ocho casos con las dos políticas. No son ensayos repetidos ni estimaciones de exactitud. Las categorías de suceso heredadas mezclan dimensiones y no ofrecen una medida limpia de comprensión narrativa." >}}

Con la canción completa, los lectores coinciden en la relación en los ocho casos, uno más que con los dos bloques. Al mismo tiempo, el acuerdo sobre la voz baja de ocho a siete, y el de la categoría del suceso, de tres a dos. En «Sanitarium» llegan a la misma etiqueta, y solo OpenAI oye una voz distinta.

Que en los sucesos coincidan tan poco quizá diga más de la pregunta que de los lectores. Las opciones eran `actual`, `recalled`, `quoted`, `hypothetical`, `none` y `unclear`, y un hecho citado o recordado también puede haber ocurrido. La categoría obligaba a escoger entre cosas que pueden ser ciertas a la vez. Más votos no arreglan eso; hay que rehacer la pregunta. El [explorador de evidencia](/research/motif-arcs/returns.html) (en inglés) pone lado a lado los pasajes, los contextos, las lecturas y las citas que fallaron, con paráfrasis en lugar de letras.

## Anotar quién habla y comprobar qué recibió el modelo

En estos ocho casos, el motivo a veces trae de vuelta su significado y a veces trae solo las palabras. La similitud no distingue una cosa de la otra, y un modelo que cita el pasaje correcto puede no haberlo recibido.

{{< figure class="wide" link="/img/motif-arcs/es/embeddings-to-rag.svg" src="/img/motif-arcs/es/embeddings-to-rag.svg" alt="Un recorrido conceptual conecta pasajes ordenados de la letra, un espacio de embeddings, evidencia seleccionada y una afirmación narrativa comprobada" caption="Las tres tareas siguen conectadas: encontrar un posible eco, recuperar la evidencia que lo rodea y justificar la relación. Un vecino en el espacio de embeddings aporta el primer paso." >}}

Lo que propongo es usar la similitud como un puntero hacia los pasajes que hay que abrir. Encima va una segunda capa, un grafo donde cada nodo es una afirmación con su voz y cada enlace dice si esa afirmación reafirma otra, la matiza, la objeta, la responde o le da una razón. De cada afirmación habría que anotar por separado quién la hace, de qué tiempo habla y con cuánto compromiso se presenta, que es lo que la categoría de sucesos juntaba en una sola casilla.

{{< figure class="wide" link="/img/motif-arcs/es/convergence-argument-map.svg" src="/img/motif-arcs/es/convergence-argument-map.svg" alt="Mapas editoriales de proposiciones de Something, Master of Puppets y Puesto Pa Ti distinguen la persistencia, la compatibilidad y una objeción de otro rol" caption="Los identificadores de la fuente apoyan una interpretación del autor. Los enlaces nombran relaciones interpretativas propuestas y no prueban causalidad. Puesto Pa’ Ti separa intervenciones que comparten un bloque. En Master of Puppets, el rol que controla se infiere de cómo se dirige a la persona dependiente." >}}

Estos mapas están hechos a mano; sus posiciones no las aprendió ningún modelo. En «Something», las dos afirmaciones hablan de tiempos distintos y pueden sostenerse juntas. En «Master of Puppets», la orden persiste mientras alguien objeta su autoridad. En «Puesto Pa’ Ti», una voz rechaza lo que la otra ofrece, y tenerlas separadas impide contar ese intercambio como la evolución emocional de una sola persona.

El flujo que se ejecutó ya comprueba que cada ID citado esté entre los de los pasajes que recibió el modelo. Cualquier RAG debería hacerlo. Confirma que el pasaje estaba disponible, no que sostenga la interpretación. Le faltaría separar los turnos de cada voz y registrar sus afirmaciones; cuando no encuentre una voz necesaria, volver a buscar o detenerse; y si los lectores discrepan sobre quién habla, guardar las dos versiones con sus fuentes. Ese grafo todavía no existe.

Tampoco se han hecho las comparaciones que dirían si funciona. Todas necesitan el mismo par de pasajes en cada condición y los criterios fijados antes de mirar. Una es partir las mismas intervenciones por voz en vez de por seis líneas, con los ganchos de una palabra incluidos, y ver si la negativa se recupera. Otra es entregar los mismos pasajes en orden y permutados, con el mismo presupuesto. También se puede quitar solo el pasaje al que le atribuimos la razón, poner otro de tamaño similar y mirar si la interpretación pierde su apoyo. El control de frases pide más paráfrasis y negaciones con otros alcances, y hay que apartar casos nuevos antes de ajustar nada. Y queda la voz cantada, que aquí solo existe por escrito: qué cambia al agregar la música, o al preguntarle a quien escucha.

Todo esto cuesta el trabajo que la similitud prometía ahorrar. Alguien tiene que separar a mano las voces que comparten un bloque, y hay que aceptar un sistema que a veces responda que le falta una y no conteste más. En «Puesto Pa’ Ti», la que se perdió era la que decía que no.

<details>
<summary><strong>Registro del experimento y límites prácticos</strong></summary>

El piloto original, que abarcaba los álbumes completos, se conserva junto a las dos pasadas exploratorias sobre los ocho retornos. Usó `gpt-5.4-mini` y `claude-haiku-4-5-20251001`, 106 anotaciones de canciones, 48 respuestas de RAG sobre álbumes, un harness sintético de 64 celdas escrito por el autor y dos tamaños de embeddings de OpenAI con 1.024 dimensiones. El tope de salida original del RAG, de 250 tokens, truncó trece respuestas de Anthropic; las dos pasadas sobre los retornos usan un tope mayor e igual para ambos. Las comparaciones entre proveedores describen aquí estas configuraciones concretas, no el mejor rendimiento disponible de cada uno.

Las anotaciones originales de canciones coincidieron menos en la postura (21 de 51 pares con valores válidos), y quince de las 106 anotaciones fallaron al menos una comprobación del esquema completo. El perfil de motivos de arriba revisa los identificadores de cada motivo por separado; no toma como verdad de referencia las anotaciones que fallaron el esquema completo. Retirar los metadatos tampoco anonimizó del todo las letras conocidas: los proveedores identificaron once de dieciséis muestras en la prueba de reconocimiento.

Las dos pasadas sobre los retornos tienen 48 celdas y 42 condiciones de entrada distintas cada una. Solo la segunda fijó el par de pasajes; en la primera el objetivo quedaba abierto. Los casos y los cambios de instrucciones son posteriores a la inspección del piloto, así que ninguna de las dos es una confirmación con casos que no se hubieran visto antes. Las consultas parten de descripciones del motivo escritas por el analista, y la búsqueda densa usa los vectores de la letra original, no las anotaciones del piloto. Los tres contextos tienen presupuestos de entrada distintos, de modo que no se comparan a igual costo de tokens.

Entre las dos pasadas suman 90 llamadas completadas a los proveedores: en cada una, tres solicitudes idénticas y simultáneas se enviaron antes de que se llenara la caché, mientras que tres celdas reutilizaron un resultado. Esos duplicados incidentales no forman una evaluación estocástica planificada. La función que hace las solicitudes ahora bloquea los envíos idénticos para evitar esa carrera en ejecuciones posteriores. El diagnóstico de frases añadió dos solicitudes de embeddings para 56 frases originales, con el diseño fijado y revisado antes de obtener los vectores. Su costo local estimado fue de USD 0,0000993; el registro acumulado es de USD 0,59965462 según las tarifas configuradas, y no es una factura del proveedor.

Las letras y los recibos sin procesar de los proveedores permanecen en la caché privada. Los artefactos públicos contienen metadatos de la fuente, métricas, salidas categóricas y paráfrasis breves, sin los campos que repetían palabras de la fuente. El corpus se seleccionó de forma deliberada, y artista, época, idioma y forma del álbum están confundidos entre sí. Estas decisiones permiten comparar casos, no hacer estimaciones de población. Ningún voto de un modelo aporta etiquetas de referencia independientes para las interpretaciones, y no se midió ninguna característica acústica.

</details>
