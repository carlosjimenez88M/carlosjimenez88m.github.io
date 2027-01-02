---
author: Carlos Daniel Jiménez
date: 2026-10-16T00:00:00-06:00
lastmod: 2027-01-01
title: "Una promesa y su rechazo en Maluma, el par más parecido de ocho"
description: "De ocho pasajes que regresan en los Beatles, Metallica y Maluma, el par que dos modelos de embeddings ven más parecido contiene una promesa y su rechazo."
categories: ["Music Analysis", "Engineering"]
tags: ["embeddings", "music", "lyrics", "narrative", "RAG", "LangGraph", "evaluation"]
draft: false
images: ["/img/social/motif-returns.png"]
socialImageAlt: "Una promesa y su rechazo en Maluma, el par más parecido de ocho"
gist:
  holds: "Que dos pasajes se parezcan no dice si el motivo conserva su sentido: una promesa y su rechazo son el par más parecido de los ocho."
  fails: "Las cuentas como reglas generales: son ocho casos elegidos a mano, y los fallos son de esta configuración."
  who: "Las lecturas de cerca y las 56 frases de prueba las redactó una IA y las revisé yo. Un modelo de OpenAI y otro de Anthropic clasificaron además los pasajes. Ninguna otra persona ha revisado nada de esto."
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

Alguien promete cambiar. Unos pasajes después, la persona a quien se lo promete le contesta que eso ya no basta. Un modelo de embeddings, que convierte cada texto en una lista de números para poder compararlo con otro, encuentra muy parecidos los dos pasajes. De los ocho pares que se compararon para este ensayo, ninguno tiene una similitud tan alta como esa promesa y su rechazo.

La canción es «Puesto Pa’ Ti», de Maluma con Farina. Quise leerla junto a una declaración de amor que persiste en The Beatles y una orden que regresa después de una protesta en Metallica. En las tres algo vuelve y lo reconocemos por sus palabras. La pregunta es si vuelve también su significado, y si un sistema que busca pasajes por parecido podría darse cuenta cuando no.

Seguir un disco en su orden tiene ese atractivo: algo que llega más tarde puede devolvernos a lo que creíamos haber entendido. El peligro de encargárselo a un modelo es que cuente, con mucha fluidez, una reconciliación donde solo hay una promesa. Aquí pasó algo parecido: con otros dos pasajes de la canción, los dos modelos oyeron a una sola persona que intentaba reconciliarse, donde había dos discutiendo.

## Para decir que algo cambió, hay que decir qué

En el [estudio anterior sobre canciones que hablan del miedo](/es/post/2026-10-11-fear-songs-embeddings/) seguí lo que las canciones temen y protegen de una década a otra. Aquí me quedo dentro de la canción. Saber que un motivo es de amor o de control dice qué buscar, pero no qué está haciendo cuando vuelve: si tranquiliza, suplica, amenaza, se justifica o discute.

Al principio dejé demasiado suelta la pregunta de qué es lo que cambia. Puede ser el compromiso de quien habla, el propósito de lo que dice o lo que entiende quien lee después de oír otra voz. Peter Hühn, al discutir [qué cuenta como un evento](https://www-archiv.fdm.uni-hamburg.de/lhn/node/39.html) en un relato, separa los cambios del mundo representado de la importancia que se les da al interpretarlos. Con esa distinción en la mano, querer salir no es haber salido, y recordar una pérdida no la hace ocurrir en ese momento. En cada retorno miro entonces cuatro cosas: las palabras, qué hacen ahí, quién las dice y qué se supo o qué pasó que pudiera cambiarles la fuerza. Las palabras no tienen que ser idénticas. Una fórmula puede volver negada, y sigue siendo un retorno.

Los pasajes salen de las ediciones originales de cuatro discos: [13 pistas de *A Hard Day’s Night*](https://www.thebeatles.com/hard-days-night-0), [17 de *Abbey Road*](https://www.thebeatles.com/abbey-road), [ocho de *Master of Puppets*](https://www.metallica.com/releases/albums/master-of-puppets-album.html) y [16 de *11:11*](https://music.apple.com/us/album/11-11/1461912465). Son 54 pistas y 53 letras, porque «Orion» es instrumental. Las letras están partidas en 369 bloques ordenados de hasta seis líneas, 363 de ellos únicos. Se quitaron las líneas de una sola palabra y los rótulos de sección, así que puede faltar algún gancho breve; cuando más abajo digo «todos los bloques», me refiero a ese texto procesado.

Los ocho retornos los elegí después de una primera lectura, para que mostraran mecanismos distintos, y contar cuántos cambian describiría sobre todo mi selección. También es letra leída y no escuchada. [Elizabeth Margulis](https://collaborate.princeton.edu/en/publications/repetition/) estudia cómo un sonido que se repite puede percibirse de otra manera, y nada de eso se mide aquí.

Las ocho lecturas que siguen las redactó una IA y las revisé yo; cuando digo «mi lectura», hablo de esa. Hay otras dos, la de un modelo de OpenAI y la de uno de Anthropic, que clasifican cada retorno. Son modelos pequeños, `gpt-5.4-mini` y Claude Haiku 4.5. Las etiquetas que más aparecen son *estable* y *recontextualizado*, que quiere decir que lo que rodea al motivo le cambió el sentido. Las uso para discutir con mi lectura, no para decidirla.

## En The Beatles, dos retornos persisten y dos vuelven con algo más

«And I Love Her» se resiste a que le encuentren un drama, y por eso va primero. La voz ofrece afecto y recibe ternura; después afirma que el vínculo durará, y la declaración regresa junto a imágenes del cielo nocturno. Entre una aparición y la otra no hay pérdida, ni separación, ni reconciliación. La permanencia es algo que afirma quien canta, no un resultado que la canción haya demostrado, y viene con una condición, que es seguir cerca de la persona amada. Repetir la declaración ya hace algo: puede tranquilizar al otro o sostener la confianza de quien habla. Pero llamarlo giro explicaría menos que aceptar su constancia. Los dos lectores lo clasifican como estable, tanto si reciben solo los dos bloques del retorno como si reciben todos.

{{< figure class="wide" link="/img/motif-arcs/es/returns-beatles.svg" src="/img/motif-arcs/es/returns-beatles.svg" alt="Cuatro lecturas cercanas de The Beatles muestran una seguridad estable, el reconocimiento del amor, la incertidumbre sobre el futuro y un cambio en la valoración de no tener destino" caption="Las lecturas de cerca. Cada fila tiene la primera aparición, el contexto pertinente y el retorno elegido, con el número del bloque de donde salen (B002 es el segundo bloque de la canción). El contexto puede estar dentro del mismo retorno, así que no son tres hechos sucesivos." >}}

En «I’m Happy Just to Dance with You», al principio basta con bailar, y la voz pone límites a la intimidad física. Cerca del final, la frase que vuelve viene acompañada del amor. Debo tener cuidado con llamarlo descubrimiento, porque el comienzo ya lo anticipa; el final lo reconoce de forma explícita. Los límites siguen en pie y el baile conserva casi todo lo que se le permitía ser, solo que ahora es también la ocasión en que alguien admite lo que siente. Los dos lectores lo llaman recontextualizado, con los dos bloques o con todos.

«Something» le costó al ensayo una lectura. La [letra](https://www.thebeatles.com/something) afirma un deseo de quedarse y más adelante admite que no sabe si el amor crecerá. El primer borrador describía esa duda como un matiz al compromiso que regresa. Pero el compromiso hablaba del presente, y nunca había prometido conocer el futuro. Se puede querer quedarse hoy sin saber qué pasará después, y la canción dice las dos cosas sin que una corrija a la otra. Con todos los bloques, los dos lectores lo llaman estable. Su voto no zanja la interpretación, aunque sí es una razón para desconfiar del entusiasmo por encontrar un giro.

El cambio más claro de los cuatro está en «You Never Give Me Your Money». La frase «nowhere to go» aparece primero entre dinero agotado y trabajo perdido. En el bloque siguiente la acompaña una descripción positiva de esa misma condición. No hace falta que las circunstancias sean otras: no tener a dónde ir puede ser un futuro cerrado y puede ser estar libre de obligaciones. La escena de partida tienta como explicación, pero cuando vuelve la frase la canción todavía no ha llegado a ella; tampoco es seguro que el montaje cuente la vida de una sola persona. Los dos lectores lo llaman recontextualizado con cualquiera de los tres contextos que recibieron.

## En Metallica, la orden vuelve después de la queja y sigue siendo una orden

En «Master of Puppets», la fuerza que domina habla con órdenes y alardes. Más adelante, una voz dependiente le reclama la promesa que recibió. Después de esa protesta regresa la declaración de control. La postura del amo no ha cambiado; lo que ha cambiado es que ya oímos una queja desde adentro de la relación.

Una plantilla narrativa conocida haría de esa protesta el comienzo de una emancipación. La letra no me da ese resultado. La orden sobrevive al reclamo, y la repetición puede transmitir lo que es seguir atrapado después de haber reconocido el engaño.

Este caso fue también el que más puso a prueba mi planteamiento. Hubo dos pasadas sobre los ocho retornos. En la primera, el lector podía tomar como objetivo otra aparición del motivo, y los dos proveedores llamaron recontextualizado a este retorno cuando tuvieron todos los bloques. En la segunda, los dos pasajes quedaron fijados, y con los mismos bloques a la vista ambos lo llamaron estable. Entre una y otra cambiaron a la vez la definición del objetivo y las instrucciones para vincular los pasajes y para abstenerse, así que no se puede saber cuál de esos cambios pesó. La diferencia, sin embargo, se entiende. Si la pregunta es por el amo, sigue donde estaba. Si es por la relación, ahora hay una objeción dentro de ella. Salvo donde lo digo, las etiquetas de este texto son de la segunda pasada.

{{< figure class="wide" link="/img/motif-arcs/es/returns-metallica.svg" src="/img/motif-arcs/es/returns-metallica.svg" alt="Master of Puppets sitúa la protesta de una voz dependiente entre mandatos que vuelven; Sanitarium sitúa una súplica repetida dentro de un conflicto entre encierro y cuidado" caption="En Sanitarium, la imagen violenta más explícita llega después del retorno elegido, así que no puede ser lo que lo cambia." >}}

«Welcome Home (Sanitarium)» enfrenta el cuidado con la coerción. La súplica de que dejen en paz a quien habla está rodeada de encierro, juicios intrusivos, promesas institucionales de tranquilidad y resistencia colectiva, y en ese entorno puede sonar más desafiante cuando vuelve. Un paso limpio de la pasividad a la acción sería demasiado cómodo, porque la ira ya está al comienzo y la imagen violenta más explícita solo aparece después del retorno.

Con todos los bloques, los dos lectores lo llaman recontextualizado y discrepan en si las dos súplicas son de la misma voz. Parte de su prosa se defiende peor que su etiqueta. Incluso con la canción entera a la vista, el modelo de Anthropic da por correcto el juicio de quienes observan a la persona encerrada y toma el aislamiento por una protección necesaria, cuando esa justificación es justo lo que la canción discute. En la primera pasada, también con todos los bloques, había pasado de la súplica de esa persona a la resistencia del grupo como si fuera una sola voz que cambia.

## En «Puesto Pa’ Ti», la promesa vuelve con un no adentro

«HP» me sirve de control contra las ganas de ver cambios en todas partes. El narrador describe varias veces a una mujer que no busca novio después de una traición. Hay tensión ahí, porque el esfuerzo por olvidar todavía se organiza alrededor de que el ex la vea, pero nada muestra que su preferencia se revierta. La oferta directa del observador llega después del estribillo elegido. Puedo preguntar qué tiene que ver su propio interés con la manera en que cuenta la autonomía de ella. No puedo deducir que ella acepte. Los dos lectores lo dejan como estable, con los dos bloques del retorno o con todos.

{{< figure class="wide" link="/img/motif-arcs/es/returns-maluma.svg" src="/img/motif-arcs/es/returns-maluma.svg" alt="HP distingue la autonomía declarada de una mujer de la oferta de un observador; Puesto Pa Ti sitúa una respuesta negada después de una promesa y un recuerdo de abandono" caption="En Puesto Pa’ Ti, otra persona discute la fórmula cuando vuelve. En HP, la oferta final del narrador no demuestra que la mujer cambie su preferencia." >}}

En «Puesto Pa’ Ti» sí hay una respuesta. Una voz se disculpa y promete cambiar de hábitos y comprometerse. La parte herida recuerda el abandono, discute que la disculpa alcance y contesta la fórmula con su versión negada. La promesa se reconoce cuando vuelve, y ahora forma parte de una disputa sobre si ofrecer algo da derecho a la reconciliación.

Un puntaje de sentimiento podría decir que un pasaje es más negativo que el otro. No diría que ahora habla otra persona, ni que esa persona puede negarse. Si alguna de las dos cambia de opinión, queda abierto. Lo que la canción sí muestra son dos roles enfrentados. El bloque que vuelve mezcla además la negativa con el compromiso original, de modo que ni siquiera una etiqueta de voz por bloque alcanza para describirlo. Con todos los bloques, los dos lectores lo llaman recontextualizado y se lo atribuyen a un rol distinto del que hizo la promesa.

Así que hay al menos tres maneras de volver cambiado. En la canción del dinero cambia cuánto vale una condición; en la del amo, lo que sabemos de una orden que sigue igual; en el dúo, contesta otra persona. Y en «And I Love Her» y «HP» la postura persiste, que también es una respuesta que un método tiene que poder dar. ¿Cuánto de esto se ve sin leer?

## Una etiqueta de tema no dice qué hace el motivo

Lo primero que se le puede pedir a un modelo es que diga de qué trata cada canción. En un piloto anterior, los dos proveedores anotaron las canciones de los cuatro discos con una lista fija de motivos. La figura cuenta un motivo una vez por canción, siempre que la anotación cite pasajes que existen.

{{< figure class="wide" link="/img/motif-arcs/es/convergence-theme-overlap.svg" src="/img/motif-arcs/es/convergence-theme-overlap.svg" alt="Para cada álbum y motivo, el gráfico separa las canciones elegidas por ambos lectores de las elegidas solo por uno, con la intersección sobre la unión" caption="Tres de los ocho motivos de la lista. Los dos lectores coinciden solo cuando eligen el mismo motivo en la misma canción; la proporción divide esas canciones entre las que eligió al menos uno de los dos (Jaccard). Un motivo que nadie eligió puede estar ahí de todos modos." >}}

Coinciden menos de lo que sugieren los totales. De los 138 pares canción–motivo que eligió al menos uno de los dos, los dos eligieron 54, el 39 %. Cuánto coinciden depende del motivo y del disco. En *Master of Puppets*, OpenAI elige el control en las siete canciones con letra, y Anthropic en seis de ellas. El vínculo lo comparten en nueve de 13 canciones de *A Hard Day’s Night* y en ocho de 15 de *11:11*, contando solo las canciones donde lo eligió al menos uno de los dos. En *Abbey Road* ese mismo motivo baja a cuatro de 12, y la autonomía está en tres canciones para OpenAI y en 12 para Anthropic. El motivo en que más coinciden no sale en la figura. Es el refugio, con cinco canciones compartidas de seis, muy pocas para decir mucho. Y unos totales parecidos pueden esconder canciones distintas: en *A Hard Day’s Night* OpenAI elige el control en una canción y Anthropic en dos, y no comparten ninguna.

Coincidir en la canción y en el motivo tampoco basta. De los 54 pares canción–motivo que ambos eligieron, solo 36 reciben el mismo papel. En *11:11* los dos señalan el control con frecuencia, pero OpenAI lo trata sobre todo como un medio o como algo ambivalente, y Anthropic, por lo general como un obstáculo. Promediarlos daría una figura más limpia y taparía justo lo que quiero saber, que es qué hace el motivo.

## La similitud conserva las palabras mientras la afirmación cambia

La otra opción es no preguntar por el tema y medir el parecido. Cada pasaje se vuelve un vector, la lista de números que le da el embedding, y la similitud coseno compara las direcciones de dos vectores: cuanto más cerca de 1, más parecidos los ve ese modelo. Los ocho pares se compararon con `text-embedding-3-small` y `text-embedding-3-large`, los dos con 1.024 dimensiones.

{{< figure class="wide" link="/img/motif-arcs/es/convergence-endpoints.svg" src="/img/motif-arcs/es/convergence-endpoints.svg" alt="Los cosenos de los ocho pares objetivo con ambos encoders aparecen junto a los mecanismos interpretativos propuestos y los identificadores de la fuente" caption="Puesto Pa’ Ti tiene el par más parecido en los dos modelos, y su segundo pasaje contiene una negativa. Cada modelo tiene su propia escala, así que un valor de small no se puede comparar con uno de large." >}}

El par más cercano es el mismo en los dos modelos, y es el de Maluma y Farina: **0,896** en small y **0,885** en large. Eso no prueba que el modelo no entienda la negación, porque buena parte de la formulación se repite y el bloque que vuelve trae el rechazo mezclado con la disculpa. Sí muestra que un vecino muy cercano puede ser la respuesta que discute el primer pasaje.

¿Y si fuera la distancia la que delata el cambio? Con todos los bloques, los dos lectores coinciden en cuatro retornos estables y cuatro recontextualizados. En small, los estables van de 0,619 a 0,855 y los recontextualizados de 0,388 a 0,896; en large, de 0,690 a 0,848 y de 0,380 a 0,885. Unos rangos quedan dentro de los otros, y ningún umbral de coseno, en ninguna de las dos direcciones, separa los dos grupos. Son ocho casos escogidos, muy pocos para estimar algo general, pero en ninguno de los dos modelos la distancia avisa de forma consistente que algo cambió.

{{< figure class="wide" link="/img/motif-arcs/es/convergence-trajectories.svg" src="/img/motif-arcs/es/convergence-trajectories.svg" alt="Ocho trayectorias comparan bloques sucesivos con una primera aparición fija en ambos encoders; los anillos identifican el par objetivo elegido" caption="Cada bloque se compara con el primer pasaje elegido, que consigo mismo da 1. Las zonas grises quedan antes o después del par elegido. Las curvas muestran parecido, no emoción." >}}

La figura fija la primera aparición y mide cuánto se le parece cada bloque que viene después. En «Puesto Pa’ Ti», la curva vuelve a subir en el bloque que contiene la negativa. En «Master of Puppets» hay un pico intermedio, un eco fuera del par elegido. En «You Never Give Me Your Money» el retorno queda más lejos, y ahí la lectura encuentra un cambio de valoración. La curva sirve para decidir qué pasajes abrir. Para saber quién manda y quién reclama hay que leer.

También sirve para encontrar parientes entre discos. Si se promedian los cuatro bloques únicos de «And I Love Her» y se comparan con el mejor bloque de cada pista de *Abbey Road*, la primera es «Something» con los dos modelos (0,651 y 0,678), aunque con esa regla las pistas con más bloques tienen más oportunidades. Una canción está acreditada a [Lennon–McCartney](https://www.thebeatles.com/and-i-love-her) y la otra a [George Harrison](https://www.thebeatles.com/something), así que el parecido es entre dos textos y no cuenta la vida emocional de un compositor.

### Una posibilidad puede quedar más cerca que una paráfrasis

Los bloques mezclan voces. Para mirar la negación por separado hacen falta frases más simples, y trabajos como [SemAntoNeg](https://aclanthology.org/2022.blackboxnlp-1.20/) ya plantean ese problema: distinguir una reformulación de un cambio de significado por negación o por antónimos. Una IA redactó frases para cuatro situaciones en inglés y español, y yo las revisé. Cada situación tiene una afirmación de partida, una paráfrasis, una negación y cambios de participante, tiempo, modalidad y tema, 56 frases en total, fijadas antes de obtener los vectores. «Elena quiere quedarse en esta ciudad este año», por ejemplo, se compara con su negación y con otra manera de decir lo mismo. Negarlo no afirma que Elena quiera irse.

{{< figure class="wide" link="/img/motif-arcs/es/convergence-controlled-negation.svg" src="/img/motif-arcs/es/convergence-controlled-negation.svg" alt="Ocho plantillas bilingües comparan el coseno de la paráfrasis y el de la negación con la afirmación de partida, en small y large, con sus márgenes pareados" caption="El margen es la similitud de la paráfrasis menos la de la negación. En small es negativo en tres de las ocho plantillas, una de ellas casi un empate; en large, en ninguna. Son cuatro situaciones en dos idiomas, no ocho pruebas independientes." >}}

En small, la negación queda más cerca de la afirmación que la paráfrasis en tres de las ocho plantillas: un caso casi empatado sobre quedarse y las dos versiones de un permiso para salir. En large no ocurre en ninguna. Es una ventaja de large con este criterio y estas frases, en las que la negación cambia menos palabras que la paráfrasis y las traducciones comparten situación.

Con la posibilidad ocurre en los dos modelos. En siete de las ocho plantillas de cada modelo, decir que algo *puede* ser queda más cerca de la afirmación que repetirla con otras palabras. Que alguien pueda aceptar una disculpa no demuestra que la haya aceptado. Es la distinción que pierde una lectura apresurada cuando convierte una promesa en reconciliación. Las 56 frases, con sus contrastes, están en el [explorador de convergencia y divergencia](/research/motif-arcs/convergence.html) (en inglés).

### El promedio de una canción olvida el orden

Hay una pérdida anterior a todas estas comparaciones. Si se promedian los vectores de los bloques de una canción, el resultado es el mismo al derecho y al revés. Es una propiedad del promedio (mean pooling) y no quiere decir que el modelo ignore el orden de las palabras dentro de un pasaje. Pero a ese promedio ya no se le puede preguntar qué pasó entre una aparición y la otra. Un mapa en dos dimensiones pierde por otro lado. Reducidos a las dos direcciones en que más difieren (las dos primeras componentes principales), estos vectores conservan el 15,4 % de su variación en small y el 17,3 % en large.

## El modelo puede citar lo que no ha leído

Si la similitud propone los pasajes, falta ver qué hace con ellos un modelo de lenguaje. En la generación aumentada por recuperación (RAG), el modelo recibe pasajes de la fuente para contestar con ellos. En este experimento, cada modelo contestó tres veces sobre cada retorno, una con cada uno de tres contextos: los dos bloques que eligió una búsqueda densa dentro de la canción (aquellos cuyos vectores quedan más cerca de una descripción del motivo), los dos bloques del retorno, escogidos a mano, o todos los bloques. La pregunta nombraba siempre los identificadores de los dos pasajes que había que comparar, aunque su texto no hubiera llegado, y las instrucciones pedían abstenerse si faltaba la evidencia.

{{< figure class="wide" link="/img/motif-arcs/es/targeted-langgraph-workflow.svg" src="/img/motif-arcs/es/targeted-langgraph-workflow.svg" alt="El flujo de LangGraph ejecutado recupera bloques candidatos de la letra, elige el contexto, fija el par de pasajes, le pide a cada modelo su interpretación y comprueba los identificadores citados antes de una comparación separada" caption="El flujo registra qué pasajes entregó y compara las citas con ellos. Eso confirma que el modelo tuvo el texto que cita, no que ese texto sostenga la interpretación." >}}

Está hecho con LangGraph, una biblioteca para encadenar pasos que llaman a modelos, y es un flujo en el sentido de su [documentación](https://docs.langchain.com/oss/python/langgraph/workflows-agents): los pasos están prescritos. Lo que aporta es una traza donde se puede ver qué texto recibió cada respuesta. Lo que compara es el acceso a la evidencia. No prueba el orden, que es lo que estudian [ChronoRAG](https://arxiv.org/abs/2508.18748) y [NAREOR](https://arxiv.org/abs/2104.06669). Aquí los bloques van siempre en el orden de la fuente, y entre un contexto y otro cambian a la vez cuánto texto llega y cuál, así que tampoco aísla el efecto de un pasaje intermedio.

{{< figure class="wide" link="/img/motif-arcs/es/return-evidence-exposure.svg" src="/img/motif-arcs/es/return-evidence-exposure.svg" alt="Para cada una de las ocho canciones, qué bloques recibió el modelo con la búsqueda densa, con el par elegido y con todos los bloques" caption="La búsqueda densa conserva los dos pasajes en tres de ocho casos. Un anillo dorado vacío es un pasaje que la pregunta nombra y el modelo no recibió. Los otros dos contextos contienen el par por diseño." >}}

La búsqueda, hecha con los vectores de small, conservó los dos pasajes en tres de los ocho casos. Lo que pasó en los demás está en la primera fila:

| Contexto | Casos en que llegaron los dos pasajes | Respuestas que citan un pasaje que no recibieron | Respuestas que solo citan lo recibido y solo contestan con los dos pasajes |
| --- | ---: | ---: | ---: |
| Búsqueda densa, dos bloques | 3/8 | 8/16 | 7/16 |
| Los dos bloques del retorno | 8/8 por diseño | 0/16 | 16/16 |
| Todos los bloques | 8/8 por diseño | 0/16 | 16/16 |

**Ocho de las dieciséis** respuestas con búsqueda densa citan un identificador cuyo texto nunca recibieron. Las ocho están entre las diez a las que les faltaba al menos uno de los dos pasajes; siete de esas diez dieron de todos modos una relación, pese a la instrucción de abstenerse. De las tres que se abstuvieron, dos también citaron material que no tenían.

La pregunta traía los identificadores, así que una respuesta podía copiarlos. ¿De dónde salió la interpretación que los acompañaba? Pudo ser memoria, inferencia o un patrón familiar, y esta ejecución no permite saberlo. Lo que se ve es que pedir la abstención no alcanzó, y que una comprobación que solo mirara si el identificador existe en el corpus habría dado por buenas esas citas. Con los otros dos contextos no ocurre ninguna vez, y en ellos los pasajes llegan por diseño. La tasa es de esta configuración, no de RAG en general: son 48 respuestas a 42 entradas distintas, porque en tres canciones la búsqueda eligió los mismos dos bloques que yo. Cada respuesta tenía un tope de 1.000 tokens, los pedazos de palabra en que cuentan los modelos, y no se planificó ninguna repetición para medir cuánto varían.

### Con dos bloques recuperados, dos voces se volvieron una

En la primera pasada, con solo dos bloques similares de «Puesto Pa’ Ti», los dos proveedores fundieron la negativa y la súplica en una sola voz que avanzaba hacia la reconciliación. Coincidieron, y borraron el desacuerdo de la canción. Un resumen así puede conservar todo el vocabulario del amor y el perdón y perder de vista quién puede aceptar.

{{< figure class="wide" link="/img/motif-arcs/es/targeted-rag-comparison.svg" src="/img/motif-arcs/es/targeted-rag-comparison.svg" alt="Tabla de los ocho retornos con las etiquetas de relación y de voz que dieron dos modelos con cada uno de los tres contextos; las respuestas que no pasaron las comprobaciones de la fuente llevan marco rojo" caption="Marco rojo: la respuesta cita un pasaje que no recibió, o contesta sin tener los dos. Que dos modelos coincidan no hace correcta la lectura." >}}

En la segunda pasada, ir de los dos bloques del retorno a la canción completa deja iguales **14 de las 16** etiquetas de relación. Las dos que cambian son de «Puesto Pa’ Ti»: OpenAI pasa de estable a recontextualizado, y Anthropic, de contraste de voces a recontextualizado. En varias de las otras canciones, como la del baile, los bloques de seis líneas ya traían la diferencia. Más contexto solo cambió la etiqueta de la relación en la canción donde dos personas discuten.

### Dos lectores pueden dar el mismo veredicto por razones distintas

Con la canción completa, los lectores coinciden en la relación en los ocho casos, uno más que con los dos bloques. Al mismo tiempo, el acuerdo sobre la voz baja de ocho a siete, y el de la categoría del suceso, de tres a dos. En «Sanitarium» llegan a la misma etiqueta, y solo OpenAI oye una voz distinta.

Que en los sucesos coincidan tan poco quizá diga más de la pregunta que de los lectores. Las opciones eran en inglés, ocurrido (`actual`), recordado (`recalled`), citado (`quoted`), hipotético (`hypothetical`), ninguno (`none`) y poco claro (`unclear`), y un hecho citado o recordado también puede haber ocurrido. La categoría obligaba a escoger entre cosas que pueden ser ciertas a la vez. Más votos no arreglan eso; hay que rehacer la pregunta. El [explorador de evidencia](/research/motif-arcs/returns.html) (en inglés) pone lado a lado los pasajes, los contextos, las lecturas y las citas que fallaron, con paráfrasis en lugar de letras.

## Para seguir un motivo hay que saber quién habla {#anotar-quién-habla-y-comprobar-qué-recibió-el-modelo}

En estos ocho casos, el motivo a veces trae de vuelta su significado y a veces trae solo las palabras. La similitud no distingue una cosa de la otra, y un modelo que cita el pasaje correcto puede no haberlo recibido.

Lo que propongo es usar la similitud como un puntero hacia los pasajes que hay que abrir. Encima va una segunda capa, un grafo donde cada nodo es una afirmación con su voz y cada enlace dice si esa afirmación reafirma otra, la matiza, la objeta, la responde o le da una razón. De cada afirmación habría que anotar por separado quién la hace, de qué tiempo habla y con cuánto compromiso se presenta, que es lo que la categoría de sucesos juntaba en una sola casilla.

{{< figure class="wide" link="/img/motif-arcs/es/convergence-argument-map.svg" src="/img/motif-arcs/es/convergence-argument-map.svg" alt="Mapas editoriales de proposiciones de Something, Master of Puppets y Puesto Pa Ti distinguen la persistencia, la compatibilidad y una objeción de otro rol" caption="Las flechas nombran relaciones que propongo; no prueban que una afirmación cause otra. En Puesto Pa’ Ti separé dos voces que comparten un bloque. En Master of Puppets, infiero el papel de quien manda por la manera en que se dirige a quien depende de él." >}}

Estos mapas salen de las lecturas de cerca; sus posiciones no las puso ningún embedding. En «Something», las dos afirmaciones hablan de tiempos distintos y pueden sostenerse juntas. En «Master of Puppets», la orden persiste mientras alguien objeta su autoridad. En «Puesto Pa’ Ti», una voz rechaza lo que la otra ofrece, y tenerlas separadas impide contar ese intercambio como la evolución emocional de una sola persona.

El flujo que se ejecutó ya comprueba que cada ID citado esté entre los de los pasajes que recibió el modelo. Cualquier RAG debería hacerlo. Confirma que el pasaje estaba disponible, no que sostenga la interpretación. Le faltaría separar los turnos de cada voz y registrar sus afirmaciones; cuando no encuentre una voz necesaria, volver a buscar o detenerse; y si los lectores discrepan sobre quién habla, guardar las dos versiones con sus fuentes. Ese grafo todavía no existe.

Tampoco se han hecho las comparaciones que dirían si funciona. Todas necesitan el mismo par de pasajes en cada condición y los criterios fijados antes de mirar. Una es partir las mismas intervenciones por voz en vez de por seis líneas, con los ganchos de una palabra incluidos, y ver si la negativa se recupera. Otra es entregar los mismos pasajes en orden y permutados, con el mismo presupuesto. También se puede quitar solo el pasaje al que le atribuimos la razón, poner otro de tamaño similar y mirar si la interpretación pierde su apoyo. El control de frases pide más paráfrasis y negaciones con otros alcances, y hay que apartar casos nuevos antes de ajustar nada. Y queda la voz cantada, que aquí solo existe por escrito: qué cambia al agregar la música, o al preguntarle a quien escucha.

Por ahora hay ocho casos, y tiran para dos lados. Yo iba buscando cambios, y con la canción completa los dos modelos dejan cuatro de los retornos donde estaban. Pero el par que los dos modelos de embeddings ven más cercano es el de la canción donde alguien se niega. Con dos pasajes parecidos de esa misma canción, los dos modelos de lenguaje oyeron a una sola persona que avanzaba hacia la reconciliación. En «Puesto Pa’ Ti», la voz que se perdió era la que decía que no.

<details>
<summary><strong>Registro del experimento y límites prácticos</strong></summary>

El piloto original, que abarcaba los álbumes completos, se conserva junto a las dos pasadas exploratorias sobre los ocho retornos. Usó `gpt-5.4-mini` y `claude-haiku-4-5-20251001`, 106 anotaciones de canciones, 48 respuestas de RAG sobre los álbumes, una prueba controlada de 64 respuestas sobre escenas inventadas y dos tamaños de embeddings de OpenAI con 1.024 dimensiones. El tope de salida original del RAG, de 250 tokens, truncó trece respuestas de Anthropic; las dos pasadas sobre los retornos usan un tope mayor e igual para ambos. Las comparaciones entre proveedores describen aquí estas configuraciones concretas, no el mejor rendimiento disponible de cada uno.

Las anotaciones originales de canciones coincidieron menos en la postura (21 de 51 pares con valores válidos), y quince de las 106 anotaciones fallaron al menos una comprobación del esquema completo. La figura de motivos de arriba revisa por separado los pasajes citados para cada motivo, así que un motivo puede contar aunque haya fallado otro campo de la misma anotación. Retirar los metadatos tampoco anonimizó del todo las letras conocidas: los proveedores identificaron once de dieciséis muestras en la prueba de reconocimiento.

Las dos pasadas sobre los retornos tienen 48 celdas y 42 condiciones de entrada distintas cada una. Solo la segunda fijó el par de pasajes; en la primera el objetivo quedaba abierto. Los casos y los cambios de instrucciones son posteriores a la inspección del piloto, así que ninguna de las dos es una confirmación con casos que no se hubieran visto antes. Las consultas parten de descripciones de cada motivo escritas para este estudio, y la búsqueda densa usa los vectores de la letra original, no las anotaciones del piloto. Los tres contextos tienen presupuestos de entrada distintos, de modo que no se comparan a igual costo de tokens.

Entre las dos pasadas suman 90 llamadas completadas a los modelos. En cada una, tres solicitudes duplicadas salieron al mismo tiempo antes de que se guardara la primera respuesta, y tres celdas reutilizaron una ya guardada. Esos duplicados son un accidente y no miden cuánto varían las respuestas. La prueba de frases añadió dos solicitudes de embeddings para 56 frases escritas para ella, con el diseño fijado antes de obtener los vectores. Todo el estudio costó cerca de USD 0,60, estimados con las tarifas configuradas y no con una factura.

Las letras y los recibos sin procesar de los proveedores permanecen en la caché privada. Los artefactos públicos contienen metadatos de la fuente, métricas, salidas categóricas y paráfrasis breves, sin los campos que repetían palabras de la fuente. Los cuatro discos los elegí yo, y de uno a otro cambian a la vez el artista, la época, el idioma y el tipo de álbum, así que esto compara casos y no puede decir qué efecto tiene cada diferencia. El voto de un modelo no sirve de referencia para las interpretaciones, y no se midió nada del sonido.

</details>
