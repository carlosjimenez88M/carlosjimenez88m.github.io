# Queens of the Stone Age: ¿cambian los temas o cambia la forma de mirarlos?

*Cuaderno de diseño, 26 de octubre de 2026. Este texto establece las preguntas y las pruebas de una investigación; todavía no presenta resultados sobre las letras del catálogo.*

Volver a un disco después de varios años tiene algo de conversación aplazada. Reconocemos una frase, pero nosotros ya escuchamos desde otro lugar. ¿Cambió la escritura de la banda o cambió lo que estamos dispuestos a reconocer en ella? Quiero acercarme a Queens of the Stone Age con esa duda abierta. La palabra «madurez» expresa una intuición interesante, aunque resulta demasiado cómoda si basta con encontrar más tristeza, menos certezas o un vocabulario más oscuro para darla por demostrada.

El [estudio anterior sobre el regreso de los motivos](https://carlosdanieljimenez.com/post/2026-10-16-when-a-motif-returns-embeddings-rag/) dejó una distinción útil: dos pasajes pueden hablar de lo mismo y sostener posiciones distintas. Una promesa puede recibir una negativa; un deseo puede persistir sin realizarse. Ahora quiero llevar esa pregunta desde el interior de una canción hasta una discografía: **¿qué asuntos permanecen, qué cambia en la manera de abordarlos y qué vuelve después de un aparente alejamiento?**

## Dos cambios que conviene escuchar por separado

Imaginemos un catálogo en el que aumentan las canciones sobre pérdida. Su representación conjunta se desplazará, aunque cada pérdida se trate de una manera parecida. Imaginemos después otro: el asunto conserva su presencia, pero pasa de justificar una exigencia a ponerla en duda. El primer cambio afecta al repertorio temático; el segundo, a la posición que una voz adopta ante ese repertorio. Confundirlos convertiría una diferencia de proporciones en una historia de transformación personal.

Esta será la comparación central. Primero estimaremos cuánto ocupa cada tema en cada disco. Después preguntaremos, dentro de los temas compartidos, quién desea, quién responde, qué se considera valioso y qué sucede realmente. Para comprobar si el cambio depende de la mezcla, recalcularemos las posiciones manteniendo una distribución temática común. Así podremos distinguir «hay más canciones de este asunto» de «este asunto recibe otro tratamiento».

La distinción también exige separar autor, intérprete y personaje. Los créditos documentan colaboraciones y voces distintas; el «yo» de una letra requiere una lectura propia. Tampoco una publicación en 2013 nos informa por sí sola de cuándo se escribió cada verso. Estudiaremos una secuencia editorial del catálogo, conservando esas preguntas donde la documentación no permita resolverlas.

## Qué catálogo vamos a comparar

El inventario reúne ocho álbumes de estudio publicados entre 1998 y 2023: desde el debut hasta *In Times New Roman...*. Son **90 registros de pistas y 88 candidatas a contener letra**: dos posibles instrumentales aún requieren comprobación. Por ahora se han adquirido **cero letras**. Los títulos y las ediciones están documentados; la cobertura textual todavía debe verificarse canción por canción. Un catálogo completo evita que la selección de éxitos termine decidiendo por nosotros qué cambió.

![Ocho momentos de publicación y el límite temporal del estudio](figures/corpus-timeline.svg)

Cada canción tendrá el mismo peso al resumir su álbum. Conservaremos estribillos y líneas de una palabra; compararemos el resultado con una vista que reduce repeticiones para averiguar cuánto depende de ellas. Los años sin disco quedarán como intervalos, sin inventar observaciones anuales.

Hay además una oportunidad: [*Perfecth* está anunciado para el 30 de octubre](https://qotsa.bandcamp.com/album/perfecth), después de nuestro corte. Tres adelantos ya son públicos. Solo el material al que no hayamos accedido antes de fijar las hipótesis podrá servir como prueba posterior; conocer el anuncio ya impide llamar completamente ciega a esa lectura.

## Qué pueden aportar los embeddings

Un embedding convierte un texto en una lista de números que permite buscar proximidades con otros textos. Podemos encontrar canciones alejadas por fecha y cercanas por situación, o descubrir un disco internamente más heterogéneo que otro. La cercanía abre una comparación; para entenderla habrá que volver a las palabras y a sus relaciones.

La matriz prevista compara `text-embedding-3-small` y `text-embedding-3-large` de OpenAI, Gemini Embedding 2, una representación local E5 y una referencia léxica sencilla. E5 es una familia de modelos abiertos que produce vectores de texto; quedarán registrados sus pesos, instrucciones y versión. Distintos modelos pueden conservar vecindades diferentes. Por eso empezamos con frases originales que separan paráfrasis, negación, participante, tiempo y posibilidad, antes de atribuirles un acierto sobre QOTSA.

### Una primera comprobación que cambia la forma de leer el mapa

Fijamos doce tripletas antes de obtener sus vectores. Cada una contiene una afirmación, una paráfrasis propuesta y otra frase que conserva mucho vocabulario pero cambia su alcance. En una de ellas se invierte quién persuade a quién. Los dos encoders de OpenAI acercan más esa inversión que la paráfrasis en voz pasiva. El asunto permanece; la dirección de la acción cambia. Ese es precisamente el tipo de diferencia que no podemos dejar a cargo de un mapa de proximidad.

![Doce contrastes originales muestran qué distinciones preserva cada representación](figures/original-controls.svg)

`Small` privilegia la paráfrasis prevista en nueve casos y `large` en siete; dos preferencias positivas de `small` están casi empatadas. Son doce casos construidos, con diferencias de longitud y formulación, de modo que el conteo no establece un ganador general. Los lectores GPT-5.4 mini y Claude Haiku 4.5, ante las mismas opciones contrabalanceadas y sin las etiquetas de diseño, coinciden con las doce preferencias propuestas. Su acuerdo tampoco convierte esas preferencias en una verdad literaria: muestra que aquí la tarea de explicar proposiciones y la geometría de proximidad producen evidencias diferentes. **Todavía no se ha medido ninguna letra de la banda.**

BERTopic agrupará canciones próximas y buscará vocabulario representativo. Ajustaremos los grupos con el catálogo completo, sin darle el año, y después observaremos su presencia por disco. Su [representación temporal](https://maartengr.github.io/BERTopic/getting_started/topicsovertime/topicsovertime.html) necesita controles: suavizar entre períodos puede hacer parecer continua una evolución. Conservaremos grupos inestables y canciones sin asignar; un catálogo pequeño puede sostener menos subtemas de los que nos gustaría dibujar.

## Ocho figuras para ocho preguntas

| Pregunta | Figura prevista y lectura que permite |
|---|---|
| ¿Qué canciones se parecen pese a su distancia temporal? | Atlas UMAP por modelo, con los vecinos de cada canción. Orienta comparaciones; sus islas dependen de la proyección. |
| ¿Cambia el centro del disco o se amplía su repertorio? | Desplazamiento entre álbumes junto a dispersión interna, medidos en los vectores originales. |
| ¿Cuánto se pierde al dibujar? | PCA 3D con varianza explicada y matriz completa de distancias. La matriz permite buscar retornos que una trayectoria oculta. |
| ¿Qué subtemas ganan presencia? | Proporciones por álbum, con denominadores y canciones sin asignar; cada grupo abre sus ejemplos. |
| ¿El mismo asunto adquiere otra función? | Mapa de motivos, voces y posturas: deseo, amenaza, recurso u objeción, siempre ligados a pasajes. |
| ¿Qué ocurre antes de que vuelva una idea? | Cronogramas de canciones: afirmación, respuesta, condición y acontecimiento en su posición original. |
| ¿Los modelos organizan igual el catálogo? | Comparación de relaciones y vecinos, mediante RSA y solapamiento. Muestra acuerdo estructural y discrepancias concretas. |
| ¿Qué añade recuperar contexto? | Grafo LangGraph y comparación de respuestas con el mismo texto, su orden alterado o un pasaje clave retirado. |

PCA resume direcciones de variación y declara qué fracción conserva; UMAP aproxima vecindades. Ninguno trae un eje llamado «madurez». La comparación entre modelos atenderá a las relaciones entre las mismas canciones, pues sus coordenadas pertenecen a espacios distintos. El acuerdo tampoco decide qué interpretación literaria debemos aceptar.

## Recuperar una razón, conservar una objeción

El [trabajo sobre acontecimientos narrativos de Peter Hühn](https://www-archiv.fdm.uni-hamburg.de/lhn/node/39.html) ayuda a formular una pregunta concreta: ¿la letra representa un cambio o expresa el deseo de que ocurra? Un arco puede desarrollar razones y objeciones mientras deja una situación abierta. Necesitamos conservar ese recorrido para entender qué significa un retorno.

![Diseño del recorrido de evidencia con LangGraph](figures/workflow-design.svg)

LangGraph organizará la recuperación de pasajes, dos lecturas separadas, una contralectura y la comprobación de fuentes. Compararemos búsqueda por palabras y por embeddings, con presupuestos de contexto equivalentes. La condición principal recibirá letras sin fechas; otra añadirá contexto oficial para medir cuánto cambia la interpretación al conocerlo. Ocultar un título no garantiza que un modelo desconozca una canción famosa.

*Nota de operación:* OpenAI y Anthropic ya respondieron a pruebas de inferencia. Gemini Embedding 2 devolvió un límite de cuota; esa condición queda pendiente, sin sustituir sus resultados por los de otro modelo. Las pruebas originales sobre frases todavía no constituyen evidencia sobre la banda.

## Qué tendría que sostener el post

Buscamos una explicación capaz de mostrar un tema persistente cuyo tratamiento cambia, una ruptura que resiste otras representaciones y algún retorno que contradice una evolución demasiado recta. También debemos admitir que esas hipótesis fallen. Antes de publicar harán falta letras verificadas, figuras reproducibles, pares de canciones que sostengan cada afirmación y contraejemplos que acoten su alcance. El hallazgo valioso será poder explicar **qué relación cambió, dónde se ve y qué permanece cuando volvemos a escuchar**, sin pedirle al mapa que escriba por nosotros la historia.
