# Primera lectura independiente del post

Revisado: `post.es.md`, versión recibida para el primer ciclo. Se contrastaron los pasajes pertinentes con la transcripción privada, `metodos.es.md`, `literary-state-maps.es.json`, `temporal-argument-atlas.es.json`, los dos juegos de prototipos y `context-probe-results.json`. No se modificó el post, no se llamaron APIs ni se exportaron versos.

La tesis tiene interés: conocer un coste, afirmar una separación y trabajar sobre su resto son operaciones distintas. Los mejores ejemplos son concretos —escucha, fotografía, perfume; refugio y deuda— y la distinción entre afirmación y proyecto corrige lecturas demasiado fáciles. Lo que aún debilita el artículo es que trata como conclusión general algún resultado particular y dedica más espacio a limitar la evolución que a producir una comparación histórica con contenido. Estas son las tres intervenciones que priorizaría.

## 1. La lectura de Made to Parade deja fuera una dependencia que aparece inmediatamente después de la ruptura

**Pasaje exacto:** «*Parade* combina una ruptura figurada afirmada y una reconsideración del precio. Esto permite hablar de una transformación localizada en el tratamiento del valor» (párrafo de la línea 33). El párrafo siguiente desarrolla por qué no hay que inventar una novela de emancipación, pero no examina lo que sí aparece entre las cadenas y el consejo laboral.

**Por qué importa:** el argumento principal contrapone la recurrencia del yo mercantil de *Designer* con otra relación con el valor en *Parade*. Después de las cadenas cortadas, la segunda canción vuelve a definir el yo por lo que significa el tú y sitúa la adoración como fuente de autoridad. No es un detalle lateral: permite preguntar si la ruptura cambia el principio de valoración o desplaza la dependencia hacia otro destinatario. Tampoco obliga a resolver quién es ese tú. Omitirlo deja la comparación menos exigente de lo que permite la fuente.

**Reemplazo concreto del párrafo que empieza «Tampoco hace falta completar una novela»:**

> La ruptura tampoco deja al yo fuera de toda relación de dependencia. Inmediatamente después de las cadenas, la voz define lo que es mediante el tú y vincula la adoración con aquello que gobierna. El texto pasa después al precio de entregar los mejores años a una corporación. Esa secuencia complica la salida: se rechaza una autoridad mientras sigue abierta la pregunta por aquello a lo que se concede valor. El tú no tiene por qué ser una sola figura en todos los pasajes; la comparación gana precisamente al conservar esa tensión.

**Evidencia:** `Q2023T05L025–L030` y `Q2023T05L032–L036`, cotejados en la fuente privada. `literary-state-maps.es.json`, caso `Q2023T05`, salta de P3 (L025–026) a P4 (L032–036): el intervalo decisivo no tiene nodo. No propongo sustituir una historia de emancipación por una historia cerrada de sumisión; propongo leer la secuencia que la selección actual omite.

## 2. La conclusión sobre la ventana amplia generaliza el resultado de small y large

**Pasaje exacto:** «En las naves, el ranking de la ventana amplia favorece la distancia, mientras retirar la línea del choque altera especialmente el contraste fijado» (línea 149).

**Por qué importa:** el desarrollo del artículo identifica correctamente small y large. La conclusión pierde esa especificación y parece resumir el resultado de los embeddings examinados. Con seis líneas, E5 conserva un margen B−A positivo con la redacción A; las dos referencias TF–IDF también favorecen B con A y A con B. El resultado más informativo es la combinación de sensibilidad a ventana, encoder y redacción. No hay error en los cuatro márgenes publicados para large ni en el rango de la ablación; el problema es el alcance de la frase final y la ausencia del contrarresultado en la exposición principal.

**Reemplazo concreto del final del párrafo de la línea 105, después de los márgenes de large:**

> Small presenta la misma inversión. E5, en cambio, queda ligeramente del lado de colisión con una redacción y del lado de distancia con la otra. Las referencias léxicas también cambian de preferencia entre redacciones. El aumento de contexto no produce, por tanto, una respuesta uniforme: la recurrencia del paso distante compite con la imagen del choque de maneras distintas según cómo se represente y se formule la comparación.

**Reemplazo concreto de la frase final citada:**

> En las naves, small y large favorecen la distancia al ampliar la ventana; E5 y las referencias léxicas muestran además una dependencia de la redacción. Retirar la línea del choque altera especialmente el contraste fijado en los tres encoders densos.

**Evidencia:** `context-probe-results.json`, filas `case_id=CP02`, `window=6`: small A/B = −0,100983/−0,105872; large A/B = −0,067067/−0,073603; E5 A/B = +0,000842/−0,008857; TF–IDF unigramático A/B = +0,037470/−0,025579; TF–IDF con bigramas A/B = +0,014488/−0,010990. Los márgenes positivos favorecen B, la descripción de colisión. Son valores descriptivos; no hace falta atribuir significado estadístico al margen pequeño de E5 para registrar que impide la generalización.

## 3. La cronología enumera antecedentes, pero puede producir una comparación histórica más incisiva con evidencia ya reunida

**Pasajes exactos:** «Esta lectura cambia lo que llamaríamos evolución» (línea 53) y «El recorrido permite situar antecedentes. La crítica del intercambio no nace en 2023; el descarte aparece ya en 2007; la oferta de protección no convierte todo 2017 en cuidado» (línea 81).

**Por qué importa:** la lectura demuestra diferencias entre canciones; colocar fechas junto a ellas no convierte esas diferencias en un desarrollo histórico. El artículo sabe esto y lo repite, pero deja a 1998–2002 sobre todo en el atlas. La oportunidad no exige contar motivos en las 88 letras: el propio archivo contiene un antecedente de 2002 que enfrenta fotografía, piel y pérdida de acceso. Incorporarlo permite mostrar una persistencia histórica concreta y vuelve menos arbitrario el salto de 2005/2007 a 2023. La coexistencia de ofertas y capturas en 2017 puede funcionar entonces como segunda parte del argumento histórico: los problemas persisten mientras las respuestas divergen dentro de un mismo disco.

**Reemplazo concreto del párrafo de la línea 81:**

> En *Go With the Flow*, de 2002, perder acceso a alguien ya convivía con conservar su marca: fotografía, presencia y piel no obedecían al mismo final. En 2005 la escucha permite reproducir una presencia; en 2007 se ordena enterrar una imagen; en 2023 se proyecta retirar un perfume después de una separación declarada. Lo que atraviesa esas publicaciones es el desfase entre el vínculo y su huella. Cambian los soportes y las acciones disponibles, mientras persiste el problema. La coexistencia de refugio y captura en 2017 muestra, además, que una publicación puede desplegar respuestas opuestas a una misma dificultad.

**Ajuste breve de la línea 53:** sustituir «Esta lectura cambia lo que llamaríamos evolución» por «Estas canciones permiten comparar qué se hace con una huella y qué queda pendiente». La conclusión histórica queda mejor situada después del atlas y sostenida por el antecedente de 2002.

**Evidencia:** `temporal-argument-atlas.es.json`, caso TA03 (`Q2002T08`), anclajes `Q2002T08L002–L004`, y su hilo `trace`, que ya conecta TA03 con TA05/TA06, TA07 y TA12. Ese hilo sustenta persistencia y variación de operaciones; no obliga a una tendencia de maduración ni a continuidad biográfica.

Las cifras principales revisadas coinciden con los archivos. No añadiría más cifras ni nuevos experimentos en este ciclo. La ganancia está en incorporar el pasaje adverso de *Parade*, devolver al cuerpo el contrarresultado de los encoders y hacer que la cronología sostenga una afirmación positiva sobre la persistencia del problema.
