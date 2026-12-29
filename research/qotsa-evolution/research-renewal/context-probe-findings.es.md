# Resultados del nuevo experimento de contexto

Contrato congelado: `f2927c2a8c56968280e31078afeb27730d81403d68f791d2fbf93931ee645c87`. Se ejecutaron 81 textos únicos para tres encoders densos y dos referencias léxicas. Se conservan 240 filas de afinidades, 180 ablaciones de una línea y 30 inversiones de orden. El coste de las dos peticiones de embeddings de OpenAI fue USD 0,0003924 estimados. E5 procesó como máximo 146 tokens por entrada, sin truncamiento. `context-probe-validation.json` recalcula todos los resultados y verifica hashes, dimensiones y fuentes.

## Qué mide esta prueba

El margen es afinidad con perfil B menos afinidad con perfil A, dentro de cada encoder y formulación. La diferencia tardío–temprano permite seguir un contraste. No es una probabilidad, un índice de madurez, un clasificador de verdad ni un modelo de cambio histórico. Los dos perfiles pueden estar sostenidos a la vez. La palabra aislada usa el mismo input para ambas posiciones: su igualdad es un control de identidad por construcción.

La selección comprende tres contrastes de función y tres persistencias acotadas, elegidos por lectura previa. Las formulaciones se escribieron inicialmente por separado y se revisaron para reconciliar su alcance antes de generar vectores. No se cambiaron después. Son dos formulaciones revisadas de hipótesis, no dos réplicas semánticas ciegas ni una referencia verdadera.

## 1. La fortaleza: alineación estable, sin aislar un módulo de roles

Las ventanas tempranas de CP03 se aproximan más al perfil de defensa/encierro del destinatario, y las tardías al ofrecimiento de protección propia. Ocurre en las tres ventanas, los dos juegos y los tres encoders densos. El cambio de margen, por juego, es:

| Encoder | Juego | Una línea | Tres líneas | Seis líneas |
| --- | --- | ---: | ---: | ---: |
| Small | A | +0,167 | +0,345 | +0,232 |
| Small | B | +0,137 | +0,302 | +0,213 |
| Large | A | +0,110 | +0,303 | +0,246 |
| Large | B | +0,134 | +0,385 | +0,323 |
| E5 | A | +0,027 | +0,070 | +0,053 |
| E5 | B | +0,030 | +0,081 | +0,072 |

Los valores de un encoder no calibran los de otro. Lo compartido es la dirección y el perfil de afinidad dentro de cada espacio. El efecto crece de una a tres líneas y se reduce de tres a seis: tampoco aquí más contexto significa una mejora monótona.

La referencia TF–IDF también separa los perfiles en tres y seis líneas; en una línea suele empatar para el pasaje tardío. Cambian palabras, condiciones y relaciones además del posesor. Por ello, no se aisló comprensión de roles sintácticos. La calibración previa con inversión de participantes sigue siendo relevante: en sus dos plantillas, ambos modelos de OpenAI favorecían la variante que intercambiaba a los participantes. El resultado nuevo permite decir que las ventanas de esta canción se alinean con nuestras descripciones funcionales; no que el encoder resolvió en general quién hace qué.

La ablación tiene otra limitación concreta. La oferta aparece tres veces en la ventana tardía, y la condición de derrumbe, dos. Quitar L050 no elimina toda la protección: quedan L048 y L052. Su bajo impacto individual no puede interpretarse como ausencia de la función. Esta redundancia está documentada en `context-probe-source-guide.es.json`.

## 2. Las naves: una señal local que no domina necesariamente el contexto

En CP02, la línea aislada separa los perfiles de distancia y colisión bajo ambos juegos y los tres encoders densos. Al ampliar a tres y seis líneas, los dos modelos de OpenAI vuelven a favorecer el perfil de paso distante en el pasaje tardío. La ventana tardía contiene dos retornos de ese marco y una aparición del choque. La lectura localizada también conserva ambos: el nuevo pasaje no borra retroactivamente lo anterior.

Con small y juego A, el margen pasa de −0,221 a +0,007 en una línea. En tres líneas pasa de −0,140 a −0,081; en seis, de −0,142 a −0,101. Hay desplazamiento relativo hacia B sin que B se convierta en vecino más próximo en los contextos mayores. El juego B mantiene ese comportamiento cualitativo en small/large. En E5 la dirección del contraste también depende de formulación y ventana: el juego A de seis líneas da una diferencia de −0,002, mientras el B da +0,015.

La ablación proporciona una observación más específica. Retirar el anclaje L032 produce la mayor pérdida del margen hacia B entre las seis eliminaciones, en todos los pares de modelo denso y juego de prototipos. Los impactos son +0,034/+0,052 en small, +0,024/+0,038 en large y +0,013/+0,017 en E5. En cambio, retirar cada retorno del paso distante suele elevar el margen relativo hacia B. Se observan contribuciones contrapuestas de los pasajes a esta comparación geométrica.

Esta es una evidencia más informativa que bautizar una coordenada como conflicto. La línea que modifica la imagen deja una señal local, aunque el contexto completo pueda permanecer más próximo al marco repetido. No se trata de pesos de atención, una causa del sentido ni prueba de una operación mental del modelo: la ablación cambia palabras, longitud y normalización. La relación literaria necesita seguir argumentándose con los pasajes.

## 3. La fuente: el marco nuevo se añade y la formulación importa

CP01 no representa una fuente benigna que después se vuelve mala. El primer anclaje ya sitúa la aspiración de renovación junto a inmovilidad y acceso frustrado. La ventana tardía contiene ahogo colectivo, pero también el retorno del acceso bloqueado. El objeto sostiene una tensión que se intensifica y se reformula.

La diferencia tardío–temprano del margen es positiva en todas las combinaciones densas de formulación y tamaño. Esa estabilidad de dirección no hace intercambiables los perfiles finales. Con el juego A, el tardío sigue más próximo a A en las nueve configuraciones. Con el juego B, la línea aislada y las seis líneas favorecen B en small/large; tres líneas conservan A. E5 favorece B en las tres ventanas de ese juego.

El contraste, por tanto, existe bajo las dos redacciones, mientras la etiqueta más cercana depende de cómo se formule la hipótesis y de cuánto contexto reciba. No es una contradicción que un lector encuentre daño y el coseno siga favoreciendo el acceso frustrado: esa comparación exige distinguir contenido añadido y predominio relativo de una descripción. Forzar una decisión exclusiva habría llamado error a una parte del sentido que el texto conserva.

La eliminación de L070 mueve el margen hacia B, pero no siempre es la de mayor impacto sobre su afinidad absoluta. Con small/large intervienen también la comparación de escala, la inmovilidad y los vocables repetidos. E5 sitúa el anclaje primero en ambos tipos de impacto y las dos formulaciones. Es una sensibilidad de estas representaciones, no una jerarquía de inteligencia.

## 4. Qué dicen las persistencias

El compromiso sin regreso cumplido de CP06 permanece más próximo al perfil sostenido en todas las configuraciones densas. En la enumeración de CP04, E5 con juego A y una línea tiene un margen de +0,002 para el perfil de acciones sucesivas; el otro juego favorece la enumeración. La entrada temprana y tardía de esa condición es idéntica: el dato no puede representar un giro entre posiciones. Muestra sensibilidad a cómo se describió el contraste.

En CP05, small con el juego B y seis líneas pasa de −0,084 a +0,002 para el perfil de nueva elección. La fuente mantiene negativa y presión; el margen tardío mínimo no acredita un cambio. Large queda cerca del límite en esa condición, pero conserva el perfil sostenido. No se fijó ni se debe inventar ahora un umbral que convierta estas cifras en certezas. El resultado aconseja examinar la magnitud y las dos afinidades, no solo el signo.

La referencia léxica favorece en varios casos perfiles no sostenidos o empata, sobre todo cuando las descripciones abstractas comparten poco vocabulario con la letra. Eso no constituye un campeonato entre modelos: el baseline es transductivo, se ajustó a los textos congelados y conserva palabras funcionales. Sirve para mostrar qué puede producir coincidencia léxica sin atribuirle estructura narrativa.

## 5. Invertir líneas y quitar líneas responden preguntas distintas

La inversión conserva exactamente el multiconjunto de palabras. Los unigramas producen el mismo vector por construcción; los bigramas pueden variar en los límites entre líneas. En los densos, la similitud original–invertido va aproximadamente de 0,926 a 0,967 en OpenAI y de 0,996 en E5. Los márgenes también cambian, con direcciones que dependen del caso y del juego.

Esto mide sensibilidad al orden suministrado. No convierte el orden inverso en una historia falsa ni su afinidad en una tasa de comprensión: son ventanas líricas con repetición y marcos que pueden coexistir. La ablación, a su vez, pregunta por el efecto de retirar contenido. Una gran diferencia geométrica no determina por sí sola un evento, y una pequeña diferencia no prueba que el motivo carezca de relevancia.

## Conclusión que puede sostener la nueva lógica del post

Las representaciones no ofrecen una única etiqueta literaria escondida en un punto. Bajo descripciones revisadas, algunas relaciones se alinean de manera estable con el contexto; otras cambian de predominio según qué redacción y qué entorno se comparen. En las naves, el pasaje nuevo contribuye de manera localizada aun cuando la repetición mantenga el contexto próximo al marco previo. En la fuente, la adición de daño no requiere la desaparición de una aspiración bloqueada. En la fortaleza, cambian los términos de una relación, con apoyo contextual y con señales que también puede aprovechar una referencia léxica.

El hallazgo investigable es una diferencia entre **reaparición, contribución local y predominio de un marco**. No son la misma variable. El arco necesita mostrar qué relación cambia y qué conserva el retorno. El embedding permite probar afinidades y saliencias bajo condiciones explícitas; el RAG debe exponer tanto el pasaje que introduce el cambio como los que impiden simplificarlo. La comparación por años viene después y conserva su alcance de casos: estas seis pruebas no estiman una evolución general de la discografía.
