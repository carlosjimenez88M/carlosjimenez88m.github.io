# Revisión independiente 2

Fecha: 2026-10-28. Lectura completa de la versión recibida de `post.es.md`, sin leer informes de revisores anteriores. Contraste acotado con los ocho mapas de lectura, el atlas temporal, los perfiles y los resultados guardados de la prueba de contexto. Inspeccioné los cuatro gráficos especialistas mediante sus PNG locales de QA y comprobé sus textos y fuentes en los SVG. No edité el post ni ejecuté APIs o nuevos experimentos. No fue necesario consultar ni exportar las transcripciones privadas.

## Diagnóstico

Se entiende el hallazgo literario: reconocer un coste, afirmar una separación y actuar sobre su resto pueden ocupar tiempos y niveles diferentes. La comparación de las huellas ofrece el ejemplo más concreto; la oposición entre Fortress y Hideaway y el retorno de la atadura en Sicily impiden convertir las fechas en una progresión moral. El caso temprano de Go With the Flow también hace trabajo argumentativo: muestra que la diferencia entre vínculo y huella ya estaba presente en 2002.

Los cuatro gráficos respetan las modalidades de su fuente. Parade conserva la ruptura figurada afirmada; Suture distingue la carga enterrada de la orden sobre la foto; Emotion distingue la transición de la fiebre, la partida declarada y la tarea futura sobre el perfume; Fortress dibuja la oferta condicional. Las flechas y los carriles se identifican como decisiones de lectura. El plano de medición explicita que sus flechas cambian la entrada y que sus ejes proceden de los perfiles. No encontré un error de modalidad que justifique rehacer estos gráficos.

Quedan dos mejoras sustantivas. Ambas aprovechan evidencia ya calculada y convierten los límites del estudio en una explicación más afirmativa de qué se midió y qué se observó.

## 1. Usar Fortress para unir la lectura con la medición

**Problema concreto.** Tras los ocho mapas literarios, el lector entra en la prueba de las naves y puede sentir que empieza otra investigación. Fortress es la única canción compartida entre esos ocho mapas y los seis casos medidos. Su correspondencia experimental aparece bastante después, en una oración junto a las persistencias. Moverla al puente permite seguir la misma distinción desde los actores y la condición hasta las entradas, perfiles y cosenos.

**Ubicación.** Después del párrafo que define el embedding y explica que las descripciones son parte del instrumento; antes de la introducción expositiva a Alammar y de la sección de las naves. Adelantar aquí la definición del margen B−A evita usar «preferencia» sin explicar la operación. Luego puede retirarse la oración sobre Fortress de «Las persistencias ayudan...» para evitar duplicación.

**Texto propuesto, adaptable al enlace con la figura siguiente:**

> Fortress permite llevar al cálculo una lectura que ya recorrimos. Es la única canción compartida entre los ocho mapas de lectura y los seis casos de esta prueba. Un perfil describe las defensas emocionales del destinatario; el otro, el refugio propio que la voz ofrece si aquellas caen. Codificamos cada pasaje y ambas descripciones. El margen es el coseno con el segundo perfil menos el coseno con el primero: su signo indica cuál de los dos queda más cerca.
>
> En las dieciocho combinaciones de encoder denso, redacción y tamaño de ventana, el pasaje temprano favorece las defensas del destinatario y el tardío la protección ofrecida. Por ejemplo, con large, la redacción I y seis líneas, los márgenes son −0,153 y +0,093. La referencia léxica también los separa con tres y seis líneas. La diferencia de posesor y función que motivó la lectura tiene así una correspondencia observable en estas comparaciones. Las naves permiten examinar una situación más difícil: el pasaje tardío conserva la imagen anterior junto a la que la modifica.

**Evidencia.** `context-probe-design.json`, CP03, define los anclajes Q2017T04L001 y Q2017T04L050. `prototype-set-a.json` y `prototype-set-b.json`, CP03, preservan posesores, condicionalidad y ausencia de rescate relatado. `context-probe-results.json` contiene 18 filas densas CP03 con ventanas 1/3/6: en todas, margen temprano negativo y tardío positivo. En large/A/6: −0,152735 y +0,093408. La afirmación léxica con tres y seis líneas ya está documentada en el propio post. Este cambio integra datos existentes; no añade una evaluación del cuidado ni del razonamiento del encoder.

## 2. Publicar en el cuerpo la diferenciación relativa que ya muestra el plano

**Problema concreto.** El cuerpo destaca que small y large invierten el perfil ganador del retorno al ampliar la ventana. La figura contiene un resultado complementario que el relato principal no desarrolla: para ambos encoders y ambas redacciones, el retorno conserva un margen B−A mayor que el pasaje temprano en cada tamaño. El perfil A puede ganar en ambos pasajes mientras la comparación aún distingue sus posiciones relativas. Hacer explícita esa coexistencia explica mejor lo que el instrumento sí registró.

**Ubicación.** Sustituir el párrafo que comienza «La conclusión precisa es sobre esa comparación...» por el siguiente, después de los resultados de E5/TF–IDF y antes de las eliminaciones. Mantener la explicación posterior de las ablaciones, que responde otra pregunta.

**Texto propuesto:**

> Conviene leer juntos los dos pasajes. En small y large, el margen B−A es mayor en el retorno que en el anclaje temprano en las doce combinaciones de redacción y ventana. Con large, la redacción I y seis líneas, pasa de −0,123 a −0,067: A queda primero en ambos, mientras el retorno se desplaza +0,056 hacia B respecto al pasaje temprano. El cálculo conserva una diferencia relativa aunque cambie el perfil ganador. La ventana amplia contiene el paso distante y la colisión; preguntar cuál domina y preguntar cuánto se distinguen los dos pasajes produce respuestas complementarias con los mismos cosenos.

**Evidencia.** `context-probe-results.json`, CP02: `delta_margin > 0` en las 12 filas small/large × A/B × 1/3/6. En large/A/6: temprano −0,122821; tardío −0,067067; diferencia +0,055754. El texto del SVG `specialist-measurement-walkthrough.svg` ya explica ese patrón para el ejemplo large/A. La figura representa correctamente la comparación; la mejora consiste en elevar su resultado al argumento del post.

## Criterio de cierre del ciclo

Aplicar estos dos cambios basta para esta pasada. No propongo nuevos experimentos ni otra ampliación de cautelas. La lectura literaria ya tiene contracasos y conserva sus niveles; lo pendiente es conectar una canción compartida con la tarea numérica y presentar tanto la inversión del ranking como la diferenciación relativa. Después de hacerlo, el lector podrá responder con un mismo ejemplo qué observamos en la letra, qué entrada recibió el encoder y qué relación específica conservó la comparación.
