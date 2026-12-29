# Auditoría de especialista: embeddings, NLP y desarrollo narrativo

Fecha: 29 de octubre de 2026 UTC. Revisión posterior a la prueba congelada; ninguna nueva llamada de API. No altera el protocolo anterior ni pretende ser una confirmación reservada.

## Diagnóstico

El artículo actual corrigió errores importantes de lectura, pero todavía presenta un estudio de afinidad con perfiles como si estuviera cerca de una explicación del desarrollo de una discografía. Son dos problemas distintos. Las ventanas de seis canciones permiten inspeccionar sensibilidad a entradas. No explican por sí mismas qué cambió entre 1998 y 2023. El atlas histórico, a su vez, argumenta desde casos; no estima la frecuencia ni el crecimiento de operaciones narrativas. La nueva versión debe elegir un hilo conductor y dejar esas dos escalas relacionadas sin intercambiarlas.

La conclusión «el giro deja señal aunque no domine» es defendible solo en su forma operacional: retirar la línea cambia el contraste fijado de cierta manera. Como descubrimiento literario queda corta: no establece que el modelo reconozca una colisión, que esa línea sea causalmente decisiva dentro de su red o que el resto del vector contenga un arco. La ablación altera el texto y su normalización; su rango describe sensibilidad a esa intervención. El verbo «comprender» exigiría una batería de generalización con participantes, modalidad, orden y realizaciones léxicas controlados.

Hay que decir al lector qué introdujimos nosotros. Introdujimos los anclajes, las descripciones y la distinción entre funciones. El encoder no encontró esos dos sentidos ni les asignó los nombres. Sus coordenadas se compararon con representaciones de nuestras frases. Esta precisión puede representarse gráficamente: texto de la canción y texto del perfil entran por la misma puerta; el coseno sale de su comparación. Los perfiles están fuera del encoder, visibles y discutibles.

## Qué aporta más investigación narrativa

**Tema, curso y resultado.** El [SemEval-2026 Task 4](https://narrative-similarity-task.github.io/) separa tema abstracto, curso de acción y resultado. Sus historias son resúmenes de Wikipedia, no letras. La separación ayuda a formular tres preguntas diferentes: de qué trata un pasaje, qué relaciones u operaciones desarrolla y qué llega a establecer. No obliga a que toda canción tenga los tres componentes. Las [guías de anotación](https://narrative-similarity-task.github.io/static/narrative-similarity_annotation-guidelines.pdf) incluyen comparaciones donde solo coincide una faceta; compartir ambiente o motivo no basta para el mismo desarrollo.

**Representación especializada frente a representación global.** [COGNAC](https://aclanthology.org/2026.semeval-1.290/) compara componentes narrativos y sus embeddings: en su evaluación, la representación del curso de acción fue más útil que las otras representaciones exploradas para la tarea de embeddings. Ese resultado pertenece a su benchmark y no acredita el método de este post. Su lección de diseño es concreta: una representación global y una representación de relaciones no son intercambiables. Aquí no hemos entrenado un encoder de arcos ni extraído automáticamente un curso de acción validado.

**Eventos con participantes.** Las [cadenas de eventos de Chambers y Jurafsky](https://aclanthology.org/P08-1090/) conectan eventos mediante participantes correferentes y papeles gramaticales. Su [recurso de esquemas narrativos](https://aclanthology.org/L10-1029/) conserva además roles y orden temporal. Esto explica por qué una colección de verbos o una curva emocional no reconstruyen por sí solas un relato. Para QOTSA interesa anotar quién ofrece, quién recibe, qué se niega y qué queda condicionado. La identidad estable de una voz lírica no debe importarse desde el supuesto de protagonista compartido.

**Lo representado y lo inferido.** [GLUCOSE](https://aclanthology.org/2020.emnlp-main.370/) distingue explicaciones causales de eventos, estados, motivaciones y emociones mediante estructuras explícitas. En una canción, completar una causa plausible puede precisamente inventar el arco que se pretende analizar. Una representación crítica debería mantener un campo de apoyo textual y otro de inferencia, y permitir «no se establece». El contexto puede sugerir un propósito sin acreditar su cumplimiento.

**Superficie y argumento.** [Narrative Twins](https://aclanthology.org/2026.eacl-long.71/) entrena contra historias de superficie distinta y mismo argumento, y distractores de superficie cercana y argumento diferente. El artículo de QOTSA todavía no tiene esa separación: sus contextos cambian palabras, relaciones y longitud juntos. Las inversiones de orden tampoco constituyen automáticamente un argumento distinto, pues el orden de exposición y la cronología de los hechos no coinciden siempre. Esta limitación debe guiar la conclusión, no quedar escondida en un pie de figura.

## Cómo aprovechar el método visual de Jay Alammar

En [The Illustrated Word2vec](https://jalammar.github.io/illustrated-word2vec/), Alammar construye la intuición mediante ejemplos pequeños, coordenadas visibles y operaciones sucesivas antes de pasar a representaciones de más dimensiones. En [The Illustrated Retrieval Transformer](https://jalammar.github.io/illustrated-retrieval-transformer/), distingue el vector que sirve de clave del texto recuperado que se entrega al modelo. Son dos recursos expositivos apropiados para este estudio. No debe trasladarse la arquitectura RETRO al LangGraph implementado ni presentar sus gráficos como evidencia del funcionamiento interno de OpenAI.

Aplicación recomendada: un solo ejemplo atraviesa cinco estados visibles: (1) dos pasajes con su relación y modalidad anotadas; (2) cada entrada se codifica; (3) dos descripciones fijan una pregunta; (4) una figura exacta muestra qué ordena el coseno; (5) se vuelve a los pasajes para decidir qué sostiene la explicación. Las dimensiones nativas no tienen etiquetas literarias. Tampoco se necesita dibujar barras de «tristeza», «madurez» o atención inexistente para volver intuitiva la representación.

## Análisis geométrico nuevo ejecutado sin APIs

El archivo `narrative-nlp-geometry.json`, reconstruible con `narrative-nlp-geometry.py`, reexpresa exactamente las matrices existentes. Tiene 60 bases, 360 puntos, 180 comparaciones temprano–tardío y 30 comparaciones de dirección entre redacciones. No contiene letras ni nuevos vectores. El error máximo al reconstruir las afinidades A/B es 2,22 × 10⁻¹⁶.

Para prototipos normalizados A y B definimos dos ejes ortogonales:

- suma: `(A+B)/||A+B||`;
- contraste: `(B−A)/||B−A||`.

La coordenada de una ventana sobre el segundo eje, multiplicada por `||B−A||`, recupera exactamente el margen `cos(ventana,B)−cos(ventana,A)`. El primer eje y el segundo permiten reconstruir las dos afinidades originales. Esto es una base construida con las frases del experimento, no una lectura de dos dimensiones nativas ni una demostración de que la suma represente el «tema común».

El residuo ortogonal informa cuánto vector no dibuja ese plano. No significa ruido, falta de significado, ausencia de comprensión ni varianza semántica perdida. Las distancias dentro del plano son exactas como proyecciones, pero en general subestiman las distancias completas entre ventanas.

### Resultado que vuelve más estricta la lectura

Las dos redacciones no definen un eje idéntico. Para las naves, el coseno entre las direcciones de contraste es 0,317 en small; 0,208 en large; 0,529 en E5. Para Fortress es 0,656; 0,643; 0,668. Las direcciones mantienen una orientación positiva entre sí, pero no son dos mediciones idénticas. Coincidir en el signo de un resultado no convierte esa coincidencia en replicación independiente ni prueba que ambas frases aislaron la misma propiedad narrativa. Un ángulo distinto tampoco demuestra que una redacción sea errónea.

En las naves a seis líneas, el plano de los perfiles conserva estas fracciones del desplazamiento temprano–tardío al cuadrado:

| Encoder | Redacción I | Redacción II | Coseno temprano–tardío completo |
| --- | ---: | ---: | ---: |
| small | 0,47319 % | 0,11858 % | 0,727733 |
| large | 0,77705 % | 1,97099 % | 0,719345 |
| E5 | 0,23013 % | 1,44967 % | 0,962416 |

Son fracciones geométricas, no porcentajes de significado explicado. La mayor parte del desplazamiento entre esos textos no se describe con las dos direcciones elegidas. Ello no invalida la pregunta local, pero impide vender el margen como resumen del cambio de sentido completo. Tampoco el coseno alto de E5 permite decidir que las naves conservan su relación: ese número mide cercanía global bajo esa representación, no equivalencia de sus relaciones figuradas.

La figura debe presentar la construcción del plano y luego los datos, con flechas entre ventanas y un indicador del residuo. No conviene mostrar únicamente las flechas y pedir al lector que adivine que son «madurez», «conflicto» o «cuidado».

## Qué conclusiones actuales requieren corregirse

1. **«Más contexto puede cambiar qué sentido gana».** Conservar como resultado descriptivo de una selección fija. Es más riguroso hablar de qué descripción queda primero. No se comparó comprensión completa con distintos presupuestos de contexto ni calidad de RAG en búsqueda libre.
2. **«La línea del choque es la más importante».** Sustituir por «su eliminación produjo el mayor descenso de este contraste entre las seis eliminaciones». No hubo un control que igualara el número o tipo de palabras retiradas; tampoco se aislaron todas las repeticiones a la vez.
3. **«18 configuraciones mantienen la función».** Esas configuraciones de un caso no son 18 réplicas ni muestras narrativas. Son sensibilidades limitadas a tres encoders, dos formulaciones y tres ventanas relacionadas. La referencia léxica separa también Fortress, lo que reduce la base para atribuir razonamiento relacional especializado.
4. **«La fuente superpone sentidos».** Esta es una conclusión de lectura de pasajes. Los scores y la evaluación de generadores son instrumentos que responden a ella; no originan ni establecen su verdad. Hay que mostrar por qué siguen juntos aspiración, bloqueo y daño.
5. **«Los ocho discos evolucionan de esta manera».** El material sostiene comparaciones entre casos y contracasos. La evidencia histórica más interesante puede ser una transformación de operaciones concretas sin cambio de tópico general: conservar/retirar una huella; ofrecer/rechazar amparo; someterse/discutir el precio. La selección debe quedar visible y un ejemplo temprano debe poder contradecir la cronología simple.
6. **«Los agentes validan».** Pueden proponer, disentir y cotejar. Una votación entre sistemas no sustituye la evidencia de modalidad, actor y resultado. Una cita existente tampoco acredita toda la afirmación.

## Prueba futura que sí distinguiría representación narrativa

Para una fase posterior, antes de llamar APIs: producir tripletas originales con el mismo tema y dos realizaciones de cada operación; variar por separado actor/afectado, posibilidad/aserción, promesa/cumplimiento y orden causal. Cruzar realización léxica con relación y evaluar transferencia a léxico no usado en los perfiles. Un control de superficie cercana debe cambiar la relación; una paráfrasis de superficie distinta debe conservarla. La evaluación debería incluir familias no usadas al diseñar los contrastes y criterios de apoyo independientes de los modelos evaluados.

No se ejecutó aquí esa fase. Doce controles originales son calibración ilustrativa, no sustituyen ese diseño. Añadir más scatterplots del mismo corpus no cerraría esta brecha.

## Propuesta editorial final

La pregunta más productiva para el artículo no es si el embedding «vio la madurez». Es si una misma materia verbal conserva su función cuando cambian el posesor, la modalidad, el coste o el cumplimiento. La respuesta debe permanecer doble: las canciones ofrecen desarrollos concretos que la lectura distingue; las representaciones aportan afinidades parciales cuyo comportamiento depende también del texto con que interrogamos el espacio. El post gana profundidad cuando deja que esas dos respuestas se corrijan entre sí.
