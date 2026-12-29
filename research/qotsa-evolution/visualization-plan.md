# QOTSA: diseño visual y comparación entre representaciones

Propuesta de investigación; todavía no son resultados. Fuentes primarias consultadas el 26 de octubre de 2026. No se hicieron llamadas de inferencia ni se enviaron letras a proveedores al preparar este documento.

## Qué queremos reconocer

La pregunta productiva es si cambian los problemas que plantean las voces de las canciones, las posiciones que adoptan frente a ellos y las consecuencias que reconocen. Un desplazamiento geométrico puede sugerir un cambio de asunto. Para hablar de una revisión de valores necesitamos además atribuir una proposición a una voz y observar qué la sostiene, limita o contradice. “Maduración” será una interpretación que debe defenderse con ejemplos y contraejemplos, no el nombre de una coordenada ni una puntuación que crece por construcción.

Usar un mismo encoder congelado sobre todo el catálogo mide diferencias entre textos en esa representación. No demuestra que la lengua misma haya cambiado ni permite atribuir al autor las posiciones de una voz lírica. Los años son fechas de publicación, no fechas de composición ni observaciones anuales de una persona.

## Matriz de modelos y tratamiento simétrico

Los encoders y los lectores tendrán papeles diferentes. El encoder convierte texto en una geometría; los lectores proponen interpretaciones con direcciones de evidencia. La interpretación de Claude no constituye un “embedding de Anthropic”. La documentación actual de Anthropic dice que no ofrece un encoder propio y dirige a Voyage, que es otro proveedor y requiere acceso separado. [Anthropic: embeddings](https://platform.claude.com/docs/en/build-with-claude/embeddings).

| Familia | Condiciones propuestas | Propósito |
| --- | --- | --- |
| OpenAI | `text-embedding-3-small`, 1024 y 1536 dimensiones; `text-embedding-3-large`, 1024 y 3072 | Contrastar tamaño del encoder a 1024 y sensibilidad al número de dimensiones dentro de cada encoder. |
| Google | `gemini-embedding-2`, 1024 y 3072; `gemini-embedding-001` como comparación opcional si el acceso existe | Comparar una familia independiente y comprobar sensibilidad a configuración, sin mezclar sus vectores. |
| Local | `intfloat/multilingual-e5-large`, 1024; `BAAI/bge-m3`, dense 1024 | Contraste reproducible con pesos abiertos. Elegir primero uno si recursos limitados. |
| Lectores | Un modelo de OpenAI, uno de Anthropic y uno de Google disponibles en la cuenta | Misma rúbrica, mismo texto y presupuesto suficiente de salida; resultados individuales y desacuerdos. |

OpenAI documenta 1536 dimensiones por defecto para `small`, 3072 para `large` y reducción mediante `dimensions`. Por tanto, “small 3072” no es una condición comparable admitida por esa documentación. Guardar modelo, dimensiones solicitadas y longitud recibida; normalizar explícitamente los vectores usados en estadísticas. [OpenAI: vector embeddings](https://developers.openai.com/api/docs/guides/embeddings).

La documentación vigente incluye `gemini-embedding-2` y mantiene `001`. Ambos admiten hasta 3072 dimensiones; sus espacios son incompatibles. `001` usa `task_type`; `2` utiliza instrucciones en el texto. No pasar una lista de entradas a `2` suponiendo que devolverá un vector por canción: puede agregarlas. Verificar una salida por unidad y conservar la configuración exacta. La comparación principal debe fijar un propósito de similitud semántica; recuperación usa otro índice con el formato apropiado. [Google: embeddings](https://ai.google.dev/gemini-api/docs/embeddings).

E5 requiere prefijos de tarea: `query:` para similitud simétrica o clustering; en recuperación, `query:` y `passage:`. Su escala de cosenos tiende a ser elevada según la propia ficha, de modo que no se comparan umbrales absolutos entre encoders. BGE-M3 permite dense, sparse y multivector; fijar dense para la comparación principal y reservar las otras dos modalidades para el experimento de recuperación. [E5: ficha del modelo](https://huggingface.co/intfloat/multilingual-e5-large), [BGE-M3: ficha del modelo](https://huggingface.co/BAAI/bge-m3).

### Operación y coste

No convertir “todas las claves” en “todas las combinaciones”: la matriz anterior distingue decisiones que responden preguntas diferentes. A la fecha de consulta, OpenAI lista USD 0,02 y USD 0,13 por millón de tokens para small y large; Google lista USD 0,20 por millón de tokens de texto para Embedding 2 en modo estándar y USD 0,10 en batch. Son precios de documentación, no evidencia de crédito o acceso de esta cuenta. Fijar presupuesto local, cachear por hash del texto y configuración y registrar el coste real. [OpenAI small](https://developers.openai.com/api/docs/models/text-embedding-3-small), [OpenAI large](https://developers.openai.com/api/docs/models/text-embedding-3-large), [Google: precios](https://ai.google.dev/gemini-api/docs/pricing).

Los límites de Google se aplican por proyecto y varían por modelo; varias claves del mismo proyecto no multiplican su cuota. Registrar fallos de disponibilidad en el cuaderno técnico y representar explícitamente condiciones no ejecutadas en las comparativas. No sustituir sus datos por los de otro encoder. [Google: límites](https://ai.google.dev/gemini-api/docs/rate-limits).

## Unidades que evitan una historia fabricada

- Catálogo principal: ediciones de estudio verificadas, una fecha y un ID por lanzamiento original; bonus, versiones en vivo y reediciones en un análisis separado. Instrumentales figuran en cobertura, sin inventar letras.
- Canción: una unidad con peso igual en comparaciones por álbum. Una canción más larga no aporta automáticamente más votos al retrato de una época.
- Bloque: conservar líneas de una palabra y marcadores de sección si la fuente los ofrece. Ventanas de líneas no son por sí mismas versos, estribillos ni eventos. Guardar posiciones originales y una segmentación alternativa.
- Duplicados: análisis principal de los textos efectivamente repetidos y sensibilidad con estribillos deduplicados. Un retorno tiene valor narrativo, pero cien copias no son cien observaciones independientes.
- Conservar el texto original y su hash en caché privada. Las salidas públicas muestran metadatos, paráfrasis y IDs; no redistribuyen letras completas.
- Los años sin lanzamiento no tienen una prevalencia observada. Las líneas que unen álbumes sirven de guía temporal y se rotulan así; evitar interpolación suave y afirmaciones sobre 2026 si no existe una nueva observación.

## Ocho figuras, con pregunta, dato y condición de refutación

### 1. Un catálogo, varias geometrías: atlas paralelo

**Pregunta.** ¿Encuentran encoders distintos vecindades semejantes entre canciones antiguas y recientes?

**Diseño.** Panel por encoder, UMAP global ajustado una vez con todas las canciones elegibles; un punto por canción y color secuencial por lanzamiento. Al seleccionar una canción, señalar sus diez vecinos en todos los paneles y mostrar sus títulos, álbumes y distancias en una tabla. Un segundo modo ofrece PCA 3D con los tres porcentajes de varianza en los ejes. Una flecha une solo las posiciones medias de álbumes consecutivos como guía temporal.

**Dato y estadística.** Vectores de canciones normalizados, derivados con el mismo procedimiento en todos los encoders. Si se promedian bloques, cada canción aporta el mismo peso; contrastar con embeddings de la letra completa cuando no haya truncamiento. Mostrar trustworthiness para k=5 y 10; PCA de cada encoder ajustado globalmente y sin whitening. Semillas UMAP 17, 42 y 73, vecindades 10/20/40, min_dist 0,1/0,3 como sensibilidad predefinida.

**Qué permite concluir.** Proximidad y vecindades dentro de una representación; identifica parejas que conviene leer.

**Qué lo refuta o limita.** Una separación que desaparece con semilla o parámetros, o que no coincide con las vecindades originales, no sostiene una periodización. No comparar el eje X de OpenAI con el X de Google. No llamar “más diversidad” a una nube UMAP más grande: UMAP no conserva densidades y puede crear separaciones artificiales. [UMAP: clustering](https://umap-learn.readthedocs.io/en/latest/clustering.html), [UMAP: reproducibilidad](https://umap-learn.readthedocs.io/en/latest/reproducibility.html), [trustworthiness](https://scikit-learn.org/stable/modules/generated/sklearn.manifold.trustworthiness.html).

### 2. ¿Se desplaza el centro o se ensancha el repertorio?

**Pregunta.** ¿Un álbum introduce otra zona semántica, reúne más asuntos distintos o hace ambas cosas?

**Diseño.** Dos líneas de puntos por encoder sobre el eje de fechas reales. Arriba: distancia entre los centroides de álbumes consecutivos; abajo: dispersión interna de canciones por álbum. Añadir número de canciones y norma del centroide. Fondo con rango nulo por permutación de etiquetas de álbum conservando sus tamaños. Los intervalos de remuestreo se denominan sensibilidad a selección de canciones, no error de medición de todo el catálogo.

**Dato y estadística.** Para canción unitaria x_i, centroide sin renormalizar mu_A y D_A = promedio(||x_i - mu_A||²) = 1 - ||mu_A||². Cambio de centro C_AB = ||mu_A - mu_B||. Son dos operaciones diferentes. Complemento: mediana de distancias coseno entre canciones dentro del álbum. Remuestrear canciones, no bloques como si fueran independientes. No promediar scores crudos de proveedores; mostrar cada panel y efectos respecto de su propio nulo.

**Qué permite concluir.** Diferencia entre desplazamiento del repertorio y heterogeneidad. Un centro quieto puede esconder polarización; por eso se inspeccionan canciones extremas.

**Qué lo refuta o limita.** Un cambio sostenido por una sola canción, el número de bloques o una reedición deja de ser un patrón robusto. Un pico presente solo en un encoder exige explicar esa sensibilidad. Ni dispersión ni distancia prueban maduración intelectual.

### 3. Varianza visible y diferencias que la proyección oculta

**Pregunta.** ¿Cuánto del catálogo cabe en las imágenes que acabamos de mirar?

**Diseño.** Panel izquierdo: varianza explicada acumulada por número de componentes, todos los encoders en líneas separadas, marcadores en 2, 3 y 10. Panel derecho: matriz álbum×álbum de distancias originales con igual orden cronológico, selector de encoder y un recuadro con pares de canciones que parecen cercanos en 2D pero no lo son en el espacio original.

**Dato y estadística.** PCA global centrado, porcentaje acumulado y rango efectivo. En matriz usar mediana de distancia entre pares de canciones de dos álbumes; para diagonal, excluir pares idénticos. La leyenda deja claro que las escalas de familias no están calibradas. Elegir ejemplos por máximo error de vecindad usando una regla previa y no por conveniencia editorial.

**Qué permite concluir.** Hace visible el coste de resumir miles de dimensiones; muestra posibles continuidades entre álbumes no adyacentes.

**Qué lo refuta o limita.** Si PC1–3 explica poco, la trayectoria 3D ilustra una fracción pequeña de la variación y no es el argumento principal. Una matriz de álbumes no demuestra una evolución lineal. [PCA: definición y explained_variance_ratio](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html).

### 4. El asunto persiste, cambia su presencia

**Pregunta.** ¿Qué subtemas ganan o pierden presencia en los lanzamientos, y cuánto depende esto del encoder?

**Diseño.** Pequeños múltiples de tópicos: X fecha real de publicación; Y fracción de canción asignada al tópico, primero promediada dentro de canción y después por álbum. Fila visible de no asignados. Alternativa visual tipo río, sin sugerir que una canción concreta se transformó en otra. Cada tópico abre sus bloques representativos y contraejemplos para lectura.

**Dato y estadística.** BERTopic global sin fecha en el entrenamiento; una identidad de tópico compartida por toda la serie. Luego representación por álbum. Reportar cobertura y estabilidad al retirar un álbum y al deduplicar estribillos. No ajustar un modelo independiente por año ni unir el tópico 0 de modelos distintos. Construir correspondencias entre modelos mediante solapamiento de canciones/bloques; los tópicos sin correspondencia quedan visibles. No interpretar las probabilidades de HDBSCAN como probabilidad de que la interpretación literaria sea verdadera.

**Qué permite concluir.** Una distribución de asuntos y su vocabulario contextual; genera hipótesis sobre persistencia, sustitución y combinación de temas.

**Qué lo refuta o limita.** Si la supuesta aparición coincide con un tópico inestable, una sola letra o ruido reclasificado, no hay evidencia de emergencia. BERTopic permite suavizar representaciones con información global y del tiempo anterior; ejecutar primero sin evolution_tuning para no fabricar continuidad y mostrar la sensibilidad al suavizado. [BERTopic: topics over time](https://maartengr.github.io/BERTopic/getting_started/topicsovertime/topicsovertime.html).

### 5. La misma palabra, otra apuesta: mapa de roles y posiciones

**Pregunta.** Cuando reaparece un motivo —control, deseo, escape, pérdida—, ¿es meta, amenaza, recurso, obstáculo o algo ambivalente para la voz que habla?

**Diseño.** Matriz motivo×álbum. Cada celda tiene dos o tres barras paralelas, una por lector, con distribución de roles. Abajo, un gráfico de afirmaciones con nodos separados por voz y enlaces rotulados: sostiene, limita, contradice o deja sin resolver. Selección de un motivo muestra dos canciones de décadas distintas y una contraejemplo. Las citas se ofrecen por ID y paráfrasis original.

**Dato y estadística.** Rúbrica fijada antes de ver la tendencia: voz, objeto, proposición, rol del motivo, fundamento, objeción y desenlace textual. Lectores reciben texto sin año/título en condición principal, pero eso no garantiza que no lo reconozcan. Una asignación puede tener evidencia válida en dirección y seguir siendo una interpretación debatible. Separar validación de IDs, apoyo textual e interpretación. Mostrar desacuerdos y cambios de rol para el mismo tópico.

**Qué permite concluir.** Distingue mayor frecuencia de un motivo y cambio en su valoración. Es la figura más cercana a la hipótesis de maduración, pero requiere explicar de forma reflexiva el criterio normativo elegido.

**Qué lo refuta o limita.** Si los lectores no distinguen voces, atribuyen consecuencias inexistentes o solo cambian al mostrar el año, no se presenta el resultado como transformación lírica estable. Una votación mayoritaria es consenso de sistemas, no confirmación externa.

### 6. Cómo ocurre el cambio dentro de una canción

**Pregunta.** ¿Las canciones posteriores introducen más razones, objeciones, incertidumbres o cambios de perspectiva antes del retorno?

**Diseño.** Cronogramas en carriles separados por voz: X posición original de bloque, Y voz; nodo = proposición o postura, color = motivo, forma = acto (afirmación, petición, rechazo, condición). Un retorno se enlaza con arco rotulado estable, matizado, revalorado, contrapuesto o indeterminado. Panel de self-similarity a su lado. Seleccionar parejas con alta proximidad y postura opuesta, baja proximidad y postura compatible, y controles estables.

**Dato y estadística.** Vectores de bloques para similitud; etiquetas de relaciones con fuentes y lectura editorial separada. La matriz no decide la relación. Comparar un número fijado de casos por período con una regla de selección explícita. Si se resumen proporciones de mecanismos por álbum, usar denominador de canciones elegibles y mostrar ejemplos que no cumplen el patrón.

**Qué permite concluir.** Dónde se construye una relectura: nueva voz, razón intermedia, cambio de objeto o revaloración. Puede mostrar que una letra conserva su posición y cambia nuestra lectura del conflicto.

**Qué lo refuta o limita.** Si la relación desaparece al fijar quién habla o al distinguir evento de deseo, retirar la conclusión. Una curva de sentimiento no sustituye estos mecanismos. No colocar el contexto posterior al retorno como causa de lo ocurrido antes.

### 7. ¿Coinciden las herramientas sobre lo que está cambiando?

**Pregunta.** ¿La evolución propuesta es compartida por geometrías distintas o depende de una sola familia?

**Diseño.** Heatmap encoder×encoder de correlación de disimilitudes; heatmap paralelo de coincidencia de vecinos top10. Tabla de las canciones más y menos estables. Cada fila muestra las cinco vecindades y los motivos propuestos por lectores. Matriz adicional de signo de contraste entre álbumes para cada encoder.

**Dato y estadística.** Mismas canciones en todas las condiciones. RSA: Spearman sobre triángulo superior de matrices de distancia, excluyendo diagonal. Vecinos: media de |N_a(i)∩N_b(i)|/k. Remuestrear unidades canción y reconstruir matrices; los N(N−1)/2 pares no son observaciones independientes para un p-valor estándar. CKA lineal puede ser diagnóstico complementario; no hace falta alinear coordenadas por Procrustes para estas dos medidas. [RSA, Kriegeskorte y colegas](https://www.frontiersin.org/journals/systems-neuroscience/articles/10.3389/neuro.06.004.2008/full), [CKA, Kornblith y colegas](https://proceedings.mlr.press/v97/kornblith19a.html).

**Qué permite concluir.** Acuerdo de estructura y localización de desacuerdos; no exactitud. Una lectura robusta debe explicar tanto las vecindades compartidas como sus excepciones.

**Qué lo refuta o limita.** Una alta RSA global puede convivir con discrepancias en las canciones centrales del argumento. Mostrar ambas escalas. Más dimensiones, más coste o mayor acuerdo no equivalen a mejor comprensión literaria.

### 8. Qué añade recuperar contexto: la prueba de LangGraph

**Pregunta.** ¿El contexto permite reconocer cambios de posición que un vecino semántico deja fuera, y qué parte del contexto importa?

**Diseño.** A la izquierda, grafo de workflow real: consulta→recuperación→control de voces/fechas→lectores independientes→validación de citas→contralectura→síntesis con incertidumbre. A la derecha, mapa caso×condición con juicio, apoyo y acceso. Condiciones emparejadas: top-k denso, BM25/híbrido, extremos objetivo, contexto en orden, mismo contexto permutado y contexto con puente retirado. Misma evidencia y presupuesto por lector.

**Dato y estadística.** Congelar casos y preguntas antes de ejecutar, incluyendo controles negativos escritos por el investigador. Medir acceso a ambos extremos, cobertura de evidencias clave, citas no expuestas, apoyo del juicio y cambios del juicio al alterar una sola condición. Un límite de tokens equivalente y un conjunto común de bloques son necesarios para atribuir el efecto al orden; la ablation del puente conserva todo lo demás. Versionar prompts y no llamar “ablación del orden” a una comparación que también cambia longitud, instrucciones y targets.

**Qué permite concluir.** Un efecto localizado de recuperación, orden o acceso sobre interpretaciones auditables. El grafo permite rastrear dónde una objeción se perdió y evita que una narración fluida esconda falta de evidencia.

**Qué lo refuta o limita.** Si el juicio no cambia con texto alterado, podría depender de reconocimiento o de una rúbrica insensible; probar un control con contenido original y entidades nuevas. Una síntesis mejor redactada no demuestra mejor evidencia. Las claves disponibles no obligan a incluir una familia que no pudo ejecutar el mismo protocolo.

## Orden de lectura recomendado

El texto abre con dos canciones que comparten un problema y lo colocan en posiciones distintas. Presenta la hipótesis, muestra el cambio de asunto y dispersión (2), la persistencia de subtemas (4) y la función que adquieren (5). Después entra en las trayectorias concretas (6). Solo entonces explica qué compartieron los encoders (1, 3, 7) y qué añadió recuperar contexto (8). Cada gráfico se acompaña de una afirmación empírica, una explicación y un contraejemplo. La conclusión debe poder sobrevivir aunque retiremos el UMAP más vistoso.

## Decisiones que conviene congelar antes de resultados

1. Alcance de álbumes y ediciones, elegibilidad de letras, tratamiento de instrumentales y voces acreditadas.
2. Segmentación principal y alternativa; tratamiento de estribillos y ventanas; hash de cada unidad.
3. Modelos y configuraciones exactas; estrategia de normalización; corpus común efectivo para comparar proveedores.
4. Definiciones de “asunto”, “postura”, “cambio”, “objeción” y “maduración”; etiquetas abiertas para casos indeterminados.
5. Casos de lectura profunda y controles, elegidos antes de ver qué condición produce el relato más atractivo.
6. Estadísticas primarias: desplazamiento y dispersión originales, prevalencia por canción, RSA y vecindad. Proyecciones como apoyo exploratorio.
7. Sensibilidades y condiciones que nos harían retirar una afirmación. No transformar cada resultado negativo en un nuevo prompt hasta obtener la historia deseada.

