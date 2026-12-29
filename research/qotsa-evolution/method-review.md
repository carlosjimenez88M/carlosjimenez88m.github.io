# QOTSA: diseño metodológico para investigar cambio lírico

Revisión metodológica, 26 de octubre de 2026. Documento de diseño: no contiene resultados empíricos del catálogo ni afirmaciones biográficas. Se revisaron el post publicado sobre el retorno de motivos y `research/fear-lyrics/README.md`; las fuentes primarias consultadas están enlazadas junto a las recomendaciones.

## Qué pregunta podemos contestar

La pregunta no debería fijar su desenlace: **¿qué cambia, qué persiste y qué regresa en las situaciones, las posiciones y las relaciones que representan las letras a lo largo de los discos?** «Maduración» puede ser la inquietud inicial del lector, pero no una variable única ni el nombre anticipado de la conclusión.

Con un encoder congelado observamos cómo organiza textos escritos en momentos distintos. No observamos que el propio encoder haya aprendido a envejecer, ni medimos el desarrollo psicológico de una persona. Tampoco hacemos automáticamente *lexical semantic change*: que cambie el asunto o la valoración de una canción no demuestra que una palabra haya adquirido otro significado en la lengua. Los estudios clásicos de cambio léxico usan corpus históricos y evalúan usos o sentidos; esta discografía requiere otra unidad de interpretación. [Hamilton, Leskovec y Jurafsky, ACL 2016](https://aclanthology.org/P16-1141/).

Esta precaución tiene evidencia metodológica: cambios en variación contextual y sintaxis pueden producir altas puntuaciones de cambio sin un cambio lexicográfico defendible. Las evaluaciones recientes separan comparación de usos, inducción de sentidos y detección agregada de cambio. Nuestro estudio debe separar cambio de mezcla temática, cambio de postura dentro del tema y variación de forma. [Kutuzov, Velldal y Øvrelid, 2022](https://aclanthology.org/2022.nejlt-1.9/), [Periti y Tahmasebi, NAACL 2024](https://aclanthology.org/2024.naacl-long.240/).

Un título de trabajo que mantiene abierta la pregunta: **¿Cambian las palabras o cambia lo que hacemos con ellas? La evolución lírica de Queens of the Stone Age vista desde los embeddings.**

## Qué conservar y qué corregir respecto al estudio anterior

Conservar la distinción entre proximidad temática, compatibilidad de proposiciones y acuerdo entre lectores. Conservar también las fuentes identificadas por pasaje, las lecturas alternativas, los controles de negación y los recibos privados de las llamadas. Un encoder produce vectores; el modelo generativo redacta interpretaciones; una comprobación de IDs verifica acceso a documentos. Ninguno de esos tres productos sustituye a los otros.

Corregir la unidad textual: no descartar líneas de una palabra ni identificar seis líneas con una escena o una voz. Un estribillo corto puede concentrar justo lo que interesa. Guardar la transcripción íntegra de forma privada, las posiciones de cada línea y la segmentación utilizada; comparar varias segmentaciones sin modificar retrospectivamente el experimento congelado. Las etiquetas de sección de un proveedor pueden ayudar, pero no constituyen una anotación musical verificada.

No imponer a todos los textos un arco de recuperación o una secuencia de sucesos consumados. La teoría de la eventfulness distingue el cambio representado de la significación interpretativa que se le atribuye; un deseo puede persistir sin convertirse en un acontecimiento. [Peter Hühn, «Event and Eventfulness»](https://www-archiv.fdm.uni-hamburg.de/lhn/node/39.html).

## Corpus y unidades

1. Definir una edición original por álbum de estudio, verificar títulos, años, orden y créditos con fuentes oficiales; excluir reediciones, bonus, remixes, directos y duplicados del análisis principal. Contabilizar instrumentales sin inventarles letra. Registrar idioma, compositor y voz cuando haya evidencia, sin confundir personaje, intérprete y autor.
2. El álbum es el período de publicación observado. No rellenar con interpolaciones años sin álbum ni asignar la fecha de publicación como fecha conocida de escritura. El año real y el orden ordinal de álbum son dos análisis distintos.
3. **Canción como unidad principal:** cada canción pesa uno. Los bloques sirven para interpretación y representación, no para inflar el tamaño muestral. Una canción extensa o repetitiva no debe aportar más votos al disco por defecto.
4. **Bloques como unidad secundaria:** guardar longitud, número de líneas, posición relativa y turnos de voz comprobables. Usar ventanas cortas solapadas solo para recuperación; no tratar ventanas solapadas como observaciones independientes.
5. Comparar tres vistas preregistradas: letra íntegra; líneas únicas dentro de cada canción conservando la primera aparición; y representación equilibrada por sección cuando la segmentación sea fiable. La segunda vista mide contenido sin su frecuencia; no debe usarse para reconstruir el arco narrativo porque elimina retornos deliberados.
6. Para sintetizar embeddings de bloques, promediar dentro de canción antes de promediar canciones del álbum; guardar norma y dispersión. Comparar ese resumen con el embedding de la canción entera, comprobando truncamiento y límite de tokens. El promedio pierde orden por construcción.

Si el catálogo principal consta de ocho álbumes verificados, hay ocho momentos editoriales, aunque existan cientos de bloques. No hay ocho bandas independientes: el objeto es un catálogo, no una muestra representativa del rock.

## Variables que no deben fusionarse en «madurez»

| Dimensión | Unidad y operación | Qué no autoriza concluir |
| --- | --- | --- |
| Tema y subtema | Categorías descubiertas globalmente más etiquetas justificadas por pasajes; pertenencia múltiple en la lectura | Un tema nuevo es automáticamente más adulto |
| Relación y posición | Quién sostiene qué ante quién; aceptación, rechazo, dependencia, confrontación, retirada o coexistencia, con paráfrasis y fuentes | Un yo gramatical es el compositor; un reclamo demuestra separación |
| Agencia | Actor, acción, objetivo y realización por separado | Mencionar libertad demuestra haberla alcanzado |
| Tiempo y compromiso | Pasado/presente/futuro; real, deseado, posible o condicional; certeza del hablante, no del anotador | Incertidumbre equivale a profundidad o resignación |
| Valoración | Qué se protege o rechaza y si su valor cambia entre apariciones | Sentimiento negativo equivale a decadencia |
| Evento y presentación | Cambio representado; recuerdo, anticipación, cita; función en el discurso | El orden del relato siempre es el orden de los sucesos |
| Recursos formales | Densidad de repeticiones, longitud, pronombres, modalidad, diversidad léxica controlada por longitud | Vocabulario más diverso equivale a mejores letras |
| Metáfora | Expresión, lectura literal alternativa y función propuesta, con fuentes | Una similitud entre vectores demuestra intención autoral |

Las variables interpretativas necesitan una rúbrica con ejemplos positivos, negativos y casos ambiguos. Los campos pueden coexistir: un evento recordado puede haber ocurrido realmente; una voz puede conservar su deseo y reconocer su incertidumbre. Las categorías del estudio anterior mezclaban esas dimensiones y generaban desacuerdo artificial.

## Cinco pruebas prioritarias y falsables

### 1. ¿Hay una trayectoria más allá del vocabulario y la repetición?

Fijar antes de mirar las salidas un pequeño conjunto de contrastes, por ejemplo control externo/agencia propia o certeza/ambivalencia, con varias anclas originales por polo y contraejemplos. No llamarlos «ejes de madurez». La puntuación de un texto puede ser la media de cosenos con un polo menos la media con el otro; registrar fórmula, texto y versión exactos de las anclas. Una frase que contiene ambos polos es un caso de prueba, no un error a ocultar.

Medir canciones y resumir por álbum. Contrastar la tendencia con el año y con el orden de álbum. **Hipótesis refutable:** la dirección sobrevive al cambio de encoder, al retiro de cada álbum y a equilibrar repeticiones. Si cambia de signo al omitir un álbum o al reformular una ancla, no hay una trayectoria robusta que contar. Mostrar también el efecto de la longitud y una representación TF–IDF/LSA; si el patrón solo sigue vocabulario explícito, esa es una explicación más económica que comprensión narrativa.

Visual principal: puntos por canción, promedio de álbum y paneles por encoder, con la misma pregunta semántica y escala rotulada. Los intervalos de remuestreo reflejan sensibilidad a composición, no ignorancia sobre las canciones censadas.

### 2. ¿Cambia de temas o cambia de postura dentro de los temas que persisten?

Entrenar un modelo temático global sin usar el año como dato de entrada, conservar outliers y después comparar proporciones por álbum con peso igual por canción. Separar dos cantidades: la distribución de temas del disco y la postura o valoración **dentro** de un tema compartido. Un desplazamiento de centroide puede proceder solo de que haya más canciones de cierto tema; no es prueba de que ese tema se trate de otra manera.

Para una descomposición sencilla, fijar pesos temáticos comunes y calcular puntuaciones de postura estandarizadas a esa mezcla. Compararlas con las medias observadas. Si la tendencia desaparece al fijar la mezcla, el hallazgo es una redistribución temática. Si persiste dentro de un tema con suficientes canciones y fuentes claras, hay evidencia para investigar un cambio de tratamiento. No calcular tendencias intratema con uno o dos ejemplos como si fueran poblaciones.

Visual: dos paneles relacionados: proporción temática por álbum y distribución intratema del eje de postura. Un río de temas puede ser útil, siempre que su leyenda diga que conecta categorías equivalentes entre discos y no canciones que se convierten unas en otras.

### 3. ¿El encoder distingue una nueva postura de un eco léxico?

Crear antes de obtener los vectores un pequeño conjunto original reservado: paráfrasis, negación con alcance explícito, cambio de participante, cambio de referencia temporal, posibilidad frente a hecho y misma palabra con otra valoración. Igualar razonablemente las longitudes. Medir márgenes entre paráfrasis y transformaciones, sin hacer de la negación un sinónimo universal de contradicción. Comparar los mismos ítems en todos los encoders y mostrar casos de fracaso.

Después usar una selección explícita de pares reales que reusan un objeto o motivo en álbumes distintos. Para cada par, registrar proposiciones, voces, tiempos y una lectura alternativa. El modelo generativo debe aportar IDs de pasajes expuestos. La evaluación es de recuperación y de preservación de esas distinciones, no una votación sobre quién lee mejor.

Hipótesis refutable: un desplazamiento geométrico que llamamos de postura debe corresponder a cambios de postura anotados en pares reservados y no únicamente a palabras diferentes. No basta con un alto coseno o un buen resultado NLI genérico. Los problemas que causa la proximidad superficial motivaron objetivos específicos de entrenamiento con negaciones. [Wang et al., SNCSE, 2022](https://arxiv.org/abs/2201.05979).

Visual: matriz de similitud ordenada por transformación y un mapa de proposiciones con etiquetas interpretativas y fuentes. Una región semántica compartida puede contener rechazo y acuerdo.

### 4. ¿Coinciden los proveedores sobre la geometría, aunque no las coordenadas?

Comparar sobre exactamente las mismas canciones las matrices de similitud, el solapamiento de vecinos y CKA lineal centrado. Las dimensiones pueden diferir; no hace falta reducir todos los modelos a la misma dimensión para comparar una matriz de relaciones. Normalización, centrado y ponderación de canciones deben quedar registrados. CKA mide similitud entre representaciones, no calidad interpretativa ni validez literaria. [Kornblith et al., ICML 2019](https://proceedings.mlr.press/v97/kornblith19a.html).

No comparar diferencias crudas de coseno entre encoders como si compartieran escala. Usar rangos, vecinos y efectos estandarizados dentro de modelo. Un Procrustes sobre puntos emparejados puede ayudar a alinear dos proyecciones para una ilustración, pero ajustar y evaluar la alineación en los mismos puntos puede disimular diferencias. No tratar ese dibujo como validación independiente.

Hipótesis refutable: los discos que llamamos próximos y las separaciones que justificamos se sostienen en más de una representación y frente al baseline léxico. Si se sostienen solo en un modelo, reportar la divergencia y estudiar qué rasgo la explica.

Visual: panel CKA/RSA entre modelos, calor de distancias entre álbumes en el espacio original y líneas de rango de los vecinos concretos de una canción seleccionada. No promediar embeddings de proveedores diferentes.

### 5. ¿Hay retornos, desvíos o rupturas, en vez de una sola escalera hacia adelante?

Calcular distancias entre distribuciones de canciones de álbumes, además de centroides. Mostrar dispersión interna, porque dos álbumes con igual media pueden contener conjuntos distintos. Comparar distancia entre álbumes adyacentes con la separación temporal real; mostrar la matriz completa permite detectar un disco posterior que se acerca a uno temprano. Verificar cada supuesta reaparición mediante pares de canciones y motivos con evidencia.

Hipótesis refutable: la serie puede no ser monótona; una narrativa de avance continuo debe perder frente a la matriz si existen regresos consistentes. Evitar elegir retrospectivamente un punto de ruptura y luego presentar su p como confirmatorio. Los cambios de integrantes, voces o ediciones pueden describirse como contexto verificado, pero este diseño no identifica sus efectos causales.

Visual: matriz cronológica de distancias más un recorrido de centroides en PCA global con nubes de canciones. La línea de álbumes solo une momentos de publicación; no demuestra el proceso mental entre ellos.

## BERTopic y gráficos temporales: uso preciso

`topics_over_time` parte de un BERTopic ya ajustado globalmente: el tiempo caracteriza la frecuencia y la representación local de esos temas, no vuelve a descubrir de forma libre la estructura de cada álbum. Por defecto puede mezclar representaciones con el promedio global y con el período anterior. Para estudiar vocabulario realmente presente en cada disco, ejecutar también `global_tuning=False, evolution_tuning=False` y mostrar la sensibilidad; el smoothing no debe crear en la lectura una continuidad que proviene del parámetro. Conservar las frecuencias originales y los outliers. [Documentación primaria de BERTopic](https://maartengr.github.io/BERTopic/getting_started/topicsovertime/topicsovertime.html), [implementación de `topics_over_time`](https://github.com/MaartenGr/BERTopic/blob/master/bertopic/_bertopic.py).

No confundir este procedimiento con el modelo probabilístico temporal de Blei y Lafferty, que modela evolución de distribuciones temáticas con un modelo de espacio de estados. No parece necesario añadir ese modelo complejo a una discografía pequeña si no responde a una pregunta adicional. [Blei y Lafferty, ICML 2006](https://www.cs.cmu.edu/afs/cs/usr/lafferty/www/pub/dtm.pdf).

En pocos documentos, HDBSCAN puede producir muchos outliers o pocos grupos. Ese resultado es informativo. No forzar suficientes topics para llenar una figura. Evaluar un pequeño grid fijado de antemano; estabilidad de coasignación por canción, palabras representativas, ejemplos y cobertura son más informativos que escoger el gráfico visualmente más claro. HDBSCAN no convierte la probabilidad de pertenencia en probabilidad de que una canción «trate de» ese tema.

## UMAP, PCA y trayectoria: tres advertencias concretas

- Ajustar **un UMAP global por encoder**, con canciones de todos los álbumes en el mismo espacio y colores por fecha. No ajustar un UMAP independiente por disco y conectar sus centroides. Semillas y parámetros cambian el plano; comprobar vecinos del espacio original y una cuadrícula pequeña de estabilidad. La documentación explica que UMAP altera densidad y estructura al contraer componentes. El tamaño o vacío de una isla no es la diversidad semántica original. [UMAP FAQ](https://umap-learn.readthedocs.io/en/latest/faq.html).
- AlignedUMAP necesita relaciones entre observaciones de cortes distintos. Sus ejemplos usan entidades que reaparecen. Las canciones diferentes de discos sucesivos no son entidades emparejadas; no inventar correspondencias para obtener una animación convincente. [Documentación de AlignedUMAP](https://umap-learn.readthedocs.io/en/latest/aligned_umap_politics_demo.html).
- En PCA global, rotular cada eje con su varianza explicada y mostrar también la varianza acumulada. No renombrar PC1 como madurez porque los álbumes se ordenan por fecha. Las diferencias y pruebas se calculan en las representaciones originales o en ejes semánticos definidos, no en distancias del plano UMAP. Un PCA 3D puede ser un explorador complementario, sin hacer que la tercera dimensión se convierta en el año por sorpresa.

## Inferencia y sensibilidad con pocos álbumes

Si se estudia el catálogo definido completo, sus proporciones son descripciones de ese catálogo. La variación entre canciones es real, no un error de muestreo que una banda estrecha borre. Mostrar puntos individuales y denominadores en primer lugar.

Un bootstrap de canciones **dentro de cada álbum** describe cuánto depende una media de esa composición. No resamplear bloques como observaciones independientes; y no llamarlo incertidumbre sobre toda la carrera o todas las canciones posibles. Hacer leave-one-song-out y leave-one-album-out es más legible para detectar un resultado dominado por una sola obra.

Para una tendencia con ocho álbumes, una permutación de etiquetas de tiempo por álbum conserva la agrupación y admite hasta 8! asignaciones; su null supone intercambiabilidad bajo esa referencia. La carrera real no está aleatorizada: reportar el resultado como referencia descriptiva, no evidencia causal. No repartir fechas distintas a canciones del mismo álbum. Distinguir año real y orden ordinal; ambos dan preguntas diferentes cuando hay pausas largas.

No usar «clustered by artist»: hay un solo artista. Errores robustos por ocho álbumes son frágiles; un modelo mixto complejo tampoco crea nuevos momentos históricos. Con pocos períodos, priorizar magnitud, direcciones concordantes, sensibilidad y ejemplos verificables por encima de significación. Limitar las hipótesis principales; si se exploran muchos ejes, publicar todos y distinguir exploración de confirmación.

La estabilidad entre encoders no suministra independencia absoluta: pueden compartir datos y objetivos. El acuerdo entre modelos lectores es repetibilidad bajo esas configuraciones, no una probabilidad de verdad. La evaluación del cambio semántico se fortalece con juicios de usos explícitos y criterios independientes, como ilustra el diseño de SemEval. [Schlechtweg et al., SemEval 2020 Task 1](https://aclanthology.org/2020.semeval-1.1/).

## Papel del RAG y el grafo

LangGraph debería hacer visible la cadena: seleccionar pregunta → recuperar candidatos con más de un método → diversificar por álbum → comprobar acceso → separar proposiciones y voces → contrastar lectura y contraejemplo → validar fuentes → computar métricas → redactar una afirmación acotada. La herramienta útil es un registro de pruebas, no un comité que fabrique consenso.

Separar recuperación de explicación. En retrieval, comparar BM25, dense, híbrido y recuperación contrastiva de pasajes que apoyen y contradigan una hipótesis; medir cobertura de pares anotados y concentración por álbum. En generación, comparar los mismos paquetes de evidencia, mismo presupuesto de entrada y salida, misma pregunta y misma rúbrica. Un resultado que solo ve un proveedor no permite atribuir su diferencia al lector.

Cada afirmación temporal debe poder desplegar qué canciones la sostienen y cuáles la contradicen. Las fuentes biográficas no deben entrar en la primera lectura lírica: inducirían la historia que el estudio intenta comprobar. Una segunda capa, claramente distinguida, puede preguntar si el contexto documentado cambia la interpretación. Ocultar títulos no garantiza anonimato cuando las letras son reconocibles.

## Qué debe entregar la primera ejecución

1. Un manifiesto verificable, cobertura real y tabla por canción, con controles de repetición y longitud.
2. Las cinco pruebas anteriores ejecutadas con resultados negativos preservados y comparativas de los mismos textos.
3. Al menos tres mecanismos interpretativos sostenidos por evidencia concreta, o una explicación honesta de por qué los datos no permiten distinguirlos.
4. Una galería en la que cada figura indique unidad, denominador, espacio de cálculo y límite: cronología; UMAP exploratorio; distancias/PCA; temas y tratamiento intratema; ejes por canción; acuerdo de geometrías; casos con proposiciones y fuentes; trazas de recuperación.
5. Un cuaderno ejecutado, métricas públicas sin letras completas, explorador de evidencia y un borrador español que empiece por una pregunta musical y termine en lo que las pruebas permiten afirmar. No prometer de antemano que el grupo «maduró», que se volvió más introspectivo o que una experiencia personal explica un cambio.
