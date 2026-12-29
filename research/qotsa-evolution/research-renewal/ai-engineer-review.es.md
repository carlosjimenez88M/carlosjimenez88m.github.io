# Auditoría de ingeniería: separar representación, evidencia e interpretación

La versión anterior es más rigurosa que una lectura de islas UMAP, pero todavía obliga al lector a reconstruir demasiados pasos. La pregunta literaria, la definición de los perfiles, la codificación, el coseno y el juicio de un generador aparecen separados. La abundancia de precauciones no sustituye una experiencia en la que el lector pueda comprobar una afirmación. El problema gráfico principal es esa discontinuidad, no la falta de otra proyección.

## Qué permite afirmar la ejecución y qué requiere otro experimento

1. **Un cambio de ranking no equivale a una pérdida de información.** El resultado de las naves demuestra sensibilidad del contraste fijado a la ventana. La eliminación de una línea vuelve inspeccionable esa sensibilidad. No demuestra dónde ni cómo guarda la relación un encoder, y retirar texto cambia léxico y longitud. La inferencia defendible es condicional: la etiqueta dominante entre estos perfiles puede ocultar una diferencia a la que la representación sí responde.
2. **Los perfiles aportan la pregunta del investigador.** No son subtopics encontrados de forma autónoma. Sus dos redacciones revisadas ponen a prueba una dependencia concreta, sin eliminar la selección inicial de los casos o construir una verdad de referencia. El explorador debe dejar disponibles ambas formulaciones reales en inglés y sus rótulos de orientación en español.
3. **La secuencia de ventanas no es una trayectoria narrativa.** Cambiar una entrada de una a seis líneas y volver a codificarla produce representaciones de textos diferentes. No se está promediando una representación por línea ni observando el estado interno del modelo mientras lee. El gráfico debe nombrar su eje como cantidad de líneas suministradas. El orden de aparición de primer pasaje y retorno pertenece a otro eje conceptual.
4. **El grafo ejecutado es un workflow.** `context_readers.py` tiene tres nodos predeterminados: recuperación por anclajes ya elegidos, interpretación y validación de direcciones. No hay búsqueda libre, elección autónoma de herramientas o revisión dinámica por nueva evidencia. La [documentación oficial de LangGraph](https://github.com/langchain-ai/docs/blob/main/src/oss/langgraph/workflows-agents.mdx) distingue recorridos definidos previamente y agentes que deciden sus propios pasos. El post debería hablar de workflow inspeccionable, sin presentar el mero uso de la biblioteca como prueba de agencia.
5. **Una cita válida no valida la afirmación.** Los 286 campos estructuralmente utilizables no son 286 interpretaciones correctas. El ejemplo del inventario convertido por mini en acciones sucesivas es especialmente útil: hay que enseñar la discrepancia entre juicio guardado y cotejo semántico de fuente. La etiqueta global de cambio fue ambigua y permanece excluida; no resucitarla en un gráfico.
6. **El RAG previo no acredita una mejora general.** Los cuatro recuperadores completaron dos de seis preguntas dirigidas. La política aleatoria comparable tiene una esperanza de 1,892 preguntas completas; una tarea muestra todos los bloques y otra toma cuatro de cinco. Esa proximidad no prueba equivalencia estadística, pero impide exhibir 2/6 como éxito selectivo. La diferencia de cobertura media puede motivar un benchmark mejor, no cerrar la investigación.
7. **La cronología del catálogo necesita su propia unidad de análisis.** Un atlas de casos de ocho álbumes permite comparación histórica de operaciones y contrapruebas. No mide prevalencia de subtopics ni madurez. Los modelos actuales no son ocho modelos históricos. Una curva interpolada entre publicaciones haría parecer medida una transición temporal que estos datos no identifican.

## Artefacto implementado

`narrative-explorer.html`, `narrative-explorer.css`, `narrative-explorer.js` y `narrative-explorer.json` constituyen un laboratorio local autónomo, sin librerías, tipografías, analítica o llamadas externas. El constructor `build_narrative_explorer.py` extrae únicamente resultados públicos guardados; no usa las letras privadas ni credenciales y no llama APIs.

El caso inicial es CP02, large, redacción I, seis líneas. La interfaz mantiene los pasajes primero/retorno y sus límites; muestra los dos perfiles antes del número; y permite variar una condición mientras se conserva el caso. Dos gráficos cumplen funciones diferentes:

- El plano de afinidades sitúa cada entrada por sus cosenos con A y B. No se llama mapa de embeddings ni PCA. Un punto por posición hace visible que ambas afinidades cambian y que el margen no es una propiedad aislada. El rango se amplía para inspeccionar diferencias y se declara explícitamente.
- La curva de contexto muestra todas las ventanas del mismo modelo y redacción. La palabra aislada es una construcción de identidad; su primer segmento usa trazo discontinuo. No se presenta la curva como tiempo de lectura o desarrollo de la historia.

La inspección adicional abre las seis eliminaciones, con paráfrasis, IDs, palabras y multiplicidad textual. Permite alternar impacto en cosB e impacto en B−A, evitando confundir sus rangos. Otro panel muestra los juicios de GPT y Claude de forma separada, junto con los cotejos posteriores de fuente a seis líneas. Los errores de cita se conservan como errores; no votan en silencio por un arco.

La lógica visual sigue una enseñanza compatible con las explicaciones de Alammar: mantener un ejemplo, hacer visible qué entra en cada operación y qué sale de ella, y añadir una capa cuando la anterior ya puede inspeccionarse. No se simulan valores de dimensiones ni se atribuye significado humano a colores de componentes arbitrarios.

## Integración

Copiar los cuatro archivos juntos a `local/qotsa-evolution/research-renewal/` y enlazar o embeber `research-renewal/narrative-explorer.html`. La vista manda a su padre un mensaje de altura del tipo `qotsa-narrative-height` cuando está en iframe; el padre debe comprobar el origen y que el emisor sea `iframe.contentWindow` antes de ajustar altura. Así las inspecciones adicionales pueden abrirse sin quedar atrapadas en un scroll anidado. No se modificaron el post ni `build_preview.py` en esta contribución.

## Validación realizada

- Sintaxis JavaScript comprobada con `node --check`.
- Las 240 filas cubren seis casos × cinco representaciones × dos formulaciones × cuatro tamaños; todos los márgenes se recalcularon desde cosA y cosB.
- 36 ventanas y 36 respuestas cargadas sin exportar texto de letras.
- Navegador: valores CP02 large I/II a una línea y seis, cambio a E5, CP03 con las dos métricas de eliminación, CP04 con citas inválidas y discrepancias conservadas, y control de palabra aislada sin lectores.
- Escritorio 1280px: dos gráficos visibles, sin desbordamiento horizontal; captura en `/private/tmp/qotsa-narrative-explorer-desktop.png`.
- Lectura a 400px comprobada con un iframe de ese ancho: controles reorganizados, perfiles y gráficas apilados, sin recorte visual de los paneles. Captura en `/private/tmp/qotsa-narrative-explorer-mobile.png`.

Esta contribución no ejecutó nuevas llamadas pagadas.
