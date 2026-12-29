# Convergencia: diagnóstico complementario, 16 de octubre de 2026

Esta revisión no modifica las entradas, salidas ni etiquetas de las pasadas v1/v2.
Separa cuatro preguntas: proximidad geométrica, compatibilidad de proposiciones,
desarrollo del retorno y coincidencia entre lectores. No las combina en un índice.

## Antes de obtener los nuevos vectores

`convergence-control.py prepare` fija 56 frases originales: cuatro situaciones,
cada una en inglés y español, con afirmación, paráfrasis, negación, cambio de
participante, tiempo, modalidad y tema. El archivo JSON de diseño se congela y
se vincula a los recibos mediante SHA256. No se cambiarán las frases en función
de los valores obtenidos. Las relaciones son intenciones de construcción del
autor, revisables; no constituyen anotaciones de referencia independientes.

Se obtendrán embeddings small y large de 1.024 dimensiones mediante el helper
existente y su tope acumulado de USD 1. El único criterio de orden fijado es el
margen coseno(afirmación, paráfrasis) menos coseno(afirmación, negación).
Se mostrarán todos los márgenes, sin elegir umbrales ni un modelo ganador.
Los otros contrastes permiten inspeccionar cambios de atribución, tiempo y
modalidad que no deben llamarse contradicciones. No se enviarán nuevas letras.

Las traducciones comparten cuatro familias semánticas. La mínima edición de
la negación conserva más léxico que la paráfrasis: esto permite observar si el
orden por proximidad basta para la lectura deseada, pero no aislar una capacidad
abstracta de comprender negación. El diagnóstico no estima el rendimiento en
canciones, idiomas o proveedores en general.

## Reanálisis local de las respuestas guardadas

`convergence_analysis.py` compara extremos y todos los bloques por campo y caso,
cuenta transiciones, descompone intersecciones temáticas por identidad de canción
y conserva trayectorias de coseno contra un anclaje fijo. Ni un aumento de coseno
es acuerdo de ideas, ni acuerdo de lectores es exactitud. La frecuencia de un
mecanismo en ocho casos seleccionados no estima la obra de un artista.

El campo `event` del instrumento anterior mezcla realización, modalidad,
referencia temporal y discurso citado. Se conserva tal cual y se critica su
validez. Una siguiente tarea deberá anotar esos ejes por proposición; no se
recodificarán silenciosamente las respuestas anteriores.
