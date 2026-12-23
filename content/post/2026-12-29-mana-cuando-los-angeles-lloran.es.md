---
author: Carlos Daniel Jiménez
date: 2026-12-29T00:00:00-06:00
title: "El estribillo es el instrumento: lo que una red de palabras ve en *Cuando los ángeles lloran*"
description: "Un grafo de correlaciones entre palabras, embeddings de OpenAI y el audio como serie de tiempo sobre el disco de Maná de 1995. Las tres herramientas confunden repetición con estructura. Cuando se quita la repetición, queda poco, y lo que queda es concreto."
categories: ["Music Analysis", "Engineering"]
tags: ["widyr", "embeddings", "audio", "MIR", "lyrics", "evaluation", "OpenAI", "Maná"]
draft: true
readerGuide:
  summary: "Tres herramientas (un grafo de correlaciones entre palabras, embeddings de texto y análisis del audio como serie de tiempo) encuentran estructura en este disco. Casi toda esa estructura es repetición: estribillos que marcan dónde empieza y termina cada canción. Al quitarla quedan tres observaciones pequeñas: una canción tocada sin rejilla fija, una canción cuya armonía se mueve donde el texto se repite y una fórmula compartida, «¿qué pasó?»."
  scope: "Las 12 letras de *Cuando los ángeles lloran* (1995), con *¿Dónde jugarán los niños?* (1992) y *Falta amor* (1990) como controles. Audio para 5 de 12 pistas, AAC a 128 kbps, de un master moderno (probablemente el remaster de 2019). Cuatro agentes especialistas y un revisor escéptico; su acuerdo no es validación. Exploratorio, con un prerregistro para las 7 pistas que faltan."
---

> **En corto, ordenado por cuánto confío en cada resultado**
> - **Sólido:** el grafo de widyr mide dónde empieza y termina cada canción, no el disco. De 28 asociaciones significativas, 25 viven dentro de una sola canción; con un nulo que respeta las canciones no queda ninguna. Los dos discos de control se comportan igual.
> - **Sólido:** *Como un perro enloquecido* es la única de cinco pistas cuyo tempo fluctúa (0,94 BPM de desviación frente a 0,04–0,05 en las otras cuatro).
> - **Sugerente:** la mitad del acople entre letra y música es repetición. Con todos los pares, ρ = 0,13; sin las copias del estribillo, 0,06.
> - **Exploratorio:** en *Selva negra* la armonía se mueve donde el texto se repite. La dirección la vi después de mirar los datos.

Quería escribir sobre un disco de Maná y terminé escribiendo sobre lo que mis herramientas confunden.

*Cuando los ángeles lloran* (1995) mezcla canciones de amor con crónicas: la tala de la selva, la muerte de Chico Mendes, una muchacha que se irá «al jamás». Mi impresión al escucharlo era que el disco tenía un argumento: que la naturaleza herida y el amor perdido hablan el mismo idioma, el de la lluvia y el llanto. Quise medirlo con tres instrumentos: un grafo de correlaciones entre palabras, embeddings de texto y el audio tratado como serie de tiempo.

Los tres encontraron estructura. Casi toda era la misma cosa: **repetición**. El estribillo, que vuelve dentro de cada canción, deja huellas fuertes en cualquier medida de similitud. Esas huellas parecen tema, parecen arco y parecen acople entre letra y música. Este ensayo cuenta cómo lo descubrí, qué queda cuando se quita la repetición y por qué eso importa fuera de la música, en cualquier sistema que recupere o compare fragmentos de texto.

## Qué tenía y qué no

- **Letras:** las 12 canciones, sincronizadas línea por línea desde LRCLIB, con duraciones que coinciden al segundo con la edición del disco. Divididas en estrofas: 158 en total, 124 únicas. Las letras completas no se publican; aquí cito como mucho una línea.
- **Controles:** los dos discos anteriores de la banda, *¿Dónde jugarán los niños?* (98 estrofas únicas) y *Falta amor* (80). Sin control, cualquier rasgo del disco podría ser simplemente cómo escribe Maná.
- **Audio:** 5 de las 12 pistas (*Como un perro enloquecido*, *Selva negra*, *Hundido en un rincón*, *El reloj cucú* y *Déjame entrar*), en AAC a 128 kbps. Su loudness integrado está entre −7,7 y −9,8 LUFS, con un rango de apenas 3,7 a 5,9 LU. Eso es sonoridad de master moderno: casi seguro el remaster de 2019, no el disco de 1995. Por eso no saco ninguna conclusión sobre dinámica ni brillo: esas cifras describen a un ingeniero de mastering, no a la banda.
- **Lectores:** cuatro agentes de IA con roles de especialista (ingeniería de audio, musicología, análisis literario y estadística) y un quinto que hizo de escéptico y editor. Sus coincidencias son hipótesis, no validación. Cuando el escéptico encontró errores en los otros, me quedé con su versión y lo digo abajo.

## El paso básico y poderoso: un grafo de widyr

Empecé por lo más simple que conozco que funciona. [widyr](https://github.com/juliasilge/widyr), el paquete de David Robinson, calcula con `pairwise_cor` la correlación entre palabras según aparezcan juntas en la misma unidad de texto. Con una matriz binaria de unidades por palabras, esa correlación es el coeficiente phi, que es exactamente una correlación de Pearson sobre ceros y unos. Lo comprobé: sobre las mismas 116 estrofas, widyr y numpy coinciden hasta 10⁻¹⁵.

Tres decisiones importan más que el algoritmo:

1. **La unidad es la estrofa.** La línea da muy pocas coincidencias y la canción da solo 12 unidades.
2. **Quito las estrofas repetidas exactas.** Si no, el grafo dibuja el estribillo tantas veces como se canta.
3. **Lematizo con spaCy y conservo las negaciones.** Las listas de palabras vacías en español eliminan *no*, *sin*, *nunca* y *dónde*, que en estas letras cargan el sentido. El lematizador falla con los clíticos: convertía «lloraste» en «llorastir». Corregí a mano las formas frecuentes.

Con palabras presentes en al menos 3 estrofas quedan 66 lemas y 2.145 pares. Este es el grafo:

{{< figure class="wide" link="/img/mana-angeles/widyr-grafo.svg" src="/img/mana-angeles/widyr-grafo.svg" alt="Grafo de correlaciones entre lemas de Cuando los ángeles lloran; los nodos forman cúmulos que coinciden con canciones" caption="Cada nodo es un lema y cada arista, una correlación phi alta entre estrofas. El color indica la canción donde más aparece la palabra. Los cúmulos son canciones." >}}

Es una figura bonita y parece decir algo: *selva* con *negro*, *llover* con *parar*, *rincón* con *hundir*. El problema se ve en los colores: cada cúmulo es una canción.

## Por qué engaña

Para saber qué aristas son más que azar usé la prueba exacta de Fisher con corrección de Benjamini–Hochberg. Sobreviven 28 aristas. **Veinticinco viven dentro de una sola canción.** En los controles pasa lo mismo: 20 de 26 en *¿Dónde jugarán los niños?* y 15 de 17 en *Falta amor*.

El estadístico del equipo señaló el fallo de fondo. Fisher trata todas las estrofas del disco como intercambiables, pero una estrofa pertenece a una canción y las estrofas de una canción comparten estribillo, variaciones del estribillo y vocabulario. La prueba no pregunta «¿estas palabras se asocian?», sino «¿estas palabras son de la misma canción?». Y la respuesta casi siempre es sí.

Hice dos pruebas para comprobarlo:

- **Fusionar las estrofas casi idénticas** (las variaciones del estribillo, con similitud de Jaccard de al menos 0,5): las aristas significativas pasan de 28 a 6, de 26 a 3 y de 17 a 2.
- **Usar un nulo estratificado**, que solo reparte las palabras entre estrofas *de la misma canción*: quedan **cero aristas** en los tres discos.

{{< figure class="wide" link="/img/mana-angeles/aristas-dentro-fuera.svg" src="/img/mana-angeles/aristas-dentro-fuera.svg" alt="Barras por álbum: aristas significativas dentro de una canción y entre canciones bajo tres pruebas; casi todas son de una sola canción y desaparecen con el nulo estratificado" caption="Aristas significativas por disco con tres pruebas. Las tres caídas son paralelas: el patrón es de la herramienta, no de este disco." >}}

Cero no significa que no haya asociaciones dentro de las canciones. Significa que con estos datos no se pueden probar: dentro de una canción de 10 estrofas, el p más pequeño posible es del orden de 1/120, y con 2.145 pruebas la corrección exige algo como 10⁻⁵. El grafo sirve como descripción de cada canción. Como evidencia de lo que une al disco, no sirve.

La lección es general. Una correlación de co-ocurrencia mide la unidad que elegiste y lo que esa unidad tiene de repetido. En letras de pop, eso es el estribillo. En un índice de documentos, puede ser una plantilla, un encabezado o un descargo legal que se repite en cada página.

## Lo que sí cruza canciones

Si el tema compartido no aparece como asociación, ¿qué une a las canciones? Entre los pares de palabras que aparecen en al menos dos canciones, 15 tienen p < 0,05. Por azar se esperaban 15,05. No hay exceso.

Solo un par destaca: *pasar–qué*, la fórmula «¿qué pasó?». Aparece en *Selva negra*, ante la selva arrasada, y en *No ha parado de llover*, ante una ruptura. Es la misma pregunta frente a una catástrofe ecológica y frente a una pérdida amorosa. Me gusta esa coincidencia como lectura, y por eso hay que decir sus límites. Sobrevive solo dentro de una familia de pruebas definida después de mirar, y es una fórmula del habla, no un tema. Tampoco hace al disco más interrogativo: la proporción de estrofas con pregunta es 0,08, frente a 0,16 y 0,09 en los controles.

La lluvia y el llanto, que eran mi hipótesis de partida, aparecen en 7 de las 12 canciones. En *¿Dónde jugarán los niños?* aparecen en 8 de 12. Es cómo escribe la banda, no lo que distingue a este disco.

## Del texto al sonido

Aquí la pregunta cambia. No es qué palabras van juntas, sino si la estructura de la letra coincide con la de la música. Para cada canción con audio construí dos matrices:

- una de **texto**, con la similitud (coseno de embeddings `text-embedding-3-large`) entre cada par de estrofas;
- una de **audio**, con lo parecido que suenan los tramos de esas dos estrofas, a partir de una matriz de autosimilitud calculada por beat con timbre (MFCC) y armonía (chroma).

Los tiempos de cada estrofa salen de la letra sincronizada. Si las dos matrices se parecen, la canción repite música donde repite texto.

{{< figure class="wide" link="/img/mana-angeles/ssm-hundido-selva.svg" src="/img/mana-angeles/ssm-hundido-selva.svg" alt="Cuatro matrices: autosimilitud del audio y similitud de texto por estrofa para Hundido en un rincón y Selva negra" caption="A la izquierda, el audio; a la derecha, el texto, con las marcas de inicio de cada estrofa. Más oscuro significa más parecido. En Selva negra, la matriz de audio usa solo armonía (chroma)." >}}

La primera pasada daba un resultado limpio: *Hundido en un rincón* acopla con fuerza (ρ = +0,24, p = 0,003) y *Selva negra* no acopla (ρ ≈ 0). La canción ecológica parecía desacoplar el texto del sonido. Era demasiado limpio.

Primer problema: **las copias del estribillo**. Dos estrofas idénticas tienen similitud de texto 1 y, como se cantan sobre la misma música, también se parecen en el audio. Eso infla ρ sin decir nada de la composición. En las cinco pistas combinadas, con un nulo que rota la matriz de audio en el tiempo:

| Pares que entran | ρ combinado | p (Stouffer) |
|---|---|---|
| Todos | 0,13 | 0,0025 |
| Sin pares de copias del mismo estribillo | 0,06 | 0,035 |
| Solo estrofas únicas | 0,10 | 0,049 |

**La mitad del acople era repetición.**

Segundo problema: **los tramos**. Cada estrofa llegaba hasta el inicio de la siguiente, así que absorbía las partes instrumentales: el 32 % de la duración en *Selva negra*, el 25 % en *Hundido*. El escéptico del equipo probó 8 combinaciones por canción (tipo de rasgo, tramos completos o recortados, con o sin repetidos), siempre con el nulo temporal:

{{< figure class="wide" link="/img/mana-angeles/malla-mantel.svg" src="/img/mana-angeles/malla-mantel.svg" alt="Malla de cinco canciones por ocho variantes de análisis con la correlación y su intervalo nulo" caption="Cada fila es una variante del mismo test. Punto relleno: p < 0,05 contra el nulo temporal. Son unas 80 pruebas correlacionadas; por azar se esperarían unas 4." >}}

- ***Hundido en un rincón*** acopla en 2 de 8 variantes, ambas con tramos completos (ρ 0,20–0,24). Con tramos recortados, p sube a 0,09–0,16. El acople depende en buena parte de las colas instrumentales. Como lectura musical tiene sentido: según el análisis de forma, cada tipo de estrofa trae su propio estado de arreglo. Como resultado estadístico es frágil.
- ***Selva negra*** es negativa en las 4 variantes que usan solo armonía (ρ −0,31 a −0,41). Los versos que avanzan la historia van sobre el vamp más estático, y el refrán de texto fijo es el tramo armónicamente más móvil. Es lo más estable de la malla, pero no lo predije: vi la dirección después de mirar.
- ***Como un perro enloquecido*** acopla por timbre (4 de 4 variantes mixtas), no por armonía.
- La diferencia entre *Hundido* y *Selva negra* no queda demostrada (p = 0,067). Con 5 pistas, la potencia para detectarla rondaba 0,46.

Lo que puedo decir: en *Hundido en un rincón*, texto y música se repiten juntos más de lo que permite el azar temporal, siempre que se cuenten las colas instrumentales. En *Selva negra*, la armonía se mueve donde el texto se queda quieto, como observación exploratoria. Con 5 pistas no puedo afirmar que las canciones difieran entre sí.

## El reloj humano

Un resultado del audio no depende del master ni de los estribillos: la regularidad del tempo.

El primer extractor daba coeficientes de variación entre beats de 0,02–0,03 para todas las canciones. El agente de audio mostró que eso era ruido de cuantización: con ventanas de 23 ms, un intervalo de 350 ms da esa cifra aunque la banda toque con metrónomo. Medido bien, por ventanas de 30 s y por dos vías independientes:

{{< figure class="wide" link="/img/mana-angeles/tempo-local.svg" src="/img/mana-angeles/tempo-local.svg" alt="Tempo local a lo largo de cada canción, relativo a su mediana; cuatro líneas casi planas y una que fluctúa y sube" caption="Tempo local respecto de la mediana de cada pista. Como un perro enloquecido fluctúa y acelera; las otras cuatro van sobre una rejilla casi fija." >}}

- Cuatro canciones tienen una desviación del tempo local de **0,035 a 0,054 BPM**: rejilla fija, sea click, secuenciador o una banda muy disciplinada.
- ***Como un perro enloquecido***, a unos 170 BPM, tiene **0,94 BPM**, unas 20 veces más, y acelera alrededor de +0,34 BPM por minuto (intervalo de 0,05 a 0,78).

Sugiere que es la única de las cinco tocada sin rejilla fija. Lo que no puedo inferir es *por qué*. «Las otras usaron click» es una hipótesis que tendrían que confirmar los créditos o una entrevista. Tampoco está resuelto si *Perro* va a 170 o a 85, ni si *Hundido* va a 132 o a 66: el audio no decide el nivel métrico, el oído sí.

## Embeddings: lo que miden los ejes y los giros

Antes de calcular nada definí cuatro ejes con frases ancla que no salen de las letras: naturaleza, deseo, pérdida y sociedad. Cada canción recibe una puntuación por eje.

{{< figure class="wide" link="/img/mana-angeles/ejes-embedding.svg" src="/img/mana-angeles/ejes-embedding.svg" alt="Puntuaciones por canción en cuatro ejes semánticos para los tres discos, con intervalos bootstrap" caption="Cada punto es una canción. Ninguna diferencia entre discos sobrevive a la corrección por ocho comparaciones." >}}

*Cuando los ángeles lloran* puntúa más en naturaleza que *Falta amor* (diferencia +0,019, intervalo 0,005–0,031). No se distingue de *¿Dónde jugarán los niños?* y no sobrevive a la corrección por ocho comparaciones. Además, el eje tiene un problema de validez: *No ha parado de llover*, una canción de ruptura, es la tercera más «natural» del disco. El eje no distingue la lluvia literal de la metáfora. El de sociedad falla de otra forma: *Antifaz*, una denuncia, casi no puntúa.

El segundo intento fue detectar el **giro** de cada canción, la estrofa donde el argumento cambia. El agente literario marcó los giros leyendo y comparó con la «novedad» del embedding, es decir, cuánto se aleja una estrofa de las anteriores. El resultado parecía bueno: los giros caían en el tercio más novedoso (p = 0,037). El escéptico lo desarmó con dos observaciones:

- La novedad **baja con la posición** en la canción (ρ = −0,36): las primeras estrofas son siempre las más nuevas, porque todavía no hay nada que repetir. Un predictor tonto que elige siempre la primera estrofa candidata acierta *mejor* que la lectura (percentil 0,24 frente a 0,33).
- El archivo de predicciones se creó en el mismo segundo que el código que las evaluaba. No puedo demostrar que las predicciones fueran previas.

{{< figure class="wide" link="/img/mana-angeles/novedad-posicion.svg" src="/img/mana-angeles/novedad-posicion.svg" alt="Novedad del embedding frente a la posición relativa de la estrofa, decreciente, con los giros marcados" caption="La novedad cae a lo largo de la canción. Un detector de giros basado en novedad es, sobre todo, un detector de posición." >}}

Lo descarto. Es la misma trampa del grafo con otra forma: lo que parecía un giro era el estribillo que todavía no había llegado.

## Qué cambia esto si construyes sistemas

Las tres herramientas tienen el mismo punto ciego, y no es un defecto de la música:

- Una **correlación de co-ocurrencia** mide la unidad que elegiste y lo que en ella se repite.
- Una **similitud entre fragmentos** sube cuando hay copias, y un promedio no te dice cuánto de lo que ves son copias.
- Una **novedad acumulada** confunde «nuevo» con «temprano».

En un sistema de recuperación, el equivalente del estribillo es la plantilla, el párrafo duplicado o el aviso legal que aparece en cada documento. Si tu evaluación no separa lo repetido de lo nuevo, mide la repetición. Los arreglos son baratos: deduplicar antes de medir, usar un nulo que respete la unidad natural (la canción, el documento) y comparar siempre contra un predictor tonto (la primera estrofa, el primer párrafo).

## Límites

- **El master.** El audio viene casi seguro del remaster de 2019, en AAC a 128 kbps. Tempo, tonalidad y estructura no deberían cambiar con el master; loudness, brillo y balance armónico/percusivo sí, y por eso no los interpreto.
- **5 de 12 pistas.** Toda afirmación sobre el audio del disco completo es preliminar.
- **Tiempos de LRCLIB.** Las marcas de estrofa tienen un error de 1 a 2 s y las comprobé a oído solo en parte.
- **Etiquetas modales.** Los acordes y modos salen de plantillas sobre chroma. Hay empates que solo resuelve el oído: si *Déjame entrar* es dórico o eólico, si *Perro* está en Mi o en Si mixolidio. No afirmo ninguno.
- **Los agentes.** Escribieron código y propusieron lecturas; el revisor escéptico corrigió a dos de ellos. Ese acuerdo o desacuerdo entre modelos no es validación humana.
- **Muchas pruebas.** Corrí muchas variantes. Lo que llamo sólido sobrevive a todas; lo que llamo sugerente o exploratorio, no.

## Lo que sigue

Este ensayo se queda con las cinco pistas que tengo: las letras cubren el disco entero, el audio no. Para no convertir lo exploratorio en hallazgo cuando aparezcan las otras siete, dejé escrito un [prerregistro](https://github.com/carlosjimenez88M/carlosjimenez88m.github.io/blob/master/research/mana-angeles/PREREGISTRATION.md) con fecha y huella SHA-256. Fija qué mediría y en qué dirección: que el acople sin repetidos sea positivo, que la repetición lo infle en la mayoría de las pistas y que en las canciones de vamp la armonía vaya en sentido inverso al texto. Si algún día corro esa prueba y las predicciones fallan, lo publicaré igual.

Lo que más me sorprendió no es lo que encontré en Maná, sino cuánto de lo que «encontré» al principio era el estribillo. En un disco hecho para repetirse, el estribillo es el instrumento más fuerte, y también el que más fácilmente se confunde con un argumento.
