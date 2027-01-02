---
math: true
author: Carlos Daniel Jiménez
date: 2026-02-10
lastmod: 2027-01-01
title: "La ventaja de Pink Floyd sobre los Beatles cabe en «Eclipse»"
description: "Medí cuántas líneas seguidas se parecen en Abbey Road y The Dark Side of the Moon. Ganan los Beatles, hasta que quitas las repeticiones. Sin una canción, vuelven a ganar."
categories: ["Music Analysis", "LLMs"]
tags: ["llms", "nlp", "music-analysis", "embeddings", "computational-musicology"]
series: ["NLP", "LLMs", "Embeddings", "Musicología computacional"]
editorialNote:
  date: "1 de enero de 2027"
  text: "Ensayo reescrito con una medición nueva, hecha desde cero con otros dos modelos. Las cifras de 2026 siguen al final, como historia. La conclusión que aquella versión sacaba sobre coherencia temática sigue retirada."
images: ["/img/social/threshold-sets-number.png"]
socialImageAlt: "La ventaja de Pink Floyd sobre los Beatles cabe en «Eclipse»"
readerGuide:
  summary: "La media de líneas seguidas parecidas es mayor en Abbey Road con todas las líneas, mayor en The Dark Side of the Moon sin las repetidas, y otra vez mayor en Abbey Road si además se quita Eclipse."
  scope: "Un álbum de cada banda, 17 canciones y 7, y solo la letra. Las preguntas y los umbrales se fijaron antes de medir; la comprobación sin Eclipse se hizo después de ver los resultados. Nadie ha anotado a mano si los versos comparten tema."
  resources:
    - label: "Protocolo, escrito antes de medir"
      url: "https://github.com/carlosjimenez88M/carlosjimenez88m.github.io/blob/master/research/attention-windows/protocol.md"
    - label: "Código y resultados, sin letras"
      url: "https://github.com/carlosjimenez88M/carlosjimenez88m.github.io/tree/master/research/attention-windows"
    - label: "Origen de las cifras de 2026"
      url: "/examples/editorial-review-2026/provenance.json"
gist:
  holds: "Los versos repetidos deciden quién gana. Con ellos, la media es mayor en Abbey Road; sin ellos, en The Dark Side of the Moon, en los dos modelos."
  fails: "Que una banda sostenga sus ideas más que la otra. Con la canción como unidad, la diferencia entre los discos no se distingue del azar."
  who: "La pregunta y la escucha son mías. La medición la escribió y la corrió un agente de IA, con un protocolo fijado antes. Nadie más ha revisado los versos."
  listen:
    - label: "The End"
      url: "https://music.apple.com/us/album/the-end/1441164426?i=1441164602"
    - label: "Eclipse"
      url: "https://music.apple.com/us/album/eclipse/1065973699?i=1065973712"
---

Toma un verso de *Abbey Road* y cuenta cuántos de los siguientes se le parecen antes de que uno deje de parecerse. Haz lo mismo con todos los versos del disco, y después con *The Dark Side of the Moon*. ¿Cuál de los dos sostiene más tiempo una idea?

Yo habría apostado por Pink Floyd, un disco que vuelve una y otra vez sobre el tiempo, el dinero y la locura. Los números dieron ganadores a los Beatles. Quité los versos repetidos y ganó Pink Floyd. Quité una sola canción y volvieron a ganar los Beatles.

{{< figure class="wide" src="/img/attention-windows/winner-changes-es.svg" alt="Ventana media de los dos discos en tres casos. Con todas las líneas es mayor la de Abbey Road; sin líneas repetidas, la de The Dark Side of the Moon; sin repetidas ni Eclipse, otra vez la de Abbey Road. Pasa igual en BGE-M3 y en MiniLM." caption="Cada punto es la media de un disco. La última fila la calculé después de ver las otras dos." >}}

## Una ventana es una racha de versos parecidos

Un *embedding* convierte cada verso en un punto de un mapa, y dos versos parecidos quedan cerca. La **ventana** de un verso es el número de versos siguientes, sin saltarse ninguno, que siguen cerca de él. Se corta en el primero que se aleja y nunca sale de la canción.

Las letras vienen de LRCLIB, una base pública, y las medí con dos modelos abiertos, BGE-M3 y MiniLM. Falta decidir qué es «cerca», y ahí está el umbral. En cada modelo usé el suyo: el parecido que solo supera el 5 % de las parejas de versos de canciones distintas (su percentil 95). También probé con el 25 %, el 10 % y el 1 %. A estos cuatro umbrales los llamo relativos, porque su valor cambia con el modelo. Probé además otros fijos, de 0,50 a 0,95, iguales para los dos.

En 2026 llamé a esto «ventana de atención», y el nombre prometía demasiado. No mide la atención de quien escucha, ni el mecanismo que en los modelos de lenguaje lleva ese nombre.

## *The End* repite, y la medida lo cuenta como idea

Con todas las líneas, la ventana media de *Abbey Road* es de 1,69 versos y la de *The Dark Side of the Moon*, de 0,83 (BGE-M3). Más de un tercio del total de los Beatles sale de *The End*, que canta «love you» una y otra vez. Un verso se parece por completo a su copia, así que la racha sigue abierta aunque no se diga nada nuevo.

Si dejo solo la primera vez que aparece cada verso, los Beatles bajan a 0,48 y Pink Floyd se queda en 0,85. Pasa con los dos modelos y con los cuatro umbrales relativos. Con umbrales fijos altos (desde 0,80 en BGE-M3 y desde 0,60 en MiniLM) los Beatles siguen delante, pero ahí cada media ronda la décima de verso o queda por debajo.

Eso se parecía más a mi lectura, y por eso mismo desconfié.

## La ventaja de Pink Floyd cabe en *Eclipse*

*Eclipse* pone 103 de los 140 versos que suman las ventanas de Pink Floyd sin repeticiones. Es una lista: «all that you touch», «all that you see», y así casi hasta el final. Ningún verso es igual a otro, pero casi todos empiezan igual, y el modelo los ve juntos.

Sin *Eclipse*, Pink Floyd baja a 0,27 y los Beatles vuelven a ganar, también con los dos modelos y los cuatro umbrales relativos. Esta cuenta no estaba en el plan; la hice al ver cuánto pesaba la canción.

¿Hay que quitarla, entonces? Yo no la quitaría. *Eclipse* cierra el disco reuniendo todo lo que vino antes, y esa lista es una idea sostenida de verdad. La de *The End* también puede serlo, a su manera. La medida no sabe distinguirlas: ve versos parecidos, y no si insisten, enumeran o avanzan.

## Dos discos no alcanzan para hablar de dos bandas

Las rachas no son un accidente. Si barajo los versos dentro de cada canción, se acortan en los dos discos. En 15 de las 16 comparaciones que hice, menos del 5 % de las barajadas llegó a la media real. El orden sí importa.

La diferencia entre los discos es otra cosa. Un verso depende de los que tiene al lado, de modo que lo justo es comparar canciones, y hay 17 contra 7. Repartí al azar diez mil veces las etiquetas de los discos, y diferencias como la observada, o mayores, salieron entre el 43 % y el 80 % de las veces, según el modelo y el umbral. Con esto no se puede decir que una banda sostenga más sus ideas que la otra.

Para saber si una idea vuelve haría falta que varias personas leyeran los versos, cada una por su lado, y marcaran si el segundo repite, contrasta o continúa al primero. Eso sigue pendiente.

## Cada disco se apoya en una canción {#antes-de-publicar-una-media-quita-lo-que-más-pesa}

Yo habría apostado por el tiempo, el dinero y la locura, y esos temas casi no aparecen en esta medida. Sin las repeticiones, todas las ventanas de *Time* suman 12 versos y las de *Money*, 10, contra 103 en *Eclipse* (BGE-M3). Lo que puso delante a Pink Floyd fue la lista que cierra el disco. Bastaron dos cuentas, una sin los duplicados y otra sin la canción que más pesa, para cambiar de ganador dos veces, y a cualquier promedio de parecido entre textos le puede pasar lo mismo.

*The End* y *Eclipse* están, además, casi en el mismo sitio. *Eclipse* es la última canción de su disco, y después de *The End* solo queda *Her Majesty*. Una repite dos palabras y la otra empieza casi todos los versos igual. Para la medida, cada una es una sola idea larga.

## Lo que decía la versión de 2026

La primera versión comparaba 0,57 líneas de los Beatles con 0,25 de Pink Floyd y concluía que los embeddings fallan al captar la coherencia temática del rock progresivo. Esa conclusión está retirada. También avisaba de un borrador anterior con cifras inventadas. Ese borrador no se puede reconstruir, y por eso en enero de 2027 medí todo de nuevo.

La medición nueva no replica la vieja: usa otros modelos y otro corte de versos, 452 y 173 en lugar de 403 y 208. Las cifras de entonces quedan aquí para quien las necesite.

<details>
<summary>Las cifras de 2026 y de dónde salen</summary>

La ventana, escrita como fórmula:

$$W_i(\theta) = \max\{k : \operatorname{sim}(e_i,e_{i+j}) > \theta \text{ para todo }j=1,\ldots,k\}.$$

El barrido guardado de `text-embedding-ada-002`, en líneas:

| Umbral $\theta$ | The Beatles | Pink Floyd |
|---:|---:|---:|
| 0,75 | 9,22 | 8,80 |
| 0,80 | 1,13 | 0,91 |
| 0,85 | 0,57 | 0,25 |
| 0,90 | 0,45 | 0,05 |
| 0,95 | 0,35 | 0,01 |

Otro barrido guardado del mismo modelo, de 0,50 a 0,70, pone delante a Pink Floyd: 17,30 contra 15,13, igual en los cinco umbrales. Dentro de una canción, ninguna pareja de versos baja tanto, así que cada ventana llega hasta el final y solo cuenta los versos que quedan.

Los valores varían mucho de un verso a otro: con 0,85, la desviación estándar es de 1,48 en los Beatles y de 0,97 en Pink Floyd, varias veces la diferencia entre las medias.

Circularon dos pares de medias que parecían contradecirse. Son dos configuraciones de la misma medición:

| Configuración | Umbral | The Beatles (403 líneas) | Pink Floyd (208 líneas) |
|---|---:|---:|---:|
| OpenAI `text-embedding-ada-002` | 0,85 | 0,57 | 0,25 |
| Gemini `text-embedding-004` | 0,70 | 0,412 | 0,053 |

Quien quiera seguir el rastro tiene el [resumen de la inspección y el hash de origen de la exportación de Gemini](/examples/editorial-review-2026/provenance.json), el [script de inspección](https://github.com/carlosjimenez88M/carlosjimenez88m.github.io/blob/master/scripts/audit_editorial_exports.py) y el [artículo anterior en el historial del repositorio](https://github.com/carlosjimenez88M/carlosjimenez88m.github.io/blob/29082f64450113a170e77f65c3c72427872fcdba/content/post/2026-02-10-attention-windows-beatles-floyd.md), que conserva las afirmaciones que ya no se sostienen.

</details>
