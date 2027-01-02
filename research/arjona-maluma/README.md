# Maluma y Arjona, letra a letra

Adelanto del próximo ensayo de Reading Distance (1 de enero de 2027). Nada de esto está publicado.

**Pregunta de Carlos Daniel Jiménez:** ¿se acercan las letras de Maluma, con los años, a las de Ricardo Arjona?

**Corpus:** 199 letras de Arjona (1993–2025), 148 de Maluma (2012–2026) y 94 de Maná como vecino de control, de LRCLIB. Las letras están en `private/`, que git ignora. En `data/` solo hay títulos, discos y años.

## Resultado de la primera corrida

- **La hipótesis, como se escribió antes de medir, no se sostiene.** Ninguna de las tres predicciones pasa la corrección de Holm: p = 0,24, 0,10 y 0,50.
- **Un falso acercamiento.** Al restar la media de tres artistas, alejarse de Maná parece acercarse a Arjona. Sin esa resta, la pendiente hacia Arjona es plana (ρ = −0,02 con BGE-M3; 0,15 con MiniLM, p = 0,11).
- **Lo que sí cambia es 2020.** Hay 462 maneras de partir los 11 lanzamientos de Maluma en grupos de 6 y 5. La que mejor separa su vocabulario es antes y después de *Papi Juancho* (`src/split2020.py`; cada disco se puntúa con palabras aprendidas sin él). También es la primera si solo cuentan palabras que usan Arjona o Maná, así que no depende de escribir «vamo» o «ere». Sin las canciones con invitados queda sexta de 252.
- **Hacia dónde cambia (exploratorio).** Las canciones con alguna de 14 palabras de calle y cuerpo pasan del 26 % al 79 %. Las palabras se eligieron después de ver los datos.
- **Una pista a favor de la hipótesis (exploratoria).** Desde 2020 la línea hacia Arjona sube. Descontando que el año se eligió mirando, p = 0,08 con BGE-M3 y 0,035 con MiniLM.
- **Qué hay en las parejas más cercanas.** Un modelo leyó ocho parejas de canciones. Algunas comparten tema, como «Extrañándote» y «Realmente no estoy tan solo», que hablan de alguien ausente. Otras solo comparten palabras: «Goyard/GTA» y «Si el norte fuera el sur» coinciden en marcas, drogas y Estados Unidos. Falta que las lea una persona.

## Segunda ronda: el contexto

La primera ronda comparó letras completas: cada verso distinto una vez, por estrofas, con su significado general y sus palabras. No miraba a quién le habla la voz ni qué pasa. Para eso, `gpt-5.4-mini` leyó las 441 letras sin artista, título ni año y llenó una ficha con cinco campos (`src/context.py`). Las predicciones se escribieron antes (`HYPOTHESES.md`).

- **El contexto en conjunto tampoco se acerca a Arjona.** Ninguna de las tres predicciones se cumple (p = 0,77, 0,55 y 0,20 antes de corregir).
- **Una situación sí: extrañar a alguien.** Es lo que pasa en el 4 % de las canciones de Maluma de 2012 a 2019, el 11 % de 2020 a 2022 y el 28 % de 2023 a 2026; en *Loco x volver*, en 6 de 12. En Arjona es el 20 %. Es la única opción de las fichas que cambia con claridad al descontar todas las demás (p = 0,02; 0,03 sin invitados; `src/longing.py`). Es exploratoria, y en Maná es el 26 %, así que no es un rasgo propio de Arjona.
- **Lo dice de otra manera.** El lenguaje es figurado en el 89 % de las letras de Arjona y en el 5 % de las últimas de Maluma.
- **«Mujeres»** es, en su ficha, un retrato de las mujeres en general. Ninguna canción de Maluma tiene esa situación. Las que más se le parecen coinciden en dos campos de cinco: «Junio», «ADMV» y «Tengo un amor».
- **Cuánto fiarse.** `gpt-5.5` repitió 80 letras: coincide bien en destinatario, situación y mujer (κ de 0,74 a 0,77), regular en registro (0,57) y poco en lo que hace la voz (0,40). Ninguna persona ha revisado las fichas.
- **El sonido no se mide.** Si el parecido está en el pop, está fuera de estas letras.

## Arquitectura

```
corpus ─┬─ embeddings ── predictions ─┐
        ├─ words ─────────────────────┼─ controls ── reader ── skeptic ── check ── [persona] ── report
        ├─ topics ────────────────────┤
        └─ context ───────────────────┘
```

Es un grafo de LangGraph (`src/graph.py`) con puntos de control en SQLite: si algo falla, sigue donde se quedó.

- **El código mide.** Los agentes no calculan nada: piden cifras ya guardadas o cuentas cerradas.
- **`reader`** es un deep agent: planea, reparte parejas de canciones entre subagentes que leen las dos letras, y se queda con lo que se repite.
- **`skeptic`** es otro deep agent. Recibe las afirmaciones sin los argumentos a favor y busca el control que las tumbe.
- **`check`** es código: cada canción citada existe, ninguna respuesta copia seis palabras seguidas de una letra y toda afirmación tiene veredicto.
- **La persona decide.** El grafo se detiene (`interrupt`) hasta que alguien apruebe. Lo que dicen los modelos no es validación humana.

## Métodos

- Log odds ponderado (Monroe, Colaresi y Quinn, 2008) con la fórmula de [tidylo](https://juliasilge.com/blog/introducing-tidylo/); coincide con el paquete de R hasta el decimal 14.
- Estimación beta con prior empírico, como en [Bayesian blues](https://juliasilge.com/blog/bayesian-blues/), con los discos en lugar de los estados.
- BERTopic por estrofa. Es la parte más débil: el 61 % de las estrofas queda sin tema y, al cambiar la semilla, los grupos coinciden a medias (ARI de 0,50 y 0,53).
- UMAP solo para mirar. Las distancias se miden en el espacio original.

## Repetir

```
python src/collect.py                       # descarga las letras a private/
python src/graph.py run                     # hasta el turno de la persona
python src/graph.py approve "nota"          # con el mismo STUDY_MODEL; escribe out/report.es.md
python src/figures.py
```

`STUDY_MODEL` elige el modelo de los agentes (`claude-opus-5-6` por defecto; esta corrida usó `gpt-5.5`). Las letras que leen los agentes viajan al proveedor del modelo; los embeddings son locales. `HYPOTHESES.md` tiene lo que se escribió antes y lo que cambió después.
