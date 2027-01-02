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

## Arquitectura

```
corpus ─┬─ embeddings ── predictions ─┐
        ├─ words ─────────────────────┼─ controls ── reader ── skeptic ── check ── [persona] ── report
        └─ topics ────────────────────┘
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
