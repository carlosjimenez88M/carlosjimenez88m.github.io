# Criterios de validación a ciegas de los 210 pares sintéticos

**Estado:** Fijados por escrito antes de generar o leer las hojas de respuesta.  
**Naturaleza de la revisión:** Revisión ciega multifamilia ejecutada por modelos de lenguaje. **No es validación humana** y no debe llamarse así en ningún texto ni informe.

## 1. Objeto y alcance

Se revisan **los 210 pares completos** (840 comparaciones individuales) de `research/qotsa-evolution/synthetic-relational-benchmark/items.json` (`sha256: 51b081e267ab3c415186c20c9051210272df9cc92c974dc50ed1dbc27704fa21`). Ninguna persona ha validado ni los 70 pares confirmados por DeBERTa ni los 140 que DeBERTa dejó fuera; revisar los 210 en un solo protocolo ciego evita filtrar qué pares aprobó el auditor automático y permite auditar tanto falsos negativos como posibles falsos positivos de DeBERTa.

## 2. Protocolo de cegamiento

1. Las 840 comparaciones se desagrupan y se barajan globalmente con una semilla fija (`20261229`) en 12 hojas de 70 comparaciones (`hojas-ciegas/hoja-01.jsonl` a `hoja-12.jsonl`).
2. Cada fila lleva únicamente un identificador opaco (`B001`–`B840`), `query`, `A` y `B`.
3. En cada comparación se sortea de forma independiente si `c1` aparece como `A` o como `B`.
4. Los anotadores **no ven** el `item_id`, `comp_id`, categoría, subcategoría, `surface_order`, etiqueta esperada (`right`/`wrong`), puntajes de los modelos evaluados ni el veredicto de DeBERTa.
5. Mientras los anotadores trabajan, la tabla de correspondencia (`clave-ciega.json`) permanece fuera de la carpeta `internal/pares-validacion/` y los anotadores operan en modo de solo lectura restringido a este documento y a sus hojas ciegas.

## 3. Panel de anotadores (familias distintas)

El repositorio no registra qué familia de modelo redactó `build_items.py`, aunque un commit del mismo día lleva `Co-Authored-By: Claude Opus 5.6`. Para proteger el panel principal contra posible sesgo de misma familia, se definen antes de anotar dos paneles:

- **Panel principal (3 familias, sin Anthropic/Claude):**
  1. `gemini-4-neon` (Google Gemini)
  2. `grok-4.7` (xAI Grok)
  3. `muse-wonder-1.0` (Muse)
- **Panel ampliado (4 familias, sensibilidad y contraste de sesgo propio):** los 3 anteriores más `claude-opus` (`claude -p --model opus --effort max --tools ""`, Anthropic).

Todos los anotadores son de familias distintas de los modelos evaluados en el benchmark (BGE, E5, MiniLM) y del auditor automático (DeBERTa-v3).

## 4. Criterios lingüísticos y lógicos por comparación

Para cada comparación `(query, A, B)`, donde `A` y `B` tienen exactamente las mismas palabras con la relación invertida, el anotador juzga **equivalencia semántica bidireccional en inglés literal estándar** y responde con una de cuatro etiquetas:

### `A` (o simétricamente `B`) — Paráfrasis válida y unívoca de `A` (y no de `B`)

Se elige `A` **únicamente** si se cumplen las tres condiciones:

1. **Implicación mutua (`query <-> A`):** Bajo lectura literal estándar en inglés, si `query` es verdadera entonces `A` es verdadera, **y** si `A` es verdadera entonces `query` es verdadera. Se admiten sinónimos estándar, cambios de voz activa/pasiva y reformulaciones sintácticas naturales que conserven intactos quién actúa sobre quién, el orden temporal o causal y la dirección de la condición.
2. **Contraste relacional claro con `B`:** `B` describe un estado de cosas distinto e incompatible con `query` (no es equivalente a `query` ni igualmente compatible con `query`).
3. **Gramaticalidad e interpretabilidad:** `query`, `A` y `B` son inglés interpretable y gramaticalmente claro.

**Regla clave sobre plausibilidad en el mundo real:** Al invertir una relación, una de las dos frases candidatas suele describir una situación inusual o contraintuitiva en el mundo real (por ejemplo, que un efecto cause a su causa habitual, que un evento ocurra en orden inverso al esperado o que una regla exija una condición rara). **No rechaces una comparación solo porque la situación sea poco probable en la vida real.** Evalúa únicamente si las frases están bien formadas en inglés y si `query` expresa exactamente la misma relación lógica/lingüística que una candidata y no la otra.

### `BOTH` — Ambigua o simétrica

Elige `BOTH` si:
- `A` y `B` no difieren realmente en condiciones de verdad (relación simétrica o inversión sin cambio de sentido), **o**
- `query` es genuinamente ambigua de modo que un hablante competente de inglés podría hacerla corresponder por igual con `A` o con `B`.

### `NEITHER` — Ninguna candidata equivale limpiamente a `query`

Elige `NEITHER` si falla la equivalencia bidireccional con ambas candidatas por cualquiera de estos defectos:

- `semantic_drift` (**deriva léxica o semántica**): `query` introduce entidades, dominios, objetos o restricciones específicas que **no están** en la candidata (por lo que `candidata -> query` falla), o bien omite o altera un predicado sustantivo de la candidata (por lo que `query -> candidata` falla). Distingue esto de sinónimos legítimos que preservan las condiciones de verdad.
- `logic_error` (**error lógico o de dirección condicional**): `query` invierte la relación o confunde condición suficiente (`If P, Q`: `P -> Q`) con condición necesaria (`X only if Y`: `X -> Y`), o emplea una fórmula que no equivale a la dirección condicional de ninguna candidata.
  - En `If P, Q`: equivale a `P -> Q` (P basta para Q), distinto de su recíproca `If Q, P` (`Q -> P`). Verifica si `query` (por ejemplo con *whenever*) conserva la misma dirección `P -> Q` sin colapsar en la recíproca ni alterar el sentido.
  - En `X only if Y`: equivale a `X -> Y` (Y es condición necesaria para X: sin Y no ocurre X), distinto de `Y only if X` (`Y -> X`). Verifica si `query` (por ejemplo *For X, Y must...* o *Y must... for X*) expresa de manera clara y sin ambigüedad la misma condición necesaria y no una mera finalidad distinta.
- `temporal_causal_mismatch` (**desajuste temporal o causal**): en pares de orden temporal (`before`/`after`/`only after`) o causal (`caused`/`triggered`/`brought about`/`resulted from`), `query` no preserva de forma exacta y bidireccional la dirección temporal o causal de ninguna de las dos candidatas.
- `unnatural_or_broken` (**inglés roto o ininterpretable**): error gramatical, pérdida de referente o formulación tan forzada que impide establecer equivalencia veritativa (distinto de un escenario meramente contraintuitivo).

## 5. Formato estricto de salida por hoja

Una línea JSON válida por comparación (JSONL), exactamente en el mismo orden de `blind_id` que la hoja de entrada, sin bloques de código ni texto extra:

```json
{"blind_id": "B001", "choice": "A", "defect": "ok", "note": ""}
```

- `choice`: `"A"`, `"B"`, `"BOTH"` o `"NEITHER"`.
- `defect`: `"ok"` cuando `choice` es `"A"` o `"B"`; cuando `choice` es `"BOTH"` o `"NEITHER"`, exactamente uno de `"semantic_drift"`, `"logic_error"`, `"temporal_causal_mismatch"`, `"symmetric_or_ambiguous"`, `"unnatural_or_broken"`.
- `note`: cadena vacía `""` si no hay observación; si `choice` es `"BOTH"` o `"NEITHER"`, explicación breve (máximo 15 palabras).

## 6. Reglas prefijadas de agregación, acuerdo y recálculo

Al descifrar `A`/`B` con `clave-ciega.json`, el voto de un anotador cuenta como **confirmación** de la comparación si y solo si su `choice` coincide exactamente con la candidata esperada (`right`). Cualquier otra respuesta (`wrong`, `BOTH`, `NEITHER`) cuenta como **no confirmación**.

### Clasificación por par (4 comparaciones por par)

1. **Panel principal de 3 familias (`gemini-4-neon`, `grok-4.7`, `muse-wonder-1.0`):**
   - **Confirmado (unánime, 3/3 en las 4 comparaciones):** los 3 anotadores eligen `right` en las 4 comparaciones del par. **Este es el conjunto principal para recalcular las cifras del ensayo.**
   - **En disputa:** todas las comparaciones tienen mayoría a favor (`≥ 2/3`), pero al menos una tiene división `2/3` (un disidente).
   - **Rechazado:** al menos una de las 4 comparaciones pierde por mayoría (`0/3` o `1/3` eligen `right`).
   - *Sensibilidad por mayoría simple (`≥ 2/3` en las 4 comparaciones):* equivale a `Confirmados + En disputa`.

2. **Panel ampliado de 4 familias (+ `claude-opus`):**
   - **Confirmado unánime (`4/4` en las 4 comparaciones):** los 4 anotadores eligen `right` en las 4 comparaciones.
   - **Confirmado por supermayoría (`≥ 3/4` en las 4 comparaciones):** al menos 3 de 4 eligen `right` en cada una de las 4 comparaciones.
   - **En disputa (bajo criterio unánime):** ninguna comparación queda en `≤ 1/4`, pero al menos una queda en `2/4` o `3/4`.
   - **Rechazado:** al menos una comparación queda en `≤ 1/4` (3 o 4 anotadores no la confirman).

### Métricas de acuerdo entre anotadores

- **Nominal en 4 clases** (`right`, `wrong`, `BOTH`, `NEITHER`) sobre las 840 comparaciones: Fleiss' $\kappa$, Krippendorff's $\alpha$ (nominal), $\kappa$ de Cohen por pares de anotadores y acuerdo porcentual bruto.
- **Binario (`right` vs. no-`right`)** tanto por comparación ($N = 840$) como por par (4/4 comparaciones confirmadas por ese anotador, $N = 210$): Fleiss' $\kappa$, Krippendorff's $\alpha$, AC1 de Gwet (robusto ante alta prevalencia) y $\kappa$ de Cohen por pares, más contraste frente al auditor DeBERTa.

### Recálculo del benchmark

Se recalculan todas las cifras principales del ensayo a partir de `results-scores.csv` con las mismas funciones estadísticas de `run_benchmark.py` (bootstrap por conglomerados de par con 10.000 remuestreos y semilla `20261103`, intervalos de Wilson al 95 % para conteos de pares y pruebas pareadas con permutación bilateral y corrección BH-FDR) sobre:
- los pares confirmados por el panel principal (3/3 sin Claude),
- los pares de sensibilidad (`≥ 2/3` sin Claude, `4/4` con 4 familias y `≥ 3/4` con 4 familias),
- contrastados contra los 70 confirmados por DeBERTa, los 140 no confirmados por DeBERTa y los 210 totales.
