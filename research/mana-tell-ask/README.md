# En las canciones de Maná, el pasado se retira

Código, hipótesis y resultados del artículo [«En las canciones de Maná, el pasado se retira»](https://carlosdanieljimenez.com/es/post/2026-12-29-mana-first-tell-then-ask/) ([en inglés](https://carlosdanieljimenez.com/post/2026-12-29-mana-first-tell-then-ask/)). Corpus: las 94 canciones de los ocho discos de estudio de 1990 a 2015, comparadas con pop, rock, fábulas, cartas, discursos y biografías en español. Fecha del estudio: 29 de diciembre de 2026. Ese mismo día se corrigió; antes se titulaba «Primero cuentan, después piden», y qué cambió está en las [notas de correcciones](https://carlosdanieljimenez.com/es/research-notes/).

Lo corrieron agentes de IA, sin llamadas de pago. Las medidas nuevas usan modelos locales; la comparación entre letra y audio reutiliza los embeddings de OpenAI del [estudio anterior del disco](../mana-angeles). Ninguna persona ha revisado los verbos ni los temas.

**Aquí no hay letras, ni cartas, ni artículos, ni audio.** Hay medidas, títulos y palabras sueltas. Las letras salen de LRCLIB y se quedan en `private/`, que Git ignora.

## Qué hay

| Carpeta | Contenido |
| --- | --- |
| `data/` | Lo que dibujan las figuras, y `verb_audit.csv`, la relectura a ciegas de los verbos, sin una palabra de las letras. `songs.csv`, `profiles.json` y `networks.json` se descargan también desde el artículo. |
| `figures.py` | Dibuja las ocho figuras, en los dos idiomas y con versión para teléfono. Solo usa la biblioteca estándar. |
| `out/` | Los resultados que cita el artículo, tal como los escribió cada script. |
| `src/` | El análisis de las letras (Python y R) y `src/sound/`, el del audio. |
| `hypotheses/` | Las hipótesis escritas antes de medir y diez candados con fecha, nueve de ellos con la huella SHA-256 del código (al cuarto le falta). |

## Comprobar sin las letras

```bash
python src/cifras.py     # las cifras del artículo, en los dos idiomas, contra out/ y data/
python src/candados.py   # los archivos publicados contra las huellas de los candados
python figures.py        # vuelve a dibujar las figuras
```

## De dónde sale cada afirmación

| En el artículo | Script | Resultado |
| --- | --- | --- |
| El pasado baja y las peticiones suben, por quintos y en puntos; qué ocupa el lugar del pasado | `ocupa.py` | `ocupa.json` |
| Los discos de 2011 y 2015, las p a dos colas y con más predicciones, el disco como unidad, cuántas canciones abren en pasado, los conteos por azar, cómo piden las sociales y las de amor, y la relectura de los verbos | `revision.py` | `revision.json` |
| La prueba en las 59 canciones nuevas (H6 y H7) | `confirm2.py` | `confirmacion2.json` |
| Sin el último bloque; otros cortes; artista por artista; Maná con la regla de las otras bandas | `remate.py verbo` | `remate_verbo.json` |
| Órdenes y futuros por separado | `ordenes.py` | `ordenes.json` |
| Otra transcripción | `tiempos.py` sobre `private/alt` | `tiempos_alt.json` |
| Quince canciones de los ochenta | `tempranos.py` | `tempranas.json` |
| Biografías, cartas y discursos | `vecinos.py`, `vecinos2.py`, `cartas_autor.py` | `vecinos.json`, `vecinos2.json`, `cartas_autor.json` |
| El puntaje con las biografías en siete bloques; de qué hablan al final | `nota_largo.py`, `secciones.py` | `nota_largo.json`, `secciones.json` |
| ¿Cuentan para pedir? | `peticion.py` | `peticion.json` |
| La red de palabras de 1995 y la de canciones | `redes_post.R` | `redes_post.json` |
| Uniones al juntar estrofas casi iguales y al respetar la canción | `network_stratified.py`, del [estudio anterior](../mana-angeles/agents/stats) | [`network_stratified.json`](../mana-angeles/agents/stats/out/network_stratified.json) |
| Parejas esperadas y parejas que podían llegar al umbral | `check_exceso.py`, `alcance.py` | `check_exceso.json`, `alcance.json` |
| Qué acerca a dos canciones | `redes_pruebas.py` | `redes_pruebas_94.json` |
| La distancia y el eje «contar o pedir» | `arcs.py`, `eje_giro.py`, `eje_giro2.py` | `total94_canciones.csv`, `eje_giro2.json` |
| Letra y sonido, con y sin repeticiones | `acople_control.py`, `acople_umbral.py` | `acople_control.json`, `acople_umbral.json` |
| Los acordes de *Selva negra*, promediados y en orden | `selva_metric.py`, del [estudio anterior](../mana-angeles/agents/armonia) | [`selva_metric.json`](../mana-angeles/agents/armonia/out/selva_metric.json) |
| ¿Se oye el paso de contar a pedir? | `voz_giro.py` | `voz_giro.json` |
| Lluvia y llanto por disco | `lluvia.py` | `lluvia.json` |
| Canciones sociales y de amor; el «nosotros» | `social.py`, `nosotros.py`, `nosotros2.py` | `social.json`, `nosotros.json`, `nosotros2.json` |
| Las letras con las dos mitades del giro, las que no se pueden medir, «Prende la luz» y otros recuentos | `comprobaciones.py` | `comprobaciones.json` |
| Las predicciones sobre fábulas y rimas (P1 y P2) | `remate.py deriva` | `remate_deriva.json` |

## Qué se fijó antes de mirar

Las 35 canciones de 1990, 1992 y 1995 sirvieron para buscar. Las hipótesis están en [HIPOTESIS.md](hypotheses/HIPOTESIS.md), escrita antes de bajar las 59 letras de 1997 a 2015, y en [HIPOTESIS-2.md](hypotheses/HIPOTESIS-2.md), escrita después de leerlas para asignarles tema y antes de medir nada en ellas. Las del giro son de la segunda.

De 16 predicciones fallaron siete: C1, C2, C3, H8, H12, H13 y P2. Los candados 9 y 10 fijan la comparación con cartas, discursos y biografías; ahí fallaron V1, W2, W3 y una parte de V6. Fuera de esa cuenta falló también que el pasado bajara en el rock.

La regla de la comparación con biografías no se escribió a ciegas. Otra revisión ya había visto el problema en 29 artículos, y el candado 10 se escribió después de conocer el resultado del 9.

No estaba previsto y es exploratorio: el corte entre 2006 y 2011, cómo piden las canciones sociales y las de amor, qué ocupa el lugar del pasado y qué queda sin los cuatro últimos versos (`ocupa.py`), órdenes y futuros por separado, si cuentan para pedir, las cartas agrupadas por autor, el puntaje con las biografías en siete bloques, las secciones del final, el corte de 1997 del «nosotros», las medidas de la voz, los pasos que quitan variantes en letra y sonido, y la lectura de «dime qué pasó».

La primera versión citaba una revisión de 243 verbos, ninguno de los discos de 1990 a 1995. La reemplaza `data/verb_audit.csv`: la canción, el número de verso, la clase que puso el programa y la que puso un modelo al releer sin verla. `program` queda vacío donde el programa no vio el verbo.

Un candado documenta el orden del trabajo. No lo prueba ante terceros, porque la hora y la huella las puso el mismo agente que hizo el análisis. `embed.py` y `lexicon.py` no coinciden con su huella: al publicarlos se cambió en cada uno la línea con la ruta de una carpeta local. Todo lo demás coincide.

## Columnas de `songs.csv`

| Columna | Qué es |
| --- | --- |
| `id`, `titulo`, `anio`, `pista` | La canción y su sitio en el disco |
| `tema_1`, `tema_2` | Tema según cada modelo de lenguaje: `A` amor, `S` social, `s` social en sentido amplio, `O` otro |
| `tu`, `yo`, `nos`, `el`, `marcas` | Reparto de las marcas de persona gramatical, y cuántas hay |
| `verbos`, `pasado`, `adelante` | Verbos conjugados, y qué parte está en pasado o mira adelante (orden, ruego, futuro) |
| `bloques` | Bloques de cuatro versos distintos |
| `z_pasado`, `z_adelante`, `z_giro` | Pendiente a lo largo de la letra; 0 es el azar y la unidad, una desviación estándar |
| `eje_giro`, `eje_giro_sin_persona`, `eje_giro_minilm` | La misma pendiente sobre el eje «contar o pedir» de los embeddings |
| `deriva_sin_repetir`, `deriva_cantada` | Si las estrofas se alejan al avanzar, sin líneas repetidas y tal como se canta |
| `verbos_nosotros` | Verbos en primera persona del plural |

## Repetir el análisis

Hacen falta las letras y dos entornos de Python 3.12 (`requirements.txt` y, para la morfología, `requirements-ud.txt`), R 4.6 con `widyr`, `tidygraph` y `ggraph`, y los modelos BGE-M3, multilingual-e5-large-instruct, Qwen3-Embedding-0.6B y MiniLM en `hf/`. Todo se corre desde esta carpeta.

1. `private/base/lyrics.json` son las letras de 1990, 1992 y 1995, que baja [`collect_lyrics.py`](../mana-angeles/collect_lyrics.py). Las demás las bajan `collect_ext.py`, `collect_ref.py`, `collect_pop.py`, `collect_poe.py`, `vecinos.py bajar` y `vecinos2.py bajar`, cada una a su carpeta de `private/`.
2. `.venv-ud/bin/python src/dump_verbs.py` guarda en `private/` los infinitivos que lee `features.py`. También hace falta WordNet en español, que se baja con `.venv/bin/python -m nltk.downloader -d nltk wordnet omw-2.0`; sin él, `features.py` imprime «falta…» y sigue con cero palabras de daño.
3. `src/run_set.sh private/base private/ext …` anota los verbos y calcula los embeddings; `src/run_vecinos.sh` hace lo mismo con la prosa.
4. Cada script dice en su primera línea qué lee y qué escribe. `export_public.py` arma `data/` y `figures.py` dibuja.

El audio de 1995 (cinco pistas) tampoco se publica. `src/sound/` contiene los scripts que lo midieron y los tiempos de cada estrofa.
