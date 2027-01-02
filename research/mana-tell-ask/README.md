# En las canciones de Maná, el pasado se retira

Código, hipótesis y resultados del artículo [«En las canciones de Maná, el pasado se retira»](https://carlosdanieljimenez.com/es/post/2026-12-29-mana-first-tell-then-ask/) ([en inglés](https://carlosdanieljimenez.com/post/2026-12-29-mana-first-tell-then-ask/)). Corpus: las 94 canciones de los ocho discos de estudio de 1990 a 2015, comparadas con pop, rock, fábulas, cartas, discursos y biografías en español. Fecha del estudio: 29 de diciembre de 2026. Ese mismo día se corrigió; antes se titulaba «Primero cuentan, después piden», y qué cambió está en las [notas de correcciones](https://carlosdanieljimenez.com/es/research-notes/).

Lo corrieron agentes de IA, sin llamadas de pago. Las medidas nuevas usan modelos locales; la comparación entre letra y audio reutiliza los embeddings de OpenAI del [estudio anterior del disco](../mana-angeles). Carlos Daniel Jiménez revisó los verbos; de esa revisión no hay un porcentaje de acuerdo publicado. Ninguna persona ha revisado los temas ni la lectura de comienzos y finales.

**Aquí no hay letras, ni cartas, ni artículos, ni audio.** Hay medidas, títulos y palabras sueltas. Las letras salen de LRCLIB y se quedan en `private/`, que Git ignora.

## Qué hay

| Carpeta | Contenido |
| --- | --- |
| `data/` | Lo que dibujan las figuras, y `verb_audit.csv`, la relectura a ciegas de los verbos, sin una palabra de las letras. `songs.csv`, `profiles.json` y `networks.json` se descargan también desde el artículo. |
| `figures.py` | Dibuja las ocho figuras, en los dos idiomas y con versión para teléfono. Solo usa la biblioteca estándar. |
| `out/` | Los resultados que cita el artículo, tal como los escribió cada script. |
| `src/` | El análisis de las letras (Python y R) y `src/sound/`, el del audio. |
| `sources/` | De dónde salió cada letra (id de LRCLIB y huella SHA-256) y quién la firma. |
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

Un candado documenta el orden del trabajo. No lo prueba ante terceros, porque la hora y la huella las puso el mismo agente que hizo el análisis. `embed.py` y `lexicon.py` no coinciden con su huella: al publicarlos se cambió en cada uno la línea con la ruta de una carpeta local, y `embed.py` busca ahora cada modelo al usarlo y dice cuál falta. Todo lo demás coincide.

El 1 de enero de 2027 se añadió `data/open_close.csv`: qué hace la voz, sobre todo, en el primer quinto y en el último de cada letra, a quién le habla y el número del verso que lo justifica. Leyeron dos modelos, Claude Opus (A) y Claude Sonnet (B), cada extremo en una sesión distinta; el comienzo, sin título ni el resto de la letra. Las columnas `same_verb`, `past_line` y `later_line` marcan un mismo verbo que aparece primero en pasado y después como orden o futuro. Es exploratorio: se hizo con el resultado de los verbos ya conocido. Ese día salió del ensayo la comparación del sustantivo «olvido» entre 41 intérpretes, porque su lista y su código no están aquí.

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

## Las tablas de `sources/`

`transcriptions.csv` tiene una fila por letra. `conjunto` dice para qué se usó: `base`, las 35 canciones de 1990, 1992 y 1995; `ext`, las 59 de 1997 a 2015; `alt`, otra transcripción de esas 94; `tem`, quince de los ochenta; `noc`, nueve regrabaciones de 2025; `ref`, rock; y `pop`. En el rock, `anio` es el que daba iTunes.

`credits.csv` tiene los autores de las 94 canciones, con el enlace a la revisión de Wikipedia que los da. `letra` y `musica` van separadas cuando la página las separa, y si no, en `autores`. `en_el_estudio` marca los 80 créditos que usó `remate.py`. Quedaron fuera los 13 de 2011, que no se habían comprobado, y «Somos más americanos», que es una versión.

## Repetir el análisis

Todo corre en local, sin API de pago. Hace falta un Mac con chip de Apple, porque los embeddings usan su GPU y el segundo modelo de temas usa MLX; [uv](https://docs.astral.sh/uv/); y R 4.6 con `dplyr`, `tidyr`, `readr`, `igraph`, `widyr`, `tidygraph`, `ggraph` y `jsonlite`. Los comandos se corren en zsh, desde esta carpeta.

**1. Entornos y modelos.** El código busca BGE-M3, E5 y MiniLM en la carpeta habitual de Hugging Face, y los dos modelos de Qwen en `hf/`.

```bash
uv venv .venv --python 3.12 && uv pip install --python .venv -r requirements.txt
uv venv .venv-ud --python 3.12 && uv pip install --python .venv-ud -r requirements-ud.txt
source .venv/bin/activate
python -m nltk.downloader -d nltk wordnet omw-2.0
hf download BAAI/bge-m3 --revision 5617a9f61b028005a4858fdac845db406aefb181 --exclude 'onnx/*'
hf download intfloat/multilingual-e5-large-instruct --revision 274baa43b0e13e37fafa6428dbc7938e62e5c439 --exclude 'onnx/*'
hf download sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 --revision e8f8c211226b894fcb81acc59f3b34ba3efd5f42 --exclude 'onnx/*' --exclude 'openvino/*' --exclude '*.h5' --exclude '*.bin'
export HF_HOME=$PWD/hf OMP_NUM_THREADS=4
hf download Qwen/Qwen3-Embedding-0.6B --revision 97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3
hf download mlx-community/Qwen2.5-7B-Instruct-4bit
```

Sin WordNet, `features.py` imprime «falta…» y sigue con cero palabras de daño. `coder2.py` carga la última revisión de Qwen2.5-7B; la del estudio es `c26a38f`.

**2. Letras y textos.** Todo queda en `private/`, que Git ignora.

```bash
python src/collect_ids.py
.venv-ud/bin/python src/base.py
.venv-ud/bin/python src/dump_verbs.py
mkdir -p private/poe && python src/collect_poe.py && python src/poe_build.py
python src/vecinos.py bajar && python src/vecinos2.py bajar
```

`collect_ids.py` baja las transcripciones que usó el estudio, por el id de LRCLIB que guarda `sources/transcriptions.csv`, y avisa si alguna cambió. Las encontraron `collect_ext.py`, `collect_ref.py`, `collect_pop.py` y `local_sets.py`, que buscan por título: hoy podrían traer otras.

**3. Verbos, embeddings y temas del segundo modelo.** `--lector` le pide a Qwen2.5-7B el tema de cada canción. `juntar.py` une las 35 canciones de 1990 a 1995 con las 59 nuevas.

```bash
src/run_set.sh --lector private/base private/ext private/ref
src/run_set.sh private/alt private/tem private/noc private/pop private/poe
src/run_vecinos.sh private/vec private/car private/dis private/art
python src/juntar.py private/m94 private/base private/ext
```

**4. Los análisis.** `run_all.sh` corre cada script con los argumentos del estudio y vuelve a escribir `out/`, `data/` y las figuras. Después, Git dice qué salió distinto.

```bash
src/run_all.sh
git diff --stat . ../../static
```

## Qué se comprobó y qué no se puede repetir

El 29 de diciembre de 2026 se siguieron estos pasos en una copia limpia del repositorio, con entornos y modelos recién bajados, en el mismo Mac del estudio. Las 468 transcripciones coincidieron con su huella. De los 48 archivos de resultados se volvieron a escribir 45, y salieron idénticos a los publicados. `revision.py` se añadió después y se corrió sobre esa misma copia.

Los otros tres son los del sonido: `acople_control.json`, `acople_umbral.json` y `voz_giro.json`. Hacen falta las cinco pistas de 1995, que no se publican, y los embeddings de OpenAI del estudio anterior. Por eso la figura de letra y música solo se puede volver a dibujar con `data/coupling.json`. `src/sound/` contiene los scripts que midieron las pistas y los tiempos de cada estrofa.

Tampoco hay un script para dos lecturas que hizo un modelo: los temas del primer codificador (`src/coding.py`) y la relectura de los verbos (`data/verb_audit.csv`). Se publican tal como quedaron. Las biografías, las cartas y los discursos se bajan de Wikipedia y Wikisource como estén ese día, y una edición puede mover sus cifras.
