---
cursor:
  subagentId: "bc-8d04d38b-7530-5cce-949b-67b6fd3533f1"
---
# Hipótesis fijadas antes de descargar las letras de 1997 a 2015

Fijadas el 29 de diciembre de 2026 (hora de El Salvador, UTC-6; la hora exacta está en `candado.json`), con las 35 canciones de 1990, 1992 y 1995 ya exploradas y ninguna letra posterior en disco. El candado es el SHA-256 de este archivo y del código de medición.

**Lo que el candado no garantiza.** Quien escribe es un modelo de lenguaje que conoce el catálogo de Maná por su entrenamiento: sabe, por ejemplo, que «En el muelle de San Blás» se narra en tercera persona. El candado fija medidas, pruebas y umbrales; no garantiza ignorancia. La persona gramatical y la deriva las calcula el código, no el lector. Los temas sí dependen de una lectura, y por eso llevan un segundo codificador.

## Datos

- **Descubrimiento**: 35 canciones (*Falta amor* 1990, *¿Dónde jugarán los niños?* 1992, *Cuando los ángeles lloran* 1995).
- **Confirmación**: canciones de estudio de *Sueños líquidos* (1997), *Revolución de amor* (2002), *Amar es combatir* (2006), *Drama y luz* (2011) y *Cama incendiada* (2015), según las listas de iTunes. Se excluyen remezclas, versiones alternativas, dub, directos, pistas de menos de 90 s y regrabaciones (*Noches de cantina*, 2025). Las canciones ajenas («Somos más americanos») se conservan y se repite el análisis sin ellas. Letras de LRCLIB con la regla del proyecto (`collect_lyrics.py`). Una canción sin letra o con menos de 4 bloques en la vista sin repetición queda fuera y se informa.

## Medidas

- **Vista sin repetición**: solo la primera aparición de cada línea (casi copias incluidas). **Vista cantada**: todas.
- **Bloques**: ventanas de 4 líneas. Sensibilidad: estrofa de la fuente, pausas entre marcas de tiempo, línea.
- **Deriva**: r de Pearson entre la separación de dos bloques y su distancia coseno, con la longitud descontada, expresada como z frente a los mismos bloques en otro orden (todas las permutaciones si son 5.000 o menos; si no, 5.000 al azar). Se promedia sobre BGE-M3, multilingual-e5-large-instruct y Qwen3-Embedding-0.6B. MiniLM y TF-IDF, aparte.
- **Persona**: parte de las marcas de persona (verbos finitos, pronombres, posesivos) que son «tú», «yo», «nosotros» o tercera, en las líneas únicas.

## Confirmatorias (Holm sobre las cinco, alfa 0,05)

| | Hipótesis | Prueba | En descubrimiento |
|---|---|---|---|
| **C1** | Las letras que narran en tercera persona avanzan más: rho(deriva, tercera persona) > 0 | Spearman, permutación dentro de cada disco, una cola | +0,43 (n=35) |
| **C2** | Las que le hablan a un «tú» se quedan en su sitio: rho(deriva, tú) < 0 | igual | −0,41 |
| **C3** | El avance que se ve en la canción cantada viene de repetir el estribillo: deriva cantada − deriva sin repetición > 0 | pareada, cambio de signo, una cola | +0,42 (0,72 frente a 0,30) |
| **C4** | En las letras sociales el «yo» casi desaparece: parte de «yo» menor que en las de amor | permutación de etiquetas, una cola; solo canciones en que coinciden los dos codificadores | 0,11 frente a 0,42 |
| **C5** | El estribillo no cambia a quién se le habla: \|tú en coro − tú en verso\| < 0,10 | equivalencia (dos pruebas t de una cola) | +0,02 |

C1 y C2 son la versión medible de una idea de Jonathan Culler («Apostrophe», *Diacritics* 7(4), 1977, p. 68): el apóstrofe se resiste a la narración porque su «ahora» no es un momento en una secuencia.

**Fracaso** de cada una: p de Holm ≥ 0,05 en las canciones nuevas. Se informará igual, y una C1 fallida deja la relación como hallazgo exploratorio de 1990–1995.

## Secundarias (con intervalo, fuera de Holm)

S1 correlación parcial de C1 y C2 por número de bloques y de palabras. S2 rejilla de 3 vistas × 4 cortes × 5 representaciones. S3 «nosotros»: 1,2 % de las marcas en 1990–1995; se espera que suba en las letras sociales posteriores. S4 en las letras sociales el responsable no queda identificado en más de la mitad. S5 la primera estrofa es la más central (z_ini < 0).

## Control del instrumento, sin haber visto sus resultados

- **P1**: en fábulas en verso de Samaniego (narrativas; Wikisource; 16 a 80 versos) la deriva media es > 0 y mayor que en las *Rimas* de Bécquer (líricas, 16 versos o más). Si falla, la deriva no mide avance narrativo y C1 pierde esa lectura.
- **P2**: en esos poemas juntos, rho(deriva, tercera persona) > 0.

## Contraste con otras bandas, sin haber visto sus letras

Las 8 primeras canciones distintas que iTunes devuelve para cada banda, sin directos ni remezclas, con letra en español en LRCLIB: Soda Stereo, Caifanes, Café Tacvba, Héroes del Silencio, Enanitos Verdes, Los Fabulosos Cadillacs, Molotov, Jaguares, La Ley, Los Prisioneros, Maldita Vecindad, Fobia, El Tri, Hombres G, Aterciopelados, Jarabe de Palo. Preguntas: ¿se cumplen C1 y C2 fuera de Maná?, ¿el «yo» también desaparece en sus letras sociales?, ¿usan más «nosotros»? Tema por el segundo codificador.

## Exploratorio (Benjamini–Hochberg por familia)

Redes de palabras, canciones y temas; orden de las pistas; deriva entre discos.
