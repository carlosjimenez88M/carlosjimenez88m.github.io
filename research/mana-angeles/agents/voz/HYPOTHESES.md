# Hipótesis de `voz` (escritas antes de calcular f0; 2026-12-23)

Unidad: estrofa LRC de las 5 pistas con audio (stanzas.json, ventana [start_i, start_{i+1}) o +20 s la última, recortada a la duración).
"Estribillo" = estrofa con repeat_of no nulo O que es fuente de alguna copia (bloque repetido).
Métrica de registro: f0 de pYIN sobre la voz separada (demucs htdemucs), frames con voiced_prob >= 0.5 y tras limpieza de octavas; en semitonos MIDI.

(a) Clímax: el percentil 95 de f0 por estrofa es mayor en estrofas de estribillo que en versos.
    Estadístico: media dentro de canción de (p95_estribillo - p95_verso), promediada sobre canciones con ambos tipos.
    Nulo: permutar la etiqueta estribillo/verso dentro de canción moviendo bloques de copias juntos
    (cada bloque = fuente + sus copias recibe la misma etiqueta). Unilateral, alfa 0.05.
(b) Semántica: dentro de canción, estrofas únicas con más rel_perdida (y, por separado, rel_deseo) se cantan más agudo (mediana f0),
    controlando posición (pos) por regresión de residuos dentro de canción; excluyendo copias (repeat_of no nulo).
    Estadístico: Spearman de residuos agrupado; nulo: permutar scores dentro de canción. Dos pruebas (perdida, deseo).
(c) Melisma: sílabas por segundo de voz (sílabas / segundos con voz) menor en estribillo que en verso. Mismo nulo que (a).
Validación: inicio de voz detectada vs marcas LRC por verso (desfase con signo, mediana y media absoluta).
Total pruebas planeadas: 4 (a, b-perdida, b-deseo, c). Bonferroni 0.0125.
Predictor tonto para (a): posición en la canción (¿las estrofas tardías son más agudas sin importar etiqueta?).
