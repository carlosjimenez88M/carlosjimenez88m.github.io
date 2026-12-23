# Prerregistro: las 7 pistas que faltan de *Cuando los ángeles lloran*

Fijado el 2026-12-22, **antes** de tener el audio de: Mis ojos, Ana, Siembra el amor,
Cuando los ángeles lloran, No ha parado de llover, Antifaz, El borracho.
La huella SHA-256 de este archivo queda en `PREREGISTRATION.sha256`; cualquier cambio posterior
se anota abajo como enmienda fechada, sin reescribir lo anterior.

## Datos
- Audio: la fuente que se consiga se registra (formato, bitrate, LUFS integrado, LRA) antes de analizar.
  Si es un master distinto del de las 5 pistas actuales, se reporta por separado.
- Tiempos de estrofa: LRCLIB sincronizado (`stanzas.json`, campo `start`), ya descargado.
- Código congelado: `audio_features.py`, `text_audio_alignment.py`, `agents/stats/mantel_robust.py`,
  `agents/skeptic/mantel_grid.py`, `agents/skeptic/tempo_check.py` en su versión de esta fecha.

## H1 — Acople texto–sonido sin repetición (confirmatoria)
- Estadístico: ρ de Spearman entre similitud de texto (coseno, text-embedding-3-large) y similitud de audio
  (bloque medio de la SSM beat-sync) por par de estrofas, **excluyendo pares de copias del mismo original (NOREP)**.
- **Regla primaria:** tramos recortados (inicio de estrofa → inicio de la siguiente, máximo 30 s), SSM mixta MFCC+chroma.
- Nulo: rotación circular de la SSM de audio entre 16 y n−16 beats, B = 5000.
- Combinación: Stouffer sobre las 7 pistas nuevas (las 5 previas no cuentan: ya se vieron).
- Predicción: z combinado > 0, α = 0,05 unilateral.

## H2 — La repetición infla el acople (confirmatoria)
- Para cada pista nueva: ρ_ALL (con pares de copias) − ρ_NOREP.
- Predicción: la diferencia es positiva en la mayoría; prueba de signo sobre 7 pistas, α = 0,05 unilateral.
- Réplica textual sin audio: en las 35 letras de los tres álbumes, la proporción de pares texto-similares
  (coseno > 0,9) que son copias exactas supera 0,5.

## H3 — Armonía inversa en canciones de vamp (confirmatoria, dirección fijada)
- Canciones de vamp, fijadas antes de escuchar el análisis: **Siembra el amor, Antifaz**
  (y Selva Negra como referencia ya vista, fuera del test).
- Estadístico: ρ NOREP con SSM de solo chroma, tramos recortados, mismo nulo.
- Predicción: ρ < 0 en ambas (Stouffer unilateral inferior, α = 0,05).
  Si la lectura de oído muestra que alguna no es de vamp, se reporta, pero no se cambia la lista.

## H4 — Tempo humano frente a rejilla (descriptiva con umbral fijado)
- Estadístico: DE del tempo local en ventanas de 30 s (ACF del envolvente de onsets al lag de 4 beats).
- Umbral fijado: DE > 0,2 BPM = "sin rejilla fija"; DE ≤ 0,2 = "rejilla". Se reporta cuántas de 7 superan el umbral.
- No se infiere «click» sin créditos o entrevistas.

## Corrección y reporte
- Holm sobre H1–H3. H4 es descriptiva.
- Todo análisis no listado aquí se etiqueta como exploratorio en el ensayo.
- Si una pista nueva no tiene tiempos de estrofa fiables (desfase > 2 s comprobado a oído), se excluye y se dice.

## Enmiendas
(ninguna)
