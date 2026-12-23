# Maná — Cuando los ángeles lloran (1995): estudio texto + sonido

Controles (solo letra): ¿Dónde jugarán los niños? (1992), Falta amor (1990).
Letras: LRCLIB sincronizadas (duración = iTunes ±0 s), solo en `.research-cache/mana-angeles/` (privado).
Audio: 5 de 12 pistas (Perro, Selva Negra, Hundido, Reloj Cucú, Déjame Entrar), MP4/AAC 128 kbps que dejó Carlos en el
Escritorio; WAV solo en caché privada. Duraciones = álbum (±1 s). Loudness −7.7…−9.8 LUFS, LRA 3.7–5.9 LU →
casi seguro remaster 2019: dinámica/loudness describen ese master, no el disco de 1995. Nada >16 kHz es interpretable.

## Hecho (2026-12-22)
- widyr pairwise_cor (estrofa única, df≥3) = Pearson binario (dif. 4.8e-15 sobre las mismas unidades).
- Fisher+BH, verificado con curveball: aristas q<.05 dentro de una sola canción — Ángeles 25/28, Niños 20/26, Falta 15/17.
  → widyr crudo mide fronteras de canción. Cruzan canciones en Ángeles: casa–vivir, pasar–qué, decir–qué.
- Embeddings OpenAI text-embedding-3-large de 302 estrofas únicas + 4 ejes ancla preregistrados (`anchors.json`).
- Audio: `audio_features.py` (tempo, IBI, Krumhansl, HCDF/tonnetz, SSM beat-sync, Foote, HPSS).
  Pendiente validar: octava de tempo (Perro 172?), novedad demasiado sensible.
- Alineación texto–audio por estrofa (Mantel, sin corregir): Hundido +0.24 p=.003; Perro +0.30 p=.054;
  Reloj +0.08; Déjame +0.05; Selva Negra −0.01. Auditar: repeticiones exactas, autocorrelación, multiplicidad.

## Ronda 1 de agentes (en curso)
DSP/MIR · musicólogo · analista literario · estadístico → informes en scratchpad/mana/round1/.
Ronda 2: escéptico + editor; parada = pasa el nulo, robusto a parámetros/master, no igual en los controles.

## Notas
- Clave Anthropic del .env: variable `ANTROPIC_API_KEY` (falta H) y responde 401.
