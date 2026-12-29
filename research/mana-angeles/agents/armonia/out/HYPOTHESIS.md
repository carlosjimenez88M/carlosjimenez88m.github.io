# armonia — hipótesis fijada ANTES de calcular sorpresa (acordes ya extraídos, sorpresa aún no)
Escrito tras chords.py, antes de analyze.py.

H1 (primaria). Los picos de sorpresa armónica preceden a la entrada del estribillo.
- Serie: IC_t = -log2 p(acorde | 2 acordes previos) en cada pulso donde empieza un acorde nuevo (secuencia comprimida),
  0 en pulsos sin cambio. Acordes = método B (chroma+HMM). Punto de vista primario: (intervalo de raíz desde el acorde
  previo, calidad) — independiente de la tónica, así Hundido/Perro no dependen de la lectura tonal.
  Modelo primario: LTM leave-one-song-out (n-gramas orden ≤2, Witten-Bell interpolado), entrenado en las otras 4.
- Ventana: los 16 pulsos detectados (≈4 compases de 4) que terminan en el pulso de entrada del estribillo.
- Estribillo: estrofas que pertenecen a un grupo de repetición con ≥2 miembros (cadenas repeat_of, o coseno de
  embedding ≥0.85 entre estrofas únicas de la canción). Entrada = estrofa de estribillo cuya anterior no lo es.
- Estadístico: media sobre todas las entradas (5 canciones juntas) de [suma IC en ventana/16 − tasa media de IC de la canción].
- Nulo: rotación circular de la serie IC dentro de cada canción (desfase uniforme), 10000 rotaciones, una cola.
- Predictor tonto: lo mismo con nº de cambios de acorde (ritmo armónico) en vez de IC. Si el tonto explica igual, la sorpresa no añade nada.
- Secundarias (exploratorias, se cuentan): STM (modelo dentro de la canción, incremental), máximo en vez de suma,
  y ventana control = 16 pulsos antes de entradas de estrofa no-estribillo.
