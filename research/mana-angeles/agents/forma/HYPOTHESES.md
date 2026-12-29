# Hipótesis de `forma` (escritas antes de calcular; 2026-12-23)

Unidad: canción (35: ang 12, nin 12, fal 11). Datos: marcas LRC por verso + duración itunes_seconds.
Reconstrucción: fin de verso = min(siguiente marca, marca en blanco intermedia, inicio + k*sílabas + 1 s),
k = mediana por canción de (IOI/sílabas). Hueco instrumental = intervalo sin voz >= 4 s (variantes 3 y 6 s; k*1.5).

Q1 (contraste ang vs nin+fal agrupados; secundario ang vs nin, ang vs fal). Direcciones previstas por el pedido:
 M1 proporción instrumental (1 - voz/duración): ang mayor
 M2 inicio de la primera repetición de estrofa / duración: ang más tardío
 M3 cola instrumental (s): ang mayor
 M4 estrofas nuevas después del 60%: ang menos
 M5 duración (s): ang mayor (descriptivo; se sabe ya)
 M6 sílabas por segundo cantado: sin dirección (bilateral)
Estadístico: diferencia de medias; nulo: permutar etiquetas de disco entre canciones (20000). Tamaño: Hedges g y
diferencia en unidades, IC bootstrap 95% estratificado por disco. 6 métricas x 1 contraste primario -> Holm sobre 6.
Descomposición: duración extra de ang = segundos cantados extra + segundos instrumentales extra (intro/interno/cola).
Predictor tonto: ¿la proporción instrumental se explica solo por duración? (regresión dentro de los 35).

Q2 plantilla: secuencias de forma con letras (repetición = solapamiento de versos normalizados >= 0.5;
variante: solo copias exactas). Distancia de Levenshtein normalizada. Plantilla = medoide. Nulo: barajar
el orden de estrofas dentro de cada canción (conserva multiconjunto de letras) -> ¿las canciones se parecen
más entre sí que versiones barajadas? Y ¿intra-disco < entre discos? (permutación de etiquetas).

Q3 orden del disco: estadístico = suma de |diferencias sucesivas| de rasgos estandarizados (sílabas/s, prop.
instrumental, duración, inicio 1a repetición) a lo largo del tracklist. Nulo: 100000 permutaciones del orden.
Unilateral (más contraste que azar). Controles: mismo cálculo en nin y fal. 3 pruebas (una por disco), más
desglose por rasgo como descriptivo.

Validación: en las 5 pistas con audio, inicio de verso LRC vs subida de energía de la voz separada (o banda
vocal si no hay stems). Error típico = mediana |error|. Si > 1 s, rebajar conclusiones de huecos cortos.
