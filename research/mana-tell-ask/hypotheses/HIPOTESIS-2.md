---
cursor:
  subagentId: "bc-8d04d38b-7530-5cce-949b-67b6fd3533f1"
---
# Segundo candado: tiempo verbal, redes y arco de la carrera

Amplía [HIPOTESIS.md](HIPOTESIS.md), que no se ha tocado. La hora y los SHA-256 están en `candado-2.json`. Todas las elecciones se hicieron mirando números de 1990, 1992 y 1995 solamente.

**Qué tan ciego es.** Menos que el primero. C1–C5 se fijaron antes de tener las letras de 1997–2015. H6–H11 se fijan **después de haberlas leído** para asignar temas y **antes de medir nada** en ellas: no se había calculado persona, deriva, tiempo verbal, eje ni red. Las anclas de los ejes también se escribieron después de esa lectura. Las 128 canciones de otras bandas y los poemas están descargados y sin leer ni medir.

## De dónde salen

Al buscar qué cambia dentro de cada canción, ni los temas ni la persona ni los tres ejes semánticos mostraron movimiento. El tiempo del verbo sí: en las 35 canciones, el pasado baja de 27 % a 17 % y a 10 % de los verbos entre el primer, el segundo y el último tercio de las líneas únicas, y lo que mira adelante (orden, ruego o futuro) sube de 13 % a 14 % y a 25 %.

## Confirmatorias (Holm sobre las seis, alfa 0,05, una cola)

| | Hipótesis | Prueba | En 1990–1995 |
|---|---|---|---|
| **H6** | El pasado se retira a lo largo de la canción | pendiente < 0; vista sin repetición, ventanas de 4 líneas; permutación de bloques | −0,70 (n = 24; p = 0,001) |
| **H7** | El ruego, la orden y el futuro crecen | pendiente > 0; igual | +0,66 (n = 29; p = 0,001) |
| **H8** | 1995 es el disco que más narra en pasado | parte de verbos en pasado, 1995 frente a los discos nuevos; permutación de canciones | 0,28 frente a 0,13 en 1990 y 1992 (p = 0,011) |
| **H9** | 1995 es el disco más colectivo | eje «colectivo», igual | +0,34 frente a −0,18 (p = 0,073) |
| **H10** | La red de canciones se ordena por persona gramatical | beta > 0 en MRQAP, media de BGE, E5 y Qwen | 0,18 (p < 0,001) |
| **H11** | Y por tema | igual | 0,23 (p < 0,001) |

**Fracaso**: p de Holm ≥ 0,05. H6 y H7 se dan por robustas solo si conservan el signo en las ocho celdas sin repetición (vistas «sinrep» y «versos» por cuatro cortes) y al quitar el último bloque, que suele ser un resto más corto.

**Medida.** Pendiente = r entre la posición del bloque y la proporción de esa clase de verbo, multiplicada por √(T−1): bajo otro orden de los bloques tiene media 0 y varianza 1. Pasado = pretérito, imperfecto o perfecto. Adelante = imperativo, imperativo negado, futuro o «ir a + infinitivo».

## Se espera que NO haya nada

- **Orden de las pistas**: no distinto de barajarlas (ya es así en los tres primeros discos).
- **Disco como unidad**: las canciones de un disco no se parecen entre sí más que las de otro. Se da por roto si R² supera lo esperado con p < 0,05 en tres o más de las cinco representaciones.
- **Pares de palabras y pares de temas**: con 35 canciones ninguno sobrevive a BH. Se repite con todas.

## Contraste, sin haber visto nada

- H6 y H7 en las 128 canciones de otras 16 bandas. **Mi pronóstico es que también se cumplen**: en ese caso son un rasgo de la canción pop en español y no de Maná, y así se dirá.
- H6 y H7 en Samaniego y en Bécquer, por si es un rasgo de cualquier texto breve en verso.

## Si llega un disco que no está en las listas

C1, C2, C3, H6 y H7 se corren tal cual sobre él, sin cambiar nada. Sería el único conjunto de Maná cuya letra no he leído.

## Exploratorio (dos colas, Benjamini–Hochberg por familia)

Tendencia de cada medida con el año sobre los ocho discos (permutación exacta de los discos), pendiente de los 14 campos temáticos con la longitud descontada, precedencia entre campos, comunidades y puentes, temas aprendidos con NMF. Un modelo solo opina sobre un eje si separa las anclas que no se usaron para construirlo con AUC ≥ 0,80; por esa regla Qwen queda fuera del eje «ausencia» (0,68).
