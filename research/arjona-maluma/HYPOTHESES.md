# Hipótesis, escritas antes de medir

1 de enero de 2027. La hipótesis es de Carlos Daniel Jiménez: **las letras de Maluma, con los años, se acercan a las de Ricardo Arjona.** Las pruebas las redactó un agente de IA (Claude) antes de calcular ninguna similitud, palabra característica ni tema.

## Lo que ya se había visto

Al revisar la descarga se miraron, por disco, las palabras por canción y la proporción de palabras distintas (Maluma: de 0,33 en 2012 a 0,39 en 2026; Arjona, de 0,38 a 0,46). Cualquier cosa sobre repetición es, por eso, exploratoria.

## Corpus

Discos de estudio, EP y el mixtape: 187 letras de Arjona (1993–2025) y 148 de Maluma (2012–2026), de LRCLIB. Fuera: en vivo, remezclas, demos y canciones con menos del 12 % de palabras función en español. Cada verso cuenta una vez por canción. Referencia: 94 letras de Maná (1990–2015), del estudio anterior. En las canciones con invitados no se separa quién canta cada verso; se repite todo solo con las que firma Maluma.

La unidad es la canción, pero las canciones de un disco salen juntas. Por eso la p se calcula barajando los años entre los 11 lanzamientos de Maluma, no entre las 148 canciones.

## Predicciones

| | Medida | Se cumple si |
| --- | --- | --- |
| **P1** | Embeddings (BGE-M3): coseno de cada canción de Maluma con el centro de Arjona, restada la media del corpus | sube con el año |
| **P2** | La misma pendiente hacia Arjona menos la pendiente hacia Maná | es mayor que cero. Es la prueba del vecino: si Maluma se acerca igual a Maná, se aleja del reguetón, no va hacia Arjona |
| **P3** | Palabras: puntaje medio de log odds ponderado, Arjona frente a Maluma, aprendido sin el disco que se puntúa | sube con el año |

Una cola, Spearman, 10.000 permutaciones por lanzamiento, corregidas con Holm entre las tres. **La hipótesis se sostiene si se cumplen las tres.** Si se cumplen P1 y P3 pero no P2, la conclusión es otra: Maluma cambia, y Arjona es uno de los sitios a los que se parece.

## Exploratorio, sin predicción

- Probabilidad beta de cada palabra característica de Arjona en cada disco de Maluma, con prior empírico (como en *Bayesian blues*, de Julia Silge).
- Mapa UMAP y temas de BERTopic por estrofa. UMAP sirve para mirar; las distancias se miden en el espacio original.
- Si se mueve Arjona y no Maluma.
- Qué Arjona: el de los noventa o el reciente.
