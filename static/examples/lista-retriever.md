# Cuatro pruebas antes de confiar en un retriever: lista de comprobación

Del ensayo: https://carlosdanieljimenez.com/es/post/2026-12-22-four-tests-before-trusting-a-retriever/

Las pruebas se pueden llevar a otros sistemas. Las tasas de fallo del ensayo, no: mide las tuyas.

Sistema: ____________________  Retriever y versión: ____________________
Fecha: ____________________    Revisado por: ____________________

## 1. Compara cada cita con lo que el modelo recibió (empieza aquí)

- [ ] Cada respuesta se guarda con los ID y el texto exactos de los pasajes que entraron en su prompt.
- [ ] Falla cualquier respuesta que cite un ID de fuera de ese conjunto, aunque exista en el corpus.
- [ ] Se cuentan las respuestas escritas sin un pasaje necesario: ¿cuántas se abstuvieron y cuántas contestaron de todos modos?

```python
def citas_no_recibidas(ids_citados, ids_recibidos):
    """ID que la respuesta cita y cuyo texto nunca estuvo en su prompt."""
    return sorted(set(ids_citados) - set(ids_recibidos))

assert citas_no_recibidas(["p1", "p9"], ["p1", "p2"]) == ["p9"]
```

Respuestas revisadas: ____  Respuestas que citan algo que no recibieron: ____

## 2. Cuenta los pasajes que la respuesta necesita

- [ ] Alguien que conoce los documentos anota, antes de correr la recuperación, los pasajes que cada respuesta correcta tiene que usar.
- [ ] Se mide qué proporción de esos pasajes le llega al modelo.
- [ ] Se cuentan las preguntas que reciben todos sus pasajes.
- [ ] Las dos cifras se comparan con una selección al azar del mismo tamaño, entre los mismos candidatos.

Pasajes necesarios recuperados: ____ de ____  Al azar: ____
Preguntas con todos sus pasajes: ____ de ____  Al azar: ____

## 3. Agrega pares en los que cambie quién hace qué, o si ocurrió

- [ ] Para una muestra de tus pasajes, escribe una paráfrasis fiel.
- [ ] Escribe una copia casi idéntica que intercambie a los participantes, niegue la afirmación o convierta un hecho en una posibilidad.
- [ ] Cambia el orden en algunas paráfrasis, para que el orden de las palabras no delate la respuesta.
- [ ] Comprueba que el retriever pone la paráfrasis por encima. Informa cada tipo de cambio por separado.
- [ ] Si agregas un reranker, pásalo antes por los mismos pares.

| Cambio | Pares | Paráfrasis por encima |
| --- | --- | --- |
| Participantes intercambiados | | |
| Afirmación negada | | |
| Hecho convertido en posibilidad | | |

## 4. Califica por separado la evidencia y la afirmación

- [ ] En cada respuesta, anota si la evidencia necesaria estaba presente.
- [ ] En cada afirmación, anota si esa evidencia la sostiene.
- [ ] Una persona revisa una muestra. El acuerdo entre modelos no es validación humana.

| Respuesta | ¿Evidencia presente? | Afirmación | ¿Respaldada? |
| --- | --- | --- | --- |
| | | | |

## Decide

Fallo más frecuente: ____________________
El único cambio que vas a probar ahora: ____________________
Cómo sabrás si funcionó: ____________________

---
Carlos Daniel Jiménez. Si quieres revisar los resultados conmigo: https://carlosdanieljimenez.com/es/work-with-me/
