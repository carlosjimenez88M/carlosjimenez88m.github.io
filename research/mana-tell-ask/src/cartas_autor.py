"""Las cartas con el autor como unidad: 16 son de Portales y 15 de Egaña, y dos corresponsales no deberían decidir el resultado.
Uso: cartas_autor.py <salida.json>. Descriptivo: se pensó después de ver el resultado por carta."""
import json, re, sys
sys.path.insert(0, 'src')
import numpy as np, pandas as pd
import corpus as C, vecinos as V

C.PRE['Carta'] = 'car'
S = C.load('private/car/lyrics.json')
Z = pd.read_csv('out/vecinos_z.csv', index_col=[0, 1]).loc['cartas']
IGUAL = {'Cesar Vallejo': 'César Vallejo', 'Domingo F. Sarmiento': 'Domingo Faustino Sarmiento', 'Miguel Grau Seminario': 'Miguel Grau', 'renuncia': 'Augusto Pinochet'}


def autor(t):
    if 'Pinochet por su cumpleaños' in t: return 'Augusto Pinochet'
    m = re.match(r'Cartas?[^A-ZÁÉÍÓÚÑ]*(?:de|del)\s+(.+?)(?:\s+(?:a|al|para|dirigida|en|con motivo|sobre|desde)\s.*|,.*|\s*\(.*|$)', t)
    a = m.group(1) if m else t
    return IGUAL.get(a, a)


A = pd.Series({s: autor(S[s]['title']) for s in Z.index})
R = dict(cartas=len(A), autores=A.nunique(), con_mas={k: int(v) for k, v in A.value_counts().head(6).items()}, por_autor={}, sin_los_dos_mayores={}, por_carta={})
for k in ('pasado', 'adelante', 'giro', 'eje', 'a1', 'a2'):
    x = Z[k].dropna()
    R['por_carta'][k] = V.media(x)
    R['por_autor'][k] = V.media(x.groupby(A[x.index]).mean())
    R['sin_los_dos_mayores'][k] = V.media(x[~A[x.index].isin(['Diego Portales', 'Mariano Egaña'])])
O = pd.read_csv('out/ocupa_textos.csv', index_col=[0, 1]).loc['cartas']
R['puntos_por_autor'] = {}
for k in ('pasado', 'adelante', 'irreal', 'presente'):
    v = V.media(O[k].groupby(A[O.index]).mean())
    R['puntos_por_autor'][k] = dict(n=v['n'], puntos=round(v['z'], 1), ic95=[round(q, 1) for q in v['ic95']])
print('puntos por autor', R['puntos_por_autor'])
print(R['cartas'], 'cartas,', R['autores'], 'autores', R['con_mas'])
for g in ('por_carta', 'por_autor', 'sin_los_dos_mayores'): print(g, {k: (v['z'], v['p'], v['n']) for k, v in R[g].items()})
json.dump(R, open(sys.argv[1], 'w'), ensure_ascii=False, indent=1)
