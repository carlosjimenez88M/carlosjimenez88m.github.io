"""¿Cuántas parejas de palabras de 1995 podían llegar al umbral si solo se reparten las palabras dentro de cada canción? Uso: alcance.py <salida.json>

p mínimo de una pareja: las dos palabras coinciden todo lo que cabe en cada canción. Se compara con el primer umbral de Benjamini-Hochberg, 0,05 / parejas,
que es el que necesita una pareja que llegue sola, y con el caso en que todas tocaran su mínimo a la vez.
"""
import json, sys
import numpy as np, pandas as pd
from scipy.stats import hypergeom
d = pd.read_csv('private/base/tidy_lemmas.csv'); d = d[d.tag == 'ang'].drop_duplicates(['unit', 'lemma'])
c = d.groupby('lemma').unit.nunique(); L = sorted(c[c >= 3].index); d = d[d.lemma.isin(L)]
n = d.drop_duplicates('unit').groupby('title').unit.nunique()
X = d.groupby(['title', 'lemma']).unit.nunique().unstack(fill_value=0).reindex(index=n.index, columns=L, fill_value=0).to_numpy(); n = n.to_numpy()
p = np.sort([np.prod([hypergeom.pmf(min(a, b), m, a, b) for a, b, m in zip(X[:, i], X[:, j], n) if a and b]) for i in range(len(L)) for j in range(i + 1, len(L))])
k = np.arange(1, len(p) + 1)
R = dict(parejas=len(p), umbral=.05 / len(p), llegan_solas=int((p <= .05 / len(p)).sum()), llegan_todas_a_la_vez=int((k * (p <= .05 * k / len(p))).max()))
print(R); json.dump(R, open(sys.argv[1], 'w'), ensure_ascii=False, indent=1)
