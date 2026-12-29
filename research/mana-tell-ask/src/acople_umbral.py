"""¿Depende el resultado de dónde se corta «parecida»? Umbrales de palabras compartidas y criterio de línea compartida. Uso: python acople_umbral.py <salida.json>"""
import json, sys, difflib, re
sys.argv = [sys.argv[0], '/dev/null', *sys.argv[1:]]
import io, contextlib
with contextlib.redirect_stdout(io.StringIO()): import acople_control as A
import numpy as np
K = [('vad', 'chroma_orden'), ('vad', 'mert_L6_nv'), ('vad', 'chroma_bloque'), ('full', 'chroma_bloque')]; R = {}
norm = lambda l: ' '.join(re.findall(r'\w+', l.lower()))
for n, t in A.son.TRACKS:
    ss = sorted([s for s in A.raw if s['album'] == A.son.ALBUM_TITLE and int(s['n']) == n], key=lambda s: int(s['stanza'])); L = [[norm(x) for x in s['text'].split('\n') if x.strip()] for s in ss]; d = A.D[t]
    d['lin'] = np.array([any(difflib.SequenceMatcher(None, a, b).ratio() >= .85 for a in L[i] for b in L[j]) for i, j in zip(d['iu'], d['ju'])]).astype(float)
def go(name, f, B=2999):
    for t, d in A.D.items(): d['_jac'], d['jac'] = d['jac'], f(d)
    r = A.run(K, 'parecidas', False, B=B); r2 = A.run(K, 'parecidas', True, B=B); R[name] = dict(sin_control=r, control=r2)
    for t, d in A.D.items(): d['jac'] = d.pop('_jac')
    print(f'{name:26s} pares', r['pares'], ' '.join(f"{k.split('|')[0]}|{k.split('|')[1]} {v['media']:+.2f} (p {v['p']:.3f}; con control {r2['r'][k]['media']:+.2f} p {r2['r'][k]['p']:.3f})" for k, v in r['r'].items()), flush=True)
go('solo copias exactas', lambda d: np.zeros(len(d['iu'])))
for u in (.8, .7, .6, .5, .4, .3): go(f'>= {u:.0%} de palabras', lambda d, u=u: np.where(d['jac'] >= u, 1., 0.))
go('alguna línea en común', lambda d: d['lin'])
r = A.run(K, 'todas', False, B=2999); R['con todas las copias'] = dict(sin_control=r); print('con todas las copias', r['pares'], {k: (v['media'], v['p']) for k, v in r['r'].items()}, flush=True)
for t, d in A.D.items():
    m = d['bl'][d['iu']] != d['bl'][d['ju']]; q = m & (d['jac'] >= .5)
    pc = lambda v: float(np.mean([(v[m] < x).mean() for x in v[q]])) if q.any() else None
    R.setdefault('variantes', {})[t] = dict(pares=int(q.sum()), de=int(m.sum()), percentil_letra=pc(d['T'][d['iu'], d['ju']]), percentil_acordes=pc(d['A'][('vad', 'chroma_orden')]), percentil_mert=pc(d['A'][('vad', 'mert_L6_nv')])); print(t, R['variantes'][t])
json.dump(R, open(sys.argv[2], 'w'), ensure_ascii=False, indent=1)
