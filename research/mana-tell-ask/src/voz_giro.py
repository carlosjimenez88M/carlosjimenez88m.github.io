"""¿Marca la música el paso de contar a pedir? Cinco pistas de 1995, estrofa por estrofa. Exploratorio, hecho al escribir el post. Uso: voz_giro.py <salida.json>

Letra: eje «contar <-> pedir» de eje_giro.py en cada estrofa (media de BGE-M3, E5 y Qwen) y, aparte, (adelante - pasado) / verbos.
Sonido: medidas por estrofa del estudio de audio (altura mediana y percentil 95 de la voz, energía de la voz, energía y brillo de la mezcla) en el tramo cantado.
Se quitan las copias exactas. Correlación parcial por canción descontando la posición (y su cuadrado); azar: barajar las estrofas distintas de cada canción. Holm sobre las medidas."""
import json, pathlib, sys
sys.path.insert(0, 'src')
import numpy as np, pandas as pd
from scipy import stats as st
import tags, embed as M, eje_giro2 as G2, tiempos as T, corpus as C, contraste as Q
ST = pathlib.Path(__file__).resolve().parent / 'sound'
B, rng = 9999, np.random.default_rng(20261229)
V = pd.read_csv(ST / 'stanza_vocal_features.csv'); sp = json.loads((ST / '01_audit_and_vocal_results.json').read_text())['vocal_analysis']['stanza_spans']
mir = np.load('private/sound/out/mir_features.npz')
raw = [s for s in json.load(open('private/base/stanzas.json')) if s['album'] == 'Cuando los ángeles lloran']
ax, _ = G2.ejes(); S, U = Q.carga('base'); P = {}
for n in (1, 2, 3, 4, 9):
    ss = sorted([s for s in raw if int(s['n']) == n], key=lambda s: int(s['stanza'])); T_ = {M.h(s['text']): s['text'] for s in ss}
    e = np.mean([st.zscore(np.array([M.encode(T_, m, 'private/ejes')[M.h(s['text'])] @ ax[m, 'giro'] for s in ss])) for m in ('bge', 'e5', 'qwen')], axis=0)
    ud = {k.strip(): v for k, v in U.items()}; g = []
    for s in ss:
        c = pd.DataFrame([T.cuenta(ud[l.strip()]) for l in s['text'].split('\n') if l.strip() in ud]).sum(); g.append((c.adelante - c.pasado) / c.verbos if len(c) and c.verbos else np.nan)
    v = V[V.n == n].sort_values('stanza').reset_index(drop=True); p = f't{n:02d}_'; ft = mir[p + 'frame_times']
    d = pd.DataFrame(dict(eje=e, gram=g, unica=[s['repeat_of'] is None for s in ss], pos=np.arange(len(ss)) / max(1, len(ss) - 1), altura=v.f0_med_midi, agudo=v.f0_p95_midi))
    f = lambda k: [float(np.nanmean(np.where(np.isfinite(mir[p + k][m]), mir[p + k][m], np.nan))) for a in sp[str(n)] for m in [(ft >= a['start']) & (ft < a['end_vad'])]]
    d['voz'], d['energia'] = f('frame_vrms_rel'), f('frame_rms_db')
    ws, w = mir[p + 'win_centers'], mir[p + 'w_cent']; d['brillo'] = [float(np.mean(w[(ws >= a['start']) & (ws < a['end_vad'])])) if ((ws >= a['start']) & (ws < a['end_vad'])).any() else np.nan for a in sp[str(n)]]
    P[ss[0]['title']] = d
MED = ('altura', 'agudo', 'voz', 'energia', 'brillo'); R = {}
def res(y, Z): return y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0]
for letra in ('eje', 'gram'):
    for k in MED:
        o, nul = [], np.zeros(B)
        for t, d in P.items():
            q = d[d.unica].dropna(subset=[letra, k]); x, y = (st.rankdata(q[c]) for c in (letra, k)); Z = np.c_[np.ones(len(q)), q.pos, q.pos ** 2]
            if len(q) < 6: continue
            a, b = res(x, Z), res(y, Z); cc = lambda u, w: float(u @ w / (np.linalg.norm(u) * np.linalg.norm(w) + 1e-12)); o.append((t, len(q), round(cc(a, b), 3)))
            nul += np.array([cc(a[rng.permutation(len(a))], b) for _ in range(B)])
        m = float(np.mean([v for *_, v in o])); nul /= len(o); R[f'{letra}|{k}'] = dict(por_cancion=o, media=round(m, 3), p=round(float((np.sum(abs(nul) >= abs(m)) + 1) / (B + 1)), 4))
for letra in ('eje', 'gram'):
    ks = sorted([k for k in R if k.startswith(letra)], key=lambda k: R[k]['p']); mx = 0
    for i, k in enumerate(ks): mx = max(mx, min(1, (len(ks) - i) * R[k]['p'])); R[k]['p_holm'] = round(mx, 4)
for k, r in R.items(): print(f"{k:14s} {r['media']:+.2f} p {r['p']:.3f} holm {r['p_holm']:.3f}", r['por_cancion'])
json.dump(R, open(sys.argv[1], 'w'), ensure_ascii=False, indent=1)
