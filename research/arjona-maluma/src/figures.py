"""Three figures for the preview, in Spanish and English, for desktop and phone. Writes figures/."""
import json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy import stats
R = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(R / 'src'), str(R.parent / 'album-memory-v2')]
import essay_figures as F
import corpus as C, controls as K, measure as Q, words as W

F.IMG = R
RED, BLUE, INK, GRAY = '#b4432c', '#2465a4', '#202d37', '#b9bdb9'
SHORT = {'PB.DB. The Mixtape': 'PB.DB.', 'Pretty Boy, Dirty Boy': 'Pretty Boy', 'The Love & Sex Tape': 'Love & Sex'}
REL = sorted({(int(Q.year[i]), Q.release[i][1]) for i in Q.M})
ORDER = [i for r in REL for i in Q.M if (int(Q.year[i]), Q.release[i][1]) == r]
num = lambda v, l, d=1: f'{v:.{d}f}'.replace('.', ',' if l == 'es' else '.')


def smooth(v, k=15):
    """Centred mean of k songs; near the ends the window shrinks, it is not padded with zeros."""
    return [float(np.mean(v[max(0, i - k // 2):i + k // 2 + 1])) for i in range(len(v))]


def trajectory(lang, mobile):
    t = dict(es=('En catorce años, Maluma no se acerca de forma sostenida a Arjona', 'Lugar de cada canción de Maluma entre el resto de su obra (0) y las letras de cada artista (1), según un modelo de embeddings (BGE-M3). Media de 15 canciones seguidas. No mide calidad ni influencia.', 'hacia Arjona', 'hacia Maná', 'punteada: la letra completa, con interjecciones, inglés y firmas de productor', 'Canciones de Maluma, en orden de publicación'),
             en=('In fourteen years, Maluma makes no sustained move toward Arjona', 'Where each Maluma song falls between the rest of his work (0) and each artist’s lyrics (1), by one embedding model (BGE-M3). Mean of 15 consecutive songs. It doesn’t measure quality or influence.', 'toward Arjona', 'toward Maná', 'dotted: the full lyric, with ad-libs, English, and producer tags', 'Maluma’s songs, in order of release'))[lang]
    f = F.Figure(t[0], t[1], mobile); f.legend([(RED, t[2]), (BLUE, t[3])]); f.y -= 2 if mobile else 10
    f.y = f.block(f.m, f.y + 4, t[4], f.w - 2 * f.m, 11 if mobile else 12.5, F.MUTED) + 8
    pos = lambda p, clean: smooth([v for _, v in sorted(zip([ORDER.index(i) for i in Q.M], K.axis(p, 'bge', clean)))])
    S = [(RED, pos(Q.A, True), None), (BLUE, pos(Q.K, True), None), (RED, pos(Q.A, False), '2 5'), (BLUE, pos(Q.K, False), '2 5')]
    lo, hi = min(min(s) for _, s, _ in S) - .03, max(max(s) for _, s, _ in S) + .03
    x0, x1, top, h = f.m + 34, f.w - f.m, f.y, 250 if mobile else 360
    X, Y = lambda i: x0 + (x1 - x0) * i / (len(ORDER) - 1), lambda v: top + h * (hi - v) / (hi - lo)
    for v in np.arange(np.ceil(lo * 5) / 5, hi, .2):
        f.line(x0, Y(v), x1, Y(v), GRAY if abs(v) < 1e-9 else F.GRID); f.text(x0 - 6, Y(v) + 4, num(v, lang).replace('-', '−'), 11, F.MUTED, anchor='end')
    k = 0
    for n, (y, al) in enumerate(REL):
        m = sum(Q.release[i][1] == al for i in Q.M); a = k; k += m
        if a: f.line(X(a - .5), top, X(a - .5), top + h, F.GRID)
        if not mobile: f.text(X(a + (m - 1) / 2), top + h + (16 if n % 2 == 0 else 46), y, 11, F.INK, 700, 'middle'); f.text(X(a + (m - 1) / 2), top + h + (29 if n % 2 == 0 else 59), SHORT.get(al, al), 10.5, F.MUTED, anchor='middle')
        elif al in ('Magia', 'F.A.M.E.', 'Papi Juancho', 'Don Juan', 'Loco x volver'): f.text(X(a + (m - 1) / 2), top + h + 16, y, 11, F.INK, 700, 'middle')
    for c, s, d in S: f.path('M' + 'L'.join(f'{X(i):.1f} {Y(v):.1f}' for i, v in enumerate(s)), c, 1.5 if d else 3.2, .75 if d else 1, d)
    end = top + h + (40 if mobile else 82); f.text((x0 + x1) / 2, end, t[5], 11.5, F.MUTED, anchor='middle'); f.save('figures', 'trajectory' , lang, end + 16)


def rates(lang, mobile):
    g = set(K.GROUPS['street and body'].split()); hit = np.array([bool(g & set(s['tokens'])) for s in K.T])
    n = [int(hit[[i for i in Q.M if Q.release[i][1] == al]].sum()) for _, al in REL]; N = [sum(Q.release[i][1] == al for i in Q.M) for _, al in REL]
    B = W.beta_rates(n, N); before = hit[[i for i in Q.M if Q.year[i] < 2020]].mean(); since = hit[[i for i in Q.M if Q.year[i] >= 2020]].mean()
    t = dict(es=(f'Las palabras de calle y cuerpo pasan de una de cada cuatro canciones a cuatro de cada cinco', f'Canciones de Maluma con alguna de 14 palabras, como «chimba» o «perreo»: del {before:.0%} antes de 2020 al {since:.0%} desde entonces. Punto: estimación beta; línea: intervalo del 95\u202f%. Las palabras se eligieron después de ver los datos.'.replace('%', '\u202f%').replace('\u202f\u202f', '\u202f'), 'Maluma, antes de 2020', 'Maluma, desde 2020', 'canciones'),
             en=(f'Words of street and body go from one song in four to four in five', f'Maluma songs with any of 14 words, such as “chimba” or “perreo”: from {before:.0%} before 2020 to {since:.0%} since. Dot: beta estimate; line: 95% interval. The words were chosen after seeing the data.', 'Maluma, before 2020', 'Maluma, since 2020', 'songs'))[lang]
    f = F.Figure(t[0], t[1], mobile); f.legend([(GRAY, t[2]), (INK, t[3])]); top = f.y; row = 30 if mobile else 32
    x0, x1 = f.m + (118 if mobile else 250), f.w - f.m - (14 if mobile else 20); X = lambda v: x0 + (x1 - x0) * v; pc = lambda v: f'{v:.0%}'.replace('%', '\u202f%' if lang == 'es' else '%')
    bottom = top + row * len(REL) + 22
    for v in (0, .25, .5, .75, 1): f.line(X(v), top + 18, X(v), bottom, F.GRID); f.text(X(v), bottom + 16, pc(v), 11, F.MUTED, anchor='middle')
    for v, name, c in ((hit[Q.K].mean(), 'Maná', BLUE), (hit[Q.A].mean(), 'Arjona', RED)):
        f.line(X(v), top + 18, X(v), bottom, c, 1.6, '5 4'); f.text(X(v), top + 10, f'{name} {pc(v)}', 11, F.INK, 700, ('end' if name == 'Maná' else 'start') if mobile else 'middle')
    for k, ((y, al), b) in enumerate(zip(REL, B)):
        yy = top + 40 + row * k; c = INK if y >= 2020 else '#8c938f'
        f.text(f.m, yy + 4, f"{y} {SHORT.get(al, al) if mobile else al}", 11 if mobile else 13); 
        if not mobile: f.text(x0 - 14, yy + 4, f'{N[k]} {t[4]}', 11, F.MUTED, anchor='end')
        f.line(X(b['low']), yy, X(b['high']), yy, c, 2, cap='round'); f.dot(X(b['rate']), yy, 5.5, c)
    f.save('figures', 'street-and-body' , lang, bottom + 34); return before, since


def space(lang, mobile):
    P = json.loads((R / 'out/map.json').read_text())
    t = dict(es=('Cada uno tiene su barrio: la mayoría de los vecinos de una letra son del mismo artista', 'Cada punto es una letra; cerca quiere decir parecida según los embeddings (BGE-M3, UMAP). El mapa sirve para mirar: las distancias del ensayo se miden en el espacio original.', 'Arjona', 'Maná', 'Maluma, antes de 2020', 'Maluma, desde 2020'),
             en=('Each has its own neighborhood: most of a lyric’s neighbors are by the same artist', 'Each dot is a lyric; close means similar by embeddings (BGE-M3, UMAP). The map is for looking: the essay’s distances are measured in the original space.', 'Arjona', 'Maná', 'Maluma, before 2020', 'Maluma, since 2020'))[lang]
    f = F.Figure(t[0], t[1], mobile); f.legend([(RED, t[2]), (BLUE, t[3]), (GRAY, t[4]), (INK, t[5])]); top = f.y; h = 330 if mobile else 560
    x, y = [np.array([p[k] for p in P]) for k in 'xy']; lim = lambda v: (np.percentile(v, .5), np.percentile(v, 99.5)); (a, b), (c, d) = lim(x), lim(y)
    for p in P:
        col = RED if p['artist'] == 'arjona' else BLUE if p['artist'] == 'mana' else INK if p['year'] >= 2020 else GRAY
        f.dot(f.m + 6 + (f.w - 2 * f.m - 12) * min(1, max(0, (p['x'] - a) / (b - a))), top + h * (1 - min(1, max(0, (p['y'] - c) / (d - c)))), 3 if mobile else 4.6, col, .85, '#ffffff')
    f.save('figures', 'map' , lang, top + h + 18)


if __name__ == '__main__':
    for lang in ('es', 'en'):
        for mobile in (False, True):
            trajectory(lang, mobile); b = rates(lang, mobile); space(lang, mobile)
    print('before', b[0], 'since', b[1])
