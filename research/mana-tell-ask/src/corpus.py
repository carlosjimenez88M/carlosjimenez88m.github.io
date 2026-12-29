"""Letras -> líneas, repeticiones, vistas y segmentaciones. Entrada y salida privadas (contienen letra).

Vistas:  cantada (todas las líneas) | sinrep (primera aparición de cada línea) | versos (solo líneas que no regresan)
Cortes:  estrofa (líneas en blanco de la fuente) | win4 (ventanas de 4 líneas) | pausa (silencios entre marcas de tiempo)
Una línea es ESTRIBILLO si una casi copia suya aparece a >=4 líneas de distancia; repetir la misma línea seguida no cuenta.
"""
import difflib, json, re, unicodedata
import numpy as np

TS = re.compile(r'^\[(\d+):(\d+(?:\.\d+)?)\]\s*(.*)$')
VOCAL = set('oh ooh uoh uooh ouh uh uhh uo uoo uooo wo woh wou ah aah ahh ay ayy ayay ayayay eh ehh ey hey yeah yeh yea ye na nana la lala lara laralá laralaira lai larai '
            'mmm mm hm uh huh ou oo ooo oooh oohh ohh ohhh oouh u o a e uy uyuyuy ja jaja hu huy yei yeii oeo eo oe oa wow uah aha ajá aay aayy uhu uhh aaa aaah ohoh ohohoh'.split())
LEN_MIN = 6          # palabras por bloque
def toks(s): return re.findall(r"[a-záéíóúüñ]+", s.lower().replace('’', "'"))
def strip(s): return ''.join(c for c in unicodedata.normalize('NFKD', s.lower()) if not unicodedata.combining(c))
def key(s): return ' '.join(re.findall(r'[a-zñ]+', strip(s)))
def is_vocal(s):
    t = toks(s); return not t or sum(x in VOCAL for x in t) / len(t) >= .8
def near(a, b):
    if a == b: return True
    ta, tb = a.split(), b.split()
    if min(len(ta), len(tb)) < 3: return False
    A, B = set(ta), set(tb)
    return len(A & B) / len(A | B) >= .75 or difflib.SequenceMatcher(None, a, b).ratio() >= .88

def parse(rec, sid):
    """Devuelve la lista de líneas con estrofa de origen, tiempo, repetición y marca de estribillo."""
    synced = [TS.match(x) for x in (rec.get('synced') or '').splitlines()]
    times = [(int(m[1]) * 60 + float(m[2]), key(m[3])) for m in synced if m]
    out, st, ti = [], 0, 0
    for block in re.split(r'\n\s*\n', rec['plain'].strip()):
        used = False
        for raw in block.splitlines():
            raw = re.sub(r'\[[^\]]*\]', '', raw).strip()
            raw = re.sub(r'^\(?\s*(coro|estribillo|verso|puente|bis|intro|outro|solo|instrumental)\s*\)?\s*:?\s*(x?\d+)?$', '', raw, flags=re.I)
            raw = re.sub(r'\(?\b[xX]\s?\d+\)?|\(bis\)', '', raw).strip()
            if not toks(raw): continue
            k, t = key(raw), None
            for j in range(ti, min(len(times), ti + 25)):
                if times[j][1] == k or difflib.SequenceMatcher(None, times[j][1], k).ratio() >= .85:
                    t = times[j][0]; ti = j + 1; break
            out.append(dict(song=sid, i=len(out), stanza=st, text=raw, key=k, t=t, vocal=is_vocal(raw), n=len(toks(raw)))); used = True
        st += used
    n = len(out)
    for a in range(n):
        out[a]['rep_of'] = next((b for b in range(a) if near(out[a]['key'], out[b]['key'])), None)
        out[a]['coro'] = any(abs(a - b) >= 4 and near(out[a]['key'], out[b]['key']) for b in range(n) if b != a)
    return out

def view(lines, v):
    L = [l for l in lines if not l['vocal']]
    if v == 'cantada': return L
    if v == 'sinrep': return [l for l in L if l['rep_of'] is None]
    if v == 'versos': return [l for l in L if not l['coro'] and l['rep_of'] is None]
    if v == 'coro': return [l for l in L if l['coro'] and l['rep_of'] is None]
    raise ValueError(v)

def segment(L, seg):
    """Agrupa líneas en bloques; los de menos de LEN_MIN palabras se unen al anterior (o al siguiente si es el primero)."""
    if not L: return []
    if seg == 'estrofa': lab = [l['stanza'] for l in L]
    elif seg == 'win4': lab = [i // 4 for i in range(len(L))]
    elif seg == 'pausa':
        t = [l['t'] for l in L]
        if sum(x is None for x in t) > .2 * len(t): return None
        gaps = [(b - a) / max(1, l2['i'] - l1['i']) if a is not None and b is not None else np.nan for a, b, l1, l2 in zip(t, t[1:], L, L[1:])]
        med = np.nanmedian(gaps); lab, c = [0], 0
        for g, l1, l2 in zip(gaps, L, L[1:]):
            c += bool(np.isfinite(g) and g > 1.6 * med and True) or (l2['i'] - l1['i'] > 4); lab.append(c)
    else: raise ValueError(seg)
    B = []
    for l, x in zip(L, lab):
        if B and B[-1][0] == x: B[-1][1].append(l)
        else: B.append([x, [l]])
    B = [b[1] for b in B]
    if seg != 'win4':                                  # estrofas gigantes (p. ej. una sola estrofa de 40 líneas): partir a 8
        B = [b[i:i + 8] for b in B for i in range(0, len(b), 8)]
    M = []
    for b in B:
        if M and sum(l['n'] for l in b) < LEN_MIN: M[-1] = M[-1] + b
        else: M.append(b)
    if len(M) > 1 and sum(l['n'] for l in M[0]) < LEN_MIN: M[1] = M[0] + M[1]; M = M[1:]
    return M

def blocks(lines, v, seg):
    S = segment(view(lines, v), seg)
    if S is None: return None
    return [dict(text='\n'.join(l['text'] for l in b), idx=[l['i'] for l in b], n=sum(l['n'] for l in b),
                 coro=float(np.mean([l['coro'] for l in b])), t=b[0]['t']) for b in S]

PRE = {'Cuando los ángeles lloran': 'ang', '¿Dónde jugarán los niños?': 'nin', 'Falta amor': 'fal', 'Sueños líquidos': 'sue', 'Revolución de amor': 'rev',
       'Amar es combatir': 'com', 'Drama y luz': 'dra', 'Cama incendiada': 'cam'}
YEAR = dict(fal=1990, nin=1992, ang=1995, sue=1997, rev=2002, com=2006, dra=2011, cam=2015)
def load(path, prefix=PRE):
    raw = json.load(open(path)); songs = {}
    for r in raw.values():
        sid = f"{prefix[r['album']]}-{r['n']:02d}"
        songs[sid] = dict(sid=sid, tag=prefix[r['album']], n=r['n'], title=r['title'], seconds=r['itunes_seconds'], lines=parse(r, sid))
    return songs
