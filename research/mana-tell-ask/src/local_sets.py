"""Carpeta local de letras (fuera del repo) -> conjuntos con el formato de corpus.load. No imprime letra.
  tem   1981, 1983 y 1987, sin los textos que ya están en la muestra (>= la mitad de sus líneas únicas en otra canción)
  noc   regrabaciones de 2025: nunca entran en las pruebas, solo se comparan con su original
  alt   las 94 canciones de 1990-2015 con la transcripción del registro del disco de estudio, como segunda fuente de texto
"""
import glob, hashlib, json, os, re, sys
sys.path.insert(0, 'src')
import corpus as C, tags

D = os.path.expanduser('~/Documents/Projects/Personal/mana-letras-local/letras/')
FUERA = re.compile(r'remix|\bdub\b|alternativa|versi[oó]n|\blive\b|en vivo|ac[uú]stic', re.I)
norm = lambda t: C.key(re.sub(r'\(.*?\)|\[.*?\]', '', t))


def pistas():
    out = []
    for f in sorted(glob.glob(D + '*.json')):
        o = json.load(open(f))
        for t in o['tracks']:
            out.append(dict(anio=o['year'], album=o['album'], n=t['n'], title=t['title'], itunes_seconds=t.get('seconds_reference') or 0, lrclib_id=t.get('lrclib_id'), plain=t.get('plain'), synced=t.get('synced')))
    return out


def unicas(r): return [l['key'] for l in C.view(C.parse(r, 'x'), 'sinrep')]
def comun(a, b): return sum(any(C.near(x, y) for y in b) for x in a) / max(1, len(a))


def guarda(d, R):
    os.makedirs(f'private/{d}', exist_ok=True)
    json.dump({f"{r['album']}|{r['n']:02d}|{r['title']}": r for r in R}, open(f'private/{d}/lyrics.json', 'w'), ensure_ascii=False, indent=1)


if __name__ == '__main__':
    L = pistas()
    con = [r for r in L if r['plain']]
    print(len(L), 'pistas en la carpeta,', len(con), 'con letra')
    M = {}
    for d in ('base', 'ext'):
        for k, r in json.load(open(f'private/{d}/lyrics.json')).items(): M[k] = r
    MU = {k: unicas(r) for k, r in M.items()}
    tem, fuera = [], []
    for r in con:
        if r['anio'] > 1987 and r['anio'] != 2025: continue
        u = unicas(r)
        k, c = max(((k, comun(u, v)) for k, v in MU.items()), key=lambda x: x[1])
        r['en_comun'] = [k.split('|')[2], round(c, 2)]
        print(r['anio'], f"{r['title'][:32]:32s} líneas únicas {len(u):3d}  tiempos {'sí' if r['synced'] else 'no':2s}  más parecida: {k.split('|')[2][:30]} {c:.2f}")
        if r['anio'] <= 1987: (fuera if c >= .5 else tem).append(r)
    guarda('tem', tem)
    guarda('noc', [r for r in con if r['anio'] == 2025])
    alt, falta, igual = [], [], 0
    for k, r in M.items():
        q = [x for x in con if x['anio'] == C.YEAR[C.PRE[r['album']]] and norm(x['title']) == norm(r['title']) and not FUERA.search(x['title'])]
        if not q: falta.append((r['album'], r['title'])); continue
        igual += [l['key'] for l in C.parse(q[0], 'x')] == [l['key'] for l in C.parse(r, 'x')]
        alt.append({**r, 'plain': q[0]['plain'], 'synced': q[0]['synced'], 'lrclib_id': q[0]['lrclib_id']})
    guarda('alt', alt)
    print(f"early: {len(tem)} dentro, fuera por texto repetido: {[(r['anio'], r['title']) for r in fuera]}")
    print(f'segunda fuente: {len(alt)} de {len(M)} canciones, {igual} con el mismo texto línea a línea; sin pareja: {falta}')
    print('sobran en la carpeta (remezclas y versiones):', [(x['anio'], x['title']) for x in con if FUERA.search(x['title'])])
    json.dump([dict(anio=r['anio'], n=r['n'], titulo=r['title'], lrclib_id=r['lrclib_id'], sha256_texto=hashlib.sha256(r['plain'].encode()).hexdigest(), mas_parecida=r['en_comun']) for r in tem], open('out/lista_tempranas.json', 'w'), ensure_ascii=False, indent=1)
