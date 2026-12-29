"""Poemas de control -> mismo formato que las letras. Samaniego: texto wiki de cada fábula. Bécquer: páginas del libro de 1925, por secciones."""
import html, json, os, re, sys
sys.path.insert(0, 'src')
from collect_poe import raw

LIBRO = 'Página:Rimas - Los Poetas Vol. 32.pdf/%d'


def limpia(t):
    t = re.sub(r'<ref[^>]*>.*?</ref>|<ref[^/]*/>|<!--.*?-->|<noinclude>.*?</noinclude>', '', t, flags=re.S)
    t = re.sub(r'\[\[(?:Categoría|Category|Archivo|File|Imagen)[^\]]*\]\]', '', t)
    t = re.sub(r'\[\[(?:[^|\]]*\|)?([^\]]*)\]\]', r'\1', t)
    for _ in range(4): t = re.sub(r'\{\{(?:[^{}|]*\|)?(?:[^{}]*\|)?([^{}|=]*)\}\}', lambda m: m[1] if len(m[1].split()) > 1 else '', t)
    t = re.sub(r'\{\{[^{}]*\}\}', '', t, flags=re.S)
    t = html.unescape(re.sub(r'<[^>]+>', '', re.sub(r'<br\s*/?>', '', t)))
    L = [re.sub(r"'{2,}|^[:*#;]+|\s+\d+$", '', l).strip(' \t\u2003') for l in t.splitlines()]
    return re.sub(r'\n{3,}', '\n\n', '\n'.join(L)).strip()


def versos(t): return [l for l in t.splitlines() if re.search(r'[a-záéíóú]{2}', l)]


if __name__ == '__main__':
    src = json.load(open('private/poe/raw.json'))
    out, pag = {}, 'private/poe/paginas.json'
    for i, (k, t) in enumerate(sorted(src['sam'].items())):
        x = re.sub(r'^\s*\{\{\s*[Ee]ncabe.*?\n\}\}', '', t, flags=re.S)
        out[f'Samaniego|{i:03d}'] = dict(album='Samaniego', title=k, plain=limpia(x))
    if not os.path.exists(pag): json.dump(raw([LIBRO % n for n in range(9, 109)]), open(pag, 'w'), ensure_ascii=False)
    P = json.load(open(pag))
    sec = {}
    for n in range(9, 109):
        t = P.get(LIBRO % n)
        if not t: continue
        t = re.sub(r'<noinclude>.*?</noinclude>', '', t, flags=re.S)
        for m in re.finditer(r'<section begin="?([^"/>]+?)"?\s*/>(.*?)<section end="?\1"?\s*/>', t, flags=re.S): sec.setdefault(m[1].strip(), []).append(m[2])
    for k, v in sec.items():
        out[f'Bécquer|{k}'] = dict(album='Bécquer', title=f'Rima {k}', plain=limpia('\n'.join(v)))
    ok = {k: v for k, v in out.items() if 16 <= len(versos(v['plain'])) <= 80}
    for a in ('Samaniego', 'Bécquer'):
        ks = [k for k in ok if k.startswith(a)]
        for j, k in enumerate(ks, 1): ok[k].update(n=j, itunes_seconds=0, synced=None)
        L = sorted(len(versos(ok[k]['plain'])) for k in ks)
        print(a, 'poemas', sum(k.startswith(a) for k in out), 'con 16-80 versos', len(ks), 'versos', L[:1], L[len(L) // 2:len(L) // 2 + 1], L[-1:])
        if ks: print('---', ok[ks[2]]['title'], '\n' + '\n'.join(ok[ks[2]]['plain'].splitlines()[:9]))
    json.dump(ok, open('private/poe/lyrics.json', 'w'), ensure_ascii=False, indent=1)
