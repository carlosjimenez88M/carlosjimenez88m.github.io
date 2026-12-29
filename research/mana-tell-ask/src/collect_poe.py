"""Control del instrumento: fábulas de Samaniego (narrativas) y Rimas de Bécquer (líricas), dominio público, es.wikisource. Texto wiki en lotes de 50 páginas."""
import requests, re, json, html, time
A = 'https://es.wikisource.org/w/api.php'; H = {'User-Agent': 'LyricResearch/1.0 (private text analysis; batched requests)'}
def api(**p):
    for k in range(10):
        r = requests.get(A, params=dict(format='json', formatversion=2, **p), headers=H, timeout=60)
        if r.status_code == 200 and r.text[:1] == '{' and 'error' not in r.json(): return r.json()
        w = int(r.headers.get('retry-after', 0) or 0); print('espera', r.status_code, w, flush=True); time.sleep(max(w + 2, 8 * (k + 1)))
    raise SystemExit('Wikisource no responde')
def listing(key, **p):
    out, c = [], {}
    while True:
        j = api(action='query', **p, **c); out += [x['title'] for x in j['query'][key] if x['ns'] == 0]
        if 'continue' not in j: return out
        c = j['continue']; time.sleep(2)
def raw(titles):
    out = {}
    for i in range(0, len(titles), 50):
        j = api(action='query', prop='revisions', rvprop='content', rvslots='main', titles='|'.join(titles[i:i + 50]), redirects=1); back = {r['to']: r['from'] for r in j['query'].get('redirects', [])}
        for p in j['query']['pages']:
            if 'revisions' in p: out[back.get(p['title'], p['title'])] = p['revisions'][0]['slots']['main']['content']
        print(i, len(out), flush=True); time.sleep(5)
    return out
if __name__ == '__main__':
    S = listing('categorymembers', list='categorymembers', cmtitle='Categoría:Fábulas de Félix María Samaniego', cmlimit=500); B = listing('allpages', list='allpages', apprefix='Rimas (Bécquer, 1925)/Rima', aplimit=500); print(len(S), len(B), flush=True)
    json.dump(dict(sam=raw(S), bec=raw(B)), open('private/poe/raw.json', 'w'), ensure_ascii=False); print('LISTO')
