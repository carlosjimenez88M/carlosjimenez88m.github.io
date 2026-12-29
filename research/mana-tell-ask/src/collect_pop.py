"""Segundo contraste: pop y balada (lista fijada en candado-4.json), con la regla de HIPOTESIS.md. Salida privada."""
import json, re, time, sys
sys.path.insert(0, 'src')
import requests
from collect_ext import norm, pick, BAD
BANDS = ['Luis Miguel', 'Alejandro Sanz', 'Ricardo Arjona', 'Juanes', 'Shakira', 'Chayanne', 'Cristian Castro', 'Reik', 'Camila', 'Sin Bandera', 'La Oreja de Van Gogh', 'Alejandro Fernández', 'Juan Gabriel', 'Marco Antonio Solís', 'Franco de Vita', 'Ricardo Montaner']
ES = set('que de la el en y a los no me se te mi por con una un lo si para es tu'.split())
out = {}
for b in BANDS:
    r = requests.get('https://itunes.apple.com/search', params=dict(term=b, entity='musicArtist', limit=8, country='MX'), timeout=30).json()['results']; time.sleep(1.5)
    c = [a for a in r if norm(b) in norm(a['artistName'])]; 
    if not c: print(b, 'sin artista'); continue
    tr = [t for t in requests.get('https://itunes.apple.com/lookup', params=dict(id=c[0]['artistId'], entity='song', limit=60, country='MX'), timeout=30).json()['results'] if t['wrapperType'] == 'track']; time.sleep(1.5)
    k, seen, miss = 0, set(), []
    for t in tr:
        if k == 8: break
        title = re.sub(r'\s*[\(\[].*?[\)\]]|\s+-\s+.*$', '', t['trackName']); key = norm(title)
        if not key or key in seen or any(x in (t['trackName'] + ' ' + t.get('collectionName', '')).lower() for x in BAD): continue
        seen.add(key); g = pick(title, t['trackTimeMillis'] / 1000, artist=b, must=norm(b).split()[-1])
        w = g['plainLyrics'].lower().split() if g else []
        if not g or len([x for x in g['plainLyrics'].splitlines() if x.strip()]) < 16 or sum(x in ES for x in w) / len(w) < .15: miss.append(title); continue
        k += 1; out[f"{b}|{k:02d}|{title}"] = dict(album=b, n=k, title=title, itunes_seconds=round(t['trackTimeMillis'] / 1000), lrclib_id=g['id'], lrclib_album=g['albumName'], lrclib_seconds=g['duration'], plain=g['plainLyrics'], synced=g.get('syncedLyrics'))
    print(f"{b:24s} {c[0]['artistName']:24s} {k} | descartadas {miss}", flush=True); json.dump(out, open('private/pop/lyrics.json', 'w'), ensure_ascii=False, indent=1)
print(len(out))
