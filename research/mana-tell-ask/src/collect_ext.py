"""Letras de 1997-2015 (LRCLIB), con la regla del proyecto. Salida solo a la carpeta privada."""
import json, time, unicodedata, re, sys
import requests
H = {'User-Agent': 'LyricResearch/1.0 (private local text analysis)'}
ALB = {'Sueños líquidos': [306124292], 'Revolución de amor': [258905983], 'Amar es combatir': [179573002, 219381180], 'Drama y luz': [424125510, 427805744], 'Cama incendiada': [981703550]}
BAD = ('live', 'vivo', 'unplugged', 'mariachi', 'version', 'versión', 'remix', 'acustic', 'acústic', 'dub', 'demo', 'karaoke', 'instrumental', 'alternativ', 'video', 'making', 'interview', 'entrevista')
def norm(s):
    s = re.sub(r'\((feat|with|con|remaster)[^)]*\)', '', s.lower()); s = unicodedata.normalize('NFKD', s); return re.sub(r'[^a-z0-9 ]', '', ''.join(c for c in s if not unicodedata.combining(c))).strip()
def tracks(ids):
    out, seen = [], set()
    for i in ids:
        for t in requests.get('https://itunes.apple.com/lookup', params=dict(id=i, entity='song', country='MX', limit=200), timeout=30).json()['results']:
            if t['wrapperType'] != 'track' or t.get('kind') != 'song': continue
            k = norm(t['trackName']); s = t['trackTimeMillis'] / 1000
            if k in seen or s < 90 or any(b in t['trackName'].lower() for b in BAD): continue
            seen.add(k); out.append(dict(n=len(out) + 1, title=t['trackName'], seconds=round(s), artist=t['artistName'], col=i))
    return out
def pick(title, seconds, artist='Maná', must='man'):
    rows = []
    for q in ({'artist_name': artist, 'track_name': re.sub(r'\s*\(.*?\)', '', title)}, {'q': f'{artist} ' + re.sub(r'\s*\(.*?\)', '', title)}):
        for k in range(3):
            try: rows += requests.get('https://lrclib.net/api/search', params=q, headers=H, timeout=25).json(); break
            except Exception: time.sleep(3)
        time.sleep(.4)
    c = []
    for r in rows:
        if not r.get('plainLyrics') or must not in norm(r['artistName']) or norm(r['trackName']) != norm(re.sub(r'\s*\(.*?\)', '', title)): continue
        if any(b in (r['trackName'] + ' ' + (r['albumName'] or '')).lower() for b in BAD): continue
        c.append((abs((r['duration'] or 0) - seconds), not bool(r.get('syncedLyrics')), r))
    c.sort(key=lambda x: (x[0] > 4, x[1], x[0])); return c[0][2] if c else None
if __name__ == '__main__':
    out = {}
    for a, ids in ALB.items():
        for t in tracks(ids):
            r = pick(t['title'], t['seconds'])
            print(f"{a[:12]:12s} {t['n']:2d} {t['title'][:34]:34s} {t['seconds']:4d}s col {t['col']} ->", 'FALTA' if r is None else f"id {r['id']} dur {r['duration']} sync {bool(r.get('syncedLyrics'))} palabras {len(r['plainLyrics'].split())}")
            if r: out[f"{a}|{t['n']:02d}|{t['title']}"] = dict(album=a, n=t['n'], title=t['title'], itunes_seconds=t['seconds'], lrclib_id=r['id'], lrclib_album=r['albumName'], lrclib_seconds=r['duration'], plain=r['plainLyrics'], synced=r.get('syncedLyrics'))
    json.dump(out, open('private/ext/lyrics.json', 'w'), ensure_ascii=False, indent=1); print(len(out))
