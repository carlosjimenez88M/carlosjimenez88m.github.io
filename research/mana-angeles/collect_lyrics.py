"""Collect lyrics for the study albums from LRCLIB.

Raw lyrics are copyrighted: they are stored only in the private, gitignored
cache (.research-cache/mana-angeles). Public outputs contain derived data only.
"""
import json, time, unicodedata, re
from pathlib import Path
import requests

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / '.research-cache/mana-angeles'
CACHE.mkdir(parents=True, exist_ok=True)
H = {'User-Agent': 'LyricResearch/1.0 (private local text analysis)'}

def norm(s):
    s = unicodedata.normalize('NFKD', s.lower())
    return re.sub(r'[^a-z0-9 ]', '', ''.join(c for c in s if not unicodedata.combining(c))).strip()

def pick(track, seconds):
    rows = requests.get('https://lrclib.net/api/search',
                        params={'artist_name': 'Maná', 'track_name': track['title']},
                        headers=H, timeout=25).json()
    time.sleep(0.5)
    bad = ('live', 'vivo', 'unplugged', 'mariache', 'version', 'versión', 'remix', 'acustic')
    cands = []
    for r in rows:
        if not r.get('plainLyrics') or 'man' not in r['artistName'].lower():
            continue
        if norm(r['trackName']) != norm(track['title']):
            continue
        name = (r['trackName'] + ' ' + (r['albumName'] or '')).lower()
        if any(b in name for b in bad):
            continue
        dd = abs((r['duration'] or 0) - seconds)
        cands.append((dd, not bool(r.get('syncedLyrics')), r))
    cands.sort(key=lambda x: (x[0] > 4, x[1], x[0]))
    return cands[0][2] if cands else None

albums = json.loads((Path(__file__).parent / 'albums.json').read_text())
out, report = {}, []
for album, meta in albums.items():
    for t in meta['tracks']:
        r = pick(t, t['seconds'])
        key = f"{album}|{t['n']:02d}|{t['title']}"
        if r is None:
            report.append((key, 'MISSING')); continue
        out[key] = {'album': album, 'n': t['n'], 'title': t['title'], 'itunes_seconds': t['seconds'],
                    'lrclib_id': r['id'], 'lrclib_album': r['albumName'], 'lrclib_seconds': r['duration'],
                    'plain': r['plainLyrics'], 'synced': r.get('syncedLyrics')}
        report.append((key, f"id={r['id']} dur={r['duration']} vs {t['seconds']} synced={bool(r.get('syncedLyrics'))} album={r['albumName']}"))
(CACHE / 'lyrics.json').write_text(json.dumps(out, ensure_ascii=False, indent=1))
for k, v in report:
    print(k, '->', v)
