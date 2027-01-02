"""Track lists from the public iTunes catalog and lyrics from LRCLIB.

    python src/collect.py arjona      (or maluma)

Lyrics never enter the repository: they go to private/lyrics-<artist>.json, which
Git ignores. data/tracks-<artist>.csv keeps title, album, year, length, LRCLIB id
and a SHA-256 of each lyric, so anyone can check they got the same transcription.
"""
import csv, hashlib, json, re, sys, time, unicodedata, urllib.parse, urllib.request
from pathlib import Path

R = Path(__file__).resolve().parents[1]
UA = {'User-Agent': 'lyrics-research/1.0'}
# iTunes album id: (title, year of first release). Studio albums and EPs only.
# iTunes dates some reissues wrong, so the year is set here (sources in README.md).
ALBUMS = {
    'arjona': ('Ricardo Arjona', {
        322079797: ('Animal nocturno', 1993), 322117336: ('Historias', 1994), 161697126: ('Si el norte fuera el sur', 1996),
        271433560: ('Sin daños a terceros', 1998), 913621568: ('Galería Caribe', 2000), 1789202050: ('Santo pecado', 2002),
        1789203530: ('Adentro', 2005), 1789204456: ('5to piso', 2008), 1789231494: ('Poquita ropa', 2010),
        1789236206: ('Independiente', 2011), 1790445160: ('Viaje', 2014), 1789373106: ('Circo soledad', 2017),
        1789453014: ('Blanco', 2020), 1789396233: ('Negro', 2021), 1775996002: ('Seco', 2025)}),
    'maluma': ('Maluma', {
        548184445: ('Magia', 2012), 1462788013: ('PB.DB. The Mixtape', 2015), 1048181442: ('Pretty Boy, Dirty Boy', 2015),
        1377817353: ('F.A.M.E.', 2018), 1461912465: ('11:11', 2019), 1528029389: ('Papi Juancho', 2020),
        1550703993: ('#7DJ', 2021), 1627397608: ('The Love & Sex Tape', 2022), 1702255138: ('Don Juan', 2023),
        1749643730: ('1 of 1', 2024), 1895423065: ('Loco x volver', 2026)}),
}
SKIP = re.compile(r'\b(remix|en vivo|live|ac[uú]stic[oa]|instrumental|demo|karaoke|intro|outro|skit|interlud[eio]*|video)\b', re.I)


def get(url):
    for wait in (2, 6, 15):
        try:
            return json.load(urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=40))
        except Exception as error:
            last = error
            time.sleep(wait)
    print('failed', url[:90], last)
    return []


def norm(text):
    text = ''.join(c for c in unicodedata.normalize('NFD', text.lower()) if unicodedata.category(c) != 'Mn')
    return ' '.join(re.sub(r'[^a-z0-9]+', ' ', text).split())


def bare(title):
    return re.sub(r'\s*[\(\[][^)\]]*[\)\]]|\s+-\s+.*$', '', title).strip()


def find(title, artist, seconds):
    hits = {}
    for query in ({'track_name': bare(title), 'artist_name': artist}, {'q': f'{artist} {bare(title)}'}):
        for hit in get('https://lrclib.net/api/search?' + urllib.parse.urlencode(query)) or []:
            a, b = norm(bare(hit['trackName'] or '')), norm(bare(title))
            if hit.get('plainLyrics') and norm(artist) in norm(hit['artistName'] or '') and (a == b or a.startswith(b) or b.startswith(a) and len(a) > 3):
                hits[hit['id']] = hit
        time.sleep(.5)
        if any(abs((h['duration'] or 0) - seconds) <= 3 for h in hits.values()): break
    # closest length first, then the transcription most users agree on
    texts = [norm(h['plainLyrics']) for h in hits.values()]
    return min(hits.values(), key=lambda h: (round(abs((h['duration'] or 0) - seconds) / 4), -texts.count(norm(h['plainLyrics'])), h['id']), default=None)


def main(who):
    artist, albums = ALBUMS[who]
    (R / 'private').mkdir(exist_ok=True); (R / 'data').mkdir(exist_ok=True)
    lyrics, rows, seen = {}, [], set()
    for album_id, (album, year) in albums.items():
        tracks = [t for t in get(f'https://itunes.apple.com/lookup?id={album_id}&entity=song&country=US')['results'] if t.get('wrapperType') == 'track']
        for t in sorted(tracks, key=lambda t: (t['discNumber'], t['trackNumber'])):
            title, key = t['trackName'], norm(bare(t['trackName']))
            seconds, song = round(t['trackTimeMillis'] / 1000), f"{who[:2]}-{year}-{t['discNumber']}{t['trackNumber']:02d}-{album_id % 1000:03d}"
            hit, status = None, 'skipped'
            if key in seen: status = 'repeated'
            elif not SKIP.search(title):
                hit = find(title, artist, seconds)
                status = 'lyrics' if hit else 'missing'
            if hit:
                seen.add(key)
                lyrics[song] = hit['plainLyrics']
            rows.append({'id': song, 'artist': artist, 'album': album, 'year': year, 'track': t['trackNumber'], 'title': title,
                         'credited': t['artistName'], 'seconds': seconds, 'status': status, 'lrclib_id': hit['id'] if hit else '',
                         'lrclib_seconds': round(hit['duration']) if hit else '', 'sha256': hashlib.sha256(hit['plainLyrics'].encode()).hexdigest() if hit else ''})
        print(album, year, sum(r['album'] == album and r['status'] == 'lyrics' for r in rows), 'of', len(tracks), flush=True)
        (R / f'private/lyrics-{who}.json').write_text(json.dumps(lyrics, ensure_ascii=False, indent=1))
        with open(R / f'data/tracks-{who}.csv', 'w', newline='') as f:
            w = csv.DictWriter(f, rows[0]); w.writeheader(); w.writerows(rows)


if __name__ == '__main__':
    main(sys.argv[1])
