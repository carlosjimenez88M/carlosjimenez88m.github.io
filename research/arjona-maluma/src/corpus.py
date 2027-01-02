"""Songs as lists of distinct lines and short stanzas. Reads private/, returns plain Python objects."""
import csv, json, re, unicodedata
from functools import lru_cache
from pathlib import Path

R = Path(__file__).resolve().parents[1]
FUNCTION = set('que de la el no y en me te lo un por tu con se los las una mi es si para como ya a'.split())
ADLIB = set("""yeah yeh yah ey eh oh uh ah woh wuh uoh ay uy hey ja jaja jajaja ja-ja na nah la-la ra ta ba pa-pa prr muah mua mmm hmm wow brr
baby babe bebé mami mamacita papi ma boy boys girl dirty pretty royalty music rudeboyz rude the you i to is this my it and me-me in of on all love know want like just your that be we no-no let go got don t s m re ll
maluma arjona ricardo juancho kevin adg chan genio edgar barrera colombia medellín medallo farina blessd madonna ozuna anitta""".split())


def plain(text):
    return ''.join(c for c in unicodedata.normalize('NFD', text.lower()) if unicodedata.category(c) != 'Mn' or c == '\u0303')


def words(text):
    return re.findall(r"[a-zñáéíóúü]+", unicodedata.normalize('NFC', text.lower()))


@lru_cache
def songs(clean=False):
    out = []
    for who in ('arjona', 'maluma'):
        lyrics = json.loads((R / f'private/lyrics-{who}.json').read_text())
        for row in csv.DictReader(open(R / f'data/tracks-{who}.csv')):
            if row['status'] == 'lyrics': out.append(build(row['id'], who, row['album'], int(row['year']), row['title'], lyrics[row['id']], row['credited'] != row['artist'] or 'feat' in row['title'].lower() or 'with' in row['title'].lower()))
    for row in json.loads((R / 'private/lyrics-mana.json').read_text()):
        out.append(build('mana-' + row['id'], 'mana', str(row['anio']), row['anio'], row['titulo'], '\n'.join(row['lineas']), False))
    if clean:                                           # without ad-libs, English, names and producers' tags
        for s in out:
            s['stanzas'] = [' \n'.join(l for l in (' '.join(w for w in words(line) if w not in ADLIB) for line in t.split('\n')) if l) for t in s['stanzas']]
            s['stanzas'] = [t for t in s['stanzas'] if len(t.split()) > 3]
            s['tokens'] = [w for w in s['tokens'] if w not in ADLIB]
    return [s for s in out if s['spanish'] >= .12 and len(s['tokens']) >= 40]


def build(key, artist, album, year, title, lyric, guest):
    seen, stanzas, current = set(), [], []
    for line in lyric.split('\n') + ['']:
        line = re.sub(r'\[[^\]]*\]', '', line).strip()
        mark = ' '.join(words(line))
        if not mark or mark in seen:
            if not line and current: stanzas.append(current); current = []
            continue
        seen.add(mark); current.append(line)
        if len(current) == 6: stanzas.append(current); current = []
    if current: stanzas.append(current)
    merged = []
    for s in stanzas:                                   # no stanza shorter than three lines
        if merged and (len(s) < 3 or len(merged[-1]) < 3): merged[-1] = merged[-1] + s
        else: merged.append(s)
    lines = [l for s in merged for l in s]
    tokens = [w for l in lines for w in words(l)]
    return {'id': key, 'artist': artist, 'album': album, 'year': year, 'title': title, 'guest': guest, 'lines': lines, 'stanzas': ['\n'.join(s) for s in merged],
            'tokens': tokens, 'spanish': sum(w in FUNCTION for w in tokens) / max(1, len(tokens))}


if __name__ == '__main__':
    from collections import Counter
    S = songs(); print(Counter(s['artist'] for s in S), sum(len(s['stanzas']) for s in S), 'stanzas', sum(s['guest'] for s in S if s['artist'] == 'maluma'), 'with guests')
