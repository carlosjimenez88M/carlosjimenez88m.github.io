"""Collect the fixed four-album corpus into an ignored, private directory.

Only metadata and hashes are exported. Original provider responses, source HTML,
identity checks and complete lyrics stay in .research-cache/motif-arcs/. No LLM
calls occur here. Run with the existing fear-lyrics Python environment.
"""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import time
import unicodedata
from urllib.parse import urlencode

from bs4 import BeautifulSoup
from dotenv import dotenv_values
import requests

ROOT = Path(__file__).resolve().parents[2]
PUBLIC = Path(__file__).resolve().parent
PRIVATE = ROOT / '.research-cache/motif-arcs'
PROVIDERS = PRIVATE / 'providers'
UA = 'MotifArcsResearch/1.0 (private local analysis)'
BAD_VERSION = re.compile(r'\b(live|unplugged|acoustic|demo|remix|karaoke|translation|traducci[oó]n|traduzione|cover|sped\s*up|slowed)\b', re.I)
REMASTER = re.compile(r'\s*[-–(\[]?\s*(?:\d{4}\s+)?remaster(?:ed)?(?:\s+\d{4})?[)\]]?\s*$', re.I)


def now():
    return datetime.now(timezone.utc).isoformat()


def norm(value):
    s = unicodedata.normalize('NFKD', str(value)).casefold()
    return re.sub(r'[^a-z0-9]', '', ''.join(c for c in s if not unicodedata.combining(c)))


def title_norm(value):
    value = re.sub(r'\s*[([]feat\.?\s+.*?[)\]]\s*$', '', value, flags=re.I)
    return norm(REMASTER.sub('', value))


def clean(value):
    """Keep lyric order/repetition; remove headings, numeric timestamps and UI."""
    lines = []
    for line in value.replace('\r', '').split('\n'):
        line = re.sub(r'^(?:\[\d{1,3}:\d{2}(?:[.:]\d{1,3})?\])+', '', line).strip()
        if re.fullmatch(r'\[[^\]]+\]', line):
            continue
        if re.search(r'^You might also like$|^\d*\s*Contributors?\b|^Translations$', line):
            continue
        line = re.sub(r'\d*Embed$', '', line).strip()
        if line:
            lines.append(line)
    return '\n'.join(lines)


def fetch(url, dest, *, headers=None, params=None, retry=False):
    """Cache read-only HTTP response and receipt; never persist auth headers."""
    meta_path = dest.with_suffix(dest.suffix + '.receipt.json')
    if dest.exists() and meta_path.exists() and not retry:
        meta = json.loads(meta_path.read_text())
        return meta, dest.read_text()
    for attempt in range(3):
        try:
            response = requests.get(url, params=params, headers={'User-Agent': UA, **(headers or {})}, timeout=40)
            meta = {'url': response.url, 'status': response.status_code, 'retrieved_at': now()}
            text = response.content.decode('utf-8', errors='replace')
            if response.status_code not in [429, 500, 502, 503, 504] or attempt == 2:
                break
        except requests.RequestException as e:
            meta = {'url': url, 'status': 'network_error', 'error_type': type(e).__name__, 'retrieved_at': now()}
            text = ''
            if attempt == 2:
                break
        time.sleep(1 + attempt)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(text)
    meta['response_sha256'] = hashlib.sha256(text.encode()).hexdigest()
    meta_path.write_text(json.dumps(meta, indent=2))
    return meta, text


def accepted_artist(observed, album, track):
    # Genius sometimes lists a duet as the primary artist; every extra name must
    # be a verified feature on this track, never a fuzzy unrelated match.
    names = [album['artist'], *track.get('featured_artists', [])]
    valid = {norm(x) for x in names}
    observed_n = norm(observed)
    if observed_n == norm(album['artist']):
        return True
    if norm(album['artist']) not in observed_n:
        return False
    residue = observed_n
    for x in sorted(valid, key=len, reverse=True):
        residue = residue.replace(x, '')
    return residue in ['', 'and', 'x']


def titles(track):
    return {title_norm(x) for x in [track['title'], *track.get('title_aliases', [])]}


def lrclib(album, track):
    ident = track['song_id']
    dest = PROVIDERS / f'{ident}-lrclib-search.json'
    params = {'artist_name': album['artist'], 'track_name': track['title'], 'album_name': album['title']}
    meta, body = fetch('https://lrclib.net/api/search', dest, params=params)
    result = {'provider': 'lrclib', **meta, 'identity_verified': False}
    if meta['status'] != 200:
        return result
    candidates = []
    for item in json.loads(body):
        if title_norm(item.get('trackName', '')) not in titles(track):
            continue
        if not accepted_artist(item.get('artistName', ''), album, track):
            continue
        if BAD_VERSION.search(item.get('trackName', '') + ' ' + item.get('albumName', '')):
            continue
        if title_norm(item.get('albumName', '')) != title_norm(album['title']):
            continue
        if not item.get('plainLyrics') or item.get('instrumental'):
            continue
        candidates.append(item)
    if not candidates:
        return {**result, 'status': 'no_verified_original_album_match'}
    # Stable deterministic preference; do not select the longest text as quality.
    item = min(candidates, key=lambda x: int(x['id']))
    return {**result, 'status': 200, 'lyrics': clean(item['plainLyrics']),
            'source_url': f"https://lrclib.net/api/get/{item['id']}",
            'observed_title': item['trackName'], 'observed_artist': item['artistName'],
            'observed_album': item.get('albumName'), 'duration': item.get('duration'),
            'identity_verified': True,
            'version_review': 'Exact normalized title/verified artist and original album; remaster suffix allowed; alternate performances/translations rejected.'}


def genius(album, track, key):
    ident = track['song_id']
    if not key:
        return {'provider': 'genius', 'status': 'not_configured'}
    meta, body = fetch('https://api.genius.com/search', PROVIDERS / f'{ident}-genius-search.json',
                       params={'q': f"{album['artist']} {track['title']}"}, headers={'Authorization': 'Bearer ' + key})
    result = {'provider': 'genius', **meta, 'identity_verified': False}
    if meta['status'] != 200:
        return result
    hits = []
    for hit in json.loads(body).get('response', {}).get('hits', []):
        item = hit.get('result', {})
        artist = item.get('primary_artist', {}).get('name', '')
        if title_norm(item.get('title', '')) not in titles(track):
            continue
        if not accepted_artist(artist, album, track):
            continue
        if BAD_VERSION.search(item.get('title', '') + ' ' + artist):
            continue
        hits.append(item)
    if not hits:
        return {**result, 'status': 'no_verified_title_artist_match'}
    for item in hits:
        song_meta, song_body = fetch(f"https://api.genius.com/songs/{item['id']}", PROVIDERS / f'{ident}-genius-song.json',
                                     headers={'Authorization': 'Bearer ' + key})
        observed_album = None
        if song_meta['status'] == 200:
            song = json.loads(song_body).get('response', {}).get('song', {})
            observed_album = (song.get('album') or {}).get('name')
            if observed_album and BAD_VERSION.search(observed_album):
                continue
        page_meta, html = fetch(item['url'], PROVIDERS / f'{ident}-genius.html')
        if page_meta['status'] != 200:
            continue
        soup = BeautifulSoup(html, 'html.parser')
        containers = soup.select('[data-lyrics-container="true"]')
        for node in containers:
            # Genius currently nests the title/contributor/translation panel
            # inside the lyrics container; it is UI, not sung text.
            for header in node.select('[class*="LyricsHeader__Container"]'):
                header.decompose()
            for br in node.find_all('br'):
                br.replace_with('\n')
        text = clean('\n'.join(x.get_text('', strip=False) for x in containers))
        if not text or len(text.split()) < 10:
            continue
        return {**result, 'status': 200, 'lyrics': text, 'source_url': item['url'], 'genius_id': item['id'],
                'observed_title': item['title'], 'observed_artist': item['primary_artist']['name'],
                'observed_album': observed_album, 'identity_verified': True,
                'version_review': 'Exact normalized original title and verified lead/featured artist; translation/live/remix/demo identities rejected. Canonical album membership verified separately from official/distributor track list.'}
    return {**result, 'status': 'no_usable_lyric_page'}


def reuse_prior(album, track):
    paths = [ROOT / '.research-cache/album-memory']
    for directory in paths:
        if not directory.is_dir():
            continue
        for p in directory.glob('*.json'):
            try:
                item = json.loads(p.read_text())
            except (ValueError, OSError):
                continue
            if title_norm(item.get('title', '')) not in titles(track) or norm(item.get('artist', '')) != norm(album['artist']):
                continue
            text = item.get('lyrics') or '\n'.join(item.get('lines', []))
            if text:
                return {'provider': 'genius_prior_cache', 'status': 200, 'lyrics': clean(text),
                        'source_url': item.get('source_url'), 'identity_verified': True, 'retrieved_at': now(),
                        'observed_title': item['title'], 'observed_artist': item['artist'],
                        'version_review': 'Reused prior private album corpus; exact title/artist verified.',
                        'private_cache_path': str(p.relative_to(ROOT))}
    return None


def collect_one(album, track, key, refresh=False):
    dest = PROVIDERS / f"{track['song_id']}-selected.json"
    if dest.exists() and not refresh:
        selected = json.loads(dest.read_text())
        if selected.get('status') == 200:
            return selected
    if track['is_instrumental']:
        selected = {'provider': 'official_metadata', 'status': 200, 'lyrics': '',
                    'source_url': 'https://www.metallica.com/songs/orion.html', 'identity_verified': True,
                    'retrieved_at': now(), 'version_review': 'Instrumental; empty lyrics deliberately retained, never inferred/generated.'}
    else:
        selected = reuse_prior(album, track)
        if not selected:
            choices = []
            for getter in [lambda: lrclib(album, track), lambda: genius(album, track, key)]:
                response = getter()
                choices.append({k: v for k, v in response.items() if k != 'lyrics'})
                if response.get('status') == 200 and response.get('lyrics'):
                    selected = response
                    break
            (PROVIDERS / f"{track['song_id']}-verification.json").write_text(json.dumps(choices, ensure_ascii=False, indent=2))
            if not selected:
                selected = {'status': 'missing', 'provider': None, 'lyrics': '', 'source_url': None, 'retrieved_at': now()}
    dest.write_text(json.dumps(selected, ensure_ascii=False, indent=2))
    return selected


def verify_sources(albums):
    receipts = []
    for a in albums:
        for index, url in enumerate(a['sources']):
            meta, body = fetch(url, PROVIDERS / f"{a['id']}-source-{index + 1}.html")
            soup = BeautifulSoup(body, 'html.parser')
            receipts.append({'album_id': a['id'], **meta, 'h1': soup.h1.get_text(' ', strip=True) if soup.h1 else None})
    (PROVIDERS / 'source-verification.json').write_text(json.dumps(receipts, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--verify-sources', action='store_true')
    parser.add_argument('--refresh-selected', action='store_true')
    args = parser.parse_args()
    PROVIDERS.mkdir(parents=True, exist_ok=True)
    albums = json.loads((PUBLIC / 'albums.json').read_text())
    key = dotenv_values(ROOT / '.env').get('GENIUS_API_KEY')
    if args.verify_sources:
        verify_sources(albums)
    jobs = [(album, track) for album in albums for track in album['tracks']]
    assert len(jobs) == 54 and sum(t['is_instrumental'] for a, t in jobs) == 1
    assert [t['song_id'] for a, t in jobs] == [f'S{i:03d}' for i in range(1, 55)]
    selected = {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(collect_one, a, t, key, args.refresh_selected): t['song_id'] for a, t in jobs}
        for f in as_completed(futures):
            sid = futures[f]
            try:
                selected[sid] = f.result()
            except Exception as e:
                selected[sid] = {'status': 'missing', 'provider': None, 'lyrics': '', 'source_url': None, 'error_type': type(e).__name__}
            print(json.dumps({'song_id': sid, 'status': selected[sid]['status'], 'provider': selected[sid].get('provider')}), flush=True)
    corpus, manifest = [], []
    for album, track in jobs:
        data = selected[track['song_id']]
        lyrics = data.get('lyrics', '')
        digest = hashlib.sha256(lyrics.encode()).hexdigest() if data['status'] == 200 else None
        row = {'song_id': track['song_id'], 'album_id': album['id'], 'title': track['title'], 'artist': album['artist'],
               'position': track['position'], 'side': track['side'], 'language': album['language'], 'lyrics': lyrics,
               'source_url': data.get('source_url'), 'provider': data.get('provider'), 'lyrics_sha256': digest,
               'is_instrumental': track['is_instrumental']}
        if track.get('languages'):
            row['languages'] = track['languages']
        corpus.append(row)
        public = {k: v for k, v in row.items() if k != 'lyrics'}
        public.update(status='instrumental' if track['is_instrumental'] else ('ok' if data['status'] == 200 else 'missing'),
                      word_count=len(re.findall(r"\b[^\W_]+(?:['’][^\W_]+)*\b", lyrics, re.UNICODE)),
                      line_count=len(lyrics.splitlines()), retrieved_at=data.get('retrieved_at'),
                      identity_verified=data.get('identity_verified', False), version_review=data.get('version_review'))
        manifest.append(public)
    (PRIVATE / 'corpus.jsonl').write_text(''.join(json.dumps(x, ensure_ascii=False) + '\n' for x in corpus))
    (PUBLIC / 'corpus-manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')
    summary = {'tracks': len(corpus), 'lyrical_complete': sum(x['status'] == 'ok' for x in manifest),
               'instrumentals': sum(x['status'] == 'instrumental' for x in manifest),
               'missing': [x['song_id'] for x in manifest if x['status'] == 'missing']}
    print(json.dumps(summary), flush=True)
    if summary['missing']:
        raise SystemExit(2)


if __name__ == '__main__':
    main()
