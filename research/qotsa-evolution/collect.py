"""Collect the frozen eight-album census privately; export metadata, never lyrics.

Public lyric APIs and publicly accessible Genius pages are read normally. No
authentication bypass, proxy rotation or generated reconstruction is used.
Every lyric line, repeated line, single-word line and section marker is kept.
"""
from __future__ import annotations
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import threading
import time
import unicodedata

from bs4 import BeautifulSoup
from dotenv import dotenv_values
import requests

ROOT = Path(__file__).resolve().parents[2]
PUBLIC = Path(__file__).resolve().parent
PRIVATE = ROOT / '.research-cache/qotsa-evolution'
PROVIDERS = PRIVATE / 'providers'
BAD_VERSION = re.compile(r'\b(live|unplugged|acoustic|demo|remix|karaoke|translation|traducci[oó]n|traduzione|cover|sped\s*up|slowed|instrumental version)\b', re.I)
REMASTER = re.compile(r'\s*[-–(\[]?\s*(?:\d{4}\s+)?(?:remaster(?:ed)?|deluxe(?: edition)?|bonus track version|expanded edition)(?:\s+\d{4})?[)\]]?\s*$', re.I)
LOCK = threading.Lock()


def now():
    return datetime.now(timezone.utc).isoformat()


def norm(value):
    text = unicodedata.normalize('NFKD', str(value)).casefold()
    return re.sub(r'[^a-z0-9]', '', ''.join(c for c in text if not unicodedata.combining(c)))


def title_norm(value):
    value = value.replace('’', "'")
    return norm(REMASTER.sub('', value))


def album_match(observed, expected):
    aliases = {'ratedr': {'ratedr', 'r'}, 'queensofthestoneage': {'queensofthestoneage', 'queensofthestoneage1998version'}}
    expected = title_norm(expected)
    return title_norm(observed) in aliases.get(expected, {expected})


def clean(value):
    lines = []
    for line in value.replace('\r', '').split('\n'):
        line = re.sub(r'^(?:\[\d{1,3}:\d{2}(?:[.:]\d{1,3})?\])+', '', line).strip()
        if re.search(r'^You might also like$|^\d*\s*Contributors?\b|^Translations$', line):
            continue
        line = re.sub(r'\d*Embed$', '', line).strip()
        # Blank lines are structural boundaries, and are retained singly.
        if line or (lines and lines[-1]):
            lines.append(line)
    return '\n'.join(lines).strip()


def fetch(url, dest, *, params=None, headers=None):
    receipt = dest.with_suffix(dest.suffix + '.receipt.json')
    if dest.exists() and receipt.exists():
        return json.loads(receipt.read_text()), dest.read_text()
    for attempt in range(2):
        try:
            response = requests.get(url, params=params, headers={'User-Agent': 'QOTSAResearch/1.0 (private local text analysis)', **(headers or {})}, timeout=25)
            meta = {'url': response.url, 'status': response.status_code, 'retrieved_at': now()}
            body = response.content.decode('utf-8', errors='replace')
            if response.status_code not in (429, 500, 502, 503, 504) or attempt == 1:
                break
        except requests.RequestException as exc:
            meta = {'url': url, 'status': 'network_error', 'error_type': type(exc).__name__, 'retrieved_at': now()}
            body = ''
        time.sleep(1)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(body)
    meta['response_sha256'] = hashlib.sha256(body.encode()).hexdigest()
    receipt.write_text(json.dumps(meta, indent=2))
    return meta, body


def lrclib(album, track):
    sid = track['song_id']
    records, receipts = [], []
    for mode, params in [('album', {'artist_name': album['artist'], 'track_name': track['title'], 'album_name': album['title']}),
                         ('title', {'artist_name': album['artist'], 'track_name': track['title']})]:
        meta, body = fetch('https://lrclib.net/api/search', PROVIDERS / f'{sid}-lrclib-{mode}.json', params=params)
        receipts.append(meta)
        if meta['status'] == 200:
            records.extend(json.loads(body))
        exact = [x for x in records if title_norm(x.get('trackName', '')) == title_norm(track['title'])
                 and norm(x.get('artistName', '')) == norm(album['artist'])
                 and album_match(x.get('albumName', ''), album['title'])
                 and not BAD_VERSION.search(x.get('trackName', '') + ' ' + x.get('albumName', ''))]
        if exact:
            # The shortest deterministic ID preference avoids selecting text by
            # a desired interpretation or padding length. Competing hashes logged.
            exact = sorted({x['id']: x for x in exact}.values(), key=lambda x: int(x['id']))
            usable = [x for x in exact if x.get('plainLyrics') or x.get('syncedLyrics') or x.get('instrumental')]
            if usable:
                chosen = usable[0]
                text = clean(chosen.get('plainLyrics') or chosen.get('syncedLyrics') or '')
                alternatives = [{'id': x['id'], 'instrumental': x.get('instrumental', False), 'lyric_sha256': hashlib.sha256(clean(x.get('plainLyrics') or x.get('syncedLyrics') or '').encode()).hexdigest()} for x in usable]
                return {'provider': 'lrclib', 'status': 'instrumental' if chosen.get('instrumental') else 'ok', 'lyrics': text,
                        'source_url': f"https://lrclib.net/api/get/{chosen['id']}", 'source_id': chosen['id'],
                        'observed_title': chosen['trackName'], 'observed_artist': chosen['artistName'], 'observed_album': chosen['albumName'],
                        'duration': chosen.get('duration'), 'retrieved_at': meta['retrieved_at'], 'identity_verified': True,
                        'version_review': 'Exact normalized artist/title/core album; documented remaster/deluxe suffixes allowed; live/demo/remix rejected.',
                        'competing_records': alternatives, 'instrumental_evidence': 'Explicit instrumental=true on exact API record' if chosen.get('instrumental') else None}
    return {'provider': 'lrclib', 'status': 'no_exact_usable_record', 'receipts': receipts, 'identity_verified': False}


def genius(album, track, key):
    if not key:
        return {'provider': 'genius', 'status': 'not_configured'}
    sid = track['song_id']
    meta, body = fetch('https://api.genius.com/search', PROVIDERS / f'{sid}-genius-search.json',
                       params={'q': f"{album['artist']} {track['title']}"}, headers={'Authorization': 'Bearer ' + key})
    if meta['status'] != 200:
        return {'provider': 'genius', **meta}
    items = [hit.get('result', {}) for hit in json.loads(body).get('response', {}).get('hits', [])]
    for item in items:
        if title_norm(item.get('title', '')) != title_norm(track['title']) or norm(item.get('primary_artist', {}).get('name', '')) != norm(album['artist']):
            continue
        if BAD_VERSION.search(item.get('title', '')):
            continue
        song_meta, song_body = fetch(f"https://api.genius.com/songs/{item['id']}", PROVIDERS / f'{sid}-genius-song.json', headers={'Authorization': 'Bearer ' + key})
        song = json.loads(song_body).get('response', {}).get('song', {}) if song_meta['status'] == 200 else {}
        observed_album = (song.get('album') or {}).get('name')
        if observed_album and BAD_VERSION.search(observed_album):
            continue
        page_meta, html = fetch(item['url'], PROVIDERS / f'{sid}-genius.html')
        if page_meta['status'] != 200:
            continue
        soup = BeautifulSoup(html, 'html.parser')
        nodes = soup.select('[data-lyrics-container="true"]')
        for node in nodes:
            for header in node.select('[class*="LyricsHeader__Container"]'):
                header.decompose()
            for br in node.find_all('br'):
                br.replace_with('\n')
        text = clean('\n'.join(node.get_text('', strip=False) for node in nodes))
        if text and len(text.split()) >= 3:
            return {'provider': 'genius', 'status': 'ok', 'lyrics': text, 'source_url': item['url'], 'source_id': item['id'],
                    'observed_title': item['title'], 'observed_artist': item['primary_artist']['name'], 'observed_album': observed_album,
                    'retrieved_at': page_meta['retrieved_at'], 'identity_verified': True,
                    'version_review': 'Exact title and artist; core studio album membership fixed from official metadata, separate from Genius album attribution.'}
    return {'provider': 'genius', 'status': 'no_usable_public_page', 'identity_verified': False}


def lyric_quality(text):
    lines = text.splitlines()
    sung = [x for x in lines if x.strip() and not re.fullmatch(r'\[[^\]]+\]', x)]
    words = re.findall(r"\b[^\W_]+(?:['’][^\W_]+)*\b", '\n'.join(sung), re.UNICODE)
    issues = []
    if not sung:
        issues.append('no_sung_lines')
    if re.search(r'copyright|lyrics not available|enable javascript|access denied', text, re.I):
        issues.append('possible_non_lyric_interface')
    return {'word_count': len(words), 'line_count': len(lines), 'sung_line_count': len(sung),
            'single_word_lines': sum(len(x.split()) == 1 for x in sung),
            'section_label_count': sum(bool(re.fullmatch(r'\[[^\]]+\]', x)) for x in lines),
            'repeat_fraction': round(1 - len(set(sung)) / len(sung), 5) if sung else 0,
            'quality_flags': issues, 'completeness_assessment': 'Basic interface/empty checks only; provider text is not independently verified against audio.'}


def collect_one(album, track, key, corroborate):
    sid = track['song_id']
    dest = PROVIDERS / f'{sid}-selected.json'
    if dest.exists():
        saved = json.loads(dest.read_text())
        if saved.get('status') in ('ok', 'instrumental'):
            return saved
    primary = lrclib(album, track)
    choices = [primary]
    if primary.get('status') not in ('ok', 'instrumental') or corroborate:
        choices.append(genius(album, track, key))
    successful = [x for x in choices if x.get('status') in ('ok', 'instrumental')]
    chosen = dict(successful[0]) if successful else {'provider': None, 'status': 'missing', 'lyrics': '', 'retrieved_at': now(), 'identity_verified': False}
    verification = [{k: v for k, v in x.items() if k != 'lyrics'} for x in choices]
    if len(successful) > 1:
        a, b = (set(re.findall(r'\w+', x.get('lyrics', '').lower())) for x in successful[:2])
        chosen['cross_source_token_jaccard'] = len(a & b) / len(a | b) if a | b else 1.0
        chosen['cross_source_status'] = 'Two hosting providers agree to measured extent; source independence is unknown.'
    else:
        chosen['cross_source_status'] = 'One usable lyric source; no independent audio transcription verification.'
    (PROVIDERS / f'{sid}-verification.json').write_text(json.dumps(verification, ensure_ascii=False, indent=2))
    dest.write_text(json.dumps(chosen, ensure_ascii=False, indent=2))
    return chosen


def export(albums, selected):
    corpus, manifest = [], []
    for album in albums:
        for track in album['tracks']:
            sid = track['song_id']
            data = selected.get(sid, {'status': 'pending', 'lyrics': ''})
            text = data.get('lyrics', '')
            digest = hashlib.sha256(text.encode()).hexdigest() if data.get('status') in ('ok', 'instrumental') else None
            row = {'song_id': sid, 'composition_id': track['composition_id'], 'album_id': album['id'], 'album': album['title'],
                   'title': track['title'], 'artist': album['artist'], 'year': album['year'], 'position': track['position'],
                   'language': 'en', 'lyrics': text, 'status': data['status'], 'is_instrumental': data['status'] == 'instrumental',
                   'source_url': data.get('source_url'), 'provider': data.get('provider'), 'lyrics_sha256': digest,
                   'lines': [{'position': i + 1, 'text': line, 'is_section_label': bool(re.fullmatch(r'\[[^\]]+\]', line))} for i, line in enumerate(text.splitlines())]}
            corpus.append(row)
            pub = {k: v for k, v in row.items() if k not in ('lyrics', 'lines')}
            pub.update(lyric_quality(text) if text else {'word_count': 0, 'line_count': 0})
            for k in ('identity_verified', 'version_review', 'retrieved_at', 'instrumental_evidence', 'cross_source_token_jaccard', 'cross_source_status', 'observed_album'):
                pub[k] = data.get(k)
            manifest.append(pub)
    with LOCK:
        (PRIVATE / 'corpus.jsonl').write_text(''.join(json.dumps(x, ensure_ascii=False) + '\n' for x in corpus))
        (PUBLIC / 'corpus-manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')
        counts = Counter(x['status'] for x in manifest)
        summary = {'updated_at': now(), 'expected_tracks': 90, 'tracks': len(corpus), 'albums': len(albums),
                   'status_counts': dict(counts), 'lyrical_complete': counts['ok'], 'instrumentals': counts['instrumental'],
                   'missing': [x['song_id'] for x in manifest if x['status'] == 'missing'], 'pending': counts['pending'],
                   'provider_counts': dict(Counter(x['provider'] for x in manifest if x['status'] == 'ok')),
                   'audio_transcription_validation': False, 'full_lyrics_publicly_exported': False}
        (PUBLIC / 'execution-coverage.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n')
    return summary


def audit_cached(albums, key):
    """Retain source variants and quantify disagreement, not audio-level truth.

    This uses the already downloaded responses. Longer Genius transcriptions
    can include section credits, parenthetical vocalizations and DJ interludes;
    they must not be silently merged into the fixed principal transcription.
    """
    comparisons, variants = [], []
    for album in albums:
        for track in album['tracks']:
            sid = track['song_id']
            selected = json.loads((PROVIDERS / f'{sid}-selected.json').read_text())
            if selected['status'] != 'ok':
                continue
            other = genius(album, track, key)
            row = {'song_id': sid, 'principal_provider': selected['provider'], 'other_provider': 'genius',
                   'principal_sha256': hashlib.sha256(selected['lyrics'].encode()).hexdigest(),
                   'other_source_available': other.get('status') == 'ok',
                   'independent_transcription_verified': False}
            if other.get('status') == 'ok':
                texts = [selected['lyrics'], other['lyrics']]
                tokens = [re.findall(r"\b[^\W_]+(?:['’][^\W_]+)*\b", re.sub(r'\[[^\]]+\]', '', text).lower(), re.UNICODE) for text in texts]
                counters = [Counter(x) for x in tokens]
                row.update(other_sha256=hashlib.sha256(other['lyrics'].encode()).hexdigest(),
                           principal_words=len(tokens[0]), other_words=len(tokens[1]),
                           principal_vocabulary_covered=len(set(tokens[0]) & set(tokens[1])) / max(1, len(set(tokens[0]))),
                           principal_token_instances_covered=sum((counters[0] & counters[1]).values()) / max(1, len(tokens[0])),
                           other_length_ratio=len(tokens[1]) / max(1, len(tokens[0])),
                           other_section_label_count=len(re.findall(r'\[[^\]]+\]', texts[1])),
                           review_required=len(tokens[1]) > len(tokens[0]) * 1.35)
                variants.append({'song_id': sid, 'provider': 'genius', 'source_url': other['source_url'],
                                 'lyrics': other['lyrics'], 'lyrics_sha256': row['other_sha256'],
                                 'status': 'alternative_not_merged_into_principal'})
            comparisons.append(row)
    (PROVIDERS / 'source-variants.jsonl').write_text(''.join(json.dumps(x, ensure_ascii=False) + '\n' for x in variants))
    (PROVIDERS / 'source-discrepancy-audit.json').write_text(json.dumps(comparisons, indent=2))
    coverage = json.loads((PUBLIC / 'execution-coverage.json').read_text())
    successful = [x for x in comparisons if x['other_source_available']]
    coverage.update(cross_hosting_comparisons=len(successful), independent_transcription_verifications=0,
                    source_variant_reviews_required=[x['song_id'] for x in successful if x['review_required']],
                    minimum_principal_vocabulary_coverage=min(x['principal_vocabulary_covered'] for x in successful),
                    source_independence_note='Two hosting platforms are not treated as two independently verified transcriptions. Alternative lyrics remain private and are not silently merged.')
    (PUBLIC / 'execution-coverage.json').write_text(json.dumps(coverage, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({'source_comparisons': len(successful), 'large_variant_differences': coverage['source_variant_reviews_required'],
                      'minimum_principal_vocabulary_coverage': coverage['minimum_principal_vocabulary_coverage']}), flush=True)


def review_source_discrepancies():
    """Export a focused qualitative review without lyric quotations.

    The classifications follow private inspection of paired transcriptions;
    neither provider is treated as authoritative in the absence of audio or a
    verified booklet. This is a twelve-case purposive audit, not validation of
    every word in the full corpus.
    """
    import difflib
    audit = json.loads((PROVIDERS / 'source-discrepancy-audit.json').read_text())
    variants = {x['song_id']: x for x in map(json.loads, (PROVIDERS / 'source-variants.jsonl').read_text().splitlines())}
    # Editorial paraphrases only: never export source lyric lines here.
    judgements = {
        'Q1998T09': (['vocables', 'section_labels', 'orthographic_lineation'], 'low', False,
                      'La ampliación consiste en vocalizaciones, rótulos y diferencias de puntuación/lineación; al normalizar esas formas no aparece una nueva proposición.',
                      'No convertir la mayor longitud de la fuente alternativa en mayor desarrollo narrativo.'),
        'Q1998T10': (['vocables', 'repeated_words', 'temporal_lexical_variant'], 'medium', False,
                      'Se amplían vocalizaciones y palabras repetidas; además, una variante local cambia una referencia temporal específica por un futuro indefinido.',
                      'La persistencia del deseo puede estudiarse, pero una lectura precisa de su horizonte temporal depende de la transcripción.'),
        'Q2000T05': (['vocables', 'backing_vocal_propositions', 'local_propositional_variants'], 'medium', True,
                      'La fuente alternativa añade réplicas de acompañamiento y modifica la forma de presentar una sugerencia; no constituye simplemente otro verso principal.',
                      'Separar voz principal y contracanto antes de describir aceptación, duda o recuperación de agencia.'),
        'Q2002T02': (['radio_interstitial', 'section_labels', 'minor_transcription_variants'], 'high_context', False,
                      'La ampliación principal es una intervención de presentador en español que presenta la emisora y anuncia la siguiente canción; no prolonga la voz del tema cantado.',
                      'Mantener el intersticio fuera del análisis principal de letras e incluirlo solamente en un brazo explícito de contexto del álbum.'),
        'Q2002T04': (['vocables', 'vocalist_labels', 'local_propositional_variants'], 'medium', True,
                      'Predominan vocalizaciones y etiquetas de intérprete, pero hay una divergencia léxica local que altera cómo se formula la relación con el riesgo y la pérdida.',
                      'No presentar una interpretación fina de la apuesta o la derrota como estable sin contrastar la grabación.'),
        'Q2002T05': (['radio_interstitial', 'affective_lexical_variant', 'section_labels'], 'high', True,
                      'Una larga intervención radial explica gran parte de la extensión. En el canto también existe una diferencia léxica que cambia una valoración afectiva y la formulación de una dificultad.',
                      'El tema general puede persistir, pero la atribución de hostilidad o su intensidad requiere verificar el verso y retirar la voz del presentador.'),
        'Q2002T10': (['radio_interstitial', 'desire_lexical_variant', 'participant_variant', 'section_labels'], 'high', True,
                      'La fuente alternativa incorpora una secuencia de radio con presentadores y retórica religiosa. En la letra cambian una expresión de deseo y un sujeto individual frente a uno colectivo.',
                      'No interpretar el material radial como conversión del narrador; tratar como dependientes de la fuente las conclusiones sobre deseo y pertenencia colectiva.'),
        'Q2002T13': (['polarity_variant', 'participant_variant', 'vocalist_labels', 'orthographic_lineation'], 'high', True,
                      'La mayor longitud procede sobre todo de rótulos y disposición de versos, pero existe una discrepancia decisiva entre una referencia universal afirmativa y una ausencia negada en una frase de percepción.',
                      'Excluir esta frase de afirmaciones precisas sobre presencia, ausencia o multiplicación de voces hasta verificar audio o una transcripción autorizada; similitud de vocabulario no garantiza equivalencia proposicional.'),
        'Q2005T02': (['vocables', 'isolated_negation', 'sexual_lexical_ambiguity', 'section_labels'], 'medium', True,
                      'La ampliación se debe principalmente a vocalizaciones; aparecen negativas aisladas y una grafía alternativa cuya ambigüedad puede cambiar la interpretación sexual de una frase.',
                      'No usar una clasificación automática de sexualidad o negación como evidencia firme de cambio estilístico en este caso.'),
        'Q2007T01': (['vocables', 'section_labels', 'minor_function_word_variants'], 'low', False,
                      'La diferencia de extensión procede principalmente de sílabas cantadas y rótulos; las variantes restantes son de contracción, ortografía y palabras funcionales.',
                      'La duración textual adicional no sustenta una expansión del argumento ni un incremento de complejidad conceptual.'),
        'Q2007T05': (['backing_vocal_propositions', 'repeated_desire_motif', 'local_propositional_variant'], 'high', True,
                      'La fuente alternativa registra un contracanto repetido sobre la búsqueda de excitación. No es una vocalización vacía: aporta una postura semántica concurrente que falta en la transcripción principal.',
                      'Las conclusiones sobre deseo, control o transformación y cualquier arco de voces son sensibles a esa capa; representar el contracanto separadamente y comprobar ambas fuentes.'),
        'Q2013T04': (['vocables', 'affective_action_variant', 'collective_participant_variant', 'backing_vocal_repetition'], 'high', True,
                      'Además de vocalizaciones y duplicación de contracantos, cambia un verbo de afecto por una acción corporal y el cierre alternativo introduce una referencia colectiva junto a la individual.',
                      'No fundar en este caso una conclusión de mayor vulnerabilidad ni de paso del yo al nosotros sin resolver primero la discrepancia de transcripción.'),
    }
    reviews = []
    for entry in audit:
        if not entry.get('review_required'):
            continue
        sid = entry['song_id']
        primary = json.loads((PROVIDERS / f'{sid}-selected.json').read_text())
        alternative = variants[sid]
        classes, risk, proposition, paraphrase, implication = judgements[sid]
        # Token counts are descriptive and do not adjudicate which wording is right.
        def content_tokens(text):
            return re.findall(r"\b[^\W_]+(?:['’][^\W_]+)*\b", re.sub(r'\[[^\]]+\]', '', text).lower(), re.UNICODE)
        left, right = map(content_tokens, [primary['lyrics'], alternative['lyrics']])
        operations = difflib.SequenceMatcher(None, left, right, autojunk=False).get_opcodes()
        counts = {'tokens_deleted_from_principal': sum(j-i for tag,i,j,k,l in operations if tag in ('delete','replace')),
                  'tokens_added_by_alternative': sum(l-k for tag,i,j,k,l in operations if tag in ('insert','replace')),
                  'matched_token_instances': sum(j-i for tag,i,j,k,l in operations if tag == 'equal')}
        reviews.append({'song_id': sid, 'principal_words_without_section_labels': len(left),
                        'alternative_words_without_section_labels': len(right),
                        'principal_line_count': len(primary['lyrics'].splitlines()),
                        'alternative_line_count': len(alternative['lyrics'].splitlines()),
                        'alternative_section_label_count': entry['other_section_label_count'],
                        **counts, 'difference_classes': classes, 'claim_sensitivity': risk,
                        'potentially_meaning_bearing_cant_difference': proposition,
                        'review_paraphrase_es': paraphrase, 'analytical_implication_es': implication,
                        'correct_wording_adjudicated': False, 'principal_corpus_changed': False})
    output = {'scope': 'Twelve cases selected because the alternate transcription has >35% more tokens; other lyric differences are not exhaustively reviewed.',
              'method': 'Private comparison of line alignment, section labels, vocalizations, radio material and meaning-bearing lexical differences. Editorial interpretation, not independent audio verification.',
              'principal_corpus_changed': False, 'reviewed_tracks': len(reviews), 'lyrics_quoted': False,
              'variants_schema': {k: type(v).__name__ for k,v in next(iter(variants.values())).items()},
              'no_usable_genius_comparison': [x['song_id'] for x in audit if not x['other_source_available']],
              'reviews': reviews}
    (PUBLIC / 'source-review.json').write_text(json.dumps(output, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({'reviewed_tracks': len(reviews), 'high_sensitivity': [x['song_id'] for x in reviews if x['claim_sensitivity']=='high'],
                      'no_usable_genius_comparison': output['no_usable_genius_comparison']}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--corroborate', action='store_true')
    parser.add_argument('--audit-cached', action='store_true')
    parser.add_argument('--review-sources', action='store_true')
    args = parser.parse_args()
    PROVIDERS.mkdir(parents=True, exist_ok=True)
    albums = json.loads((PUBLIC / 'albums.json').read_text())
    jobs = [(a, t) for a in albums for t in a['tracks']]
    assert len(jobs) == 90 and len(albums) == 8
    key = dotenv_values(ROOT / '.env').get('GENIUS_API_KEY')
    if args.review_sources:
        review_source_discrepancies()
        return
    if args.audit_cached:
        audit_cached(albums, key)
        return
    selected = {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(collect_one, a, t, key, args.corroborate): t['song_id'] for a, t in jobs}
        for future in as_completed(futures):
            sid = futures[future]
            try:
                selected[sid] = future.result()
            except Exception as exc:
                selected[sid] = {'status': 'missing', 'provider': None, 'lyrics': '', 'error_type': type(exc).__name__}
            summary = export(albums, selected)
            print(json.dumps({'completed': len(selected), 'song_id': sid, 'status': selected[sid]['status'], 'provider': selected[sid].get('provider')}), flush=True)
    print(json.dumps(export(albums, selected)), flush=True)


if __name__ == '__main__':
    main()
