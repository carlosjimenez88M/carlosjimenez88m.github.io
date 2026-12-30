"""Album-level evolution of argumentative arcs from the saved subtopic readings.

Reuses the frozen two-reader subtopic annotations (results/subtopic-readings.json):
each reader judged six subtopics per lyric and, for every present subtopic, a
``development`` (kept / attempted / reported_change / revaluation / unclear) and
a ``mechanism``. The earlier article only counted presence. This script asks
whether the *development* field changes across the eight albums and whether that
change survives controls for lyric length and line repetition.

Post-hoc and exploratory: the rubric was written after exploring the corpus and
the eras below were chosen after seeing the album series. No API calls; no
lyric text is read or exported (only manifest counts and line-ID positions).
"""
from pathlib import Path
import collections
import hashlib
import json
import math
import random

import numpy as np
import statsmodels.api as sm

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
READINGS = BASE / 'results/subtopic-readings.json'
MANIFEST = BASE / 'corpus-manifest.json'
RUBRIC = BASE / 'subtopic-rubric.json'
OUT = HERE / 'arc-development.json'

YEARS = [1998, 2000, 2002, 2005, 2007, 2013, 2017, 2023]
ALBUMS = {1998: 'Queens of the Stone Age', 2000: 'Rated R', 2002: 'Songs for the Deaf',
          2005: 'Lullabies to Paralyze', 2007: 'Era Vulgaris', 2013: '...Like Clockwork',
          2017: 'Villains', 2023: 'In Times New Roman...'}
READERS = {'openai': 'Mini', 'anthropic': 'Haiku'}
ARC = {'attempted', 'reported_change', 'revaluation'}
STRICT_ARC = {'reported_change', 'revaluation'}
ERAS = {'temprana': (1998, 2002), 'media': (2005, 2007), 'tardía': (2013, 2023)}
SUBTOPICS = ['ST01', 'ST02', 'ST03', 'ST04', 'ST05', 'ST06']
SEED = 20261103
PERMUTATIONS = 20000


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def era(year):
    for name, (lo, hi) in ERAS.items():
        if lo <= year <= hi:
            return name
    raise ValueError(year)


def load():
    manifest = {t['song_id']: t for t in json.loads(MANIFEST.read_text()) if not t['is_instrumental']}
    rows = json.loads(READINGS.read_text())['rows']
    labels = collections.defaultdict(dict)
    for row in rows:
        if row['song_id'] not in manifest or not isinstance(row['parsed'], dict):
            continue
        labels[row['song_id']][row['provider']] = {s['id']: s for s in row['parsed']['subtopics']}
    assert len(labels) == 88 and all(len(v) == 2 for v in labels.values())
    return manifest, labels


def song_arc(subtopics, kinds=ARC, status=('present',)):
    return any(s['status'] in status and s['development'] in kinds for s in subtopics.values())


def kappa(a, b):
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return (po - pe) / (1 - pe) if pe < 1 else float('nan')


def wilson(k, n, z=1.96):
    if n == 0:
        return [None, None]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 4), round(c + h, 4)]


def logit(y, X, names):
    X = sm.add_constant(np.asarray(X, float))
    try:
        fit = sm.Logit(np.asarray(y, float), X).fit(disp=0, maxiter=200)
    except Exception as error:  # perfect separation in sparse cells
        return {'n': len(y), 'not_estimable': type(error).__name__}
    ci = fit.conf_int()
    if not fit.mle_retvals.get('converged', False) or not np.all(np.isfinite(ci)) or np.abs(ci).max() > 30:
        return {'n': len(y), 'not_estimable': 'quasi_separation_or_nonconvergence'}
    out = {}
    for i, name in enumerate(['const'] + names):
        out[name] = {'coef': round(float(fit.params[i]), 4), 'odds_ratio': round(math.exp(fit.params[i]), 3),
                     'ci95_odds_ratio': [round(math.exp(ci[i][0]), 3), round(math.exp(ci[i][1]), 3)],
                     'p_wald': round(float(fit.pvalues[i]), 4)}
    return {'n': len(y), 'terms': out, 'pseudo_r2': round(float(fit.prsquared), 4)}


def stratified_permutation(flags, eras, strata, rng):
    """Late-minus-early share, shuffling era labels within length terciles."""
    def stat(e):
        early = [f for f, x in zip(flags, e) if x == 'temprana']
        late = [f for f, x in zip(flags, e) if x == 'tardía']
        return sum(late) / len(late) - sum(early) / len(early)
    observed = stat(eras)
    groups = collections.defaultdict(list)
    for i, s in enumerate(strata):
        groups[s].append(i)
    hits = 0
    for _ in range(PERMUTATIONS):
        e = list(eras)
        for idx in groups.values():
            vals = [eras[i] for i in idx]
            rng.shuffle(vals)
            for i, v in zip(idx, vals):
                e[i] = v
        if stat(e) >= observed - 1e-12:
            hits += 1
    return {'observed_late_minus_early': round(observed, 4), 'one_sided_p': round((hits + 1) / (PERMUTATIONS + 1), 4),
            'permutations': PERMUTATIONS, 'strata': 'terciles of word count'}


def main():
    manifest, labels = load()
    rubric = json.loads(RUBRIC.read_text())
    names = {s['id']: s['label_es'] for s in rubric['subtopics']}
    songs = sorted(labels, key=lambda k: (manifest[k]['year'], manifest[k]['position']))
    words = [manifest[k]['word_count'] for k in songs]
    cut = np.quantile(words, [1 / 3, 2 / 3])
    tercile = ['corta' if w <= cut[0] else ('media' if w <= cut[1] else 'larga') for w in words]

    # 1. Form of the lyric by album: length and repeated-line fraction.
    form = []
    for y in YEARS:
        ids = [k for k in songs if manifest[k]['year'] == y]
        w = [manifest[k]['word_count'] for k in ids]
        r = [manifest[k]['repeat_fraction'] for k in ids]
        form.append({'year': y, 'album': ALBUMS[y], 'n': len(ids), 'median_words': float(np.median(w)),
                     'median_repeat_fraction': round(float(np.median(r)), 4),
                     'mean_repeat_fraction': round(float(np.mean(r)), 4),
                     'repeat_fraction_by_song': [round(x, 4) for x in r]})

    # 2. Songs with at least one arc (non-kept development), by album and reader.
    flags = {p: [song_arc(labels[k][p]) for k in songs] for p in READERS}
    strict = {p: [song_arc(labels[k][p], STRICT_ARC) for k in songs] for p in READERS}
    amb = {p: [song_arc(labels[k][p], status=('present', 'ambiguous')) for k in songs] for p in READERS}
    by_album = []
    for y in YEARS:
        idx = [i for i, k in enumerate(songs) if manifest[k]['year'] == y]
        n = len(idx)
        entry = {'year': y, 'album': ALBUMS[y], 'n': n}
        for p, name in READERS.items():
            k = sum(flags[p][i] for i in idx)
            present = [s for i in idx for s in labels[songs[i]][p].values() if s['status'] == 'present']
            moved = [s for s in present if s['development'] in ARC]
            entry[name] = {'songs_with_arc': k, 'share': round(k / n, 4), 'wilson95': wilson(k, n),
                           'strict_songs': sum(strict[p][i] for i in idx),
                           'with_ambiguous_songs': sum(amb[p][i] for i in idx),
                           'present_labels': len(present), 'labels_with_arc': len(moved),
                           'label_share': round(len(moved) / len(present), 4) if present else None,
                           'development_counts': dict(collections.Counter(s['development'] for s in present))}
        entry['both'] = sum(flags['openai'][i] and flags['anthropic'][i] for i in idx)
        entry['either'] = sum(flags['openai'][i] or flags['anthropic'][i] for i in idx)
        by_album.append(entry)

    # 3. Within length strata, per era.
    strata = collections.defaultdict(lambda: collections.defaultdict(lambda: [0, 0]))
    for i, k in enumerate(songs):
        e = era(manifest[k]['year'])
        for p, name in READERS.items():
            cell = strata[name][f'{e} · {tercile[i]}']
            cell[0] += flags[p][i]
            cell[1] += 1
    strata = {r: {c: {'arc': v[0], 'n': v[1]} for c, v in sorted(d.items())} for r, d in strata.items()}

    # 4. Logistic models: era / year, controlling log(words) and repetition.
    eras = [era(manifest[k]['year']) for k in songs]
    logw = [math.log(w) for w in words]
    rep = [manifest[k]['repeat_fraction'] for k in songs]
    decade = [(manifest[k]['year'] - 1998) / 10 for k in songs]
    models = {}
    rng = random.Random(SEED)
    for p, name in READERS.items():
        y = [int(f) for f in flags[p]]
        models[name] = {
            'year_only': logit(y, [[d] for d in decade], ['decade']),
            'year_length_repetition': logit(y, list(zip(decade, logw, rep)), ['decade', 'log_words', 'repeat_fraction']),
            'era_length_repetition': logit(y, [[e == 'media', e == 'tardía', lw, r] for e, lw, r in zip(eras, logw, rep)],
                                           ['era_media', 'era_tardia', 'log_words', 'repeat_fraction']),
            'permutation_within_length_terciles': stratified_permutation(y, eras, tercile, rng),
        }
    both = [int(a and b) for a, b in zip(flags['openai'], flags['anthropic'])]
    models['Ambos'] = {'year_length_repetition': logit(both, list(zip(decade, logw, rep)),
                                                       ['decade', 'log_words', 'repeat_fraction']),
                       'permutation_within_length_terciles': stratified_permutation(both, eras, tercile, rng)}

    # 5. Repetition and arc: songs above/below the median repeated fraction.
    med_rep = float(np.median(rep))
    repetition = {}
    for p, name in READERS.items():
        hi = [f for f, r in zip(flags[p], rep) if r > med_rep]
        lo = [f for f, r in zip(flags[p], rep) if r <= med_rep]
        repetition[name] = {'high_repetition': [sum(hi), len(hi)], 'low_repetition': [sum(lo), len(lo)]}

    # 6. Agreement.
    agreement = {'song_arc_kappa': round(kappa(flags['openai'], flags['anthropic']), 3),
                 'subtopic_presence_kappa': {}}
    for st in SUBTOPICS:
        a = [labels[k]['openai'][st]['status'] == 'present' for k in songs]
        b = [labels[k]['anthropic'][st]['status'] == 'present' for k in songs]
        agreement['subtopic_presence_kappa'][st] = round(kappa(a, b), 3)
    pairs = collections.Counter()
    for k in songs:
        for st in SUBTOPICS:
            a, b = labels[k]['openai'][st], labels[k]['anthropic'][st]
            if a['status'] == b['status'] == 'present':
                pairs[(a['development'], b['development'])] += 1
    agreement['development_when_both_present'] = {
        'pairs': sum(pairs.values()), 'same_development': sum(v for (x, y), v in pairs.items() if x == y),
        'both_arc': sum(v for (x, y), v in pairs.items() if x in ARC and y in ARC),
        'both_kept': pairs[('kept', 'kept')]}

    # 7. Mechanisms by era, per reader (present labels only).
    mechanisms = {}
    for st in SUBTOPICS:
        mechanisms[st] = {'label_es': names[st]}
        for p, name in READERS.items():
            table = {}
            for e in ERAS:
                c = collections.Counter(labels[k][p][st]['mechanism'] for k in songs
                                        if era(manifest[k]['year']) == e and labels[k][p][st]['status'] == 'present')
                table[e] = dict(c.most_common())
            mechanisms[st][name] = table

    # 8. Length-adjusted presence for the two catalogue contrasts in the article.
    presence = {}
    for st in ('ST02', 'ST04', 'ST03'):
        presence[st] = {'label_es': names[st]}
        for p, name in READERS.items():
            y = [int(labels[k][p][st]['status'] == 'present') for k in songs]
            presence[st][name] = {'era_length_repetition': logit(
                y, [[e == 'media', e == 'tardía', lw, r] for e, lw, r in zip(eras, logw, rep)],
                ['era_media', 'era_tardia', 'log_words', 'repeat_fraction'])}
        for p, name in READERS.items():
            y = [int(labels[k][p][st]['status'] == 'present') for k in songs]
            presence[st][name]['permutation_within_length_terciles'] = stratified_permutation(y, eras, tercile, rng)
    # Credibility: debut + Rated R vs the rest, adjusted.
    for p, name in READERS.items():
        y = [int(labels[k][p]['ST04']['status'] == 'present') for k in songs]
        after = [manifest[k]['year'] >= 2002 for k in songs]
        presence['ST04'][name]['from_2002_length_repetition'] = logit(
            y, list(zip(after, logw, rep)), ['from_2002', 'log_words', 'repeat_fraction'])

    # 9. Songs where both readers see an arc (titles only, no lyrics).
    agreed = []
    for k in songs:
        a, b = labels[k]['openai'], labels[k]['anthropic']
        if not (song_arc(a) and song_arc(b)):
            continue
        agreed.append({'song_id': k, 'title': manifest[k]['title'], 'year': manifest[k]['year'],
                       'Mini': {st: s['development'] for st, s in a.items() if s['status'] == 'present' and s['development'] in ARC},
                       'Haiku': {st: s['development'] for st, s in b.items() if s['status'] == 'present' and s['development'] in ARC}})

    # 10. Cross-check with the catalogue's first rubric (arc_labels and external_outcome).
    # annotation-rubric.json says it was fixed before the readings. Git can't confirm it:
    # rubric and readings entered in the same commit.
    first = collections.defaultdict(dict)
    for row in json.loads((BASE / 'results/readings.json').read_text())['rows']:
        if row['song_id'] in manifest and isinstance(row['parsed'], dict):
            first[row['song_id']][row['provider']] = row['parsed']
    moving = {'qualification', 'refusal_or_countervoice', 'revaluation', 'reported_transition'}
    first_rubric = {}
    for p, name in READERS.items():
        table = {}
        for e in ERAS:
            ids = [k for k in songs if era(manifest[k]['year']) == e]
            table[e] = {'n': len(ids),
                        'moving_arc_label': sum(bool(set(first[k][p]['arc_labels']) & moving) for k in ids),
                        'only_reaffirmation_or_juxtaposition': sum(set(first[k][p]['arc_labels']) <= {'reaffirmation', 'juxtaposition'} for k in ids),
                        'desired_or_promised_change': sum(first[k][p].get('external_outcome') == 'desired_or_promised_change' for k in ids)}
        y = [int(bool(set(first[k][p]['arc_labels']) & moving)) for k in songs]
        table['permutation_within_length_terciles'] = stratified_permutation(y, eras, tercile, rng)
        y2 = [int(first[k][p].get('external_outcome') == 'desired_or_promised_change') for k in songs]
        table['promised_change_permutation'] = stratified_permutation(y2, eras, tercile, rng)
        first_rubric[name] = table

    result = {
        'schema': 'qotsa-arc-development-v1',
        'status': 'exploratory_post_hoc',
        'inputs': {'readings': str(READINGS.relative_to(BASE)), 'readings_sha256': sha(READINGS),
                   'manifest': str(MANIFEST.relative_to(BASE)), 'manifest_sha256': sha(MANIFEST),
                   'rubric_sha256': sha(RUBRIC)},
        'definitions': {
            'arc_song': 'At least one subtopic marked present with development attempted, reported_change or revaluation.',
            'strict_arc_song': 'Same, restricted to reported_change or revaluation.',
            'eras': {k: list(v) for k, v in ERAS.items()},
            'eras_note': 'Chosen after viewing the album series; match common band periodization but are not pre-registered.',
            'readers': {'Mini': 'gpt-5.4-mini', 'Haiku': 'claude-haiku-4-5-20251001'},
            'repeat_fraction': 'Manifest field: share of sung lines that repeat another line in the same lyric.'},
        'form_by_album': form,
        'arc_by_album': by_album,
        'arc_within_length_terciles': strata,
        'models': models,
        'repetition_split': {'median_repeat_fraction': round(med_rep, 4), **repetition},
        'agreement': agreement,
        'mechanisms_by_era': mechanisms,
        'adjusted_presence': presence,
        'songs_with_arc_by_both_readers': agreed,
        'first_rubric_check': first_rubric,
    }
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=1))
    print('wrote', OUT.relative_to(BASE))


if __name__ == '__main__':
    main()
