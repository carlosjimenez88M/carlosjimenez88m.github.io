"""Within-song trajectories across six text representations, plus PCA views.

Each lyric is split into its stanza blocks (segments.json, 513 blocks, 88 lyrics).
A block is one point in an embedding space; a song is the ordered path through
its blocks. We ask whether later albums travel *away* from where they start
(arc) or come back (loop), and whether the answer depends on the encoder.

Representations
  small, large   OpenAI text-embedding-3, 1024 d (vectors already cached)
  e5_large       intfloat/multilingual-e5-large-instruct (local, instruction)
  e5_small       intfloat/multilingual-e5-small (local)
  minilm         paraphrase-multilingual-MiniLM-L12-v2 (local)
  tfidf          TF-IDF unigrams+bigrams fitted on the 513 blocks (lexical baseline)

Usage
  python arc_trajectories.py --encode   # local encoders only, writes private npz
  python arc_trajectories.py            # analysis, writes arc-trajectories.json

No API calls. Lyrics stay in the ignored private cache; the public JSON holds
only identifiers, derived metrics and low-dimensional PCA coordinates.
"""
from pathlib import Path
import argparse
import collections
import hashlib
import itertools
import json
import os
import random

import numpy as np
from scipy.stats import mannwhitneyu, spearmanr
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
ROOT = BASE.parents[1]
PRIVATE = ROOT / '.research-cache/qotsa-evolution'
SEGMENTS = PRIVATE / 'segments.json'
MODEL_CACHE = ROOT / '.research-cache/fear-lyrics/model-cache'
MANIFEST = BASE / 'corpus-manifest.json'
ARC = HERE / 'arc-development.json'
OUT = HERE / 'arc-trajectories.json'

LOCAL = {
    'e5_large': ('intfloat/multilingual-e5-large-instruct',
                 'Instruct: Represent the situation, speaker stance and action of this song passage.\nQuery: '),
    'e5_small': ('intfloat/multilingual-e5-small', 'query: '),
    'minilm': ('sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2', ''),
}
NAMES = {'small': 'OpenAI small', 'large': 'OpenAI large', 'e5_large': 'E5 large instruct',
         'e5_small': 'E5 small', 'minilm': 'MiniLM multilingüe', 'tfidf': 'TF–IDF (léxico)',
         'small_256': 'OpenAI small · 256', 'small_512': 'OpenAI small · 512', 'small_1536': 'OpenAI small · 1536 (nativa)',
         'large_256': 'OpenAI large · 256', 'large_512': 'OpenAI large · 512', 'large_3072': 'OpenAI large · 3072 (nativa)'}
MAIN = ['small', 'large', 'e5_large', 'e5_small', 'minilm', 'tfidf']
# Dimension variants of the OpenAI models (native request on 2026-11-03 and
# Matryoshka prefixes of it). Analysed when the private npz files exist.
DIMENSIONS = {'small_256': 'small-blocks-prefix256', 'small_512': 'small-blocks-prefix512',
              'small_1536': 'small-blocks-native', 'large_256': 'large-blocks-prefix256',
              'large_512': 'large-blocks-prefix512', 'large_3072': 'large-blocks-native'}
ORDER = list(MAIN)
ERAS = {'temprana': (1998, 2002), 'media': (2005, 2007), 'tardía': (2013, 2023)}
YEARS = [1998, 2000, 2002, 2005, 2007, 2013, 2017, 2023]
SEED = 20261103
NULL_SAMPLES = 2000
PERMUTATIONS = 20000


def era(year):
    return next(k for k, (a, b) in ERAS.items() if a <= year <= b)


def segments():
    seg = json.loads(SEGMENTS.read_text())
    return sorted(seg, key=lambda s: (s['song_id'], s['index']))


def encode():
    os.environ.setdefault('HF_HUB_OFFLINE', '1')
    os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
    import torch
    from sentence_transformers import SentenceTransformer
    seg = segments()
    texts = [s['text'] for s in seg]
    ids = np.array([s['block_id'] for s in seg])
    device = 'mps' if torch.backends.mps.is_available() else 'cpu'
    for short, (model_id, prefix) in LOCAL.items():
        model = SentenceTransformer(model_id, device=device, cache_folder=str(MODEL_CACHE), local_files_only=True)
        if short == 'minilm':
            # Default window is 128 tokens; the BERT backbone accepts 512 positions.
            # Raise it so that no stanza is truncated (longest block: ~130 tokens).
            model.max_seq_length = 256
        lengths = [len(model.tokenizer.encode(prefix + t)) for t in texts]
        assert max(lengths) <= model.max_seq_length, (short, max(lengths), model.max_seq_length)
        z = model.encode([prefix + t for t in texts], batch_size=16, normalize_embeddings=True, show_progress_bar=False)
        np.savez_compressed(PRIVATE / 'analysis' / f'{short}-blocks.npz', ids=ids, vectors=np.asarray(z, float))
        print(short, z.shape, 'max tokens', max(lengths), flush=True)


def load_vectors(seg):
    ids = [s['block_id'] for s in seg]
    reps = {}
    for short, file in (('small', 'small-blocks-1024'), ('large', 'large-blocks-1024'),
                        ('e5_large', 'e5_large-blocks'), ('e5_small', 'e5_small-blocks'), ('minilm', 'minilm-blocks')):
        z = np.load(PRIVATE / 'analysis' / f'{file}.npz', allow_pickle=True)
        index = {b: i for i, b in enumerate(z['ids'])}
        reps[short] = normalize(z['vectors'][[index[b] for b in ids]])
    for short, file in DIMENSIONS.items():
        path = PRIVATE / 'analysis' / f'{file}.npz'
        if path.exists():
            z = np.load(path, allow_pickle=True)
            index = {b: i for i, b in enumerate(z['ids'])}
            reps[short] = normalize(z['vectors'][[index[b] for b in ids]])
            if short not in ORDER:
                ORDER.append(short)
    tfidf = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1).fit_transform([s['text'] for s in seg])
    reps['tfidf'] = normalize(tfidf.toarray())
    return reps


def song_metrics(V, rng):
    """V: k x d unit vectors in exposition order."""
    k = len(V)
    D = 1 - np.clip(V @ V.T, -1, 1)
    pairs = [(i, j) for i in range(k) for j in range(i + 1, k)]
    mpd = float(np.mean([D[i, j] for i, j in pairs]))
    if mpd <= 1e-9:
        return None
    out = {'blocks': k, 'mean_pair_distance': round(mpd, 5),
           'return_ratio': round(float(D[0, k - 1] / mpd), 4)}
    novelty = [float(min(D[i, j] for j in range(i))) / mpd for i in range(1, k)]
    out['novelty'] = round(float(np.mean(novelty)), 4)
    out['novelty_profile'] = [round(n, 4) for n in novelty]
    out['recurrence'] = round(float(np.mean([n < 0.5 for n in novelty])), 4)
    if k >= 3:
        def drift(order):
            lag = [abs(order.index(i) - order.index(j)) for i, j in pairs]
            return spearmanr(lag, [D[i, j] for i, j in pairs]).statistic
        base = list(range(k))
        obs = drift(base)
        if k <= 6:
            null = [drift(list(p)) for p in itertools.permutations(base)]
        else:
            null = []
            for _ in range(NULL_SAMPLES):
                p = base[:]
                rng.shuffle(p)
                null.append(drift(p))
        null = np.array([x for x in null if np.isfinite(x)])
        if np.isfinite(obs) and len(null):
            out['drift_rho'] = round(float(obs), 4)
            # mid-rank percentile of the true order among all orders
            out['drift_percentile'] = round(float((np.sum(null < obs) + 0.5 * np.sum(null == obs)) / len(null)), 4)
    return out


def stratified_perm(values, eras, strata, rng):
    def stat(e):
        a = [v for v, x in zip(values, e) if x == 'tardía']
        b = [v for v, x in zip(values, e) if x == 'temprana']
        return float(np.median(a) - np.median(b))
    obs = stat(eras)
    groups = collections.defaultdict(list)
    for i, s in enumerate(strata):
        groups[s].append(i)
    hi = lo = 0
    for _ in range(PERMUTATIONS):
        e = list(eras)
        for idx in groups.values():
            vals = [eras[i] for i in idx]
            rng.shuffle(vals)
            for i, v in zip(idx, vals):
                e[i] = v
        s = stat(e)
        hi += s >= obs - 1e-12
        lo += s <= obs + 1e-12
    return {'late_minus_early_median': round(obs, 4), 'p_greater': round((hi + 1) / (PERMUTATIONS + 1), 4),
            'p_less': round((lo + 1) / (PERMUTATIONS + 1), 4)}


def analyze():
    seg = segments()
    manifest = {t['song_id']: t for t in json.loads(MANIFEST.read_text())}
    arcdev = json.loads(ARC.read_text())
    both_arc = {s['song_id'] for s in arcdev['songs_with_arc_by_both_readers']}
    reps = load_vectors(seg)
    songs = sorted({s['song_id'] for s in seg}, key=lambda k: (manifest[k]['year'], manifest[k]['position']))
    rows_of = collections.defaultdict(list)
    for i, s in enumerate(seg):
        rows_of[s['song_id']].append(i)
    rng = random.Random(SEED)
    metrics = {}
    for short in ORDER:
        V = reps[short]
        metrics[short] = {sid: song_metrics(V[rows_of[sid]], rng) for sid in songs}

    # Strata for permutation: number of blocks (short / medium / long songs in blocks).
    kblocks = {sid: len(rows_of[sid]) for sid in songs}
    cuts = np.quantile(list(kblocks.values()), [1 / 3, 2 / 3])
    stratum = {sid: 0 if kblocks[sid] <= cuts[0] else (1 if kblocks[sid] <= cuts[1] else 2) for sid in songs}

    summary = {}
    for short in ORDER:
        res = {}
        for metric in ('return_ratio', 'drift_percentile', 'novelty', 'recurrence'):
            ids = [s for s in songs if metrics[short][s] and metric in metrics[short][s]]
            vals = [metrics[short][s][metric] for s in ids]
            eras = [era(manifest[s]['year']) for s in ids]
            per_album = {y: round(float(np.median([metrics[short][s][metric] for s in ids if manifest[s]['year'] == y])), 4)
                         for y in YEARS}
            per_era = {e: round(float(np.median([v for v, x in zip(vals, eras) if x == e])), 4) for e in ERAS}
            rep_rho = spearmanr(vals, [manifest[s]['repeat_fraction'] for s in ids]).statistic
            arc_yes = [metrics[short][s][metric] for s in ids if s in both_arc]
            arc_no = [metrics[short][s][metric] for s in ids if s not in both_arc]
            res[metric] = {'n': len(ids), 'per_album_median': per_album, 'per_era_median': per_era,
                           'era_test_within_block_terciles': stratified_perm(vals, eras, [stratum[s] for s in ids], rng),
                           'spearman_with_repeat_fraction': round(float(rep_rho), 3),
                           'median_if_both_readers_see_arc': round(float(np.median(arc_yes)), 4),
                           'median_otherwise': round(float(np.median(arc_no)), 4),
                           'mannwhitney_p_two_sided': round(float(mannwhitneyu(arc_yes, arc_no).pvalue), 4)}
        summary[short] = res

    # Novelty by position in the song (quarters of blocks 2..k), per era.
    profiles = {}
    for short in ORDER:
        cells = collections.defaultdict(list)
        for sid in songs:
            m = metrics[short][sid]
            if not m:
                continue
            prof = m['novelty_profile']
            for i, v in enumerate(prof):
                pos = (i + 1) / len(prof)  # in (0, 1]
                q = min(3, int((pos - 1e-9) * 4))
                cells[(era(manifest[sid]['year']), q)].append(v)
        profiles[short] = {e: [{'quarter': q + 1, 'median': round(float(np.median(cells[(e, q)])), 4),
                                'n_blocks': len(cells[(e, q)])} for q in range(4)] for e in ERAS}

    # Agreement between representations, song by song.
    agreement = {}
    for metric in ('return_ratio', 'drift_percentile', 'novelty'):
        mat = {}
        for a, b in itertools.combinations(ORDER, 2):
            ids = [s for s in songs if metrics[a][s] and metrics[b][s] and metric in metrics[a][s] and metric in metrics[b][s]]
            mat[f'{a}|{b}'] = round(float(spearmanr([metrics[a][s][metric] for s in ids],
                                                    [metrics[b][s][metric] for s in ids]).statistic), 3)
        agreement[metric] = mat

    # PCA views.
    pca_out = {}
    for short in ORDER:
        V = reps[short]
        # (a) catalogue PCA on all blocks; album centroids by year.
        p = PCA(n_components=10, random_state=0).fit(V)
        Z = p.transform(V)
        cent = []
        for y in YEARS:
            idx = [i for i, s in enumerate(seg) if manifest[s['song_id']]['year'] == y]
            c = Z[idx, :2].mean(axis=0)
            spread = Z[idx, :2].std(axis=0)
            cent.append({'year': y, 'pc1': round(float(c[0]), 4), 'pc2': round(float(c[1]), 4),
                         'sd1': round(float(spread[0]), 4), 'sd2': round(float(spread[1]), 4)})
        # (b) within-song PCA: block minus its song mean.
        dev = V.copy()
        for sid, idx in rows_of.items():
            dev[idx] = V[idx] - V[idx].mean(axis=0)
        q = PCA(n_components=10, random_state=0).fit(dev)
        W = q.transform(V)
        paths = {}
        for sid in songs:
            idx = rows_of[sid]
            pts = W[idx, :2] - W[idx[0], :2]
            paths[sid] = [[round(float(x), 4), round(float(y), 4)] for x, y in pts]
        # end distance from start in the plane, relative to the song's mean step in the plane
        plane = {}
        for sid in songs:
            pts = np.array(paths[sid])
            steps = np.linalg.norm(np.diff(pts, axis=0), axis=1)
            plane[sid] = round(float(np.linalg.norm(pts[-1]) / steps.mean()), 4) if steps.mean() > 0 else None
        pca_out[short] = {
            'catalogue_explained_variance': [round(float(x), 4) for x in p.explained_variance_ratio_[:5]],
            'album_centroids': cent,
            'within_song_explained_variance': [round(float(x), 4) for x in q.explained_variance_ratio_[:5]],
            'paths_from_start': paths,
            'plane_end_over_mean_step': plane,
        }
    # Full-dimension check: do album centroids grow apart with the gap in years?
    # Mantel-style permutation over the 8 album labels (8! = 40320 orders, exhaustive).
    for short in ORDER:
        V = reps[short]
        C = []
        for y in YEARS:
            idx = [i for i, s in enumerate(seg) if manifest[s['song_id']]['year'] == y]
            C.append(V[idx].mean(axis=0))
        C = normalize(np.array(C))
        Dc = 1 - C @ C.T
        iu = [(i, j) for i in range(8) for j in range(i + 1, 8)]
        gaps = [abs(YEARS[i] - YEARS[j]) for i, j in iu]
        obs = spearmanr(gaps, [Dc[i, j] for i, j in iu]).statistic
        null = []
        for perm in itertools.permutations(range(8)):
            null.append(spearmanr(gaps, [Dc[perm[i], perm[j]] for i, j in iu]).statistic)
        null = np.array(null)
        nearest = []
        for i in range(8):
            j = min((j for j in range(8) if j != i), key=lambda j: Dc[i, j])
            nearest.append({'year': YEARS[i], 'nearest': YEARS[j]})
        pca_out[short]['centroid_distance_vs_year_gap'] = {
            'spearman': round(float(obs), 3), 'p_exhaustive': round(float(np.mean(null >= obs - 1e-12)), 4),
            'nearest_album': nearest,
            'adjacent_nearest': sum(1 for k, x in enumerate(nearest) if abs(YEARS.index(x['nearest']) - k) == 1)}

    # Album-centroid path agreement: correlation of centroid PC1 with year, per encoder.
    for short in ORDER:
        c = pca_out[short]['album_centroids']
        pca_out[short]['centroid_pc1_year_spearman'] = round(float(spearmanr([x['year'] for x in c], [x['pc1'] for x in c]).statistic), 3)
        pca_out[short]['centroid_pc2_year_spearman'] = round(float(spearmanr([x['year'] for x in c], [x['pc2'] for x in c]).statistic), 3)

    result = {
        'schema': 'qotsa-arc-trajectories-v1',
        'status': 'exploratory_post_hoc',
        'inputs': {'segments_sha256': hashlib.sha256(SEGMENTS.read_bytes()).hexdigest(),
                   'blocks': len(seg), 'songs': len(songs),
                   'songs_with_two_blocks': sum(1 for s in songs if kblocks[s] == 2)},
        'representations': {k: NAMES[k] for k in ORDER},
        'main_representations': MAIN,
        'local_models': {k: {'model': v[0], 'prefix': v[1]} for k, v in LOCAL.items()},
        'definitions': {
            'distance': '1 - cosine between unit vectors of stanza blocks',
            'return_ratio': 'distance(first block, last block) / mean pairwise distance of the song; <1 ends near the start (loop), >1 ends far (arc).',
            'drift_percentile': 'Percentile of the Spearman correlation between block lag and distance, against all reorderings of the same blocks (exhaustive up to 6 blocks, 2000 random otherwise). 0.5 = order does not matter; near 1 = distance grows with lag (progressive departure).',
            'novelty': 'Mean over blocks 2..k of the distance to the nearest earlier block, divided by the mean pairwise distance.',
            'recurrence': 'Share of blocks 2..k whose nearest earlier block is closer than half the mean pairwise distance (returns to earlier material).',
            'era_test': 'Median late minus median early; era labels permuted within terciles of block count.',
            'pca': 'Catalogue PCA on all blocks; within-song PCA on block deviations from each song mean, paths translated to start at the origin. Planes are for viewing; statistics use full dimensions.'},
        'songs': {sid: {'year': manifest[sid]['year'], 'title': manifest[sid]['title'], 'blocks': kblocks[sid],
                        'both_readers_arc': sid in both_arc,
                        **{short: metrics[short][sid] for short in ORDER}} for sid in songs},
        'summary': summary,
        'novelty_by_position': profiles,
        'agreement_between_representations': agreement,
        'pca': pca_out,
    }
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=1))
    print('wrote', OUT.relative_to(BASE))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--encode', action='store_true')
    args = ap.parse_args()
    if args.encode:
        encode()
    else:
        analyze()
