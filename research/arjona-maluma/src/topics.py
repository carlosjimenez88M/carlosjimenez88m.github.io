"""BERTopic over stanzas (BGE-M3, ad-libs removed) and the UMAP map. Exploratory. Writes out/topics.json, out/map.json."""
import json, sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import corpus as C, embed as E
from umap import UMAP
from hdbscan import HDBSCAN
from bertopic import BERTopic
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import adjusted_rand_score

STOP = (C.R / 'src/stopwords.txt').read_text().split()


def fit(texts, V, seed, size=25):
    m = BERTopic(language='multilingual', umap_model=UMAP(n_neighbors=15, n_components=5, min_dist=0, metric='cosine', random_state=seed), hdbscan_model=HDBSCAN(min_cluster_size=size, min_samples=5, prediction_data=False),
                 vectorizer_model=CountVectorizer(stop_words=STOP, min_df=3, token_pattern=r'[a-zñáéíóúü]{3,}'), calculate_probabilities=False)
    return m, np.array(m.fit_transform(texts, V)[0])


def main():
    S = [s for s in C.songs(True)]; V = E.stanzas('bge', True); texts, who = [], []
    for i, s in enumerate(S):
        for t in s['stanzas']: texts.append(t); who.append(i)
    keep = [k for k, i in enumerate(who) if S[i]['artist'] != 'mana']
    texts, who, V = [texts[k] for k in keep], [who[k] for k in keep], V[keep]
    seeds = [int(a) for a in sys.argv[1:]] or [7]
    runs = {s: fit(texts, V, s) for s in seeds}
    for s, (m, t) in runs.items(): print('seed', s, 'topics', len(set(t)) - 1, 'without topic', round((t == -1).mean(), 2))
    base = seeds[0]; m, t = runs[base]
    print('agreement between seeds', [round(adjusted_rand_score(t, x), 2) for s, (_, x) in runs.items() if s != base])
    out = []
    for k in sorted(set(t) - {-1}):
        I = [j for j in range(len(t)) if t[j] == k]; songs = {who[j] for j in I}
        by = Counter(S[i]['artist'] for i in songs)
        late = Counter('late' if S[i]['year'] >= 2020 else 'early' for i in songs if S[i]['artist'] == 'maluma')
        out.append(dict(topic=int(k), stanzas=len(I), songs=dict(by), maluma=dict(late), words=[w for w, _ in m.get_topic(k)][:10], ids=sorted({S[i]['id'] for i in songs})))
    (C.R / 'out/topics.json').write_text(json.dumps(out, ensure_ascii=False, indent=1))
    for o in out: print(o['topic'], o['stanzas'], o['songs'], o['maluma'], ' '.join(o['words']))
    X = UMAP(n_neighbors=15, min_dist=.1, metric='cosine', random_state=base).fit_transform(E.song_vectors('bge', True))
    (C.R / 'out/map.json').write_text(json.dumps([dict(id=s['id'], artist=s['artist'], year=s['year'], title=s['title'], x=round(float(x), 3), y=round(float(y), 3)) for s, (x, y) in zip(S, X)], ensure_ascii=False))


if __name__ == '__main__': main()
