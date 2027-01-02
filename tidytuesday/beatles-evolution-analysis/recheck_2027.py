"""Recheck of the published album claims from the saved vectors (1 January 2027). No lyrics and no model calls.

Done after the results of June 2026 were known, so it is a check and not a new test. It asks four things:
  1. do the three album measures beat shuffled labels in each of the three models (20,000 shuffles)?
  2. what is left without the reprise of "Sgt. Pepper's Lonely Hearts Club Band", a second version of the title song?
  3. does the order of the albums by internal similarity hold in the other two models?
  4. how much of the similarity between consecutive lines comes from identical consecutive lines?
It also saves the t-SNE coordinates drawn in the essay.

Needs numpy, pandas, pyarrow and scikit-learn. Run: python recheck_2027.py
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.manifold import TSNE

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs/exports"
MODELS = {"openai-3-large": "songs_openai_3large", "gemini-embedding-001": "songs_gemini_te004", "all-mpnet-base-v2": "songs_mpnet"}
SHUFFLES, K = 20_000, 5
songs = pd.read_parquet(ROOT / "data/processed/corpus_songs.parquet").reset_index(drop=True)
lines = pd.read_parquet(ROOT / "data/processed/corpus_lines.parquet").reset_index(drop=True)
albums = list(dict.fromkeys(songs.sort_values("album_order").album))
album = songs.album.map({a: i for i, a in enumerate(albums)}).to_numpy()


def unit(name):
    x = np.load(ROOT / f"data/embeddings/{name}.npy").astype(float)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def measures(vec):
    """Returns f(labels) -> silhouette, modularity, share of edges between albums, and the nearest neighbour of each song."""
    s = vec @ vec.T; n = len(s)
    off = s.copy(); np.fill_diagonal(off, -1)
    near = np.argsort(-off, axis=1)[:, :K]
    w = np.zeros((n, n))
    for i in range(n):
        w[i, near[i]] = w[near[i], i] = s[i, near[i]]
    degree, total = w.sum(1), w.sum()
    b = (w - np.outer(degree, degree) / total) / total
    linked = w > 0
    dist = 1 - s; np.fill_diagonal(dist, 0)

    def f(lab):
        one = np.eye(4)[lab]; size = one.sum(0)
        same = lab[:, None] == lab[None]
        by = dist @ one
        a = by[np.arange(n), lab] / (size[lab] - 1)
        other = by / size; other[np.arange(n), lab] = np.inf
        m = other.min(1)
        return np.array([((m - a) / np.maximum(a, m)).mean(), b[same].sum(), linked[~same].sum() / linked.sum()])
    return f, near[:, 0], int(linked.sum() // 2), s


result = {"shuffles": SHUFFLES, "models": {}, "lines": {}}
for label, file in MODELS.items():
    vec = unit(file)
    for case, keep in (("58 songs", np.ones(len(songs), bool)), ("without the reprise", ~songs.title.str.contains("Reprise").to_numpy())):
        rng = np.random.default_rng(20270101)
        f, near, edges, s = measures(vec[keep]); lab = album[keep]
        seen = f(lab); null = np.array([f(rng.permutation(lab)) for _ in range(SHUFFLES)])
        sign = np.array([1, 1, -1])
        p = ((sign * null >= sign * seen - 1e-12).sum(0) + 1) / (SHUFFLES + 1)
        row = {"edges": edges}
        for j, name in enumerate(("silhouette", "album_modularity", "cross_album_share")):
            lo, hi = np.percentile(null[:, j], [2.5, 97.5])
            row[name] = {"observed": round(seen[j], 4), "shuffled_mean": round(null[:, j].mean(), 4), "shuffled_sd": round(null[:, j].std(), 4),
                         "shuffled_95": [round(lo, 4), round(hi, 4)], "p_one_sided": round(p[j], 4)}
        row["mean_similarity_within_album"] = [round(s[np.ix_(lab == k, lab == k)][np.triu_indices((lab == k).sum(), 1)].mean(), 3) for k in range(4)]
        row["nearest_song_same_album"] = [f"{(lab[near[lab == k]] == k).sum()} of {(lab == k).sum()}" for k in range(4)]
        result["models"].setdefault(label, {})[case] = row

vec = unit("lines_openai_3large")
for name in albums:
    pairs = []
    for _, g in lines[lines.album == name].groupby("title"):
        e = vec[g.sort_values("line_num").index]; pairs += list((e[:-1] * e[1:]).sum(1))
    pairs = np.array(pairs); equal = pairs > .9999
    result["lines"][name] = {"pairs": len(pairs), "identical_pairs": int(equal.sum()), "mean": round(pairs.mean(), 3),
                             "mean_without_identical_pairs": round(pairs[~equal].mean(), 3)}
(OUT / "recheck_2027.json").write_text(json.dumps(result, indent=1, ensure_ascii=False))
xy = TSNE(n_components=2, perplexity=10, metric="cosine", init="pca", random_state=42).fit_transform(unit(MODELS["openai-3-large"]).astype("f4"))
songs[["album", "title"]].assign(x=xy[:, 0].round(3), y=xy[:, 1].round(3)).to_csv(OUT / "tsne_2027.csv", index=False)
print(json.dumps(result, indent=1))
