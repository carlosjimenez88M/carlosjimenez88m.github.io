#!/usr/bin/env python3
"""Catalogue-level representation and topic analysis; never exports lyric text.

Input is a private JSON describing cached vectors and a private lyric corpus.
The public products are coordinates, metrics, IDs and at most eight individual
topic words.  Every song has unit weight; release year is not an input to the
embedding, UMAP, clusterer or topic vocabulary.  No inference API is called.
"""
from __future__ import annotations

import os
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_name] = "1"

import argparse
import hashlib
import itertools
import json
import math
import re
import time
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from scipy.spatial.distance import jensenshannon
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.manifold import trustworthiness
from sklearn.metrics import adjusted_rand_score, silhouette_score

# Work around the execution host's dense ``@`` kernel warning/overflow path in
# sklearn.pairwise without changing packages or suppressing numerical errors.
# Dense products use explicit sums; sparse products retain scipy's sparse dot.
from scipy import sparse
import sklearn.metrics.pairwise as _pairwise
import sklearn.utils.extmath as _extmath
_original_safe_sparse_dot = _extmath.safe_sparse_dot


def checked_sparse_dot(a, b, dense_output=False):
    if sparse.issparse(a):
        result = a.dot(b)
    elif sparse.issparse(b):
        result = b.T.dot(np.asarray(a).T).T
    elif a.ndim == b.ndim == 2:
        result = np.einsum("ik,kj->ij", a, b, optimize=False)
    elif a.ndim == 2 and b.ndim == 1:
        result = np.einsum("ij,j->i", a, b, optimize=False)
    elif a.ndim == 1 and b.ndim == 2:
        result = np.einsum("i,ij->j", a, b, optimize=False)
    elif a.ndim == b.ndim == 1:
        result = np.einsum("i,i->", a, b, optimize=False)
    else:
        result = _original_safe_sparse_dot(a, b, dense_output=dense_output)
    values = result.data if sparse.issparse(result) else np.asarray(result)
    if not np.all(np.isfinite(values)):
        raise ValueError("Non-finite checked matrix product")
    return result.toarray() if dense_output and sparse.issparse(result) else result


_extmath.safe_sparse_dot = checked_sparse_dot
_pairwise.safe_sparse_dot = checked_sparse_dot

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
PRIVATE = ROOT / ".research-cache/qotsa-evolution/analysis"
RESULTS = HERE / "results"
SEEDS = [17, 42, 73]
MIN_CLUSTERS = [4, 6, 8]


def scalar(x):
    return float(x) if x is not None and np.isfinite(x) else None


def safe_array(x, decimals=8):
    a = np.asarray(x)
    if not np.all(np.isfinite(a)):
        raise ValueError("Non-finite numerical result; no partial report exported")
    return np.round(a, decimals).tolist()


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def normed(a):
    a = np.asarray(a, dtype=np.float64)
    if a.ndim != 2 or not np.isfinite(a).all():
        raise ValueError("Expected a finite 2D vector matrix")
    norms = np.sqrt(np.einsum("ij,ij->i", a, a))
    if np.any(norms <= 1e-12):
        raise ValueError("Zero vector: do not silently assign it a position")
    return a / norms[:, None]


def similarities(a, b=None):
    if b is None:
        b = a
    return np.clip(np.einsum("ik,jk->ij", a, b), -1.0, 1.0)


def correlation(a, b):
    a, b = np.asarray(a), np.asarray(b)
    if len(a) < 3 or np.ptp(a) < 1e-12 or np.ptp(b) < 1e-12:
        return None
    return scalar(spearmanr(a, b).statistic)


def neighbors_from_similarity(sim, k):
    tmp = sim.copy()
    np.fill_diagonal(tmp, -np.inf)
    return np.argsort(-tmp, axis=1, kind="stable")[:, :k]


def original_trustworthiness(x, z, k):
    """Standard trustworthiness formula with explicit original-space ranks.

    Avoid cosine_similarity's BLAS matmul on this machine. Self is excluded;
    exact ties are resolved stably by catalogue order in both spaces.
    """
    n = len(x)
    sim = similarities(x)
    np.fill_diagonal(sim, np.inf)
    ordering = np.argsort(-sim, axis=1, kind="stable")
    ranks = np.empty((n,n), dtype=int)
    for i in range(n):
        ranks[i, ordering[i]] = np.arange(n)
    squared = np.maximum(0, np.einsum("ik,ik->i", z,z)[:,None] + np.einsum("ik,ik->i", z,z)[None,:]
                         - 2*np.einsum("ik,jk->ij", z,z))
    np.fill_diagonal(squared, np.inf)
    projected = np.argsort(squared, axis=1, kind="stable")[:, :k]
    penalty = sum(np.maximum(ranks[i, projected[i]] - k, 0).sum() for i in range(n))
    return float(1 - 2*penalty/(n*k*(2*n - 3*k - 1)))


def cka(a, b):
    # Centered Gram CKA; unlike feature-space products this stays N x N even
    # for 3072-dimensional vectors. Biased finite-sample estimator, labelled.
    ga, gb = similarities(a), similarities(b)
    ga = ga - ga.mean(0)[None, :] - ga.mean(1)[:, None] + ga.mean()
    gb = gb - gb.mean(0)[None, :] - gb.mean(1)[:, None] + gb.mean()
    denom = math.sqrt(float(np.sum(ga * ga) * np.sum(gb * gb)))
    return scalar(np.sum(ga * gb) / denom) if denom > 0 else None


def strip_text(text, unique=False):
    lines, seen = [], set()
    for raw in text.splitlines():
        line = raw.strip()
        if not line or re.fullmatch(r"\[[^\]]+\]", line):
            continue
        key = re.sub(r"\W+", " ", line.casefold()).strip()
        if not unique or key not in seen:
            lines.append(line)
        seen.add(key)
    return "\n".join(lines)


def load_inputs(path):
    cfg = json.loads(path.read_text())
    corpus = [json.loads(line) for line in Path(cfg["corpus_path"]).read_text().splitlines() if line.strip()]
    docs_by_id = {r["song_id"]: r for r in corpus}
    songs = json.loads(Path(cfg["songs_path"]).read_text())
    if isinstance(songs, dict):
        songs = songs.get("songs", songs.get("data"))
    if not isinstance(songs, list):
        raise ValueError("songs_path must resolve to a song list")
    song_by_id = {r["song_id"]: r for r in songs}
    models = []
    for entry in cfg["models"]:
        dat = np.load(entry["npz_path"], allow_pickle=False)
        ids = [str(x) for x in dat["ids"]]
        if len(set(ids)) != len(ids):
            raise ValueError("Duplicate song IDs in vectors")
        vec = normed(dat["vectors"])
        if len(ids) != len(vec):
            raise ValueError("Vector and ID count mismatch")
        for sid in ids:
            if sid not in docs_by_id or sid not in song_by_id:
                raise ValueError("Vector song missing from source tables")
        key = entry.get("key") or f'{entry["id"]}__{entry.get("view", "full")}__{vec.shape[1]}'
        models.append({**entry, "key": key, "dimensions": vec.shape[1], "ids": ids, "vectors": vec})
    if len({m["key"] for m in models}) != len(models):
        raise ValueError("Model keys must be unique")
    ids = models[0]["ids"]
    if any(set(m["ids"]) != set(ids) for m in models):
        raise ValueError("All representations must cover the same songs")
    for m in models:
        order = [m["ids"].index(sid) for sid in ids]
        m["vectors"] = m["vectors"][order]
        m["ids"] = ids
    songs = [song_by_id[sid] for sid in ids]
    docs = [strip_text(docs_by_id[sid]["lyrics"]) for sid in ids]
    if not all(docs):
        raise ValueError("An analysed song has no usable lyric text")
    return cfg, models, songs, docs


def lexical_models(docs, ids, existing):
    """Fit both stopword settings on identical texts, with no dates or titles."""
    result = []
    for sw in (None, "english"):
        name = "tfidf_lsa_no_stopwords" if sw is None else "tfidf_lsa_english_stopwords"
        if any(m.get("id") == name for m in existing):
            continue
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1, max_df=0.98, sublinear_tf=True,
                              strip_accents="unicode", stop_words=sw)
        tf = vec.fit_transform(docs)
        k = min(64, tf.shape[0] - 1, tf.shape[1] - 1)
        # Full thin SVD is inexpensive for N=88 and avoids a platform-specific
        # BLAS matmul failure in sklearn's randomized range finder. Verify the
        # scores rather than suppressing its overflow/invalid warnings.
        dense = tf.toarray()
        u, singular, _ = np.linalg.svd(dense, full_matrices=False)
        scores = u[:, :k] * singular[:k]
        matrix = normed(scores)
        explained = np.var(scores, axis=0).sum() / np.var(dense, axis=0).sum()
        p = PRIVATE / f"{name}.npz"
        np.savez_compressed(p, ids=np.asarray(ids), vectors=matrix)
        result.append({"key": name, "id": name, "short": name, "view": "full",
                       "dimensions": k, "ids": ids, "vectors": matrix,
                       "family": "lexical_baseline", "fitted_without_year": True,
                       "min_df": 1, "svd_method": "deterministic full thin SVD, first64 components",
                       "lsa_explained_variance": scalar(explained),
                       "vocabulary_size": len(vec.vocabulary_), "stop_words": sw})
    return result


def album_order(songs):
    manifest_path = HERE / "albums.json"
    album_titles = {a["id"]: a["title"] for a in json.loads(manifest_path.read_text())} if manifest_path.exists() else {}
    by_id = {}
    for s in songs:
        aid = s["album_id"]
        if aid not in by_id:
            by_id[aid] = {"album_id": aid, "year": int(s["year"]), "album": s.get("album", s.get("album_title", album_titles.get(aid, aid)))}
    return sorted(by_id.values(), key=lambda a: (a["year"], a["album_id"]))


def album_geometry(x, sim, songs, albums, pc):
    rng = np.random.default_rng(20261026)
    groups = [np.asarray([i for i, s in enumerate(songs) if s["album_id"] == a["album_id"]]) for a in albums]
    means = np.vstack([x[g].mean(0) for g in groups])
    centers = normed(means)
    centroid_dist = 1 - similarities(centers)
    mean_dist = np.asarray([[(1 - sim[np.ix_(a, b)]).mean() for b in groups] for a in groups])
    euclidean = np.sqrt(np.maximum(0, 2 * (1 - sim)))
    energy = np.asarray([[2 * euclidean[np.ix_(a, b)].mean() - euclidean[np.ix_(a, a)].mean() - euclidean[np.ix_(b, b)].mean()
                          for b in groups] for a in groups])
    stats = []
    for ai, group in enumerate(groups):
        sub = 1 - sim[np.ix_(group, group)]
        upper = sub[np.triu_indices(len(group), 1)]
        radii = 1 - similarities(x[group], centers[ai:ai+1]).ravel()
        boot = []
        for _ in range(500):
            sampled = rng.choice(group, len(group), replace=True)
            c = normed(x[sampled].mean(0, keepdims=True))
            boot.append(float((1 - similarities(x[sampled], c)).mean()))
        wc = [songs[i].get("word_count", 0) for i in group]
        rr = [songs[i].get("repetition_ratio", 0) for i in group]
        centered = x[group] - means[ai]
        singular_values = np.linalg.svd(centered, compute_uv=False)
        eigenvalues = singular_values[:max(len(group)-1, 0)]**2 / max(len(group)-1, 1)
        spectrum = eigenvalues / eigenvalues.sum() if eigenvalues.sum() else eigenvalues
        effective_rank = np.exp(-np.sum(spectrum[spectrum > 0] * np.log(spectrum[spectrum > 0])))
        stats.append({"album_id": albums[ai]["album_id"], "n": len(group),
                      "mean_pairwise_cosine_distance": scalar(upper.mean()) if len(upper) else None,
                      "mean_cosine_to_centroid": scalar(radii.mean()),
                      "individual_cosine_to_centroid": safe_array(radii),
                      "song_ids": [songs[i]["song_id"] for i in group],
                      "mean_resultant_length": scalar(np.linalg.norm(means[ai])),
                      "original_space_covariance_trace_sample": scalar(eigenvalues.sum()),
                      "original_space_covariance_eigenvalues_nonzero": safe_array(eigenvalues),
                      "original_space_covariance_effective_rank": scalar(effective_rank),
                      "covariance_rank_ceiling": len(group)-1,
                      "composition_bootstrap_mean_radius_p025_p975": safe_array(np.percentile(boot, [2.5, 97.5])),
                      "pca_centroid": safe_array(pc[group].mean(0)),
                      "mean_word_count": scalar(np.mean(wc)), "mean_repetition_ratio": scalar(np.mean(rr))})
    gaps = np.abs(np.asarray([a["year"] for a in albums])[:, None] - np.asarray([a["year"] for a in albums])[None, :])
    rankgap = np.abs(np.arange(len(albums))[:, None] - np.arange(len(albums))[None, :])
    tri = np.triu_indices(len(albums), 1)
    gapcorr = correlation(gaps[tri], centroid_dist[tri])
    loa = []
    for j, a in enumerate(albums):
        keep = [k for k in range(len(albums)) if k != j]
        idx = np.triu_indices(len(keep), 1)
        subdist = centroid_dist[np.ix_(keep, keep)][idx]
        subgap = gaps[np.ix_(keep, keep)][idx]
        loa.append({"omitted_album": a["album_id"], "year_gap_distance_spearman": correlation(subgap, subdist)})
    adjacent = []
    for j in range(1, len(albums)):
        earlier = list(range(j))
        nearest = min(earlier, key=lambda k: centroid_dist[j, k])
        adjacent.append({"album_id": albums[j]["album_id"], "previous_album": albums[j - 1]["album_id"],
                         "year_gap": int(gaps[j, j-1]), "cosine_distance": scalar(centroid_dist[j, j-1]),
                         "nearest_earlier_album": albums[nearest]["album_id"],
                         "nearest_earlier_distance": scalar(centroid_dist[j, nearest]),
                         "nearest_is_previous": nearest == j - 1})
    dispersion = np.asarray([s["mean_pairwise_cosine_distance"] for s in stats])
    years = np.asarray([a["year"] for a in albums])
    lengths = np.asarray([s["mean_word_count"] for s in stats])
    repetitions = np.asarray([s["mean_repetition_ratio"] for s in stats])
    covidentity = max(abs(s["original_space_covariance_trace_sample"] - s["mean_pairwise_cosine_distance"]) for s in stats)
    if covidentity > 1e-8:
        raise ValueError("Unit-vector covariance/mean-distance identity failed")
    return {"album_ids": [a["album_id"] for a in albums], "statistics": stats,
            "cosine_distance_matrix": safe_array(centroid_dist),
            "mean_between_song_cosine_distance_matrix": safe_array(mean_dist),
            "energy_distance_unit_sphere_matrix": safe_array(np.maximum(energy, 0)),
            "temporal": {"year_gap_distance_spearman": gapcorr,
                         "album_rank_gap_distance_spearman": correlation(rankgap[tri], centroid_dist[tri]),
                         "dispersion_year_spearman": correlation(years, dispersion),
                         "dispersion_mean_length_spearman": correlation(lengths, dispersion),
                         "dispersion_mean_repetition_spearman": correlation(repetitions, dispersion),
                         "year_mean_length_spearman": correlation(years, lengths),
                         "year_mean_repetition_spearman": correlation(years, repetitions),
                         "dispersion_leave_one_album_out": [{"omitted_album": a["album_id"], "year_dispersion_spearman": correlation(np.delete(years,j), np.delete(dispersion,j))} for j,a in enumerate(albums)],
                         "leave_one_album_out": loa, "adjacent": adjacent,
                         "interpretation": "Descriptive pairwise association. Album pairs are not independent; no p value or causal claim."},
            "bootstrap_interpretation": "500 within-album resamples of songs: sensitivity to catalogue composition, not census sampling uncertainty.",
            "covariance_identity": "For L2-normalized song vectors, sample covariance trace equals mean pairwise cosine distance. These are one quantity, not independent evidence.",
            "covariance_identity_max_absolute_error": scalar(covidentity)}


def umap_projection(x, key, fast=False):
    from umap import UMAP
    digest = hashlib.sha256(x.tobytes() + ("analysis-3"+str(fast)).encode()).hexdigest()[:16]
    path = PRIVATE / f"umap-{hashlib.sha256(key.encode()).hexdigest()[:12]}-{digest}.json"
    if path.exists():
        return json.loads(path.read_text())
    rows, principal = [], None
    for seed in ([42] if fast else SEEDS):
        for nn in ([20] if fast else [10, 20, 40]):
            reducer = UMAP(n_components=2, n_neighbors=min(nn, len(x)-1), min_dist=0.1,
                           metric="cosine", random_state=seed, n_jobs=1, low_memory=True)
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=UserWarning)
                z = reducer.fit_transform(x)
            report = {"seed": seed, "n_neighbors": nn, "min_dist": 0.1,
                      "trustworthiness_cosine_k5": scalar(original_trustworthiness(x, z, 5)),
                      "trustworthiness_cosine_k10": scalar(original_trustworthiness(x, z, 10))}
            # Quantify neighbourhood preservation directly; trustworthiness does
            # not punish all forms of lost original neighbours in the same way.
            orig = neighbors_from_similarity(similarities(x), 10)
            zsim = -np.sqrt(np.maximum(0, np.einsum("ik,ik->i", z, z)[:, None]
                           + np.einsum("ik,ik->i", z, z)[None, :] - 2*np.einsum("ik,jk->ij", z, z)))
            projected = neighbors_from_similarity(zsim, 10)
            report["knn10_original_projection_overlap"] = scalar(np.mean([len(set(a) & set(b))/10 for a,b in zip(orig, projected)]))
            rows.append(report)
            if seed == 42 and nn == 20:
                principal = {**report, "coords": safe_array(z)}
    if principal is None:
        raise RuntimeError("The prescribed principal UMAP configuration was not run")
    result = {**principal, "sensitivity": rows,
              "reduced_sensitivity_grid": fast,
              "fit": "One global fit per configuration on all songs. Cross-model coordinate axes are not comparable.",
              "inference_from_projected_distance": False}
    write_json(path, result)
    return result


def model_geometry(m, songs, albums, fast=False):
    x = m["vectors"]
    sim = similarities(x)
    pca = PCA(n_components=min(20, len(x)-1, x.shape[1]), svd_solver="full")
    pc = pca.fit_transform(x)
    nei = neighbors_from_similarity(sim, min(10, len(x)-1))
    lens = np.asarray([s.get("word_count", 0) for s in songs])
    repeats = np.asarray([s.get("repetition_ratio", 0) for s in songs])
    angles = 1 - sim
    tri = np.triu_indices(len(x), 1)
    result = {k: m[k] for k in ("key", "id", "short", "view", "dimensions") if k in m}
    for k in ("family", "stop_words", "lsa_explained_variance", "vocabulary_size", "native", "pooling", "dimension_method", "source_alternative_replaced_n"):
        if k in m:
            result[k] = m[k]
    album_labels = np.asarray([s["album_id"] for s in songs])
    n_by_album = Counter(album_labels)
    same_album = {str(k): scalar(np.mean([np.mean(album_labels[nei[i,:k]] == album_labels[i])
                                          for i in range(len(songs))])) for k in (5, 10)}
    chance = scalar(np.mean([(n_by_album[a]-1)/(len(songs)-1) for a in album_labels]))
    result.update({"n": len(x), "normalization": "L2 per song before all reported geometry", "pca": {
                       "coords": safe_array(pc[:, :3]), "explained_variance_ratio": safe_array(pca.explained_variance_ratio_),
                       "first3_explained_variance": scalar(pca.explained_variance_ratio_[:3].sum()),
                       "cumulative_explained_variance": safe_array(np.cumsum(pca.explained_variance_ratio_)),
                       "pc_length_spearman": [correlation(pc[:,i], lens) for i in range(3)],
                       "pc_repetition_spearman": [correlation(pc[:,i], repeats) for i in range(3)]},
                   "umap": umap_projection(x, m["key"], fast or not (m["dimensions"] == 1024 and m.get("view", "full") in ("full", "full_ordered"))),
                   "albums": album_geometry(x, sim, songs, albums, pc[:, :3]),
                   "neighbors": [{"song_id": s["song_id"], "neighbors": [{"song_id": songs[j]["song_id"], "cosine": scalar(sim[i,j])} for j in nei[i]]} for i,s in enumerate(songs)],
                   "song_similarity_matrix": safe_array(sim),
                   "neighbor_album_assortativity": {"observed_fraction": same_album,
                                                      "size_matched_random_neighbor_expectation": chance,
                                                      "interpretation": "Descriptive within-release association; album vocabulary, voice and production-era selection are alternative explanations."},
                   "length_pair_difference_distance_spearman": correlation(np.abs(lens[:,None]-lens[None,:])[tri], angles[tri]),
                   "repetition_pair_difference_distance_spearman": correlation(np.abs(repeats[:,None]-repeats[None,:])[tri], angles[tri])})
    return result


def cross_models(models, songs):
    tri = np.triu_indices(len(songs), 1)
    result = []
    for a, b in itertools.combinations(models, 2):
        sa, sb = similarities(a["vectors"]), similarities(b["vectors"])
        row = {"model_a": a["key"], "model_b": b["key"], "rsa_spearman": correlation(sa[tri], sb[tri]),
               "linear_cka_biased": cka(a["vectors"], b["vectors"]), "knn_overlap": {}}
        if a["id"] == b["id"] and a["dimensions"] == b["dimensions"]:
            paired = np.einsum("ij,ij->i", a["vectors"], b["vectors"])
            row["paired_same_encoder_song_cosines"] = {
                "mean": scalar(paired.mean()), "minimum": scalar(paired.min()),
                "per_song": safe_array(paired),
                "lowest_ids": [songs[i]["song_id"] for i in np.argsort(paired)[:8]],
                "interpretation": "Matched-item text-view sensitivity in the same encoder coordinates. Not computed across encoders or unequal dimensions."}
        for k in (5, 10):
            na, nb = neighbors_from_similarity(sa, k), neighbors_from_similarity(sb, k)
            overlap = [len(set(i)&set(j))/k for i,j in zip(na, nb)]
            row["knn_overlap"][str(k)] = {"mean": scalar(np.mean(overlap)), "per_song": safe_array(overlap)}
        result.append(row)
    return result


def topic_words_for_labels(labels, docs, maximum=8):
    vectorizer = CountVectorizer(stop_words="english", ngram_range=(1,1), min_df=1,
                                 token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z'-]+\b")
    dt = vectorizer.fit_transform(docs)
    terms = vectorizer.get_feature_names_out()
    labelset = sorted(set(int(t) for t in labels))
    frequencies = np.vstack([np.asarray(dt[np.asarray(labels) == t].sum(0)).ravel() for t in labelset])
    tf = frequencies / np.maximum(frequencies.sum(1, keepdims=True), 1)
    # c-TF-IDF style weights are only a descriptor; not a probabilistic topic.
    idf = np.log(1 + frequencies.sum(1).mean() / np.maximum(frequencies.sum(0), 1))
    weights = tf * idf
    return {t: [str(terms[j]) for j in np.argsort(-weights[i])[:maximum] if weights[i,j] > 0]
            for i,t in enumerate(labelset)}


def label_summary(labels, songs, albums, words, x=None):
    result = []
    for label in sorted(set(int(v) for v in labels)):
        idx = np.where(np.asarray(labels) == label)[0]
        if x is not None and label != -1:
            center = normed(x[idx].mean(0, keepdims=True))
            ranking = np.argsort(-similarities(x[idx], center).ravel())
            examples = [songs[idx[j]]["song_id"] for j in ranking[:5]]
        else:
            examples = [songs[j]["song_id"] for j in idx[:5]]
        counts = Counter(songs[i]["album_id"] for i in idx)
        result.append({"topic": label, "n": len(idx), "words": words.get(label, []),
                       "song_ids": [songs[j]["song_id"] for j in idx], "representative_song_ids": examples,
                       "by_album": [{"album_id": a["album_id"], "count": counts[a["album_id"]],
                                     "denominator": sum(s["album_id"] == a["album_id"] for s in songs),
                                     "proportion": counts[a["album_id"]] / sum(s["album_id"] == a["album_id"] for s in songs)} for a in albums]})
    return result


def temporal_topic_summary(labels, songs, albums):
    labels = np.asarray(labels)
    topics = sorted(set(int(v) for v in labels) - {-1})
    rows, distributions = [], []
    for album in albums:
        idx = [i for i,s in enumerate(songs) if s["album_id"] == album["album_id"]]
        count = np.asarray([sum(labels[i] == t for i in idx) for t in topics], dtype=float)
        n_assigned = int(count.sum())
        p = count / n_assigned if n_assigned else np.zeros(len(topics))
        entropy = -np.sum(p[p>0] * np.log(p[p>0])) if n_assigned else None
        rows.append({"album_id": album["album_id"], "n": len(idx), "n_nonoutliers": n_assigned,
                     "nonoutlier_coverage": n_assigned/len(idx),
                     "entropy_nats_conditional_on_nonoutliers": scalar(entropy),
                     "effective_topic_count_conditional_on_nonoutliers": scalar(np.exp(entropy)) if entropy is not None else None,
                     "nonoutlier_topic_counts": [int(x) for x in count],
                     "conditional_proportions_nonoutliers": safe_array(p)})
        distributions.append(p)
    transitions = []
    for i in range(1,len(albums)):
        a,b = distributions[i-1:i+1]
        transitions.append({"from": albums[i-1]["album_id"], "to": albums[i]["album_id"],
                            "jensen_shannon_distance_base2_conditional_on_nonoutliers": scalar(jensenshannon(a,b,base=2)) if a.sum() and b.sum() else None})
    return {"topic_ids": topics, "albums": rows, "adjacent": transitions,
            "interpretation": "Descriptive proportions with one vote per song. Conditional diversity excludes outliers and must be read alongside coverage; neither quantity measures maturity."}


def pair_coassign(labels):
    labels = np.asarray(labels)
    return (labels[:,None] == labels[None,:]) & (labels[:,None] >= 0) & (labels[None,:] >= 0)


def agreement(a, b):
    a, b = np.asarray(a), np.asarray(b)
    assigned = (a >= 0) & (b >= 0)
    valid = int(assigned.sum())
    common_ari = adjusted_rand_score(a[assigned], b[assigned]) if valid >= 6 and len(set(a[assigned])) >= 2 and len(set(b[assigned])) >= 2 else None
    tri = np.triu_indices(len(a), 1)
    ca, cb = pair_coassign(a)[tri], pair_coassign(b)[tri]
    union = (ca | cb).sum()
    return {"ari_including_outlier_label": scalar(adjusted_rand_score(a,b)),
            "ari_common_nonoutliers": scalar(common_ari), "common_nonoutliers_n": valid,
            "nonoutlier_pair_coassignment_jaccard": scalar((ca & cb).sum()/union) if union else None,
            "note": "Noise is never treated as a discovered topic. ARI on all labels can be inflated by shared outliers."}


def posthoc_label_filter(result):
    """Readability-only sensitivity requested after viewing raw c-TF-IDF.

    Keep all original words/ranks, assignments, counts and numerical results.
    The filtered field selects from the already exported top eight words; it
    is not a new cluster solution and does not invent a literary topic label.
    """
    fillers = {"ah", "oh", "yeah", "uh", "hey", "ooh", "la", "na"}
    removed = fillers | set(ENGLISH_STOP_WORDS)
    for group in [result["primary"]] + result.get("exploratory_fixed_k", []):
        for topic in group["topics"]:
            topic["label_words_filtered"] = [w for w in topic["words"] if w.lower() not in removed]
    for row in result["primary"].get("topics_over_time", []):
        row["label_words_filtered"] = [w for w in row["words"] if w.lower() not in removed]
    result["label_filter_sensitivity"] = {
        "timing": "Post hoc after inspecting raw c-TF-IDF descriptors",
        "purpose": "Readability only, not improving cluster separation or validating a semantic interpretation",
        "interjections_removed_exact": sorted(fillers), "also_remove": "sklearn English stopword list",
        "scope": "Select from original top8 words without reranking. Preserve originals and all assignments."}
    return result


def fit_topics(m, songs, docs, albums, fast=False):
    from bertopic import BERTopic
    from hdbscan import HDBSCAN
    from umap import UMAP
    x = m["vectors"]
    digest = hashlib.sha256(("analysis-4" + m["key"] + str(fast) + ''.join(hashlib.sha256(t.encode()).hexdigest() for t in docs)).encode() + x.tobytes()).hexdigest()[:16]
    path = PRIVATE / f"topics-{digest}.json"
    if path.exists():
        return posthoc_label_filter(json.loads(path.read_text()))
    rows, label_runs, principal = [], [], None
    topic_docs = [strip_text(d, unique=m.get("view") in ("unique", "unique_lines", "unique_lines_first_occurrence")) for d in docs]
    # BERTopic vectorizes its own preprocessed, cluster-aggregated documents.
    # min_df=1 retains distinctive terms and avoids both discarding entire
    # list-like lyrics and empty columns from a prematurely frozen vocabulary.
    for seed in ([42] if fast else SEEDS):
        for size in ([6] if fast else MIN_CLUSTERS):
            reducer = UMAP(n_components=5, n_neighbors=min(15,len(x)-1), min_dist=0.0,
                           metric="cosine", random_state=seed, n_jobs=1)
            cluster = HDBSCAN(min_cluster_size=size, min_samples=2, metric="euclidean",
                              cluster_selection_method="eom", prediction_data=True)
            vectorizer = CountVectorizer(stop_words="english", ngram_range=(1,1), min_df=1,
                                         token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z'-]+\b")
            model = BERTopic(embedding_model=None, umap_model=reducer, hdbscan_model=cluster,
                             vectorizer_model=vectorizer, top_n_words=8, calculate_probabilities=False,
                             verbose=False)
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=UserWarning)
                labels, probabilities = model.fit_transform(topic_docs, embeddings=x)
            labels = np.asarray(labels, dtype=int)
            label_runs.append(labels)
            row = {"seed": seed, "min_cluster_size": size, "min_samples": 2,
                   "n_topics_excluding_outliers": len(set(labels)-{-1}), "outlier_n": int((labels == -1).sum()),
                   "coverage_nonoutlier": float((labels >= 0).mean()), "labels": labels.tolist()}
            assigned = labels >= 0
            distance = 1 - similarities(x[assigned])
            np.fill_diagonal(distance, 0)
            row["silhouette_original_cosine_nonoutliers"] = scalar(silhouette_score(distance, labels[assigned], metric="precomputed")) if len(set(labels[assigned])) >= 2 and assigned.sum() > len(set(labels[assigned])) else None
            rows.append(row)
            if seed == 42 and size == 6:
                words = {int(t): [word for word, _ in model.get_topic(t)[:8]] for t in sorted(set(labels))}
                temporal = model.topics_over_time(topic_docs, [int(s["year"]) for s in songs],
                                                 global_tuning=False, evolution_tuning=False)
                temporal_rows = []
                for _, tr in temporal.iterrows():
                    temporal_rows.append({"topic": int(tr["Topic"]), "year": int(tr["Timestamp"]),
                                          "frequency": int(tr["Frequency"]),
                                          "words": [w.strip() for w in str(tr["Words"]).split(',')[:8]]})
                hierarchy = []
                if row["n_topics_excluding_outliers"] >= 2:
                    try:
                        ht = model.hierarchical_topics(topic_docs)
                        for _, hr in ht.iterrows():
                            hierarchy.append({"parent_id": str(hr["Parent_ID"]), "child_left_id": str(hr["Child_Left_ID"]),
                                              "child_right_id": str(hr["Child_Right_ID"]),
                                              "topics": [int(v) for v in hr["Topics"]], "distance": scalar(hr["Distance"])})
                    except (ValueError, KeyError):
                        hierarchy = []
                principal = {**row, "topics": label_summary(labels, songs, albums, words, x),
                             "temporal_summary": temporal_topic_summary(labels, songs, albums),
                             "topics_over_time": temporal_rows, "hierarchical_merges": hierarchy,
                             "temporal_tuning": {"global_tuning": False, "evolution_tuning": False},
                             "selection": "Fixed a priori seed42/min_cluster_size6; not selected for largest topic count or clearest figure."}
                # Store actual fitted model privately without vectors/weights
                # from an external encoder. The raw docs remain only in cache.
                model.save(str(PRIVATE / f"bertopic-{digest}"), serialization="safetensors", save_embedding_model=False, save_ctfidf=True)
    pair_reports = []
    for i,j in itertools.combinations(range(len(rows)), 2):
        pair_reports.append({"run_a": i, "run_b": j, **agreement(label_runs[i],label_runs[j])})
    coassign = np.mean([pair_coassign(x) for x in label_runs], axis=0)
    fixed_k = []
    for k in (4,6,8):
        km = KMeans(n_clusters=k, random_state=42, n_init=50)
        labs = km.fit_predict(x)
        words = topic_words_for_labels(labs, topic_docs)
        other_seeds = [KMeans(n_clusters=k, random_state=seed, n_init=50).fit_predict(x) for seed in (17,73)]
        fixed_k.append({"k": k, "labels": labs.tolist(), "topics": label_summary(labs, songs, albums, words, x),
                        "temporal_summary": temporal_topic_summary(labs, songs, albums),
                        "silhouette_original_cosine": scalar(silhouette_score(np.maximum(0, 1-similarities(x) - np.diag(np.diag(1-similarities(x)))), labs, metric="precomputed")),
                        "seed42_vs_17_73_ari": [scalar(adjusted_rand_score(labs, other)) for other in other_seeds],
                        "method": "KMeans on L2-normalized original vectors; exploratory resolution, not BERTopic/HDBSCAN topics.",
                        "inertia": scalar(km.inertia_)})
    result = {"key": m["key"], "method": "BERTopic with precomputed frozen embeddings",
              "fit_unit": "One complete song per document; year, album title and song title absent from inputs",
              "primary": principal, "grid": rows, "pair_stability": pair_reports,
              "coassignment_matrix": safe_array(coassign), "exploratory_fixed_k": fixed_k,
              "topic_probability_warning": "HDBSCAN membership is cluster density confidence, not probability a lyric is about a subject.",
              "hierarchy_warning": "Hierarchical topics merge existing topics; they do not discover finer independent subtopics."}
    result = posthoc_label_filter(result)
    write_json(path, result)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", type=Path, default=ROOT / ".research-cache/qotsa-evolution/analysis-inputs.json")
    parser.add_argument("--fast", action="store_true", help="Development only; reports a reduced, explicitly marked grid")
    parser.add_argument("--skip-topics", action="store_true")
    args = parser.parse_args()
    started = time.time()
    PRIVATE.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    cfg, models, songs, docs = load_inputs(args.inputs)
    models += lexical_models(docs, models[0]["ids"], models)
    albums = album_order(songs)
    geometry = {"schema": "qotsa-geometry-1", "scope": "Defined catalogue census; descriptive geometry, not psychological maturity",
                "song_ids": [s["song_id"] for s in songs], "albums": albums,
                "n_songs": len(songs), "n_album_releases": len(albums), "reduced_development_grid": args.fast,
                "models": [], "cross_model_pairs": []}
    for m in models:
        print(json.dumps({"stage": "geometry", "model": m["key"], "n": len(songs)}, ensure_ascii=False), flush=True)
        geometry["models"].append(model_geometry(m, songs, albums, args.fast))
        write_json(PRIVATE / "geometry-progress.json", geometry)
    geometry["cross_model_pairs"] = cross_models(models, songs)
    geometry["elapsed_seconds"] = round(time.time()-started, 1)
    write_json(RESULTS / "geometry.json", geometry)
    if not args.skip_topics:
        # All 1024-dimensional full-song semantic encoders and lexical controls
        # receive the same grid. Native dimensions and deduplication enter the
        # geometric comparison above; explicit requested flags can include them
        # here, avoiding silently multiplying an expensive exploratory search.
        topic_models = [m for m in models if m.get("topics", False) or
                        (m["dimensions"] == 1024 and m.get("view", "full") in ("full", "full_ordered")) or
                        m.get("family") == "lexical_baseline"]
        topic_report = {"schema": "qotsa-topics-1", "song_ids": [s["song_id"] for s in songs], "albums": albums,
                        "models": [], "coverage": "Models explicitly flagged or full-song1024 semantic encoders plus lexical baselines",
                        "reduced_development_grid": args.fast}
        stability = {"schema": "qotsa-topic-stability-1", "models": [], "cross_model_primary_agreement": []}
        for m in topic_models:
            print(json.dumps({"stage": "bertopic", "model": m["key"]}, ensure_ascii=False), flush=True)
            result = fit_topics(m, songs, docs, albums, args.fast)
            topic_report["models"].append({k:v for k,v in result.items() if k not in ("pair_stability", "coassignment_matrix")})
            stability["models"].append({k:result[k] for k in ("key", "grid", "pair_stability", "coassignment_matrix")})
            write_json(PRIVATE / "topics-progress.json", topic_report)
            write_json(PRIVATE / "topic-stability-progress.json", stability)
        for a,b in itertools.combinations(topic_report["models"], 2):
            stability["cross_model_primary_agreement"].append({"model_a": a["key"], "model_b": b["key"],
                **agreement(a["primary"]["labels"], b["primary"]["labels"])})
        write_json(RESULTS / "topics.json", topic_report)
        write_json(RESULTS / "topic-stability.json", stability)
    print(json.dumps({"status": "complete", "n_songs": len(songs), "n_albums": len(albums),
                      "models": len(models), "elapsed_seconds": round(time.time()-started,1)}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
