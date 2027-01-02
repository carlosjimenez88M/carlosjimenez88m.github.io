"""Similarity windows on Abbey Road and The Dark Side of the Moon with local models. See protocol.md.

uv run --no-project --with numpy --with scipy python analyze.py bge-m3   (and then: minilm)
The models run from the local cache through encoder.py, which checks itself against sentence-transformers output.
"""
import json
import sys
from pathlib import Path
import numpy as np
from encoder import Encoder

HERE = Path(__file__).resolve().parent
SONGS = json.loads((HERE.parents[1] / ".research-cache/attention-windows/lyrics.json").read_text())
MODELS = {"bge-m3": "BAAI/bge-m3", "minilm": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"}
BANDS = ["The Beatles", "Pink Floyd"]
ABSOLUTE = [.5, .55, .6, .65, .7, .75, .8, .85, .9, .95]
PERCENTILES = [75, 90, 95, 99]
rng = np.random.default_rng(20270101)


def windows(sim, threshold):
    """For each line, how many consecutive following lines stay above the threshold."""
    n = len(sim)
    stop = np.triu(sim <= threshold, 1)
    return np.where(stop.any(1), stop.argmax(1), n) - np.arange(n) - 1


def dedupe(lines):
    seen, keep = set(), []
    for i, line in enumerate(lines):
        key = "".join(c for c in line.lower() if c.isalnum())
        if key not in seen:
            seen.add(key); keep.append(i)
    return keep


def summarise(sims, threshold):
    per_song = [windows(s, threshold) for s in sims]
    out = {}
    for band in BANDS:
        idx = [i for i, s in enumerate(SONGS) if s["artist"] == band]
        values = np.concatenate([per_song[i] for i in idx])
        sums = {SONGS[i]["song"]: int(per_song[i].sum()) for i in idx}
        top = max(sums, key=sums.get)
        out[band] = {"lines": len(values), "mean": float(values.mean()), "sum": int(values.sum()),
                     "top_song": top, "top_share": sums[top] / max(1, values.sum()),
                     "song_mean": float(np.mean([per_song[i].mean() for i in idx]))}
    return out, per_song


def leave_one_out(per_song):
    """Smallest and largest ratio of line means when any single song is removed."""
    ratios = {}
    for drop in range(len(SONGS)):
        m = [np.concatenate([w for i, w in enumerate(per_song) if i != drop and SONGS[i]["artist"] == b]).mean() for b in BANDS]
        ratios[SONGS[drop]["song"]] = float(m[0] / m[1]) if m[1] else None
    valid = {k: v for k, v in ratios.items() if v is not None}
    low, high = min(valid, key=valid.get), max(valid, key=valid.get)
    return {"min": [low, valid[low]], "max": [high, valid[high]]}


result = {"songs": [{k: s.get(k) for k in ("artist", "song", "lrclib_id", "edition", "duration")} |
                    {"lines": len(s["lines"]), "distinct_lines": len(dedupe(s["lines"]))} for s in SONGS], "models": {}}
is_beatles = np.array([s["artist"] == BANDS[0] for s in SONGS])
owner = np.concatenate([[i] * len(s["lines"]) for i, s in enumerate(SONGS)])
for name in [MODELS[sys.argv[1]]]:
    vec = Encoder(name).encode([l for s in SONGS for l in s["lines"]])
    full = vec @ vec.T
    other = full[owner[:, None] < owner[None, :]]
    sims = [full[np.ix_(owner == i, owner == i)] for i in range(len(SONGS))]
    unique = [s[np.ix_(k, k)] for s, k in zip(sims, (dedupe(s["lines"]) for s in SONGS))]
    cells = [("absolute", t, t) for t in ABSOLUTE] + [("percentile", p, float(np.percentile(other, p))) for p in PERCENTILES]
    rows = []
    for kind, label, threshold in cells:
        all_lines, per_song = summarise(sims, threshold)
        row = {"kind": kind, "label": label, "threshold": threshold, "all_lines": all_lines,
               "without_repeats": summarise(unique, threshold)[0], "leave_one_song_out_ratio": leave_one_out(per_song)}
        if kind == "percentile":
            null = {b: [] for b in BANDS}
            for _ in range(500):
                shuffled = [windows(s[np.ix_(p, p)], threshold) for s, p in ((s, rng.permutation(len(s))) for s in sims)]
                for b in BANDS:
                    null[b].append(np.concatenate([w for w, s in zip(shuffled, SONGS) if s["artist"] == b]).mean())
            row["shuffled"] = {b: {"mean": float(np.mean(v)), "p": float((1 + sum(x >= all_lines[b]["mean"] for x in v)) / 501)}
                               for b, v in null.items()}
            means = np.array([w.mean() for w in per_song])
            observed = means[is_beatles].mean() - means[~is_beatles].mean()
            hits = 0
            for _ in range(10000):
                p = rng.permutation(is_beatles)
                hits += abs(means[p].mean() - means[~p].mean()) >= abs(observed) - 1e-12
            row["song_permutation"] = {"difference_of_song_means": float(observed), "p_two_sided": (1 + hits) / 10001}
        rows.append(row)
    result["models"][name] = rows
(HERE / f"results/windows-{sys.argv[1]}.json").write_text(json.dumps(result, ensure_ascii=False, indent=1))
for name, rows in result["models"].items():
    print(name)
    for r in rows:
        a, u = r["all_lines"], r["without_repeats"]
        print(f"{r['kind'][:4]} {r['label']:>5} θ={r['threshold']:.3f} | all B {a[BANDS[0]]['mean']:.3f} PF {a[BANDS[1]]['mean']:.3f} | uniq B {u[BANDS[0]]['mean']:.3f} PF {u[BANDS[1]]['mean']:.3f}"
              f" | top {a[BANDS[0]]['top_song'][:18]} {a[BANDS[0]]['top_share']:.2f}, {a[BANDS[1]]['top_song'][:14]} {a[BANDS[1]]['top_share']:.2f} | LOO {r['leave_one_song_out_ratio']['min'][1]:.2f}-{r['leave_one_song_out_ratio']['max'][1]:.2f}"
              + (f" | shuf {r['shuffled'][BANDS[0]]['mean']:.3f} p{r['shuffled'][BANDS[0]]['p']:.3f} / {r['shuffled'][BANDS[1]]['mean']:.3f} p{r['shuffled'][BANDS[1]]['p']:.3f} | perm Δ{r['song_permutation']['difference_of_song_means']:.2f} p={r['song_permutation']['p_two_sided']:.3f}" if r['kind']=='percentile' else ""))
