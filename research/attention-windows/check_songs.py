"""After the fact: who carries the result without repeats? Not in the protocol. Run: python check_songs.py"""
import json
import numpy as np
from encoder import Encoder
src = open("analyze.py").read()
ns = {"np": np}; exec(src[src.index("def windows"):src.index("def summarise")], ns)
songs = json.load(open("../../.research-cache/attention-windows/lyrics.json"))
out = {}
for key, name in (("bge-m3", "BAAI/bge-m3"), ("minilm", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")):
    theta = {r["label"]: r["threshold"] for r in json.load(open(f"results/windows-{key}.json"))["models"][name] if r["kind"] == "percentile"}
    enc = Encoder(name); sims = []
    for s in songs:
        v = enc.encode([s["lines"][i] for i in ns["dedupe"](s["lines"])]); sims.append(v @ v.T)
    for p, t in theta.items():
        w = [ns["windows"](x, t) for x in sims]
        mean = lambda band, skip="": float(np.concatenate([a for a, s in zip(w, songs) if s["artist"] == band and s["song"] != skip]).mean())
        share = {b: sorted(((int(a.sum()), s["song"]) for a, s in zip(w, songs) if s["artist"] == b), reverse=True)[:3] for b in ("The Beatles", "Pink Floyd")}
        out[f"{key} p{p}"] = {"beatles": mean("The Beatles"), "pink_floyd": mean("Pink Floyd"),
                              "pink_floyd_without_eclipse": mean("Pink Floyd", "Eclipse"), "heaviest": share}
        print(key, p, {k: round(v, 3) if isinstance(v, float) else v for k, v in out[f"{key} p{p}"].items()})
json.dump(out, open("results/without-repeats-by-song.json", "w"), indent=1)
