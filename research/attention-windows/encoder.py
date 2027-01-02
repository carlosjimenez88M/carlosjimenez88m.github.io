"""Run BGE-M3 and multilingual MiniLM with NumPy and SciPy only, from the files in the local Hugging Face cache.

It reproduces what sentence-transformers does for a single short text: XLM-R unigram tokens, the BERT encoder, the
pooling each model declares, and L2 normalisation. `python encoder.py` checks it against independent references: the
similarities printed in BGE-M3's model card, and MiniLM vectors computed in October 2026 with sentence-transformers.
"""
import json, re, struct, unicodedata
from pathlib import Path
import numpy as np
from scipy.special import erf

HUB = Path.home() / ".cache/huggingface/hub"


class Encoder:
    def __init__(self, name):
        root = HUB / ("models--" + name.replace("/", "--")) / "snapshots"
        find = lambda f: next(root.glob(f"*/{f}"))
        self.cfg = json.loads(find("config.json").read_text())
        self.cls = json.loads(find("1_Pooling/config.json").read_text())["pooling_mode_cls_token"]
        vocab = json.loads(find("tokenizer.json").read_text())["model"]["vocab"]
        self.ids = {piece: (i, score) for i, (piece, score) in enumerate(vocab)}
        self.longest = max(map(len, self.ids)); self.unk = min(s for _, s in vocab) - 10
        weights = find("model.safetensors")
        with weights.open("rb") as fh:
            size = struct.unpack("<Q", fh.read(8))[0]; head = json.loads(fh.read(size))
        data = np.memmap(weights, mode="r", offset=8 + size)
        self.w = {k: data[v["data_offsets"][0]:v["data_offsets"][1]].view("<f4").reshape(v["shape"])
                  for k, v in head.items() if k != "__metadata__" and v["dtype"] == "F32"}

    def tokens(self, text):
        text = "▁" + re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text)).strip().replace(" ", "▁")
        best = [(0.0, 0, None)] + [None] * len(text)
        for end in range(1, len(text) + 1):
            options = []
            for start in range(max(0, end - self.longest), end):
                hit = self.ids.get(text[start:end])
                if hit: options.append((best[start][0] + hit[1], start, hit[0]))
                elif start == end - 1: options.append((best[start][0] + self.unk, start, 3))
            best[end] = max(options, key=lambda o: o[0])
        out, end = [], len(text)
        while end: out.append(best[end][2]); end = best[end][1]
        return [0] + out[::-1] + [2]

    def _norm(self, x, name):
        mean = x.mean(-1, keepdims=True); var = ((x - mean) ** 2).mean(-1, keepdims=True)
        return (x - mean) / np.sqrt(var + self.cfg["layer_norm_eps"]) * self.w[name + ".weight"] + self.w[name + ".bias"]

    def _dense(self, x, name):
        return x @ self.w[name + ".weight"].T + self.w[name + ".bias"]

    def _forward(self, ids):
        """ids: texts with the same number of tokens, so no padding is involved."""
        n, length = ids.shape; heads = self.cfg["num_attention_heads"]
        first = self.cfg["pad_token_id"] + 1 if self.cfg["model_type"] == "xlm-roberta" else 0
        e = "embeddings."
        x = self.w[e + "word_embeddings.weight"][ids] + self.w[e + "position_embeddings.weight"][first:first + length] + self.w[e + "token_type_embeddings.weight"][0]
        x = self._norm(x, e + "LayerNorm")
        split = lambda t: t.reshape(n, length, heads, -1).transpose(0, 2, 1, 3)
        for i in range(self.cfg["num_hidden_layers"]):
            p = f"encoder.layer.{i}."
            q, k, v = (split(self._dense(x, p + f"attention.self.{z}")) for z in ("query", "key", "value"))
            a = q @ k.transpose(0, 1, 3, 2) / np.sqrt(q.shape[-1]); a = np.exp(a - a.max(-1, keepdims=True)); a /= a.sum(-1, keepdims=True)
            x = self._norm(x + self._dense((a @ v).transpose(0, 2, 1, 3).reshape(n, length, -1), p + "attention.output.dense"), p + "attention.output.LayerNorm")
            h = self._dense(x, p + "intermediate.dense"); h = (h * .5 * (1 + erf(h / np.sqrt(2)))).astype("f4")
            x = self._norm(x + self._dense(h, p + "output.dense"), p + "output.LayerNorm")
        pooled = x[:, 0] if self.cls else x.mean(1)
        return pooled / np.linalg.norm(pooled, axis=-1, keepdims=True)

    def encode(self, texts, batch=32):
        ids = [self.tokens(t) for t in texts]; out = np.empty((len(texts), self.cfg["hidden_size"]), "f4")
        for length in sorted({len(i) for i in ids}):
            group = [j for j, i in enumerate(ids) if len(i) == length]
            for s in range(0, len(group), batch):
                out[group[s:s + batch]] = self._forward(np.array([ids[j] for j in group[s:s + batch]]))
        return out


if __name__ == "__main__":
    import sys
    m = Encoder("BAAI/bge-m3")
    a = m.encode(["What is BGE M3?", "Defination of BM25"])
    b = m.encode(["BGE M3 is an embedding model supporting dense retrieval, lexical matching and multi-vector interaction.",
                  "BM25 is a bag-of-words retrieval function that ranks a set of documents based on the query terms appearing in each document"])
    print("BGE-M3, model card: [[.6265 .3477] [.3499 .678]]; here:", (a @ b.T).round(4).tolist())
    if len(sys.argv) > 1:
        study = Path(__file__).resolve().parents[1] / "fear-lyrics"; sys.path.insert(0, str(study))
        anchors = json.loads((study / "semantic-anchors.json").read_text()); texts = []
        for spec in anchors["axes"].values():
            for pole in spec.values():
                if isinstance(pole, dict): texts += [t for l in pole.values() if isinstance(l, list) for t in l]
                elif isinstance(pole, list): texts += pole
        for c in anchors["concepts"].values(): texts += c if isinstance(c, list) else [t for l in c.values() if isinstance(l, list) for t in l]
        old = np.load(sys.argv[1]); new = Encoder("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2").encode(texts)
        old = old / np.linalg.norm(old, axis=1, keepdims=True); best = (new @ old.T).max(1)
        print("MiniLM:", old.shape, new.shape, "lowest cosine with the October vector:", best.min(), "mean:", best.mean())
