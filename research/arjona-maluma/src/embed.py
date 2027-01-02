"""One vector per stanza with a local BGE-M3, saved in private/. A song is the mean of its stanzas."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import corpus as C

MODELS = {'bge': 'BAAI/bge-m3', 'minilm': 'sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2'}


def stanzas(model='bge', clean=False):
    path, S = C.R / f"private/stanzas-{model}{'-clean' if clean else ''}.npz", C.songs(clean)
    texts = [t for s in S for t in s['stanzas']]
    if path.exists():
        saved = np.load(path)
        if saved['n'] == len(texts): return saved['v']
    from sentence_transformers import SentenceTransformer
    v = SentenceTransformer(MODELS[model]).encode(texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False)
    np.savez_compressed(path, v=v.astype('float32'), n=len(texts))
    return v


def song_vectors(model='bge', clean=False):
    v, out, k = stanzas(model, clean), [], 0
    for s in C.songs(clean):
        m = v[k:k + len(s['stanzas'])].mean(0); k += len(s['stanzas'])
        out.append(m / np.linalg.norm(m))
    return np.array(out)


if __name__ == '__main__':
    for m in MODELS: print(m, song_vectors(m).shape)
