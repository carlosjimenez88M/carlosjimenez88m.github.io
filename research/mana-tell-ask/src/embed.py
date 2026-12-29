"""Embeddings de cada bloque distinto (vista x corte) con tres modelos locales. Caché privada por hash del texto."""
import sys, json, hashlib, glob, os, time
os.environ.setdefault('HF_HUB_OFFLINE', '1'); os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
sys.path.insert(0, 'src')
import numpy as np, torch; torch.set_num_threads(4)
import corpus as C
H = os.path.expanduser('~/.cache/huggingface/hub/')
MODELS = {
 'bge': (glob.glob(H + 'models--BAAI--bge-m3/snapshots/5617a9f*')[0], ''),
 'e5': (glob.glob(os.environ.get('E5_HUB', H) + 'models--intfloat--multilingual-e5-large-instruct/snapshots/*')[0], 'Instruct: Retrieve semantically similar text\nQuery: '),
 'qwen': (glob.glob('hf/hub/models--Qwen--Qwen3-Embedding-0.6B/snapshots/*')[0], ''),
 'minilm': (glob.glob(H + 'models--sentence-transformers--paraphrase-multilingual-MiniLM-L12-v2/snapshots/e8f8c21*')[0], '')}
VIEWS, SEGS = ('cantada', 'sinrep', 'versos', 'coro'), ('estrofa', 'win4', 'pausa')
h = lambda t: hashlib.sha1(t.encode()).hexdigest()[:16]
def texts_of(songs):
    T = {}
    for s in songs.values():
        for v in VIEWS:
            for g in SEGS:
                for b in C.blocks(s['lines'], v, g) or []: T[h(b['text'])] = b['text']
        for v in VIEWS:
            t = '\n'.join(l['text'] for l in C.view(s['lines'], v))
            if t: T[h(t)] = t
        for l in s['lines']:
            if not l['vocal']: T[h(l['text'])] = l['text']
    return T
def encode(T, name, path):
    f = f'{path}/emb_{name}.npz'; old = dict(np.load(f)) if os.path.exists(f) else {}
    todo = [k for k in T if k not in old]
    if todo:
        from sentence_transformers import SentenceTransformer
        p, pre = MODELS[name]; m = SentenceTransformer(p, device='mps', local_files_only=True); m.max_seq_length = 512; t0 = time.time()
        E = m.encode([pre + T[k] for k in todo], batch_size=16, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True).astype(np.float32)
        old.update(dict(zip(todo, E))); np.savez(f, **old); print(name, len(todo), E.shape, round(time.time() - t0), 's', 'nan', int(np.isnan(E).sum()), flush=True)
        del m; torch.mps.empty_cache()
    return old
if __name__ == '__main__':
    src, out = sys.argv[1], sys.argv[2]; T = texts_of(C.load(src)); print(len(T), 'textos')
    for n in MODELS: encode(T, n, out)
