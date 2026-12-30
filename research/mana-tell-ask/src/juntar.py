"""Une carpetas ya procesadas en una sola, con la opción de quitar canciones. Uso: juntar.py <destino> <carpeta> [<carpeta> ...] [--sin 'álbum|NN|título']"""
import json, os, sys
import numpy as np

a = sys.argv[1:]
sin = a[a.index('--sin') + 1:] if '--sin' in a else []
dest, *dirs = a[:a.index('--sin')] if '--sin' in a else a
os.makedirs(dest, exist_ok=True)
for f in ('lyrics.json', 'ud.json'):
    x = {}
    for d in dirs: x |= json.load(open(f'{d}/{f}'))
    for k in sin: x.pop(k, None)
    json.dump(x, open(f'{dest}/{f}', 'w'), ensure_ascii=False, indent=1)
for m in ('bge', 'e5', 'qwen', 'minilm'):
    x = {}
    for d in dirs:
        z = np.load(f'{d}/emb_{m}.npz'); x |= {k: z[k] for k in z.files}
    np.savez(f'{dest}/emb_{m}.npz', **x)
print(dest, len(json.load(open(f'{dest}/lyrics.json'))), 'canciones')
