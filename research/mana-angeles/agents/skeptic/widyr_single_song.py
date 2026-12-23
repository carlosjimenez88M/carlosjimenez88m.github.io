"""Skeptic: share of the top-k widyr (phi) edges whose co-occurrences sit inside a single song. -> out/widyr_single_song.json"""
import json, pandas as pd
from pathlib import Path
H = Path(__file__).resolve().parent; P = H.parents[1]; res = {}
for t in ['ang', 'nin', 'fal']:
    e = pd.read_csv(P / f'outputs/edges_{t}.csv'); e = e[e.co_stanzas > 0].sort_values('phi', ascending=False)
    res[t] = {str(k): round(float((e.head(k).co_songs == 1).mean()), 3) for k in (30, 100, 300)}
json.dump(res, open(H / 'out/widyr_single_song.json', 'w'), indent=1); print(res)
