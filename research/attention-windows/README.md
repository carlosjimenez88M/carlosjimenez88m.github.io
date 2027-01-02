# Similarity windows: Abbey Road and The Dark Side of the Moon

Measured from scratch on 1 January 2027 for the essay `2026-02-10-attention-windows-beatles-floyd`.
`protocol.md` was written before the lyrics were collected or any vector was computed.

| File | What it does |
|---|---|
| `collect.py` | Downloads the lyrics from LRCLIB into `.research-cache/` (never committed) |
| `encoder.py` | Runs the two models from the local cache with NumPy; `python encoder.py` checks it against the BGE-M3 model card |
| `analyze.py bge-m3`, `analyze.py minilm` | All the protocol's measurements, to `results/windows-*.json` |
| `check_songs.py` | Which songs carry the result without repeats. **Done after seeing the results; not in the protocol** |
| `figure.py` | The essay's figure |

Needs `numpy` and `scipy`, and both models in the Hugging Face cache. Seed: 20270101.

`encoder.py` was also compared with 120 MiniLM vectors computed in October 2026 with sentence-transformers: the lowest
cosine was 0.9999994. Its tokenizer normalises with NFKC, which is enough for these lyrics and not for any text.

## Results, against the questions fixed in advance

1. The ratio between the albums changes with the threshold, in both models.
2. The Beatles' advantage does **not** survive removing repeated lines: at the four percentiles and in both models,
   The Dark Side of the Moon then has the longer mean. At high absolute thresholds (0.80 and up in BGE-M3, 0.60 and
   up in MiniLM) Abbey Road stays ahead, with means below 0.11 lines.
3. Windows are longer than in shuffled songs in 15 of 16 cells at p < 0.05 (BGE-M3, 90th percentile, Pink Floyd: 0.074).
4. At the 95th percentile, *The End* gives 36% (BGE-M3) and 52% (MiniLM) of Abbey Road's total, and *Eclipse* 72% and 78%
   of the other album's. Dropping any one song keeps Abbey Road ahead there when repeats are counted.
5. With the song as the unit, the albums can't be told apart: p from 0.43 to 0.80 in the eight cells.

After the fact: without repeats and without *Eclipse*, Abbey Road is ahead again in the eight cells.
