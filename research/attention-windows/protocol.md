# Similarity windows, run again from scratch

Written on 1 January 2027, before collecting the lyrics or computing any vector for this run.
The saved 2026 figures were already known: on them the Beatles' mean is higher at every threshold.

**Material.** *Abbey Road* (17 songs) and *The Dark Side of the Moon* (7 songs with lyrics). Lyrics from LRCLIB, kept
in `.research-cache/` and never published. One version per song: the one whose duration is closest to the album track;
ties go to the lowest LRCLIB id. Blank lines are dropped. Section labels in brackets are dropped.

**Measure.** For line i, the number of consecutive following lines of the same song whose cosine similarity to line i
is above a threshold. A window never leaves the song.

**Models.** Two local encoders: `BAAI/bge-m3` and `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`.
Normalised vectors, no prefix. No paid calls. These are not the 2026 models, so the values are not a replication of
those numbers; what is tested is whether the conclusions hold.

**Thresholds.** A cosine of 0.75 does not mean the same in two models. Besides the absolute sweep (0.50 to 0.95), each
model is read at its own percentiles: 75, 90, 95 and 99 of the cosines between lines of different songs.

**Questions, fixed in advance**

1. Does the ratio between the two albums change with the threshold?
2. Does the Beatles' advantage survive removing exact repeated lines (keeping the first occurrence in each song)?
3. Are the windows longer than those of the same lines in random order within each song (500 shuffles)?
4. How much of each album's total comes from its heaviest song, and does the sign change when any one song is left out?
5. Is the difference between album means distinguishable from chance when the song is the unit (10,000 permutations of
   the album label over songs; statistic: difference of song means)?

Main reading: 95th percentile. The others are reported next to it. No correction is applied; question 5 is reported
for the 8 model-percentile cells, all of them. One album per band: nothing here generalises to either band.
