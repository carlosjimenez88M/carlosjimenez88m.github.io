# Methods research: Maná, "¿Dónde jugarán los niños?" (1992). Lyrics, audio, multi-agent

## 1. Treating album audio as a time series (MIR toolkit)

The core text is Müller, *Fundamentals of Music Processing* (2nd ed., Springer 2021), with notebooks at audiolabs-erlangen.de/FMP. Compute every feature at a fixed frame rate (for example, 22.05 kHz, hop 512, about 43 fps). Then aggregate by beat (beat-synchronous) so songs at different tempi can be compared.

- **Loudness and dynamics.** Use ITU-R BS.1770-4 / EBU R128 for integrated LUFS, short-term (3 s) and momentary (400 ms) loudness, and true peak. Use EBU Tech 3342 for loudness range (LRA). Crest factor is peak/RMS in dB, per song and per section. `pyloudnorm` (Steinmetz & Reiss 2021) covers integrated loudness but **not LRA**. For LRA and true peak use `ffmpeg -af ebur128=peak=true`. The context is Vickers 2010, "The loudness war" (AES 129th), and Deruty & Tardieu 2014 (JAES), "About dynamic processing in mainstream music". A 1992 CD comes before the steepest part of the loudness war, so expect a higher crest factor and LRA than in later remasters. Measure this rather than assuming it.
- **Onsets, tempo, micro-timing.** Use `librosa.onset.onset_strength` and `beat_track` (Ellis 2007 DP beat tracker). Better trackers are madmom's RNN+DBN (Böck et al. 2016, ACM MM) or CPJKU's `beat_this` (Foscarin et al., ISMIR 2024). Tempo stability: take inter-beat intervals (IBI), compute local BPM, its coefficient of variation, and the drift slope across the song. A near-zero CV with no drift suggests a click track. Slow drift or push in choruses suggests live tracking. Whether the album was recorded to a click is a documented production fact; check it against liner notes or interviews.
- **Harmony.** Use CQT/CENS chroma (`librosa.feature.chroma_cqt`/`chroma_cens`). Estimate key with Krumhansl–Schmuckler profiles or essentia `KeyExtractor`. Use the tonal centroid / Tonnetz (Harte, Sandler & Gasser 2006, "Detecting harmonic change in musical audio"); its frame-to-frame Euclidean distance is the **harmonic change rate**. For chords, use madmom's CNN+CRF chord recogniser or Chordino (NNLS-Chroma, Mauch & Dixon 2010).
- **Timbre.** MFCCs, spectral centroid ("brightness"), rolloff, flux, flatness and contrast. These are the features most sensitive to mastering EQ (see section 4).
- **HPSS.** `librosa.decompose.hpss` (Fitzgerald 2010; Driedger et al. 2014 margins). Use it to compute chroma on the harmonic part and onsets on the percussive part. The percussive/harmonic energy ratio over time is a useful "groove density" curve.
- **Structure.** Build a self-similarity or recurrence matrix (`librosa.segment.recurrence_matrix`, with path enhancement) on beat-synced chroma+MFCC. Foote's checkerboard-kernel novelty (Foote 2000, ICME) gives boundaries. Laplacian spectral clustering (McFee & Ellis 2014, ISMIR) gives section labels. MSAF (Nieto & Bello 2016) bundles these algorithms plus evaluation.
- **Vocal separation.** Demucs v4 / `htdemucs_ft` (Rouard, Massa & Défossez 2023). Its vocal stem gives vocal activity (RMS above a threshold) and an f0 contour (pYIN or CREPE). Align words to time with WhisperX or stable-ts forced alignment against the known lyric. The MIR literature on lyrics-to-audio alignment includes Stoller, Durand & Ewert 2019 (ICASSP) and Gupta, Yılmaz & Li 2020.
- **RQA.** Recurrence rate, determinism and laminarity from the recurrence matrix (Marwan et al. 2007, *Physics Reports*). Music precedent: Serrà, Serra & Andrzejak 2009 (*New J. Phys.*, cross-recurrence for cover songs). Compute these yourself from the librosa matrix; `pyrqa` needs OpenCL.
- **Change points.** `ruptures` (Truong, Oudre & Vayatis 2020, *Signal Processing*). Use PELT/Binseg with an RBF cost on the multivariate beat-synced features. It serves as an independent check on Foote boundaries.
- **Emotion.** Essentia-TensorFlow arousal/valence regressors trained on DEAM, emoMusic and MuSe, on musicnn/VGGish embeddings. Caveats: audio valence is predicted much worse than arousal throughout the MER literature (Yang & Chen 2012 review; Kim et al. 2010, ISMIR). The training sets are mostly Anglo-Western clips of about 45 s. Treat the output as a weak proxy and never as "the song's emotion". Optional: CLAP/MERT audio embeddings for audio–audio similarity.

**Install status on macOS ARM with Python 3.12:**

| Tool | Status |
|---|---|
| librosa | Easy. Add ffmpeg for mp3/m4a. |
| pyloudnorm, ruptures | Easy. |
| essentia | cp312 arm64 wheels exist on PyPI: dev1389 is tagged macOS 15+, dev1177 macOS 11+. `essentia-tensorflow` (about 108 MB) is needed for the emotion models. The docs still say "Linux-first". |
| madmom | Painful. PyPI 0.16.1 dates from 2018 and breaks on NumPy 2 / Py3.12. Install from GitHub master with `pip install --no-build-isolation` after cython+numpy, or use `madmom-prebuilt`, or skip it and use `beat_this`. |
| demucs | facebookresearch/demucs was archived on 2025-01-01. Use the `adefossez/demucs` fork or `demucs-infer`; torchaudio deprecations bite. Runs on CPU or MPS. |
| msaf | Last release 0.1.80 (2023), pure Python with old pins, so expect breakage. Reimplementing Foote + Laplacian segmentation in librosa is about 60 lines and more transparent. |

Run everything in a separate `uv` venv per tool group (torch / essentia / core).

Sources: [essentia PyPI](https://pypi.org/project/essentia/), [Essentia install](https://essentia.upf.edu/installing.html), [madmom install](https://madmom.readthedocs.io/en/latest/installation.html), [madmom-prebuilt](https://pypi.org/project/madmom-prebuilt/), [demucs (archived)](https://github.com/facebookresearch/demucs), [adefossez/demucs](https://raw.githubusercontent.com/adefossez/demucs/main/README.md), [demucs-infer](https://pypi.org/project/demucs-infer/), [msaf](https://github.com/urinieto/msaf), [msaf PyPI](https://pypi.python.org/pypi/msaf), [FMP notebooks](https://www.audiolabs-erlangen.de/resources/MIR/FMP/C0/C0.html).

## 2. What could produce non-superficial findings (lyrics × sound)

The relevant literature:

- Mihalcea & Strapparava 2012, "Lyrics, Music, and Emotions" (EMNLP-CoNLL, D12-1054). On 100 songs, lyric+music features beat either modality alone, with up to 31% error reduction. This implies the two channels carry partly *different* information.
- Hu & Downie 2010: "When lyrics outperform audio for music mood classification" (ISMIR) and the lyrics+audio fusion paper in JCDL 2010. Lyrics win especially on negative-valence categories.
- Ali & Peynircioğlu 2006 (*Psychology of Music*): melody dominates for happy/calm, lyrics intensify sad/angry.
- Schellenberg & von Scheve 2012 (*Psychology of Aesthetics*): Top-40 music became more minor and slower over five decades, so the mode/tempo cue mix itself shifted.
- Brattico et al. 2011 (*Frontiers*, fMRI): sad music *with* lyrics engages different processing.
- Schedl, Gómez & Urbano 2014 (*FnTIR*, "Music Information Retrieval: Recent developments"): the evaluation and validity caveats.

Word painting has musicological roots but little computational validation. If you test it, do so as a small pre-registered hypothesis.

Candidate analyses, ranked by how likely they are to be non-trivial:

1. **Cross-modal self-similarity.** Build a lyric SSM per song: line embeddings (OpenAI `text-embedding-3-large`) placed at their aligned timestamps. Compare it with the audio SSM. Mantel correlation, with a **circular-shift null** that preserves autocorrelation. Question: does the lyric's argumentative repetition track the musical form, or does the text develop while the music loops? In the second case the argument lives in the words alone, which is a real, falsifiable finding.
2. **Text-arc vs energy-arc in the title track.** Split the text into rhetorical moves (memory → damage → question). An LLM can code this blind, checked by a human. Overlay the moves on short-term LUFS, onset density and harmonic change rate. Test whether rhetorical boundaries fall nearer audio novelty peaks than random boundaries would (permutation of boundary positions).
3. **Harmonic closure at the refrain question.** Does the chorus end on the tonic (key-clarity, tonic chroma share at the last bar)? An unresolved cadence under a question is concrete and checkable by ear. The musicologist agent should verify it on the record.
4. **Valence mismatch map.** Plot lyric valence (blind LLM raters × 3 plus a lexicon, Spanish NRC/EmoLex) against audio arousal, valence and mode for every song. Flag songs where the two conflict ("sad lyrics, happy music"). Report it as descriptive only.
5. **Sequencing arc.** Is the track order "designed"? Use a statistic such as smoothness of the LUFS/brightness/tempo trajectory or position of the energy peak. Compare it with the distribution over random permutations of the 12 tracks (12! orderings; sample 100k). Testable at n=12.
6. **Micro-timing.** Tempo CV and chorus push across songs. Ballads vs rock tracks tell you about the production approach.

**Control album.** Without a baseline, "the album does X" is unfalsifiable. Run the same pipeline on *Falta amor* (1990) and/or *Sueños líquidos* (1997), or on a small genre-matched Latin-rock set.

## 3. widyr

`pairwise_cor(tbl, item, feature, value, method="pearson")`. When `value` is omitted, every value is 1, so the input is a binary unit×word incidence matrix. Pearson on binary vectors **is** the phi coefficient. Silge & Robinson, *Text Mining with R* §4.2, makes this explicit. **Python equivalent confirmed:** build a binary matrix X (units × words) and run `np.corrcoef(X, rowvar=False)` (or `pandas.DataFrame.corr()`). This equals phi exactly, because phi = (n11·n00 − n10·n01)/√(n1·n0·n·1·n·0), which is Pearson on 0/1 data.

The Silge/Robinson recipe:

- Units are 10-line sections of each novel.
- Keep words with `n() >= 20`, then edges with `correlation > .15`.
- Build the graph with `igraph::graph_from_data_frame`.
- Draw it with `ggraph(layout = "fr") + geom_edge_link(aes(edge_alpha = correlation)) + geom_node_point() + geom_node_text(repel = TRUE)`.

For a single album (about 12 songs, roughly 2–3k tokens) this needs adaptation:

- **Unit.** "Line" gives too few co-occurrences. "Song" gives only n=12, which is degenerate. Use **stanza / lyric section** (about 60–100 units). Report line-level as a sensitivity check.
- **Choruses.** Repeated choruses inflate phi. Deduplicate repeated stanzas, or weight them, and show both versions. Otherwise the graph mostly redraws the choruses.
- **Minimum count.** Use ≥3–4 units per word. Phi on rare words is unstable: two co-occurring hapax-like words give phi ≈ 1. Phi's maximum is also bounded by the marginals.
- **Null model.** Shuffle word tokens across units while preserving unit lengths and word frequencies (curveball / swap randomisation). Keep only edges above the 95th–99th null percentile. Bootstrap the stanzas to show edge stability (edge width = bootstrap frequency).
- **Spanish preprocessing.** `tidytext::get_stopwords("es")` (snowball) and stopwords-iso remove *no, sin, nunca, dónde, nada*. Those words are semantically load-bearing here (negation, the title's interrogative), so keep a curated allowlist. Lemmatise with spaCy `es_core_news_lg` or Stanza rather than a Snowball stemmer, which over-conflates. Handle clitics (*dime*), diminutives (*cachito*), accents (normalise only for matching) and verb inflection (*jugarán → jugar*). Check lemmas by hand, since the vocabulary is small enough.
- **Graph styling.** Colour nodes by the song where the word is most frequent, or use pie nodes. Edge alpha = phi.

Sources: [pairwise_cor docs](https://search.r-project.org/CRAN/refmans/widyr/html/pairwise_cor.html), [TidyText §4.2](https://bookdown.org/Maxine/tidy-text-mining/counting-and-correlating-pairs-of-words-with-widyr.html), [widyr source](https://rdrr.io/cran/widyr/src/R/pairwise_cor.R).

## 4. Rigor for n=12, and the mastering caveat

**Inference at n=12.**

- With 12 songs, |r| > 0.576 is needed for p < .05, so power is poor. Prefer within-song time-series tests, where the sample is beats.
- Frames are autocorrelated. Use circular-shift or block permutation, never i.i.d. frame p-values.
- Use a song-level bootstrap for album-level CIs.
- Pre-register about 3–5 primary hypotheses. Apply Benjamini–Hochberg to secondary ones and label everything else exploratory.
- Report effect sizes with CIs, plus a parameter-sensitivity panel (hop, feature set, kernel width).
- "Agents agreed" is not evidence. LLM judges share training biases, so treat agent consensus as hypothesis generation that is followed by a test.

**Mastering.**

- The recording exists as the 1992 Warner/WEA CD and vinyl, and a 2019 remaster (24/96, vinyl and box set).
- Loudness, LRA, crest factor and spectral centroid/rolloff are largely properties of the **master**, not of the band. Tempo, beats, chroma/key and structure are essentially invariant across masters.
- Consequences:
  - Report dynamics conclusions per source and name the source.
  - If possible, run both masters. A dumbbell plot of LUFS/LRA for 1992 vs 2019 is itself an interesting figure.
  - Interpret within-album *relative* rank order, which is more robust than absolute values.
- **Vinyl rips** add inner-groove high-frequency loss and tracing distortion, so brightness correlates with *track position on the side*. That is a confound for any "the album darkens" claim; control for side position or use a digital source. The 2019 vinyl is also cut from a different master than the 1992 pressing.

Sources: [ProStudioMasters 2019 remaster](https://prostudiomasters.com/album/page/300611), [Remastered Vol. 2 box](https://shop.rockhall.com/es/products/mana-remastered-vol-2-5-lp-vinyl-lp-boxed-set).

## 5. Legal and ethical (not legal advice)

**Analysis.** Analysing lawfully obtained audio and lyrics for research is broadly covered:

- EU DSM Directive 2019/790 arts. 3–4: text-and-data-mining exceptions.
- Spain, LPI art. 32: quotation for analysis/criticism, attributed and proportionate.
- US: fair use for non-expressive, transformative analysis.

**What you can publish:**

- Derived, non-invertible features and plots: SSMs, curves, chroma heatmaps, network graphs.
- Short attributed lyric quotes, a few lines each, in service of the argument.
- Timestamps, so readers can listen on their own copy.
- Links to official streams or videos.

**Do not publish:**

- Audio clips, separated stems (especially vocals) or full or near-full lyrics.
- Datasets of the lyrics, or embeddings at a granularity that reconstructs the lines.
- Audio that is reconstructable from published features (avoid fine-grained spectrograms with phase).

State in the post where the lyrics came from and which master you used.

## 6. Concrete plan

**Phase 0: corpus.**
- Sources: 1992 CD rip plus the 2019 remaster if available; lyrics checked by ear against the recording.
- Write a pre-registration note with 3–5 hypotheses: H1 rhetorical boundaries ↔ novelty peaks; H2 cross-modal SSM correlation; H3 sequencing arc vs permutation; H4 chorus cadence closure.

**Phase 1: lyrics.**
- Clean the text, lemmatise and split into stanzas.
- Run widyr phi with the swap null and bootstrap.
- Embed lines and stanzas with OpenAI; build an album-wide UMAP and per-song lyric SSMs.
- LLM rhetorical coding (blind, 3 runs, measure agreement).

**Phase 2: audio.**
- Loudness (ffmpeg ebur128), beats/IBI, beat-synced chroma/Tonnetz/MFCC/centroid, HPSS ratio.
- SSM, Foote novelty and ruptures.
- Demucs vocals, then WhisperX word alignment.
- Essentia arousal/valence.

**Phase 3: linkage.**
- Hypothesis tests with appropriate nulls.
- Run the control album.
- Run the remaster comparison.

**Phase 4: agents.**
- Rounds of independent analysis, cross-examination, skeptic attack and revision.
- Stop when one finding passes all three tests: the null test, robustness (master and parameters), and the control-album check (not generic to pop).

**Figures:**
1. Album timeline strip: short-term LUFS + spectral centroid across 12 concatenated tracks, with track bands and both masters overlaid.
2. Per-song SSM grid (12 small multiples) with lyric-section ribbons on the axes.
3. Title track: audio SSM | lyric-embedding SSM side by side, plus the Mantel r and its null histogram.
4. Text-arc vs energy-arc overlay: rhetorical moves as shaded spans over LUFS/onset density/harmonic change, with aligned word ticks from WhisperX.
5. Phi network (ggraph FR layout), nodes coloured by song, edge width = bootstrap stability, edges filtered by the null.
6. Valence-mismatch scatter (lyric valence × audio arousal/valence), each song with a CI cross.
7. Sequencing test: observed statistic on the permutation histogram.
8. Tempo-stability ridgeline (local BPM per song).
9. Tonnetz trajectory or key-clarity plot for the chorus endings.

**Agent team (each receives artifacts, not the hypothesis):**
1. **MIR/DSP engineer:** feature validity, parameter choices, artefacts (Demucs bleed, beat-tracker octave errors).
2. **Musicologist (harmony and form, Latin rock/pop):** chord, cadence and section labels; checks claims against listening; judges musical plausibility.
3. **Production/mastering engineer:** what is due to the 1992 vs 2019 master, the recording practice (click or not) and vinyl artefacts.
4. **Spanish lyric/literary analyst:** rhetorical moves, the ecological discourse of 1992 Mexico, which quotes carry the argument; judges whether the text reading is close, not thematic paraphrase.
5. **Statistician:** nulls, multiplicity, effect sizes, the n=12 limit; vetoes any untested claim.
6. **Skeptic/red-team, ideally a different model family:** asks "would this hold for a random album or the control album?" and tries to reproduce or break each finding from the raw outputs.
7. **Editor/judge:** scores surviving findings on novelty × evidence × listenability and writes the claims ledger, separating measurement from interpretation.

Iteration rule: a finding that fails the control-album check is downgraded to "description".
