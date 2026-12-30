# Methods: 25 years of Queens of the Stone Age lyrics, and the sentence test

This file goes with two essays on [carlosdanieljimenez.com](https://carlosdanieljimenez.com/), one about the band's lyrics and one about the test with pairs of sentences that came out of that study. It holds the full record behind both. The older notes, on the context experiment of October 2026, exist only in Spanish, in [metodos.es.md](metodos.es.md).

## Study record

Until 29 December 2026, almost all of this record was folded into the end of the essay. That day the essay was split in two: [When the Refrain Drops Out](https://carlosdanieljimenez.com/post/2026-11-03-qotsa-from-loop-to-arc/), about the band's lyrics, and [Two Opposite Queries, One Answer](https://carlosdanieljimenez.com/post/2026-12-29-two-opposite-queries-one-answer/), about the test with pairs of sentences. This is the full record, plus the technical passages that no longer fit in either.

### Corpus

Eight studio albums, from *Queens of the Stone Age* (1998) to *In Times New Roman...* (2023): 90 tracks, 88 of them with lyrics (LRCLIB transcriptions; the Genius alternatives were kept to check sensitivity). Cut every six lines, they make 513 blocks, 2 to 12 per song, and 87 songs have at least three. The lyrics, the vectors, and the providers' responses stay in a private cache; the public JSON files hold only identifiers, derived metrics, labels, and low-dimensional coordinates.

### The cut

Until 29 December 2026, the essay said the lyrics had been split at their blank lines. They hadn't: the code cuts every six lines and skips the empty ones. Only 22 of the 513 blocks match a stanza in the transcription, and of the 341 cuts that can be checked, 251 fall inside one. Fifteen lyrics (4 early, 11 late) have no blank lines at all, and in the cut by stanzas each counts as a single block and stays out of the comparison. The comparison between early and late albums was repeated with thirteen other cuts in E5 large, E5 small, MiniLM, and TF–IDF, but not in OpenAI's models. The table gives the lowest and highest one-sided p of those four representations, how many of the eight novelty and recurrence tests survive correction (which for each cut also covers the four drift tests), and, over the whole catalog, each representation's median drift. The permutations were drawn again, so the published row can differ in the third decimal. The full results are in [this JSON](cut-sensitivity.json).

| Cut | Blocks | Novelty (p) | Recurrence (p) | Survive correction | Drift percentile |
| --- | :---: | :---: | :---: | :---: | :---: |
| Every 3 lines | 985 | < 0.001 to 0.006 | < 0.001 to 0.001 | 8 of 8 | 71–80 |
| Every 4 lines | 748 | 0.005 to 0.015 | < 0.001 to 0.011 | 8 of 8 | 70–79 |
| Every 5 lines | 609 | 0.013 to 0.142 | 0.002 to 0.460 | 2 of 8 | 73–81 |
| **Every 6 lines (published)** | 513 | < 0.001 to 0.015 | < 0.001 to 0.094 | 7 of 8 | 69–81 |
| Every 6, starting 1 to 5 lines later | 528–591 | 0.002 to 0.550 | < 0.001 to 0.336 | 1 to 4 of 8 | 73–90 |
| Every 7 lines | 446 | 0.033 to 0.175 | 0.001 to 0.930 | 2 of 8 | 70–79 |
| Every 8 lines | 391 | 0.031 to 0.394 | 0.769 to 0.977 | 0 of 8 | 62–79 |
| Every 10 lines | 328 | 0.017 to 0.502 | 0.997 to 1.000 | 0 of 8 | 62–83 |
| The transcription's stanzas (73 lyrics; 71 for drift) | 563 | 0.006 to 0.099 | 0.015 to 0.021 | 0 of 8 | 35–52 |
| Those stanzas, or 6 lines where there are none | 647 | 0.002 to 0.013 | < 0.001 to 0.003 | 8 of 8 | 40–54 |

Repeated lines don't depend on the cut: their median falls from 35% on the first three albums to 24% in 2005–2007 and 21% on the last three (p = 0.0002). From the first album to the last, it falls from 35% to 17%. The lyric of "Fortress" has no blank lines, and eleven other cuts change it. Under all of them it keeps its sign in the four models, although in E5 small ρ gets as low as 0.07. In BGE-M3 the largest p is 0.0302, and the song survives correction under three of the twelve: the published one (q = 0.0496), the three-line one (0.020), and the six-line one that starts a line later (0.043).

Drift had also produced the claim that in every era, neighboring stanzas resemble each other more than distant ones. With six-line blocks they do: in those four representations, a typical lyric lands between the 69th and 81st percentile of its own shuffled versions, where chance would leave it at the 50th. With the transcription's own stanzas, it falls to somewhere between the 35th and the 52nd. Most likely the cut was supplying the resemblance, by splitting a stanza in two and leaving the halves in neighboring blocks, and the claim was withdrawn. With eight lines, novelty and recurrence go too, probably because a block that long mixes the refrain with whatever surrounds it.

### Representations

OpenAI `text-embedding-3-small` and `-large` at 1,024 dimensions (October 2026) and at native dimension (3 November 2026; 21,822 tokens per model, USD 0.0033 in total), with Matryoshka prefixes of 512 and 256. Locally, `multilingual-e5-large-instruct`, `multilingual-e5-small`, and `paraphrase-multilingual-MiniLM-L12-v2` (256-token window), plus `BAAI/bge-m3`, added for the axes and the sentence test. TF–IDF uses unigrams and bigrams. The six main representations rank the songs almost identically on novelty (ρ from 0.77 to 0.97).

### Trajectories

A stanza's **novelty** is its distance to the earlier stanza it most resembles, relative to the average distance between stanzas in that song. Below 0.5, the stanza counts as a return, and the share of returns is **recurrence**. **Drift** asks whether stanzas that sit further apart in the lyric also sit further apart in vector space, and compares the result with what the same stanzas give when they're shuffled.

| Measure | What it asks | From 1998–2002 to 2013–2023 | Survive among 18 tests | Survive among 116 |
| --- | --- | --- | :---: | :---: |
| Novelty | Does each stanza bring new material? | Rises in all 6 representations (p from < 0.001 to 0.014) | 6 of 6 | 4 of 6 |
| Recurrence | Does a stanza return to an earlier one? | Falls in all 6, and by more than chance in 5 (E5 small: p = 0.094) | 5 of 6 | 4 of 6 |
| Drift | Are distant stanzas farther apart than neighboring ones? | No detectable change (p from 0.068 to 0.78) | 0 of 6 | 0 of 6 |

The last two columns correct for running many tests at once, because with that many, one can come out well by luck. One counts only the 18 in this table; the other, the study's 116 main tests. The more lines a lyric repeats, the lower its novelty tends to be (ρ from −0.59 to −0.75). There's no sign that drift changes over the years, or that it's any different in the 14 lyrics where both readers see an arc.

Looking at how far a song ends up from where it started doesn't help either. "Feel Good Hit of the Summer" ends almost where it began, as you'd expect, but "Regular John," the song that opens the first album, ends farther from its beginning than "Fortress" does. The plane below suggests the opposite, because it flattens more than a thousand dimensions into two and keeps only 8% of the variation.

![Stanza paths in a PCA plane for three periods, all starting at the origin, with six highlighted songs](../../static/img/qotsa-evolution/trajectory-pca.svg)

*E5 large. Every trajectory starts at the origin (hollow dot) and ends at the filled dot. The plane retains only 8% of the variation: it is a view, not the measurement.*

Drift is the Spearman correlation between $|i - j|$ and $1 - \cos(v_i, v_j)$, turned into a percentile against reorderings of the same stanzas (all of them up to six stanzas, 2,000 random ones above that): between 74% and 82% of the lyrics exceed 0.50, between 8% and 20% reach 0.95, and the medians by period run from 0.67 to 0.84. Periods are compared with 20,000 permutations within thirds of stanza count, and the 18 tests in this family are corrected together (BH-FDR). Novelty rises in all six representations (one-sided p from < 0.001 to 0.014, q ≤ 0.025; with only the two ends, p from 0.0002 to 0.020). The fall in recurrence is significant in five (q ≤ 0.025) and, with only the two ends, in four (E5 large lands at p = 0.051 and E5 small at 0.070). In E5 small its median drops to 0 in the middle period and then climbs again. The 14 lyrics with an arc are compared with the other 73 by a two-sided Mann–Whitney test, and their drift can't be told apart from the rest (p from 0.43 to 0.94). Late-minus-early novelty does rise from the early albums to the late ones in five of six representations after correction (in E5 small, q = 0.051), because the closing refrains of the early albums pull their final novelty down. But on a clean path from pole to pole it equals 0.000 both ways, and it doesn't pick out the lyrics with an arc (p from 0.57 to 0.98).

### Dimensions and albums

In OpenAI's models each stanza had to fit in 1,024 numbers, and that might not be enough to hold the relation between two passages. So the same blocks were requested at full dimension, 1,536 and 3,072, and then cut down as far as 256, which these vectors allow because the first numbers in the list carry most of the load.

![Dot plot of novelty, recurrence and drift differences for text-embedding-3-small and -large at 256, 512, 1024 and native dimensions](../../static/img/qotsa-evolution/openai-dimensions.svg)

*Each row is one OpenAI model at one dimension. Filled dot: p < 0.05. All 16 differences in novelty and recurrence also survive correction among the 24 comparisons between eras, which are the first three columns. Hollow dot: no detectable difference.*

On these measures, 256 dimensions lead to the same conclusion as 3,072. But none of them asks who does what to whom. The closest thing was a set of twelve sentence triplets (a starting sentence, one that says the same thing, and one that says something different). Those were only run at 1,024 dimensions, and both models missed the two triplets in which the participants trade places. Whether a longer vector would help there is still an open question. So is whether the trouble comes from training, which tends to pull together texts about the same thing even when the relation between their actors is reversed.

Across OpenAI's eight variants, the 16 differences between eras in novelty and recurrence survive correction among their 24 tests, and drift doesn't shift (p from 0.24 to 0.73). None of another 24 tests picks out the lyrics with an arc (p from 0.38 to 1.00). Song by song, novelty at 256 dimensions correlates with novelty at native dimension at 0.95 in `large` and 0.97 in `small`. In the neural models, the center of one album sits somewhat farther from another's the more years separate them (ρ from 0.26 to 0.34; in TF–IDF, −0.02), but with eight albums none of those correlations can be told apart from chance (exhaustive permutation, p from 0.07 to 0.12 in the neural ones).

![Six panels place the center of each album's stanzas on the catalog's first two principal components, connected in release order](../../static/img/qotsa-evolution/catalogue-pca-centroids.svg)

*Each dot is the center of one album's stanzas. Rust, violet and green: early, middle and late periods.*

### All the tests together

The 116 main tests are 18 on trajectories, 48 on OpenAI's dimensions, 14 on the readers, 12 on the song axes, and 24 on the catalog axes; six appear twice, and without them the counts for novelty, recurrence, and drift don't change. With all of them corrected at once, novelty lands just outside in `large` and TF–IDF (q = 0.052), and so does recurrence in E5 large (0.053); in E5 small, recurrence comes out at 0.23. Of the 16 differences between eras across OpenAI's dimensions, 10 are left. The checks in this paragraph and the next two are in [this JSON](robustness-checks.json).

### Albums as the unit

The tests treat every song as independent, and songs come in albums. The first three albums against the last three can be split in only 20 ways, so p can't go below 0.05, and no measure gets below 0.10, repeated lines included. Spreading the three periods over the eight albums gives 560: the fall in repeated lines has p = 0.005; novelty goes below 0.05 in E5 large (0.046) and E5 small (0.039), and recurrence in `small` (0.018), `large` (0.016), and TF–IDF (0.004). These p-values are uncorrected. Songs on the same album are hardly more alike than songs on other albums from their period (intraclass correlation from −0.06 to 0.10).

### Novelty without the repeated lines

With the share of repeated lines in the regression, between 32% and 60% of the rise is left when the log of the stanza count is controlled for, and between 24% and 53% with the thirds this essay uses. The other test deletes every line that has already appeared, cuts the lyric again, and recomputes the vectors: 30% is left in E5 large, 28% in E5 small, 4% in TF–IDF, and 1% in MiniLM, and in none of them can it be told apart from chance (p from 0.078 to 0.94). OpenAI's models weren't rerun.

### Reversal and axes

Reversing the 87 lyrics with at least three stanzas changes both drift and the relative distance between first and last stanza by 0.000, in all four local models. On the clean synthetic path, six stanzas between two poles 60° apart, drift is 0.973 both ways and ρ along the axis is +1.000 and −1.000 (percentiles 0.999 and 0.001). Over 100 noisy paths of eight stanzas in 384 dimensions (σ = 0.04), mean drift is 0.8985 both ways and mean ρ is +0.9998 and −0.9998. Each pole is defined by four anchor sentences in English, written after reading the song. The table gives ρ and, in parentheses, p: one-sided for the three expected turns and two-sided for the controls, over every possible order of the stanzas (for "Un-Reborn Again," which has twelve, over two million random ones).

| Song | E5 large | E5 small | MiniLM | BGE-M3 |
| --- | :---: | :---: | :---: | :---: |
| "Fortress" (turn) | 0.617 (0.043) | 0.667 (0.029) | 0.467 (0.106) | 0.833 (0.0041) |
| "Un-Reborn Again" (turn) | 0.315 (0.160) | 0.545 (0.036) | 0.559 (0.032) | 0.280 (0.190) |
| "I Sat by the Ocean" (turn) | 0.300 (0.342) | −0.400 (0.775) | −0.100 (0.608) | 0.100 (0.475) |
| "Feel Good Hit of the Summer" (control) | 0.400 (0.750) | −0.400 (0.750) | 0.400 (0.750) | −0.400 (0.750) |
| "Sick, Sick, Sick" (control) | −0.600 (0.097) | −0.250 (0.521) | −0.100 (0.810) | −0.017 (0.982) |
| "Villains of Circumstance" (control) | 0.257 (0.658) | 0.314 (0.564) | −0.029 (1.000) | 0.371 (0.497) |

Of the twelve turn tests, only "Fortress" with BGE-M3 survives correction (q = 0.0496; with 2,000 random orders, 0.042 had been published). With the same stanza removed in all four models, q runs from 0.064 to 0.143 in eight of the nine cases and drops to 0.032 when the fourth is missing. Of the twelve control tests, four couldn't have failed: with the four stanzas of "Feel Good Hit of the Summer," the lowest possible two-sided p is 0.083. The three catalog axes don't separate the eras with any model (two-sided p from 0.12 to 0.90). On two of them, from keeping still to offering a deal and from keeping to letting go, the 14 lyrics with an arc advance less than the other 73 in all four models. That difference survives correction only once, on the axis from keeping to letting go with MiniLM (p = 0.0015, q = 0.036).

The three catalog axes run from keeping still to offering a deal with conditions, from doubting appearances to testing trust, and from keeping a trace to letting it go. The first comes closest to the definition of an arc. Of the eight differences between the lyrics with an arc and the rest on those two axes, only one survives correction, so the others may be chance. If they aren't, the axes and the readers aren't measuring the same thing, and these data can't say which of the two comes closer to an arc.

### Sentence test

The results are told in their own essay, [Two Opposite Queries, One Answer](https://carlosdanieljimenez.com/post/2026-12-29-two-opposite-queries-one-answer/), and the code and data are in [synthetic-relational-benchmark](synthetic-relational-benchmark/README.md). There are 210 pairs of sentences with the same words and the relation reversed. Each sentence is looked up with two queries: if the key went from Nadia to Omar, one follows the order of the right sentence, *Nadia gave Omar the spare key* (congruent), and the other says the same thing in the order of the wrong one, *Omar received the spare key from Nadia* (incongruent). One of the pairs is "Fortress" in miniature: Tessa offers shelter to Devon, or Devon offers it to Tessa. It was left out of the 70 confirmed ones because, with the query in the passive, it made no difference to the auditor who was sheltering whom.

Roles cover agent and patient, transfers, and asymmetric social verbs; order covers `before`/`after` and causal chains; condition covers `if`/`then` and `only if` (*The vault opens only if two officers enter their keys* and its converse). The two sentences in each pair have the same words, verified in code, and half of the 840 comparisons are congruent. The auditor was an inference model, `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`. On the 65 condition pairs it didn't confirm, what it mostly does is take the converse as equivalent (129 of the 197 rejected comparisons). On the 56 order pairs, it doesn't accept the correct paraphrase (107 of 142), and the same goes for the 19 role pairs (39 of 48).

The 70 pairs the auditor confirmed, which the protocol makes the primary set:

| Model (all local) | Type | Overall, 70 pairs [95% CI] | Roles (51) | Order (14) | Congruent / incongruent (gap) | All 4 of a pair | Overall, all 210 |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: |
| Word overlap | Baseline | 0.500 [0.500, 0.500] | 0.500 | 0.500 | 0.500 / 0.500 (0.000) | 0.0% | 0.500 |
| Position in the sentence | Baseline | 0.500 [0.500, 0.500] | 0.500 | 0.500 | 1.000 / 0.000 (+1.000) | 0.0% | 0.500 |
| TF–IDF (1–2 grams) | Baseline | 0.514 [0.493, 0.536] | 0.520 | 0.500 | 0.579 / 0.450 (+0.129) | 0.0% | 0.506 |
| `multilingual-e5-small` | Bi-encoder | 0.582 [0.543, 0.625] | 0.598 | 0.482 | 0.571 / 0.593 (−0.021) | 10.0% | 0.538 |
| `paraphrase-multilingual-MiniLM-L12-v2` | Bi-encoder | 0.571 [0.529, 0.614] | 0.613 | 0.411 | 0.700 / 0.443 (+0.257) | 4.3% | 0.550 |
| `BAAI/bge-m3` | Bi-encoder | 0.611 [0.564, 0.657] | 0.642 | 0.429 | 0.857 / 0.364 (+0.493) | 14.3% | 0.610 |
| `multilingual-e5-large-instruct` | Bi-encoder | 0.732 [0.679, 0.786] | 0.804 | 0.411 | 0.857 / 0.607 (+0.250) | 30.0% | 0.671 |
| `cross-encoder/ms-marco-MiniLM-L-6-v2` | Reranker | 0.561 [0.507, 0.611] | 0.627 | 0.286 | 0.836 / 0.286 (+0.550) | 5.7% | 0.556 |
| `BAAI/bge-reranker-v2-m3` | Reranker | **0.932** [0.900, 0.961] | 0.926 | 0.929 | 0.971 / 0.893 (+0.079) | 77.1% | 0.826 |

On the 14 confirmed pairs about what happened first, all four embedding models fall below chance, from 0.411 to 0.482. Over all 70 order pairs, half of them about cause and effect, they run from 0.450 to 0.525. When the query tells things in the order of the wrong sentence, three of the four lose between 25 and 49 points on the 70 confirmed pairs, of all types (on all 210, between 16 and 29). The fourth, E5 small, loses none, but it stays at 0.582. BGE's reranker gets all four comparisons right in 54 of the 70 pairs.

On the 70 confirmed pairs, BGE's reranker beats BGE-M3 by 0.321 (95% CI by pair, over 10,000 resamples, [0.271, 0.371]), and on the other 140, by 0.164 ([0.125, 0.204]). When the two input orders are averaged, it reaches 0.961, with 62 of the 70 pairs complete. On the five condition pairs, the embedding models score between 0.600 and 0.900, and five pairs aren't enough to conclude anything. The other table the protocol asks for, as a sensitivity check, uses all 210:

| All 210 pairs | Overall [95% CI] | Roles | Order | Condition | `if` / `only if` | Congruent / incongruent (gap) | All 4 of a pair |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Word overlap | 0.500 [0.500, 0.500] | 0.500 | 0.500 | 0.500 | 0.500 / 0.500 | 0.500 / 0.500 (0.000) | 0.0% |
| Position in the sentence | 0.500 [0.500, 0.500] | 0.500 | 0.500 | 0.500 | 0.500 / 0.500 | 1.000 / 0.000 (+1.000) | 0.0% |
| TF–IDF (1–2 grams) | 0.506 [0.496, 0.515] | 0.518 | 0.500 | 0.500 | 0.500 / 0.500 | 0.533 / 0.479 (+0.055) | 0.0% |
| `multilingual-e5-small` | 0.538 [0.519, 0.558] | 0.582 | 0.482 | 0.550 | 0.607 / 0.493 | 0.543 / 0.533 (+0.010) | 5.7% |
| `paraphrase-multilingual-MiniLM-L12-v2` | 0.550 [0.520, 0.580] | 0.604 | 0.450 | 0.596 | 0.800 / 0.393 | 0.631 / 0.469 (+0.162) | 10.5% |
| `BAAI/bge-m3` | 0.610 [0.582, 0.639] | 0.618 | 0.514 | 0.696 | 0.900 / 0.493 | 0.752 / 0.467 (+0.286) | 15.7% |
| `multilingual-e5-large-instruct` | 0.671 [0.642, 0.701] | 0.768 | 0.525 | 0.721 | 0.864 / 0.579 | 0.755 / 0.588 (+0.167) | 22.9% |
| `cross-encoder/ms-marco-MiniLM-L-6-v2` | 0.556 [0.527, 0.586] | 0.618 | 0.468 | 0.582 | 0.771 / 0.393 | 0.769 / 0.343 (+0.426) | 8.1% |
| `BAAI/bge-reranker-v2-m3` | **0.826** [0.799, 0.852] | 0.907 | 0.761 | 0.811 | 0.921 / 0.700 | 0.900 / 0.752 (+0.148) | 50.0% |

Over all 210, the four embedding models fall below 0.48 on `before`/`after`. On condition, the wording seems to matter. If the sentence says *if the server overheats* and the query says *whenever the server gets too hot*, both put the marker right before the condition; with *only if*, the query has to put it another way, and every model drops. BGE's reranker beats BGE-M3 by 0.217 ([0.183, 0.250]; p = 0.0001, q = 0.00016), and with the two input orders averaged it reaches 0.850, with 55.7% of the pairs complete. MS MARCO MiniLM is 0.006 away from MiniLM ([−0.026, 0.037], p = 0.77).

E5 large's instruction was *Given a query, retrieve the passage that expresses the exact same relation*. With it, the model scores 0.732 on the 70 pairs and 0.671 on all 210. With its authors' web-search instruction, 0.704 and 0.661; with their similar-text one, 0.732 and 0.670; with none, 0.736 and 0.688. None of those differences can be told apart from chance (p from 0.19 to 1). Everything ran locally, with no paid calls and with 64-bit dot products; an initial float16 run gave E5 large 37 rounding ties, which moved its score by 0.002.

#### Repeated answers and word order

These counts weren't in the protocol. They were made on 29 December 2026 from the scores already published, after the results had been seen. A pair counts as a repeated answer when all four queries pick the same sentence (a tie doesn't count), and as following word order when all four pick the sentence that names things in the query's order. Both give exactly two right out of four, so accuracy can't tell them apart. A coin would repeat its answer in one pair out of eight (1.75 of 14, 8.75 of 70, and 26 of 210) and follow word order in one out of sixteen (0.9, 4.4, and 13). In parentheses is the 95% Wilson interval, which assumes independent pairs and doesn't account for the fact that no person has reviewed them.

The same answer to all four queries:

| Model | 14 on order, confirmed | The other 56 on order | All 70 on order | 70 on roles | 70 on condition | 70 confirmed | All 210 |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| E5 small | 11 (52–92%) | 48 | 59 (74–91%) | 48 (57–78%) | 59 (74–91%) | 49 (58–79%) | 166 (73–84%) |
| MiniLM | 9 (39–84%) | 42 | 51 (61–82%) | 27 (28–50%) | 35 (39–61%) | 31 (33–56%) | 113 (47–60%) |
| BGE-M3 | 6 (21–67%) | 30 | 36 (40–63%) | 5 (3–16%) | 30 (32–55%) | 11 (9–26%) | 71 (28–40%) |
| E5 large | 9 (39–84%) | 39 | 48 (57–78%) | 10 (8–24%) | 31 (33–56%) | 13 (11–29%) | 89 (36–49%) |
| MS MARCO MiniLM | 1 (1–31%) | 13 | 14 (12–31%) | 6 (4–17%) | 34 (37–60%) | 8 (6–21%) | 54 (20–32%) |
| BGE reranker | 0 (0–22%) | 11 | 11 (9–26%) | 0 (0–5%) | 19 (18–39%) | 0 (0–5%) | 30 (10–20%) |

The query's word order in all four:

| Model | 14 on order, confirmed | The other 56 on order | All 70 on order | 70 on roles | 70 on condition | 70 confirmed | All 210 |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| E5 small | 0 (0–22%) | 2 | 2 (1–10%) | 1 (0–8%) | 0 (0–5%) | 0 (0–5%) | 3 (0–4%) |
| MiniLM | 0 (0–22%) | 5 | 5 (3–16%) | 10 (8–24%) | 0 (0–5%) | 5 (3–16%) | 15 (4–11%) |
| BGE-M3 | 0 (0–22%) | 1 | 1 (0–8%) | 37 (41–64%) | 0 (0–5%) | 26 (27–49%) | 38 (13–24%) |
| E5 large | 0 (0–22%) | 3 | 3 (1–12%) | 6 (4–17%) | 0 (0–5%) | 3 (1–12%) | 9 (2–8%) |
| MS MARCO MiniLM | 2 (4–40%) | 16 | 18 (17–37%) | 31 (33–56%) | 0 (0–5%) | 21 (21–42%) | 49 (18–30%) |
| BGE reranker | 0 (0–22%) | 4 | 4 (2–14%) | 6 (4–17%) | 0 (0–5%) | 3 (1–12%) | 10 (3–9%) |

All four right:

| Model | 14 on order, confirmed | The other 56 on order | All 70 on order | 70 on roles | 70 on condition | 70 confirmed | All 210 |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| E5 small | 0 (0–22%) | 0 | 0 (0–5%) | 5 (3–16%) | 7 (5–19%) | 7 (5–19%) | 12 (3–10%) |
| MiniLM | 0 (0–22%) | 0 | 0 (0–5%) | 1 (0–8%) | 21 (21–42%) | 3 (1–12%) | 22 (7–15%) |
| BGE-M3 | 0 (0–22%) | 1 | 1 (0–8%) | 7 (5–19%) | 25 (26–47%) | 10 (8–24%) | 33 (11–21%) |
| E5 large | 0 (0–22%) | 2 | 2 (1–10%) | 21 (21–42%) | 25 (26–47%) | 21 (21–42%) | 48 (18–29%) |
| MS MARCO MiniLM | 0 (0–22%) | 0 | 0 (0–5%) | 2 (1–10%) | 15 (13–32%) | 4 (2–14%) | 17 (5–13%) |
| BGE reranker | 10 (45–88%) | 9 | 19 (18–39%) | 50 (60–81%) | 36 (40–63%) | 54 (66–85%) | 105 (43–57%) |

The points of accuracy each model loses when the query tells things in the order of the wrong sentence:

| Model | 70 confirmed | Roles (51) | Order (14) | Condition (5) | All 210 | Roles (70) | Order (70) | Condition (70) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| E5 small | −2 | −6 | 11 | 0 | 1 | −4 | 6 | 0 |
| MiniLM | 26 | 30 | 18 | 0 | 16 | 34 | 17 | −2 |
| BGE-M3 | 49 | 66 | 7 | 0 | 29 | 68 | 7 | 11 |
| E5 large | 25 | 31 | 11 | 0 | 17 | 32 | 12 | 6 |
| MS MARCO MiniLM | 55 | 61 | 50 | 10 | 43 | 66 | 52 | 9 |
| BGE reranker | 8 | 15 | −14 | 0 | 15 | 19 | 15 | 11 |

On the 70 confirmed pairs, MiniLM, BGE-M3, and E5 large lose between 25 and 49 points; on all 210, between 16 and 29. On roles and on order, the drop is much the same in both sets. What changes is the mix: word order misleads most on roles, which are 51 of the 70 and only a third of the 210.

The 140 order and condition pairs are always queried with the same templates, two per subtype, and only the 70 role pairs have paraphrases of their own:

| Subtype | Congruent query | Incongruent query |
| --- | --- | --- |
| `before` | *First …, and afterward …* | *… only after …* |
| Cause and effect | *… brought about …* | *… resulted from …* |
| `if` / `then` | *Whenever …, …* | *… whenever …* |
| `only if` | *For … to …, … must …* | *… must … for … to …* |

Other wordings might change the counts. And in those pairs the congruent query always uses the first template and the incongruent one the second, so the gap between the two mixes word order with the way the question is put.

#### Blind review by four models

This isn't human validation: no person has validated any pair. On December 29, 2026, with the results already published, four language models from different families (`gemini-4-neon`, `grok-4.7`, `muse-wonder-1.0`, and Claude Opus) judged the 840 comparisons. They were given the query and the two sentences, in an order drawn at random. They weren't shown the type of pair, the expected answer, the scores, or the auditor's verdict. They could pick one sentence, both, or neither. The criteria, the sheets, the answers, and the recount are in [blind-review](synthetic-relational-benchmark/blind-review/README.md).

Of the 3,360 judgments, 2,736 picked a sentence, and 2,734 times it was the expected one. In the other 624 they answered that neither would do (621) or that both would (3), and in 617 the reason was that the query added, left out, or changed something. A pair passes unanimously if all four models pick the expected sentence for its four queries, and by majority if at least three do for each query:

| Pairs | Unanimously | By majority | Don't pass |
| --- | :---: | :---: | :---: |
| All 210 | 64 | 112 | 34 |
| The 70 the auditor confirmed | 30 | 36 | 4 |
| The 140 it didn't confirm | 34 | 76 | 30 |

The rule written beforehand used only three families, without Claude, as a precaution: a commit from the day the pairs were written has it as co-author, though it doesn't touch them. With three or with four, the same pairs pass. There is no record of which model wrote them, so the other families can't be ruled out either.

Agreement on which paraphrases fail is close to chance. By query, Krippendorff's alpha is 0.04 with the four families and −0.04 without Claude; by pair, 0.04 and −0.10. Gwet's AC1 comes out higher (0.68 by query) because almost every answer is the expected one, and it doesn't say that they agree on which ones aren't. Gemini and Claude are the only two that agree much (κ of 0.67 by pair). The other pairings run from 0.00 to 0.16, and each model against the auditor, from 0.02 to 0.20.

Almost all the disputes come from Grok. It accepted 66 pairs, against 174 for Gemini, 190 for Claude, and 206 for Muse, and in 109 of the 112 that pass by majority it's the only one to object. Without it, alpha rises to 0.25 by query and 0.36 by pair. It also changed how strict it was between sessions: it didn't accept 74% of the queries on sheets 1 to 4, 46% on 5 to 8, and 44% on 9 to 12, although the order was random. In practice, the 64 are nearly all the pairs Grok accepted. The pair about the hatch, which opens the essay, passes by majority: Grok objects that shutting a hatch isn't sealing it. The other three the essay quotes pass unanimously, including the one about Tessa and Devon, which the auditor had left out.

Accuracy on the 64, and on the 176 you get by adding the 112, with the points lost when the query tells things in the order of the wrong sentence:

| Model | 64 unanimous [95% CI] | 176 by majority [95% CI] | Auditor's 70 | All 210 | Drop on the 64 | Drop on the 176 | Drop on the 70 |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| E5 small | 0.543 [0.500, 0.586] | 0.544 [0.523, 0.567] | 0.582 | 0.538 | −1 | 1 | −2 |
| MiniLM | 0.570 [0.512, 0.629] | 0.551 [0.518, 0.584] | 0.571 | 0.550 | 17 | 18 | 26 |
| BGE-M3 | 0.621 [0.570, 0.672] | 0.611 [0.580, 0.642] | 0.611 | 0.610 | 34 | 30 | 49 |
| E5 large | 0.707 [0.648, 0.762] | 0.675 [0.642, 0.707] | 0.732 | 0.671 | 18 | 17 | 25 |
| MS MARCO MiniLM | 0.578 [0.527, 0.633] | 0.547 [0.516, 0.580] | 0.561 | 0.556 | 44 | 43 | 55 |
| BGE reranker | 0.852 [0.805, 0.898] | 0.849 [0.821, 0.876] | 0.932 | 0.826 | 13 | 13 | 8 |

BGE's reranker beats BGE-M3 by 0.230 on the 64 ([0.176, 0.285]) and by 0.239 on the 176 ([0.205, 0.273]), against 0.321 on the auditor's 70. On the 64, E5 small's interval starts at 0.500, so it can't be clearly told apart from a coin.

The pairs in which each model gives all four queries the same answer:

| Model | 64, order (12) | 64, condition (24) | 64, roles (28) | 176, order (48) | 176, condition (62) | 176, roles (66) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| E5 small | 9 | 22 | 17 | 40 | 52 | 46 |
| MiniLM | 6 | 10 | 13 | 32 | 32 | 25 |
| BGE-M3 | 6 | 14 | 1 | 23 | 29 | 5 |
| E5 large | 10 | 9 | 2 | 35 | 28 | 9 |
| MS MARCO MiniLM | 2 | 13 | 2 | 8 | 31 | 6 |
| BGE reranker | 2 | 5 | 0 | 5 | 15 | 0 |

Over all 210, order is where the answer repeats most, tied with condition in E5 small. On the 64 that only shows clearly in E5 large. BGE-M3 and E5 small repeat more on condition, and MiniLM about equally on both. With 12 order pairs, neither can be claimed. On the 176, order is ahead in MiniLM and E5 large, and the two types are level in BGE-M3 and E5 small.

Whoever wrote the criteria already knew the essay and its results. Gemini, Grok, and Muse worked on the same machine as the repository, with instructions to read only the criteria and the sheets and nothing to stop them reading more; Claude ran with no tools. The intervals don't account for the disagreement over which pairs are valid.

#### Known errors in the pairs

- **COND_028.** The sentence says the soil's acidity drops too low (*the soil acidity drops too low*), and the four queries say the earth becomes too acidic (*earth becomes overly acidic*), which is the opposite.
- **ORDER_057.** The sentence is about an overload of the gateway (*the gateway overload*), and the four queries are about the billing service being overwhelmed (*the billing service getting overwhelmed*), which is a different component.

Neither is among the 70 the auditor confirmed, and neither passed the review. They stay in `items.json` uncorrected, so the published figures can be reproduced. Without them, the accuracy that changes most over the other 208 is the BGE reranker's, from 0.826 to 0.829.

### Probes

They were designed after seeing the results, and they use all 210 pairs. They're trained with five folds grouped by pair, with scalers and regularization fitted on training data only, and a control that never sees the query scores exactly 0.500 in all four models.

| Accuracy | E5 small | MiniLM | BGE-M3 | E5 large |
| --- | :---: | :---: | :---: | :---: |
| Cosine | 0.538 | 0.550 | 0.610 | 0.671 |
| Weighted cosine | 0.524 | 0.520 | 0.602 | 0.646 |
| Bilinear, over 32 components | 0.515 | 0.518 | 0.531 | 0.548 |
| Siamese network with 128 units | 0.523 | 0.540 | 0.633 | 0.693 |
| Same network, on an unseen subtype | 0.488 | 0.440 | 0.595 | 0.669 |
| Same network, on order only | 0.471 | 0.479 | 0.525 | 0.564 |

### Readers

Mini is GPT-5.4 mini, and Haiku is Claude Haiku 4.5. They looked for eight topics first, and then for six subtopics written after exploring the corpus. The arcs come from what a lyric does with those subtopics.

`gpt-5.4-mini` and `claude-haiku-4-5-20251001`, with no title, artist, or year. The eight topics and a first set of arc labels come from the first rubric; the six subtopics were written after exploring the catalog. There are 20,000 permutations, within thirds of word count. The logistic regression controls for log word count and the share of repeated lines. The q-values correct for 14 tests.

| Lyrics with an arc | Mini | Haiku | Both |
| --- | :---: | :---: | :---: |
| 1998–2002, 2005–2007, 2013–2023 | 2/34, 2/25, 12/29 | 10/34, 11/25, 18/29 | 2/34, 1/25, 11/29 |
| Shuffling all three periods, p (q) | 0.002 (0.010) | 0.027 (0.048) | 0.003 (0.010) |
| Only the two ends, p | 0.038 | 0.056 | 0.051 |
| Odds ratio per decade, year only | 3.68 | 1.79 | not computed |
| Controlling for length and repetition [95% CI] | 2.35 [0.975, 5.663] | 1.13 [0.571, 2.240] | 2.20 [0.871, 5.541] |
| Same, p (q) | 0.057 (0.089) | 0.725 (0.725) | 0.096 (0.122) |
| First rubric, 1998–2002 to 2013–2023 | 22/34 to 27/29 (p = 0.013) | 9/34 to 7/29 (p = 0.629) | not computed |

Of the 33 disagreements over what a lyric does with a subtopic, the 16 between "kept" and "attempted" break down like this: six about holding on to the other person, three about offered shelter, two about credibility and promise, two about the remedy, two about traces, and one about the self as a price. Mini left 10 of its 153 developments unclear, and Haiku none. Neither reader marked the turn in "I Sat by the Ocean," though the rubric had a box for an image that comes back in a different role.

The disagreement has a shape. Mini sees an arc in 16 songs and Haiku in 39, and 14 of Mini's are among Haiku's. With totals that far apart, κ couldn't have gone above 0.44: even if all 16 of Mini's were on Haiku's list, that list would have 23 left over. Of the 33 disagreements above, 16 are the same argument: for one reader the subtopic is kept, for the other it's attempted. In the eight lyrics from 2005–2007 that are among the longest in the catalog, they agree on no arc; Haiku on its own sees four.

On their own they slip too. In another test, Mini was given the exact lines of "Feel Good Hit of the Summer" and accepted as supported a description in which someone changes their conduct step by step. The lines it cited exist, and they're a list.

In twelve of the fourteen lyrics where both see an arc, they also agree on the subtopic. Four report a change or give an image a different meaning, and only partway: in "Emotion Sickness" the fever breaks, but nothing says what broke it. In two more, one reads an attempt where the other reads a fact. The remaining six are attempts with no outcome: three try a remedy and three offer shelter.

### Subtopics

![Eight topics and six subtopics, album by album, on an axis of real years; topic rows are nearly flat while offered shelter, credibility and traces rise](../../static/img/qotsa-evolution/topics-timeline.svg)

*Green: topics from the first rubric. Rust: subtopics written later, each under the topic that rises most, in proportion, when that subtopic appears. Shaded ribbon: disagreement between the two readers.*

Averaging the two readers, traces of a bond rise from 24% to 43% of the lyrics. Within credibility, doubting appearances falls by about half in both, while two categories grow: promises or assurances, and accusations or withdrawn trust. In Haiku, erased traces go from 3 lyrics to 11 and kept ones from 8 to 7; Mini marks few. The two readers mark rejected, failed, or costly remedies in both eras, from "You Would Know" (1998) to "Sicily" (2023), though the count depends on borderline cases.

![Dumbbell chart by reader showing how the share of specific mechanisms within credibility, traces and remedy changes between the early and late albums](../../static/img/qotsa-evolution/mechanism-shift.svg)

*Outline: 1998–2002. Filled: 2013–2023.*

### Close reading and retrieval

In each of the six closely read songs, an early passage and a late one were compared with two descriptions written for that song: A, the starting position, and B, the turn.

![Six panels show early and late margins between two descriptions for each song at windows of one, three and six lines](../../static/img/qotsa-evolution/arc-endpoints.svg)

*OpenAI large. Hollow circle: early passage. Filled dot: late passage. Right of zero: closer to description B.*

In "Fortress," the two passages land on opposite sides with all three neural models that were tried, at one, three, or six lines, and with TF–IDF at three or six. The lyric changes vocabulary when it goes from putting up walls to offering shelter, and for TF–IDF that's enough. The vector notices that the late passage is different; nothing suggests it notices who is protecting whom.

In "I Sat by the Ocean," two ships pass in silence. The line returns twice near the end, and right after it comes the collision. If the passage is a single line, all three models separate the distance from the collision. If it's six lines, none of them does, because the collision gets mixed in with the repeated lines around it. In a search engine, repeated passages can get in the way, because they crowd out others. Here the repetition is part of the meaning: the collision carries weight because it follows the distance, and a system that stripped out repeated passages before indexing could keep the blow without what sets it up.

Another clue came from putting the lines of three six-line passages in reverse order. Their vectors barely moved: to OpenAI's models and to E5 large, a passage with its lines reversed is still almost the same passage. It's thin proof that embeddings lose relations: two sentence triplets, three reversed passages, and one lyric that dissolves in a wider block. And in a song the words, the size of the passage, and the label a reader gave it all change at once. That's why the sentence test was made.

The twelve triplets are original English sentences. OpenAI `small` gets 9 right, `large` 7, and TF–IDF 3, and all three miss both participant swaps. On the two that `small` gets right and `large` misses, `small` wins by 0.0007 and 0.0017, and neither is about roles, so the difference doesn't say which model is better. The reversed passages come from "Un-Reborn Again," "I Sat by the Ocean," and "Fortress"; cosine with the original runs from 0.958 to 0.966 in `small`, from 0.926 to 0.967 in `large`, and from 0.996 to 0.997 in E5 large. The reference is the mean cosine between the different stanzas of each song, and its median over the catalog is 0.504, 0.514, and 0.924. The search used six queries and four blocks per query, and it measures whether the evidence turns up, not whether an answer would be good. Over the full catalog, OpenAI's two models completed 0 of 6 tasks and found 2 of the 18 evidence lines. Within the right songs they completed 2 of 6, where chance would complete 1.89 on average, and one of those two couldn't fail, because there were only four blocks to choose from.

### What the history can't prove

In git, no design appears before its results. The rubrics, the triplets, and descriptions A and B went in on 29 December 2026, almost two months after the essay was published; the axes and the sentence test went in the same day, in the same commit as their results. The triplets and the descriptions carry October dates and a hash, and the topic rubric says it was fixed before the readings, but only the files themselves say so.

### Limits

Each row is a reason not to take these results any further, and what it would take to do so.

| Limit | Why it matters | What it would take |
| --- | --- | --- |
| Small catalog: 8 albums, 88 lyrics, 513 blocks | Each album contributes 9 to 14 songs, and any trend across albums has eight points. With albums as the unit, novelty stands out from chance in 2 of 6 representations | Add other complete discographies and report each album's uncertainty |
| Multiple comparisons | The p-values in the original tables were uncorrected across representations, periods, and measures; read them as exploratory. Under BH-FDR, novelty survives in 6 of 6 representations and recurrence in 5 of 6 when their 18 tests are corrected, and each in 4 of 6 when all 116 are. Arcs don't once length and repetition are controlled for, and neither do the catalog axes in the expected direction | Fix the families of tests in advance and publish BH-FDR or Holm adjustments beside the uncorrected p-values |
| Direction | Drift is invariant to order reversal. Testing direction needs a measure that changes sign when the song is reversed, such as projection onto a semantic axis fixed in advance | Preregistered signed axes, or asymmetric sequence models |
| Two small readers, no human validation | κ from 0.25 to 0.56 depending on the subtopic, and 0.34 for "has an arc" with a ceiling of 0.44. The biases they share, the rubric written after exploring the corpus, and the 16 of 33 disagreements between "kept" and "attempted" all weigh on the counts | Several people reading blind the 14 agreed lyrics, "Fortress," and the 8 long ones from 2005–2007, and saying what the voice does in each stanza |
| Period, length, and repetition move together | Controlling for length and repetition takes away almost all of Haiku's rise in arcs (odds ratio per decade, from 1.79 to 1.13) and leaves Mini and the arcs both agree on above p = 0.05 | Match lyrics on length and repetition, or study bands where form and era come apart |
| Six-line blocks, mixed voices, no audio | The cut doesn't follow the stanzas, and LRCLIB's blank lines aren't verified verse and chorus labels either. Only 11 of the 90 tracks have a documented lead vocal, and the recording carries harmonic and dynamic movement that the text doesn't have | Verified sections, full credits per track, and an analysis aligned with the audio |
| Scope of the sentence test | 210 synthetic pairs in English, of which an auditing model confirmed 70 and no person has validated any; the queries of each type of order or condition pair always use the same two templates; four embedding models and two rerankers run locally; probes designed after seeing the results, with 168 training pairs; and no threshold fixed beforehand | Two people reviewing the 140 pairs the auditor didn't confirm, domain documents, pairs in other languages, including Spanish, commercial models at several dimensions, and preregistered margins |

### What's still missing

Four steps are still ahead, and all four need other people.

1. Two or three people who don't know the album, the year, or what the models said read the 14 lyrics the readers agree on, "Fortress," and the 8 long lyrics from 2005–2007. Before anyone asks them about an arc, they're asked what the voice is doing in each stanza: telling, asking, offering, or promising.
2. Agreement is measured with Cohen's κ or Krippendorff's α, with bootstrap intervals, and agreement among the people is published next to their agreement with the models.
3. The study is repeated with larger models as readers, on this catalog and on other bands where length and era vary separately. Someone who hasn't read the songs writes the poles of each axis. The rubrics, poles, and margins are published in a commit of their own before anything runs, so that anyone can check what came first.
4. Two people review the 140 pairs the auditor didn't confirm, and the design is carried over to the prose of a real retrieval-augmented generation (RAG) system. That's also the place to see whether going from 256 to 3,072 dimensions changes anything on the pairs, which is what the dimension test never measured.

### Versions

The essay was published on 3 November 2026 as *From Loop to Arc* and renamed *More Dimensions, Same Blind Spot* the same day. Across its versions, the essay has withdrawn four conclusions: that embeddings can't perceive direction, that the loop gave way to the arc, that neighboring stanzas resemble each other more than distant ones, and that my ear seemed to have been right about "Fortress." It also said the rise in novelty survived correction in all six representations, which holds only among its own 18 tests. The details are in [Methods & corrections](https://carlosdanieljimenez.com/research-notes/).

On 29 December 2026 it was renamed *When the Refrain Drops Out: What Embeddings Measure in 25 Years of Queens of the Stone Age*, and that same day it was split in two. The essay about the band keeps the address and the date, and its title is *When the Refrain Drops Out: 25 Years of Queens of the Stone Age Lyrics*. The one about the test is new. The split didn't change any result or withdraw any other conclusion, and it added the counts of repeated answers.

### Cost

The original reading of the catalog and OpenAI's embeddings cost USD 3.61 in total, under a USD 5 ceiling. The axes, the audit, the sentence test, the probes, the test of the cuts, and the robustness checks ran locally, at USD 0.00.
