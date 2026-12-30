# Memory Is Not Context — Part II

Seven memory policy families; five fixed context budgets for three retrieval
methods; a bounded adaptive controller; six question types across four albums.
The fixed primary grid contains 456 trajectories. Two extra adaptive thresholds
add 48 cases for leave-one-album-out selection. Eight four-turn conversations add
32 separately reported turns. All scores are automated; 72 blinded human-review
items are prepared but no human labels have been collected.

## Read the results without calling a model

Use Python 3.13 with the included requirements lockfile. Extract the package so
that both `research/album-memory/results` and `research/album-memory-v2` retain
their paths, then run:

```sh
python research/album-memory-v2/analyze.py
python research/album-memory-v2/figures.py
```

These commands use public experiment outputs. Figures are written under
`static/img/album-memory-v2`. `human-review/index.html` is a standalone local
review form: download the ratings JSON after filling it in. The policy key is
kept privately and is excluded from the package. Human reviewers should work
independently. Nothing in the form is transmitted.

## Live reproduction

Place your own `OPENAI_API_KEY` in the repository-root `.env` or process
environment. The original lyric collection is already documented in Part I;
this experiment reuses its frozen analytical cards, not a new transcription.

```sh
python research/album-memory-v2/prepare.py
python research/album-memory-v2/test_engine.py
python research/album-memory-v2/run.py --smoke
python research/album-memory-v2/run.py
python research/album-memory-v2/sessions.py
python research/album-memory-v2/analyze.py
python research/album-memory-v2/human_review.py
python research/album-memory-v2/verify.py
```

Live commands incur provider usage. `prepare.py` reuses complete frozen public
preparation outputs if present. Remove the relevant prepared files deliberately
if you want to generate different relations/questions. The run commands reuse
local private completed cases and request caches. A downloaded public package
does not contain private API call caches or the tracking database, so it cannot
skip live requests merely because public answer records are present.

Never commit `.env`, `.research-cache`, raw lyrics, or the private review key.
The SQLite MLflow database and trace artifacts live in the private cache. The
verification command requires those original private receipts and database;
the included report records the audit performed on the original execution.

## What the metrics mean

- Availability counts designated target tracks exposed as source cards. An ID in
  the legacy summary does not qualify as source-claim exposure.
- Utilization counts citations conditional on target exposure. Its denominator
  changes with retrieval; it does not measure causal attention.
- Quality in the CSV is online-verifier acceptance among positive questions.
  The adaptive controller retries against that same verifier. It is not an
  independent correctness estimate.
- Post-hoc screened quality additionally rejects explicit track-name/source-ID
  mismatches. This necessary check cannot establish semantic support.
- Tokens per accepted answer count the entire workload's trajectory input and
  output, including negative questions and failures, divided only by accepted
  positive answers. No accepted positives means undefined.
- Trajectory receipts can be reused across thresholds. Logical policy resource
  use and unique completed provider-call totals are separate exports. Neither is
  automatically a dollar cost estimate.
- Bubble sizes use summed receipt latencies. Concurrent and cached execution
  does not establish production latency or cold-start performance.

The primary grid has one generation per question/setting. Neither apparent
nonmonotonicity nor the observed best budget proves an optimal policy for new
questions. Leave-one-album-out selects only adaptive thresholds; it does not
validate selecting the best embedding budget after looking at the whole grid.

## Recorded deviations and diagnostics

The initial smoke test found a verifier merging claim judgments. Native structured
output now requires a separate indexed verdict per claim. Four primary cases
initially failed on malformed generator source fields; the completed run retains
those outputs as format failures, rather than converting them into correct
abstentions. Previously completed cases and requests were reused.

After inspecting an accepted Infest answer, an explicit track-ID alignment check
was added as a post-hoc sensitivity analysis. Online acceptance and replayed
controller behavior were not rewritten. The article describes the false positive.

No human agreement or kappa is reported. The negative questions and source cards
are model-produced and model-audited. Previous corpus inspection and overlapping
musical concerns limit claims of novelty and generalization.

## Editorial revision, September 11, 2026

`editorial-review/audit.json` contains 72 qualitative AI review notes for full, embedding 1600 and adaptive threshold 3. This was a post-hoc, non-blind review of answer prose, claims, questions and source cards, not human validation. It adds no accuracy estimate and changes none of the 504 original trajectories. `editorial-review/build.py` packages the written notes; it does not generate judgments. `revision_figures.py` reproduces the task, conversation and receipt figures offline. The blank human packet now includes all three policies and has no completed ratings. Proposed controlled ablations and repeated runs in the revised article remain unexecuted.

## Final editorial scope

The article now opens with Results at a glance and links the existing 72-item blind packet (24 Full, 24 Embedding1600, 24 Adaptive). `results/mlflow_screenshot_provenance.json` identifies the original trace and the unedited UI capture included at `static/img/album-memory-v2/mlflow-infest-trace.png`. The trace contains 13 chat-model spans and 19,831 tokens. Chat-model filtering hides orchestration spans only. No model was rerun or trace reconstructed for the screenshot. Follow-up routing and budget experiments are reserved for Part III.

## Reference correction, December 29, 2026

In six of the 20 answerable questions, at least one designated ID pointed to a different card from the one its written reference describes. The rule is the one used in Part I: a designated ID names the song whose card the written reference describes.

| Album | Question | Published IDs | Corrected IDs |
| --- | --- | --- | --- |
| Californication | local | T05, T06 | T05, T07 |
| Infest | distant | T04, T11 | T04, T12 |
| Infest | multi_hop | T04, T08, T11 | T04, T09, T12 |
| Abbey Road | distant | T02, T16 | T02, T17 |
| De todas las flores | distant | T05, T10 | T05, T11 |
| De todas las flores | multi_hop | T01, T05, T10 | T01, T05, T11 |

Each of the seven changed IDs was one below the correct one. All 20 references were checked against the cards. A second model, from another family, read the shuffled cards blind and chose the same seven cards, and the published card for every other song. `results/reference-corrections.json` gives the evidence for each.

`analyze.py` applies the corrected IDs to `availability`, `utilization` and `target_recall`, and `figures.py` applies them to the track distance. The `_as_run` columns keep the original values. Pooled across the four albums, in percent:

| Setting | Availability, as run | Corrected | Utilization, as run | Corrected | Target recall, as run | Corrected |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Full | 100.0 | 100.0 | 68.2 | 61.4 | 68.2 | 61.4 |
| Recent | 22.7 | 22.7 | 90.0 | 90.0 | 20.5 | 20.5 |
| Summary | 0.0 | 0.0 | n/a | n/a | 11.4 | 15.9 |
| TF-IDF 400 | 52.3 | 50.0 | 100.0 | 100.0 | 52.3 | 50.0 |
| TF-IDF 800 | 75.0 | 72.7 | 78.8 | 78.1 | 59.1 | 56.8 |
| TF-IDF 1200 | 84.1 | 81.8 | 73.0 | 69.4 | 61.4 | 56.8 |
| TF-IDF 1600 | 95.5 | 97.7 | 69.0 | 60.5 | 65.9 | 59.1 |
| TF-IDF 2400 | 100.0 | 100.0 | 65.9 | 61.4 | 65.9 | 61.4 |
| Embedding 400 | 59.1 | 50.0 | 92.3 | 95.5 | 54.5 | 47.7 |
| Embedding 800 | 75.0 | 68.2 | 75.8 | 80.0 | 56.8 | 54.5 |
| Embedding 1200 | 81.8 | 84.1 | 66.7 | 62.2 | 54.5 | 52.3 |
| Embedding 1600 | 95.5 | 97.7 | 69.0 | 60.5 | 65.9 | 59.1 |
| Embedding 2400 | 100.0 | 100.0 | 68.2 | 61.4 | 68.2 | 61.4 |
| Relational 400 | 38.6 | 43.2 | 100.0 | 100.0 | 38.6 | 43.2 |
| Relational 800 | 54.5 | 61.4 | 83.3 | 81.5 | 45.5 | 50.0 |
| Relational 1200 | 68.2 | 75.0 | 70.0 | 69.7 | 47.7 | 52.3 |
| Relational 1600 | 77.3 | 79.5 | 64.7 | 60.0 | 50.0 | 47.7 |
| Relational 2400 | 95.5 | 95.5 | 50.0 | 47.6 | 47.7 | 45.5 |
| Adaptive, threshold 2 | 70.5 | 72.7 | 77.4 | 78.1 | 54.5 | 56.8 |
| Adaptive, threshold 3 | 70.5 | 72.7 | 77.4 | 78.1 | 54.5 | 56.8 |
| Adaptive, threshold 4 | 77.3 | 77.3 | 73.5 | 70.6 | 56.8 | 54.5 |

Quality, tokens, the Pareto frontier and the leave-one-album-out thresholds are unchanged, because none of them moves with the corrected IDs. The questions, references, answers and verifier decisions stay as recorded, and nothing was run again.

The generator saw the questions and never the references, and in several of these questions the wording also fits the published card. Among answers with both cards in view, the published and the corrected card were cited this often:

| Question | Changed ID | Answers with both in view | Cite published | Cite corrected |
| --- | --- | ---: | ---: | ---: |
| Californication local | T06 to T07 | 4 | 0 | 0 |
| Infest distant | T11 to T12 | 13 | 9 | 1 |
| Infest multi_hop | T08 to T09 | 9 | 0 | 0 |
| Infest multi_hop | T11 to T12 | 17 | 2 | 17 |
| Abbey Road distant | T16 to T17 | 10 | 9 | 2 |
| De todas las flores distant | T10 to T11 | 11 | 11 | 0 |
| De todas las flores multi_hop | T10 to T11 | 12 | 9 | 1 |

So the fall in target recall and utilization at the larger budgets comes mostly from questions and references that describe different songs. With full context, target recall on the distant questions goes from 50.0 to 12.5 percent. It is not evidence that those answers are worse.

Some cases stay open:

- Californication local asks for two adjacent songs, and T05 and T07 are not adjacent. No pair satisfies both the question and its reference, so the question remains flawed.
- De todas las flores distant asks how two songs frame mortality, which the card of T11 does not address.
- Abbey Road distant mixes T16 and T17, and its question asks about repetition, which fits T16. The reader chose T17 with medium confidence.
- Abbey Road multi_hop splits its description evenly between T16 and T17. The reader chose T16 with low confidence, so the published ID stays.

`results/reference_sensitivity.csv` gives the three metrics without the Californication question, with each doubtful pair left as published, and with T17 in Abbey Road multi_hop.
