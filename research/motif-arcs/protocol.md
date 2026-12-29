# Motifs, voices and supported arcs — frozen design

Design frozen: 2026-10-16 03:04:44 UTC, before this study's annotation, answer or harness model results. This is an internal prospective record for this run, not an externally registered study. Later corrections must be dated, preserve the original decision, and distinguish design changes from results. The implementation's run manifest records exact prompt, model, source and script hashes. No conclusion or album ranking is fixed in advance.

## Question and scope

When a motif returns, does its function, attributed voice or value at stake remain stable, change, or remain uncertain? What ordered relations can the available lyric evidence support, and what must a retrieval system preserve to answer that question? A recurring subject is not automatically a developing argument. A change of sentiment is not automatically a change of stance. Two characters with opposed attitudes are not automatically one protagonist changing a position.

The purposive corpus is The Beatles' UK *A Hard Day's Night* (1964), *Abbey Road* (1969), Metallica's *Master of Puppets* (1986), and Maluma's *11:11* (2019), in the specified original album order. The source manifest is authoritative for track coverage and variants. This is four case studies, not a representative sample or a causal test of genre, artist, language or period. Artist, era, language, collection conditions and album form are confounded. Do not regress a historical story from these four titles or generalize their differences to their genres.

The evidence is lyrics and source metadata. Musical arrangement, melody, harmony, sound, vocal delivery, production, transitions and listener reception are outside the measurement. *Orion* is retained as the instrumental album position but has no lyric observations; missing text is not neutrality, lack of a motif, or lack of musical development. Do not create MIDI, audio features or numeric audio proxies in this run.

## Source and unit rules

Record source URL/provider, acquisition time, language, album/track order, source integrity hash, retrieval status and any known version ambiguity. Preserve original text privately. Public research materials contain metadata, hashes, paraphrases and source addresses, not full copyrighted lyrics. A failed lyric retrieval remains missing; do not fill it using model memory. Never replace the stipulated original album with a deluxe, regional or compilation sequence without recording and correcting that mismatch.

Retain lyric order and repeated sections as occurrences. Do not count a deduplicated refrain as several independent observations. Any embedding view of unique text must keep a mapping back to all ordered occurrences. Section names inferred from typography are structural hints, not proof of a lyric narrator's identity. A change of track, pronoun or performer does not by itself establish a continuing or a new protagonist.

## Annotation target

For each source unit, request short paraphrases of the salient motif, what the motif does in the passage, who is speaking or being described, what stance is explicitly supported, and what value is at stake. Use source addresses and explicit uncertainty. An analyst can mark an unnamed lyrical voice; do not identify that voice with the recording artist or merge distinct unnamed voices across tracks without textual evidence. Separate an utterance from an endorsement and a described character from a narrator.

Function is a supported use of the motif, such as invitation, threat, accusation, recollection, justification or response. Value is what the text treats as worth protecting or pursuing, such as intimacy, agency, safety or status. These are interpretive annotations, not quantities read directly from an embedding. Do not assume every passage has one of each. Unknown and multiple readings are legitimate.

Annotate each passage before proposing a larger relation. A song or album arc requires addressed evidence for its endpoints and intermediate role if one is asserted, correct chronology, and an explicit account of voice continuity or discontinuity. Retrospective time inside a lyric is distinct from position in the album. Call a relation a supported reading, a contrast or an uncertain hypothesis when appropriate. Never force a resolution, recovery, escalation or thesis–antithesis pattern on every album.

## Relations and adjudication boundaries

- **Repetition:** at least two attributable statements by the same voice maintain the same target stance or function. Repeated wording can perform a different function; lexical sameness is not sufficient on its own.
- **Contrast:** opposed attitudes or uses can be juxtaposed, including across distinct voices. Establishing contrast does not establish contradiction, chronological change, or a unified protagonist.
- **Turn:** ordered evidence attributes opposed stances toward the same target to the same voice, with the earlier and later attitudes identified. A difference of emotion, character or topic alone is insufficient.
- **Insufficient:** attribution, order, target continuity or evidence is missing or ambiguous. Abstain from a directional claim rather than using the question's wording to supply it.

These narrow four-way labels are the authored harness contract. Richer album notes may describe additional relations but cannot be scored as if the harness exhausts narrative interpretation. Argumentative movement concerns a position and its reasons, objections, qualifications or consequences. Affective movement concerns feeling or tension. They may coincide, but neither substitutes for evidence of the other.

## Models and experimental exposures

The two planned hosted readers are OpenAI `gpt-5.4-mini` and Anthropic `claude-haiku-4-5-20251001`, with thinking disabled where supported and all accepted provider settings recorded in receipts. A provider rejecting a setting must be logged; never report a rejected request as a completed observation. Planned output caps are 600 for album annotations and 250 for album answers; harness may use 220 tokens to preserve its structured chronology fields. Log input/output usage, latency, failed calls and retries. Do not invent absent usage from estimates without labeling it.

A hosted model's repeated or cross-provider agreement is a consistency observation, not independent human validation. The same model may recognize familiar songs despite removed titles. Do not call anonymization blinding. No uncollected human ratings, expert annotations or gold-standard labels are to be implied.

The album experiment compares lexical retrieval (`bm25`), dense retrieval (`text-embedding-3-small` cosine), and an ordered retrieval process implemented with LangGraph. Freeze the exact budgets, selection rules and bounded expansion policy in the run manifest before calls. Rank only source content and the public question; do not feed expected answers or reference IDs to the retriever. Preserve original numeric position in the exposed evidence. Report what each policy actually exposed, including when policies converge on the same evidence. A graph is orchestration, not evidence of interpretive competence.

The controlled harness compares **full evidence** with **dense top two documents**, selected by cosine similarity to the public question and reordered by numeric position. There is no expansion in the harness. Four families × four variants × two providers × two exposure policies give 64 planned answer calls, not 64 independent tasks. There is one completion per cell; this does not estimate stochastic variance. Ranking is deterministic given saved vectors; ties require a documented deterministic rule. No tuning on the held-out test families. If development inspection changes the prompt or retrieval rules, freeze the revision before touching test outputs and report that change.

## Authored harness, frozen before results

`harness_cases.json` contains 16 original short art-performance scenes, not adaptations of existing song lyrics. Each case has three or four documents with explicit IDs and numeric positions. Families `lantern_repeat` and `bridge_turn` are development; `bell_voices` and `crown_ambiguous` are held-out test. Keep every variant of a family in the same split, so paraphrased copies of a scene cannot leak across the development/test boundary.

Each family has `base`, `order_reversal`, `evidence_removed`, and `id_renamed`. Reversal retains content and IDs, updates numeric position and serializes the documents in the new order. It leaves repetition and different-voice contrast invariant. It reverses the earlier/later stance fields of a genuine turn. Renaming changes IDs only and remaps expected support addresses. Evidence removal deletes a necessary stance and reindexes positions; the previously supported repetition, turn or contrast must become insufficient. The ambiguous family is already insufficient and remains so after removal. Its catalogue notes cannot establish performance chronology or endorsement.

The authored expected fields are `relation`, `speaker`, `sufficient`, `required_ids`, `earlier_stance`, and `later_stance`. Output fields are `relation`, `speaker`, `sufficient`, `support_ids`, `earlier_stance`, `later_stance`, and a concise `reading`. The public question states all definitions and a stance vocabulary (`welcome`, `keep_bridge`, `remove_bridge`), without disclosing which label applies. A turn and its reversal have the same relation enum, so their structured earlier/later fields are necessary to test chronological use. Speaker and stance fields are null for contrast and insufficient. Do not infer one speaker for the different-voice control.

Expected answers, family names, split and variant are scorer metadata and must never enter a model prompt or an embedding request. Send only the selected documents and their question. Save the actual prompt hash. Do not let an evaluator see withheld documents when assessing what an exposure could establish.

Frozen harness SHA-256: `02f3bce8fcc410f8739b645d2d2674af20c21221718249bfa164a2195a29e9c2`.

Before calls, run a structural validator: 16 cases; four families; exactly four variants per family; two development and two test families; three or four documents per case; unique document IDs; contiguous numeric positions; required IDs present; enum and sufficiency consistent; no cross-split family. Inspect each reversal against its base to ensure the original ID still owns the same text. Inspect renaming to ensure only IDs change and required IDs remap. Check that no expected object is serialized in prompts. Record SHA-256 of this protocol, the harness, scripts and prompts in the implementation manifest. Hashes establish the artifact version, not semantic validity.

## What scores mean

Report relation accuracy, exact speaker attribution, exact sufficiency/abstention, earlier/later chronology and required-address coverage separately. Unknown support IDs are invalid. A compound pass requires the declared fields and required evidence addresses; do not hide a chronology failure inside a relation-only score. Denominators remain cases and families, with the policies/providers as repeated conditions.

For full evidence, authored labels describe the intended controlled relation. For dense top two, also report whether the exposed subset actually contains all necessary evidence. If a necessary document is withheld, `insufficient` can be the warranted response even when the full-source relation is a turn. Retain full-source target recovery and exposure-relative abstention as separate metrics. Do not call a correct abstention a reader error or claim that more confident guessing repaired retrieval. Distinguish failure to retrieve the needed source from failure to use available evidence.

An existing source ID is not source entailment. A correct enum, a known ID or overlap with required IDs cannot establish that free prose is true. Review concrete answer statements against their cited text for attribution, stance, scope of negation, order and requested relation. Keep that review as labeled AI/editorial interpretation with examples, not a replacement human gold standard. Do not add an online judge that drives retries and then present acceptance by that same judge as independent correctness.

For the album analysis, the chain is source text → model annotation → relation proposal → retrieval/answer → editorial audit. A downstream card can be accurately retrieved while misrepresenting the original lyric. Report the annotation source and this dependency. Inspect selected claims against the lyric sources in the private review; identify cases where the representation has already lost the evidence needed for the claim. Semantic validation of a source claim and context availability are different questions.

## Figures and reporting commitments

A two-dimensional embedding map must use coordinates computed from saved embeddings with its method and seed reported (planned UMAP seed 17). Similarity and a 2-D neighborhood are not chronology, causal development or narrative roles. A nearest-neighbor graph is an exploratory geometry; ordered relation arcs are separately sourced interpretive hypotheses. Link each displayed relation to its endpoints, positions, voices and evidence. Never draw an interpretive edge as if its arc height measured confidence.

Useful figures should resolve a question: a retrieval exposure matrix can show whether an answer lacked its source; paired base/reversal fields can show whether chronology was used; a small evidence-addressed arc can show whether a returning motif retains its function or changes voice. Show the instrumental/missing positions as explicit gaps. If a figure only decorates an album classification, omit it. Plots and claims must be generated from saved artifacts, with no fabricated coordinates, scores or examples.

Write the final article in English and the notebook explanation in Spanish. Use connected case analysis: observation → evidence → method consequence. Every numerical result cites a saved table and a denominator. The four albums remain illustrative cases; no claim about a genre or historical evolution follows from their juxtaposition. Do not publish, deploy, push or merge without the user's authorization for that action.

## Freeze command

Run from the repository root before the first hosted model call. Save the output in the run manifest, without modifying either frozen file:

```sh
python3 - <<'PY'
from pathlib import Path
import hashlib
for name in ('protocol.md', 'harness_cases.json'):
    path = Path('research/motif-arcs') / name
    print(name, hashlib.sha256(path.read_bytes()).hexdigest())
PY
```
