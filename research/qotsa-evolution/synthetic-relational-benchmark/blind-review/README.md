# Blind review of the 210 pairs by four language models

This is not human validation. No person has validated the pairs yet.

On 29 December 2026, after the results had been published, four language models from different families judged the 840 comparisons in `../items.json`: `gemini-4-neon`, `grok-4.7`, `muse-wonder-1.0` and Claude Opus. For each one they were given the query and the two sentences, and answered A, B, both or neither. They weren't shown the type of pair, the expected answer, the scores or the auditor's verdict.

## What it found

- When a reviewer picked one of the two sentences, it was the expected one 2,734 times out of 2,736.
- The other 624 times the answer was neither (621) or both (3), nearly always because the query added, left out or changed a detail. The reviewers agreed on which queries those were barely more than chance would: Krippendorff's alpha is 0.04, where 0 is chance and 1 is full agreement.
- All four accepted the four queries in 64 pairs. In another 112, at least three did for each query. The other 34 didn't pass.
- One reviewer explains nearly all the disputes: in 109 of those 112 pairs, only Grok objects. The 64 are nearly all the pairs that Grok accepted, which were 66.

What that does to the published figures is in the [methods](../../methods.md#blind-review-by-four-models), along with two pairs that turned out to be badly written.

## Recount it

It calls no model and needs only `numpy`:

```bash
python recount.py --out results.json
```

## Files

- `criteria.es.md` is what the reviewers were told, in Spanish. It was written before any of them answered, by a model that already knew the essay and its results. Only an internal header has been removed. The file names it mentions are the ones used during the review; here they are `sheets.jsonl`, `answers/` and `key.csv`.
- `sheets.jsonl` is what they saw: 840 rows, in twelve sheets of 70, shuffled with seed 20261229. Which sentence is A was drawn separately for each row.
- `answers/` has one file per reviewer, in the same order. `defect` and `note` say why it picked neither or both.
- `key.csv` says which comparison each row is, its sheet, which sentence is A and which answer was expected. The reviewers didn't have it.
- `recount.py` writes `results.json`: the verdict on each pair, the agreement, and the scores of the six models on the pairs that pass. It marks the other 34 as `rejected`, as the rule for three families does. With four, the criteria would call 15 of them disputed, because the reviewers split two and two on at least one query and no query did worse.

## What to keep in mind

- There's no record of which model wrote the pairs. A commit from the same day has Claude as co-author, though it doesn't touch the pairs, so as a precaution the rule fixed beforehand used the other three families. Adding Claude gives the same 64 and the same 112.
- Grok became less strict between sessions. It didn't accept 74% of the queries on sheets 1 to 4, 46% on 5 to 8 and 44% on 9 to 12.
- Gemini, Grok and Muse ran on a machine that also had the repository. They were told to read only the criteria and their sheets, and nothing stopped them from reading more. Claude ran with no tools (`claude -p --model opus --effort max --tools ""`).
