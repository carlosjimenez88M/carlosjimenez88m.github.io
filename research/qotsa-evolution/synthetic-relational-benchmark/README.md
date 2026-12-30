# Does a model notice when the same words say something else?

*The supplier refunds the customer* and *The customer refunds the supplier* have the same words. Each pair in this test is built like that. Given a query that says the same thing as one of the two sentences in other words, a model passes if it scores that sentence above the other. The words the query shares with each sentence can't give the answer away, so counting them scores 0.500, which is chance.

It runs on your own machine with embedding models and rerankers, and calls no paid API. What it found, and what that means for choosing a model, is in [Two Opposite Queries, One Answer](https://carlosdanieljimenez.com/post/2026-12-29-two-opposite-queries-one-answer/).

## Run it

You need Python 3.12 or later. `requirements.txt` has the versions behind the published figures.

```bash
pip install -r requirements.txt

# A model of yours: a Hugging Face id or a local folder
python run_benchmark.py --models sentence-transformers/all-MiniLM-L6-v2

# Two models, compared
python run_benchmark.py --models sentence-transformers/all-MiniLM-L6-v2 cross-encoder/ms-marco-TinyBERT-L2-v2

# The same, on your own pairs
python run_benchmark.py --models ./my-model --items my-pairs.json --out my-results.json
```

A model that isn't on your machine is downloaded from Hugging Face. `--offline` prevents that. The script reads from the model's files whether it is an embedding model or a reranker; if they don't say, write `embedding:ID` or `reranker:ID`. Models that are only served through an API don't work here.

Some embedding models expect a text before each query or passage. The script uses the one the model ships with. The E5 models come without theirs, so give it:

```bash
python run_benchmark.py --models intfloat/e5-small-v2 --query-prefix "query: " --passage-prefix "passage: "
```

`python run_benchmark.py --help` lists the rest.

## Your own pairs

The rates on these sentences don't carry over to manuals, policies or clinical notes, so write pairs in the prose your system reads. This is a complete file:

```json
[
  {
    "id": "backup",
    "c1": "Stop the service before you restore the backup.",
    "c2": "Restore the backup before you stop the service.",
    "comparisons": [
      {"query": "First shut the service down, and then recover the backup.", "right": "c1", "surface_order": "congruent"},
      {"query": "Recover the backup only after the service is shut down.", "right": "c1", "surface_order": "incongruent"},
      {"query": "First recover the backup, and then shut the service down.", "right": "c2", "surface_order": "congruent"},
      {"query": "Shut the service down only after the backup is recovered.", "right": "c2", "surface_order": "incongruent"}
    ]
  }
]
```

- Give `c1` and `c2` exactly the same words. The script warns you when they differ.
- Write four queries: two for each sentence, one in each word order. The script takes fewer, but then you can't tell a model that repeats its answer from one that follows word order. With queries for only one sentence, a model that always prefers that sentence would pass.
- `category` and `subcategory` are optional and split the results.
- `surface_order` says which order a query follows. It is optional. Mark a query `congruent` if it names things in the same order as its right sentence, and `incongruent` if it follows the order of the wrong one. With both kinds, the results show whether a model is following the order instead of the meaning.

### Check the pairs first

`validate_items.py` asks an inference model, DeBERTa, whether each query really says the same as its right sentence and not the same as the wrong one:

```bash
python validate_items.py --items my-pairs.json --out my-audit.json
python run_benchmark.py --models ./my-model --items my-pairs.json --audit my-audit.json
```

The results then come first on the confirmed pairs and after that on all of them. The auditor makes mistakes: it rejects the refund pair at the top of this page, with the queries *If the order comes broken, the customer gets the money back from the supplier* and its reverse, because it takes the wrong sentence as equivalent to the query. Read what it rejects before you throw anything away. If people have reviewed your pairs, write the file yourself: `{"validated_item_ids": ["backup"]}`.

DeBERTa only knows English. For other languages, pass an inference model that knows them with `--model`.

## In CI

This fails if the reranker drops below 0.85 on the confirmed pairs:

```bash
python run_benchmark.py --models bge_reranker_v2_m3 --min-acc 0.85
```

It scores 0.932 today. The first run downloads 2.3 GB, so cache `~/.cache/huggingface` between runs. To give each model its own floor:

```bash
python run_benchmark.py --models bge_m3 bge_reranker_v2_m3 --min-acc bge_m3=0.55 bge_reranker_v2_m3=0.85
```

The exit code is 0 if every model reaches its floor, 1 if one falls below it, and 2 if the test couldn't run. Without an audit, the floor is checked on all the pairs.

## What it writes

Nothing, unless you pass `--out results.json`. Then it writes two files:

- `results.json` has the accuracy of each model with its 95% interval, on the confirmed pairs and on all of them, overall and by category. `every_comparison_right` is the share of pairs in which the model got every comparison right. `same_answer_to_every_query` counts the pairs in which it picked the same sentence for every query, though some ask for the other one; the printed table shows its share as `same answer`. `follows_word_order` counts the pairs in which it always picked the sentence that names things in the query's order. Both failures get exactly half of the queries right, so accuracy can't tell them apart. `paired_tests` compares each reranker with each embedding model, or the pairs of models the essay compares.
- `results-scores.csv` has one row per comparison, with the score each model gave to the right sentence and to the wrong one. Every accuracy can be worked out again from it.

A tie counts as half. The intervals resample whole pairs, because the comparisons inside a pair resemble each other.

## The published figures

```bash
python run_benchmark.py --both-orders --out results.json
```

This downloads about 7 GB. The script pins the revision of each of the six models. `--both-orders` also runs the rerankers with the query and the sentence swapped, and adds the average as `bge_reranker_v2_m3_sym`.

The scores were computed on an Apple M5 GPU. On a CPU, five of the six models give the same accuracies. E5 large, whose weights are stored in half precision, goes from 0.732 to 0.721 on the confirmed pairs and from 0.671 to 0.670 on all of them. In full precision it scores 0.732 and 0.674 on both.

E5 large also got an instruction written for this test: *Given a query, retrieve the passage that expresses the exact same relation*. `robustness-checks.json`, one folder up, has its score with its authors' instructions and with none.

## What it can't tell you

- DeBERTa confirmed 70 of the 210 pairs: 51 about who does what to whom, 14 about what happened first, 5 about conditions, and none of the 35 about cause and effect. No person has validated the pairs yet; the review still to come covers the other 140. The protocol makes the 70 the main result and all 210 the sensitivity check.
- Four language models also reviewed all 210 blind, after the results were published. That isn't human validation. All four accepted 64 pairs, and they agreed on which paraphrases are bad barely more than chance would. [blind-review](blind-review/README.md) has their answers and the recount.
- Two pairs are badly written. In COND_028 the sentence says the soil's acidity drops too low and the queries say the opposite. In ORDER_057 the sentence is about the gateway and the queries are about the billing service. Neither is among the 70. They stay as they are so that the published figures can be reproduced.
- The auditor reads both sentences together, as a reranker does, so the pairs it confirms may be easier for a reranker. On the 140 it rejected, the BGE reranker still beats BGE-M3, by 0.164.
- When the query names things in the order of the wrong sentence, three of the four embedding models lose 25 to 49 points on the 70 confirmed pairs and 16 to 29 on all 210. The mix explains the gap: roles, where word order misleads most, are 51 of the 70 and a third of the 210.
- The sentences are synthetic and in English. The 140 pairs about order and condition always use the same query templates, two per subcategory, and the congruent query always gets the first one. So on those pairs, the gap between word order helping and hurting also carries the change of wording.
- `same_answer_to_every_query` and `follows_word_order` weren't in the protocol. They were added on 29 December 2026, after the results had been seen, and come from the same scores.
- `protocol.json` says it was locked before the pairs were audited and scored. Git can't confirm it, because the protocol, the pairs, the audit and the results entered in the same commit.

## Files

- `protocol.json`: hypotheses, metrics, exclusion rules and models.
- `build_items.py` writes `items.json`: 70 pairs about roles, 70 about order and 70 about conditions, with four queries each.
- `validate_items.py` writes the audit, `validation-deberta-v3.json`.
- `blind-review/` has the review by four language models: what they saw, what they answered and `recount.py`.
- `run_benchmark.py` scores the models. `results.json` and `results-scores.csv` are its published output.
- `probe_embeddings.py` trains small classifiers on the vectors to see whether the relation can be recovered from them. It was designed after seeing the results. `probe-results.json` is its output.
