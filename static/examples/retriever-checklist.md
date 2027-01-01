# Four tests before you trust a retriever: checklist

From the essay: https://carlosdanieljimenez.com/post/2026-12-22-four-tests-before-trusting-a-retriever/

The tests transfer to other systems. The failure rates in the essay don't: measure your own.

System: ____________________  Retriever and version: ____________________
Date: ____________________    Reviewed by: ____________________

## 1. Check citations against what the model received (start here)

- [ ] Each answer is logged with the exact IDs and text of the passages in its prompt.
- [ ] Any answer that cites an ID outside that set fails, even if the ID exists in the corpus.
- [ ] Answers written without a required passage are counted: how many abstained, how many answered anyway?

```python
def citations_not_received(cited_ids, received_ids):
    """IDs the answer cites whose text was never in its prompt."""
    return sorted(set(cited_ids) - set(received_ids))

assert citations_not_received(["p1", "p9"], ["p1", "p2"]) == ["p9"]
```

Answers checked: ____  Answers citing something they never received: ____

## 2. Count the passages the answer needs

- [ ] Someone who knows the documents lists, before retrieval runs, the passages each correct answer must use.
- [ ] Measure the share of those passages that reaches the model.
- [ ] Count the questions that receive all of their passages.
- [ ] Compare both figures with a random selection of the same size, from the same candidates.

Required passages retrieved: ____ of ____  By chance: ____
Questions with all their passages: ____ of ____  By chance: ____

## 3. Add pairs that change who does what, or whether it happened

- [ ] For a sample of your passages, write a faithful paraphrase.
- [ ] Write a near copy that swaps the participants, negates the claim, or turns a fact into a possibility.
- [ ] Change the order in some paraphrases, so word order doesn't give the answer away.
- [ ] Check that the retriever ranks the paraphrase higher. Report each type of change separately.
- [ ] If you add a reranker, put it through the same pairs first.

| Change | Pairs | Paraphrase ranked higher |
| --- | --- | --- |
| Participants swapped | | |
| Claim negated | | |
| Fact turned into possibility | | |

## 4. Grade the evidence and the claim separately

- [ ] For each answer, record whether the evidence it needed was present.
- [ ] For each claim, record whether that evidence supports it.
- [ ] A person reviews a sample. Agreement between models isn't human validation.

| Answer | Evidence present? | Claim | Supported? |
| --- | --- | --- | --- |
| | | | |

## Decide

Most frequent failure: ____________________
The one change to try next: ____________________
How you'll know it worked: ____________________

---
Carlos Daniel Jiménez. If you'd like to review the results together: https://carlosdanieljimenez.com/work-with-me/
