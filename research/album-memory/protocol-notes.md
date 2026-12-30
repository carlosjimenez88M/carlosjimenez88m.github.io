# Execution notes

- Collection completed with 56/56 exact normalized artist/title matches. No
  identical lines were shared between the separately collected Thrown Away and
  Tightrope inputs; hidden-track text was not duplicated across those units.
- The first question-generation request was rejected by the provider because
  JSON mode requires the word JSON in the messages. The prompt was corrected;
  previously completed annotation and summary calls were reused.
- Some proposed question pairs violated the predeclared cross-half/distance
  constraints. A bounded three-attempt validator requested corrected sets before
  answer evaluation. These extra preparation calls remain in usage totals.
- The final questions reveal coarse positional constraints (first/second half or
  separation), although the initial prompt requested no positions. They reveal
  no exact target IDs or track titles. Treat this as a protocol deviation and a
  task framing limitation, not as successful enforcement of every natural
  language instruction. The same frozen questions are used for every policy.
- The memory policy comparison uses a fixed retrieval heuristic rather than
  selecting its parameters on observed answer scores. Follow-up policies must
  be identified separately from this pilot.

- After inspecting case beatles-recent3-change-0, added a post-hoc diagnostic
  of whether answer citations span both album halves and a 90-word compliance
  count. These are separate exports; original judge metrics are unchanged.
  Neither diagnostic validates the semantic claim-to-source relationship.
- On December 29, 2026, corrected one designated ID in each of six questions:
  Californication counterevidence (T09 to T10), Infest return and Infest change
  (T11 to T12), Abbey Road return (T16 to T17), De todas las flores return (T10 to
  T11), and De todas las flores change (T09 to T10). The written reference
  described one card and the ID named the one before it. The rule is that a
  designated ID names the song whose card the written reference describes. A first
  pass the same day used a stricter rule and corrected three of the six; this
  version replaces it. The evidence is in `results/reference-corrections.json`.
- A second model, from another family, read the shuffled cards blind with the 32
  answerable references of both studies, without IDs or positions. It chose the
  corrected card in all six questions and the published card for every other song
  of this study.
- Three of the six keep some wording from the published card. In the Infest
  references, "internal chaos" is T11's; morality, identity and an unresolved fate
  are T12's, and both references give the position as 12. The Abbey Road reference
  takes the repetition and the longing from T16 and the hesitation and
  unpredictability from T17. Its question asks about repetition and longing, which
  fit T16, so there the reference decides against the question. With that pair left
  as published, recall would be 54.2 / 20.8 / 65.3 / 12.5 percent for full, recent
  3, selective 6, and summary, instead of 54.2 / 16.7 / 63.9 / 12.5. The order of
  the four policies is the same.
- The three questions added in the second pass still fit the published card. Infest
  change asks for internal chaos and a struggle for control, which is how the card
  of T11 describes it. The generator saw the question and not the reference, so its
  answers tend to cite the published card: 18 of the 27 with both cards in view,
  against one for the corrected card (summary answers excluded).
- The correction changes only `evidence_recall` and `target_availability`, computed
  in `analyze.py`. `runs.json` and the probe files keep the original IDs and
  scores. The judge read the references with those IDs, so its scores stay as
  recorded. No study answer or judge score was regenerated; the blind readings are
  the only new model output.
