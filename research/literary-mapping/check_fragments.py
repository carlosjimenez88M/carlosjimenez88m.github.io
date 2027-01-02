"""Rebuild the 1,867 fragments and open the closest pairs in full (1 January 2027). No embeddings are computed.

The January 2026 run printed only the first 100 characters of each fragment. This script repeats its cleaning and its
cuts on the public TidyTuesday files, checks that they give the same counts, and prints the six fragments the essay
discusses. It also lists the books the 2026 code lost. The texts are in the public domain (Project Gutenberg).

Download christmas_novels.csv, christmas_novel_authors.csv and christmas_novel_text.csv (6 MB) from
https://github.com/rfordatascience/tidytuesday/tree/main/data/2025/2025-12-30 and run:
    python check_fragments.py FOLDER      (needs pandas and numpy)
"""
import re
import sys
from pathlib import Path
import numpy as np
import pandas as pd

folder = Path(sys.argv[1])
novels, authors, text = (pd.read_csv(folder / f"christmas_{n}.csv") for n in ("novels", "novel_authors", "novel_text"))
text["text"] = text["text"].replace(r"^\s*$", np.nan, regex=True)
full = novels.merge(text, on="gutenberg_id").dropna(subset=["text"]).merge(authors, on="gutenberg_author_id", how="left")
full["age"] = full.deathdate.astype("Int64") - full.birthdate.astype("Int64")


def clean(t):
    for pattern, new in ((r"\[illustration:.*?\]", ""), (r"\[transcriber'?s? note:.*?\]", "")): t = re.sub(pattern, new, t, flags=re.I)
    for pattern, new in ((r"\[.*?\]", ""), (r"-{3,}", " "), (r"\s+", " "), (r"_", " "), (r"<.*?>", " "), (r'"', " "), (r"\* \* \* \* \*", " ")): t = re.sub(pattern, new, t)
    return re.sub(r"\s+", " ", t.strip()).lower().strip()


# groupby drops rows whose key is empty: the books of authors with no birth or death date disappear here
books = full.groupby(["gutenberg_id", "title", "author", "age"])["text"].apply(lambda x: " ".join(s.strip() for s in x if s.strip())).reset_index()
books["text"] = books["text"].map(clean)
lost = novels[~novels.gutenberg_id.isin(books.gutenberg_id)]
print("books in the file:", novels.gutenberg_id.nunique(), "| rows analysed:", len(books), "| books analysed:", books.gutenberg_id.nunique())
print("lost:", lost.title.tolist())
frag = pd.DataFrame([(r.title, r.author, i, r.text[s:s + 3000]) for r in books.itertuples() for i, s in enumerate(range(0, len(r.text), 2900))], columns=["title", "author", "i", "text"])
print("fragments:", len(frag), "(the 2026 run printed 1867)")
for code in (17743, 42919):
    x = text[text.gutenberg_id == code].text.dropna().tolist()
    print(code, "share of lines followed by their own copy:", np.mean([x[i] == x[i + 1] for i in range(0, len(x) - 1, 2)]))
for start in ("th, $3; cloth, gilt leaves", "by mrs. harriet beecher stowe", "the christmas books of mr. m. a. titmarsh by", "known to be seen sitting in this place",
              "re most rapidly dying out", "n those virgins arose"):
    r = frag[frag.text.str.startswith(start)].iloc[0]
    print(f"\n### {r.author} | {r.title} | fragment {r.i}\n{r.text}")
