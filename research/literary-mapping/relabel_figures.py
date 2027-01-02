"""Correct two figures of the Christmas-novels essay without touching their data (1 January 2027).

- narrative-arcs: the 2026 picture is kept and only its words change. The axis said "Emotional State"; it is the
  first principal component, and nothing measured emotion. The padded ends of the red line are marked.
- author-connections: redrawn from the ten cosines printed by the original run. Its title said "Inspiration".

uv run --no-project --with pillow --with matplotlib python research/literary-mapping/relabel_figures.py
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
DEST = ROOT / "static/img/literary-mapping"
TEXT = {
    "es": {"title": "Dos novelas a lo largo de una dirección del mapa", "y": "Primera componente principal (no mide emoción)",
           "x": "Posición en el libro (fragmento)", "a": "A Christmas Carol", "b": "Mr. Blake's Walking-Stick",
           "pad": "Subida artificial:\nrelleno de ceros", "pairs": "El par de fragmentos más parecido entre cada dos autores",
           "cos": "Similitud del coseno", "ad": "parecen listas de editorial", "dec": ","},
    "en": {"title": "Two novels along one direction of the map", "y": "First principal component (doesn't measure emotion)",
           "x": "Position in the book (fragment)", "a": "A Christmas Carol", "b": "Mr. Blake's Walking-Stick",
           "pad": "Artificial rise:\nzero-padding", "pairs": "The closest pair of fragments between every two authors",
           "cos": "Cosine similarity", "ad": "both look like publishers' lists", "dec": "."}}
PAIRS = [("McIntosh", "Hale", .8113), ("Finley", "Hale", .7945), ("Thackeray", "Hale", .7928), ("Allen", "Hale", .7855),
         ("McIntosh", "Allen", .7815), ("Finley", "Allen", .7778), ("McIntosh", "Finley", .7740), ("Thackeray", "Allen", .7663),
         ("McIntosh", "Thackeray", .7623), ("Thackeray", "Finley", .7520)]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12})
source = Image.open(ROOT / "research/literary-mapping/narrative-arcs-2026.png").convert("RGB")
W, H = source.size
for lang, t in TEXT.items():
    fig = plt.figure(figsize=(W / 100, H / 100), dpi=150)
    ax = fig.add_axes([0, 0, 1, 1]); ax.imshow(source); ax.axis("off"); ax.set_xlim(0, W); ax.set_ylim(H, 0)
    for x, y, w, h in [(200, 0, 850, 32), (0, 30, 27, 470), (400, 515, 420, 30), (868, 40, 290, 50)]:
        ax.add_patch(plt.Rectangle((x, y), w, h, fc="white", ec="none", zorder=2))
    ax.add_patch(plt.Rectangle((1077, 95), 42, 398, fc="#8a8a8a", alpha=.18, ec="none", zorder=2))
    ax.text(1070, 130, t["pad"], ha="right", va="center", fontsize=11, color="#333", zorder=3)
    ax.text(W / 2, 17, t["title"], ha="center", va="center", fontsize=14, zorder=3)
    ax.text(15, 265, t["y"], ha="center", va="center", rotation=90, fontsize=11, zorder=3)
    ax.text(620, 531, t["x"], ha="center", va="center", fontsize=11, zorder=3)
    for y, color, style, name in [(54, "#E63946", "-", t["a"]), (77, "#457B9D", "--", t["b"])]:
        ax.plot([905, 940], [y, y], color=color, ls=style, lw=3, zorder=3)
        ax.text(950, y, name, va="center", fontsize=11, zorder=3)
    fig.savefig(DEST / f"narrative-arcs-{lang}.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5.6), dpi=150)
    for i, (a, b, v) in enumerate(PAIRS):
        color = "#C2492F" if i == 0 else "#2F5D8A"
        ax.plot([.74, v], [i, i], color="#d5d5d5", lw=1.5, zorder=1)
        ax.scatter(v, i, s=70, color=color, zorder=2)
        ax.text(v + .0025, i, f"{v:.2f}".replace(".", t["dec"]), va="center")
    ax.text(.852, .42, t["ad"], va="center", ha="right", fontsize=10, color="#C2492F")
    ax.set_yticks(range(10), [f"{a} – {b}" for a, b, _ in PAIRS]); ax.invert_yaxis(); ax.set_xlim(.74, .852)
    ticks = [.74, .76, .78, .80, .82]
    ax.set_xticks(ticks, [f"{x:.2f}".replace(".", t["dec"]) for x in ticks]); ax.set_xlabel(t["cos"])
    ax.set_title(t["pairs"], fontsize=13, loc="left", x=-.28, pad=14)
    for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)
    fig.tight_layout(); fig.savefig(DEST / f"author-connections-{lang}.png"); plt.close(fig)
