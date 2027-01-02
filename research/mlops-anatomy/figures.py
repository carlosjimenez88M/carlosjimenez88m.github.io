"""Figures for Part 1 of "Anatomy of an MLOps Pipeline", in English and Spanish.

Run from the root of the repository:
    python research/mlops-anatomy/figures.py

The values are the published ones:
- imputation: output of compare_all_methods(), also in static/research/mlops-part-2/runs.json
- silhouette: KMeans(k, n_init=10, random_state=42) on latitude and longitude of the
  20,640 districts in the public California housing dataset (recomputed 2027-01-01)
- importances: the registered random forest, read from the W&B panel in
  content/mlops/img/feature_selection.png
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parents[2] / "static/img/mlops-anatomy"
INK, MUTED, BAR, SOFT, RULE, PAPER = "#24343a", "#52666e", "#5f7c86", "#9fb0ab", "#dfe5e2", "#fbfaf6"
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Helvetica Neue", "Arial", "DejaVu Sans"],
    "font.size": 15, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED,
    "ytick.color": INK, "svg.fonttype": "path", "svg.hashsalt": "mlops-anatomy",
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "axes.edgecolor": RULE, "figure.facecolor": PAPER, "axes.facecolor": PAPER,
})

IMPUTATION = [("median", 450.53), ("mean", 436.71), ("knn", 65.48), ("iterative", 48.80)]
SILHOUETTE = [0.7562, 0.6472, 0.6008, 0.5829, 0.5698, 0.5721, 0.4832, 0.4966, 0.5076, 0.4984,
              0.4560, 0.5076, 0.5195, 0.4655, 0.4894, 0.4946, 0.4619, 0.4937, 0.4831]
IMPORTANCE = [("median_income", .4083), ("INLAND", .1498), ("longitude", .1284), ("latitude", .1088),
              ("total_rooms", .0377), ("population", .0364), ("housing_median_age", .0349),
              ("<1H OCEAN", .0292), ("total_bedrooms", .0222), ("households", .0200),
              ("NEAR OCEAN", .0116), ("NEAR BAY", .0081), ("cluster_label", .0048), ("ISLAND", .0000)]

TEXT = {
    "en": {
        "imp": "Filling in the gaps: error by method", "imp_x": "RMSE, in bedrooms (lower is better)",
        "median": "Median", "mean": "Mean", "knn": "KNN (5 neighbors)", "iterative": "Iterative\n(random forest)",
        "sil": "How well the groups separate", "sil_x": "Number of groups (K)", "sil_y": "Silhouette score",
        "fi": "What the random forest used", "fi_x": "Importance (the 14 add up to 1)"},
    "es": {
        "imp": "Rellenar los huecos: error por método", "imp_x": "RMSE, en dormitorios (más bajo es mejor)",
        "median": "Mediana", "mean": "Media", "knn": "KNN (5 vecinos)", "iterative": "Iterativo\n(random forest)",
        "sil": "Qué tan separados quedan los grupos", "sil_x": "Número de grupos (K)", "sil_y": "Silhouette score",
        "fi": "Lo que usó el random forest", "fi_x": "Importancia (las 14 suman 1)"},
}


def number(value, digits, lang):
    text = f"{value:.{digits}f}"
    return text.replace(".", ",") if lang == "es" else text


def title(fig, text):
    fig.text(.03, .965, text, fontsize=19, fontweight="bold", va="top")


def save(fig, name, lang):
    fig.savefig(OUT / f"{name}-{lang}.svg", metadata={"Date": None})
    plt.close(fig)


def bars(rows, labels, highlight, digits, name, head, xlabel, lang, size, left):
    fig, ax = plt.subplots(figsize=size)
    fig.subplots_adjust(left=left, right=.87, top=1 - .85 / size[1], bottom=.75 / size[1])
    values = [v for _, v in rows]
    ax.barh(labels, values, color=[BAR if k in highlight else SOFT for k, _ in rows], height=.62)
    ax.invert_yaxis()
    for i, v in enumerate(values):
        ax.text(v + max(values) * .015, i, number(v, digits, lang), va="center", fontsize=14)
    ax.set_xlim(0, max(values)); ax.set_xticks([]); ax.tick_params(length=0)
    ax.spines["bottom"].set_visible(False)
    ax.set_xlabel(xlabel, fontsize=14, loc="left"); title(fig, head)
    save(fig, name, lang)


for lang, t in TEXT.items():
    bars(IMPUTATION, [t[k] for k, _ in IMPUTATION], {"iterative"}, 1, "imputation", t["imp"], t["imp_x"],
         lang, (7.2, 4.2), .27)
    bars(IMPORTANCE, [k for k, _ in IMPORTANCE], {"cluster_label"}, 4, "importance", t["fi"], t["fi_x"],
         lang, (7.2, 7.4), .32)

    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    fig.subplots_adjust(left=.12, right=.96, top=.85, bottom=.16)
    ks = list(range(2, 21))
    ax.plot(ks, SILHOUETTE, color=BAR, lw=2, marker="o", ms=6)
    ax.set_xticks(range(2, 21, 2)); ax.set_ylim(.4, .8); ax.set_yticks([.4, .5, .6, .7, .8])
    ax.set_yticklabels([number(v, 1, lang) for v in (.4, .5, .6, .7, .8)])
    ax.yaxis.grid(True, color=RULE); ax.set_axisbelow(True); ax.tick_params(length=0)
    for k, dx, dy in ((2, .45, .0), (3, .45, .008), (8, -.2, -.045)):
        ax.text(k + dx, SILHOUETTE[k - 2] + dy, f"K={k}: {number(SILHOUETTE[k - 2], 3, lang)}", fontsize=14,
                va="center", ha="left" if k < 8 else "center")
    ax.set_xlabel(t["sil_x"], fontsize=14); ax.set_ylabel(t["sil_y"], fontsize=14); title(fig, t["sil"])
    save(fig, "silhouette", lang)
