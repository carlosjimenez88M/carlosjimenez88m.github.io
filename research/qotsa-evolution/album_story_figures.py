#!/usr/bin/env python3
"""Catalogue-first figures: what changes between QOTSA records?

Reads only saved results. Two model readers remain separate, not averaged into a
single cultural history. Every numerical plot uses songs as its unit. Passage
comparisons are explicitly selected close readings, not estimates of prevalence.
No APIs, no lyric text exports, and no changes to the existing atlas or article.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import PercentFormatter
import numpy as np

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
OUT = HERE / "story_figures"
QA = Path("/private/tmp/qotsa-story-qa")
PAPER, INK, MUTED = "#fbfaf6", "#24343a", "#5d6d72"
TEAL, RUST, LINE = "#177d78", "#b46139", "#d7dfda"
READERS = ("openai", "anthropic")
READER_NAMES = {"openai": "OpenAI · lectura A", "anthropic": "Anthropic · lectura B"}
THEMES = {
    "attachment_desire": "Vínculo / deseo", "loss_separation": "Pérdida / separación",
    "agency_control": "Control / agencia", "escape_intoxication": "Escape / intoxicación",
    "identity_performance": "Identidad / representación", "mortality_time": "Finitud / tiempo",
    "social_alienation": "Exclusión / pertenencia", "material_exchange": "Mercancía / trabajo",
    "consequences": "Consecuencias de acciones",
}
SHORT_ALBUMS = {
    "qotsa1998": "Queens of the Stone Age", "rated2000": "Rated R",
    "deaf2002": "Songs for the Deaf", "lullabies2005": "Lullabies to Paralyze",
    "era2007": "Era Vulgaris", "clockwork2013": "…Like Clockwork",
    "villains2017": "Villains", "roman2023": "In Times New Roman…",
}
FOCI = {
    "qotsa1998": ["attachment_desire", "agency_control", "social_alienation"],
    "rated2000": ["escape_intoxication", "attachment_desire", "mortality_time"],
    "deaf2002": ["attachment_desire", "loss_separation", "mortality_time"],
    "lullabies2005": ["attachment_desire", "loss_separation", "agency_control"],
    "era2007": ["identity_performance", "agency_control", "attachment_desire"],
    "clockwork2013": ["identity_performance", "loss_separation", "social_alienation"],
    "villains2017": ["attachment_desire", "agency_control", "loss_separation"],
    "roman2023": ["attachment_desire", "loss_separation", "consequences"],
}
QUESTIONS = {
    "qotsa1998": "¿Cómo se relacionan deseo, presión y pertenencia?",
    "rated2000": "La evasión convive con la fragilidad desde temprano.",
    "deaf2002": "Vínculo, pérdida y finitud ocupan una parte del repertorio.",
    "lullabies2005": "Se selecciona más la pérdida; el vínculo conserva su lugar.",
    "era2007": "Identidad y control cobran relieve; el vínculo cede espacio.",
    "clockwork2013": "La identidad permanece alta; regresan pérdida y exclusión.",
    "villains2017": "Repuntan vínculo y agencia; refugio y dominio no son lo mismo.",
    "roman2023": "Se selecciona menos el vínculo y más la pérdida que en 2017.",
}
TRANSITION_FOCI = [
    ["attachment_desire", "social_alienation", "mortality_time"],
    ["escape_intoxication", "attachment_desire", "mortality_time"],
    ["loss_separation", "attachment_desire", "mortality_time"],
    ["identity_performance", "agency_control", "attachment_desire"],
    ["agency_control", "attachment_desire", "social_alienation"],
    ["agency_control", "attachment_desire", "loss_separation"],
    ["attachment_desire", "loss_separation", "social_alienation"],
]
CAPTIONS = []
THEME_LIMIT = "Se pidieron hasta tres temas por letra; se conservan seis lecturas OpenAI con cuatro. Son selecciones, no un inventario exhaustivo: no seleccionar no demuestra ausencia."

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans", "Arial", "sans-serif"],
    "svg.fonttype": "none", "figure.facecolor": PAPER, "axes.facecolor": PAPER,
    "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED,
    "ytick.color": INK, "font.size": 11,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.spines.left": False, "axes.spines.bottom": False,
})


def wrap(s, width=50):
    return "\n".join(textwrap.wrap(str(s), width, break_long_words=False))


def load(name):
    return json.loads((RESULTS / name).read_text())


def head(fig, title, subtitle):
    fig.text(.055, .956, title, fontsize=23, fontweight="bold", va="top")
    fig.text(.055, .907, subtitle, fontsize=11, color=MUTED, va="top")


def save(fig, name, title, caption):
    OUT.mkdir(parents=True, exist_ok=True); QA.mkdir(parents=True, exist_ok=True)
    y = .15 if fig.get_size_inches()[1] < 8 else .105
    fig.text(.055, y, wrap(caption, 145), fontsize=9.6, color=MUTED, va="top", linespacing=1.65)
    fig.savefig(OUT / f"{name}.svg", facecolor=PAPER)
    fig.savefig(QA / f"{name}.png", facecolor=PAPER, dpi=140)
    plt.close(fig)
    CAPTIONS.append({"file": f"{name}.svg", "title": title, "caption_es": caption})


def field(album, provider, key):
    group = "flags" if key == "consequences" else "themes"
    obj = album["providers"][provider][group][key]
    assert obj["n"] > 0 and 0 <= obj["count"] <= obj["n"]
    return obj


def reader_legend(ax, loc="upper left", **kwargs):
    handles = [
        Line2D([], [], color=TEAL, marker="o", linestyle="none", label=READER_NAMES["openai"], markersize=7),
        Line2D([], [], color=RUST, marker="s", linestyle="none", label=READER_NAMES["anthropic"], markersize=6),
    ]
    ax.legend(handles=handles, frameon=False, loc=loc, **kwargs)


def album_map(albums):
    fig = plt.figure(figsize=(18, 14))
    ax = fig.add_axes([.045, .16, .92, .66]); ax.set_xlim(0, 1); ax.set_ylim(-.5, 7.7); ax.axis("off")
    ax.plot([.018, .018], [0, 7], color=LINE, linewidth=2, zorder=0)
    for i, album in enumerate(albums):
        y = 7 - i
        ax.scatter(.018, y, s=45, color=TEAL, zorder=3)
        if i % 2 == 0: ax.add_patch(FancyBboxPatch((.05, y - .43), .925, .86, boxstyle="round,pad=.01,rounding_size=.018", facecolor="#eff3ef", edgecolor="none", zorder=0))
        ax.text(.065, y + .25, f"{album['year']}  ·  {SHORT_ALBUMS[album['album_id']]}", fontsize=14.2, fontweight="bold", va="center")
        ax.text(.065, y - .02, wrap(QUESTIONS[album["album_id"]], 48), fontsize=10.1, color=MUTED, va="center", linespacing=1.5)
        for j, key in enumerate(FOCI[album["album_id"]]):
            x = .475 + j * .173
            a, b = field(album, "openai", key), field(album, "anthropic", key)
            ax.text(x, y + .27, wrap(THEMES[key], 20), fontsize=10.3, va="top", fontweight="bold", linespacing=1.45)
            ax.scatter(x + .005, y - .27, color=TEAL, s=28, marker="o")
            ax.text(x + .024, y - .27, f"{a['count']}/{a['n']}", color=TEAL, fontsize=12, va="center")
            ax.scatter(x + .082, y - .27, color=RUST, s=27, marker="s")
            ax.text(x + .101, y - .27, f"{b['count']}/{b['n']}", color=RUST, fontsize=12, va="center")
    head(fig, "Ocho discos; distintos lugares para el deseo, el poder y la pérdida", "Selecciones temáticas: se pidieron hasta tres asuntos por letra · cada cifra cuenta canciones, no intensidad emocional")
    fig.text(.475, .855, "● OpenAI · lectura A          ■ Anthropic · lectura B", fontsize=11, color=MUTED)
    save(fig, "story-album-map", "Un recorrido temático por ocho discos", "Cada casilla: letras donde el lector seleccionó la categoría / respuestas válidas del disco. " + THEME_LIMIT + " Los tres focos mostrados por disco son una selección editorial posterior, no tópicos automáticos. Filas con separación igual en orden de publicación, sin representar años intermedios. Consecuencias es un rasgo discursivo sin ese cupo.")


def adjacent_shifts(albums):
    fig, axes = plt.subplots(4, 2, figsize=(18, 16))
    fig.subplots_adjust(left=.16, right=.96, top=.85, bottom=.19, hspace=.72, wspace=.60)
    for i, (left, right, keys) in enumerate(zip(albums[:-1], albums[1:], TRANSITION_FOCI)):
        ax = axes.flat[i]
        ax.axvline(0, color=MUTED, linestyle=(0, (3, 3)), linewidth=1)
        for j, key in enumerate(keys):
            for provider, offset, color, marker in [("openai", -.12, TEAL, "o"), ("anthropic", .12, RUST, "s")]:
                before, after = field(left, provider, key), field(right, provider, key)
                delta = (after["proportion"] - before["proportion"]) * 100
                yy = j + offset
                ax.plot([0, delta], [yy, yy], color=color, alpha=.45, linewidth=2)
                ax.scatter(delta, yy, color=color, marker=marker, s=40, zorder=3)
                ax.text(delta + (2 if delta >= 0 else -2), yy, f"{delta:+.1f}", color=color, ha="left" if delta >= 0 else "right", va="center", fontsize=9)
            ax.text(-55, j - .02, THEMES[key], ha="right", va="bottom", fontsize=10.4, clip_on=False)
            a0, a1 = field(left, "openai", key), field(right, "openai", key)
            b0, b1 = field(left, "anthropic", key), field(right, "anthropic", key)
            ax.text(-55, j + .19, f"A: {a0['count']}/{a0['n']} → {a1['count']}/{a1['n']}   B: {b0['count']}/{b0['n']} → {b1['count']}/{b1['n']}", ha="right", fontsize=8.4, color=MUTED, clip_on=False)
        ax.set_xlim(-50, 50); ax.set_ylim(2.6, -.6); ax.set_yticks([]); ax.set_xticks([-40, -20, 0, 20, 40]); ax.tick_params(length=0, labelsize=9); ax.grid(axis="x", alpha=.12)
        ax.set_xlabel("Cambio en puntos porcentuales", fontsize=9.4)
        ax.set_title(f"{left['year']} → {right['year']}\n{SHORT_ALBUMS[left['album_id']]} → {SHORT_ALBUMS[right['album_id']]}", loc="left", fontsize=10.5, pad=13)
    note = axes.flat[7]; note.axis("off")
    note.text(0, .95, "Cómo leer un cambio", fontsize=16, fontweight="bold", va="top")
    note.text(0, .72, "Δ = proporción posterior − anterior.\nCon 10 letras, una canción equivale a 10 puntos.\nNo se sigue a los mismos personajes entre discos.\nA y B son dos lecturas; no se promedian.", fontsize=10.3, color=MUTED, va="top", linespacing=1.65)
    reader_legend(note, loc="lower left", fontsize=9.5, ncol=2, columnspacing=1)
    head(fig, "Qué cambia de un disco al siguiente", "Siete comparaciones de selecciones temáticas · se pidieron hasta tres asuntos por letra; cuentas y denominadores visibles")
    save(fig, "story-adjacent-shifts", "Cambios entre los siete pares de álbumes", "Δ = proporción de selecciones del disco posterior menos proporción del anterior. A y B son lectores separados; se muestran tres contrastes escogidos por transición después del análisis. " + THEME_LIMIT + " Son direcciones de anotación, no diferencias significativas ni cambios de los mismos personajes o canciones, ni efectos causales del año.")


def temporal_axis(ax, albums, key, annotate=True):
    years = [a["year"] for a in albums]
    for a in albums:
        one, two = field(a, "openai", key), field(a, "anthropic", key)
        ax.plot([a["year"], a["year"]], [one["proportion"], two["proportion"]], color=LINE, linewidth=3, zorder=1)
    for provider, color, marker in [("openai", TEAL, "o"), ("anthropic", RUST, "s")]:
        values = [field(a, provider, key)["proportion"] for a in albums]
        sizes = []
        for a in albums:
            own, other = field(a, provider, key), field(a, "anthropic" if provider == "openai" else "openai", key)
            same = own["count"] == other["count"] and own["n"] == other["n"]
            sizes.append(145 if same and provider == "openai" else 40 if same else 66)
        ax.scatter(years, values, color=color, s=sizes, marker=marker, edgecolors=PAPER, linewidth=.7, zorder=3)
        if annotate:
            for a, value in zip(albums, values):
                own = field(a, provider, key); other = field(a, "anthropic" if provider == "openai" else "openai", key)
                same = own["count"] == other["count"] and own["n"] == other["n"]
                if same and provider == "anthropic": continue
                offset = 11 if same or own["proportion"] > other["proportion"] else -17
                suffix = " ambos" if same else ""
                ax.annotate(f"{own['count']}/{own['n']}{suffix}", (a["year"], value), xytext=(0, offset), textcoords="offset points", ha="center", fontsize=9.1, color=INK if same else color)
    ax.set_xlim(1996.7, 2024.5); ax.set_ylim(-.12, 1.14)
    ax.set_xticks(years); ax.set_yticks(np.linspace(0, 1, 6)); ax.yaxis.set_major_formatter(PercentFormatter(1)); ax.tick_params(length=0, pad=8)
    ax.grid(axis="y", alpha=.17); ax.set_xlabel("Año del lanzamiento observado", labelpad=10)
    ax.set_ylabel("Letras con selección / respuestas válidas" if key != "consequences" else "Letras con el rasgo / respuestas válidas", labelpad=10)


def temporal_figures(albums):
    specs = [
        ("agency_control", "story-control-over-time", "El control vuelve, pero no ocupa siempre el mismo lugar", "La agencia y sus restricciones se seleccionan en todos los discos; su proporción cae en 2013 y repunta en 2017."),
        ("identity_performance", "story-identity-over-time", "La identidad destaca en Era Vulgaris y …Like Clockwork", "Representación del yo, autenticidad y papel social: dos discos contiguos en el catálogo, separados por seis años."),
        ("consequences", "story-consequences-over-time", "¿Cuándo entra en escena el coste de una acción?", "Se cuenta si la letra representa o considera consecuencias, no si el hablante aprende ni si la acción mejora."),
    ]
    for key, name, heading, subtitle in specs:
        fig, ax = plt.subplots(figsize=(16, 7.3)); fig.subplots_adjust(left=.09, right=.95, top=.73, bottom=.33)
        temporal_axis(ax, albums, key); reader_legend(ax, loc="upper center", bbox_to_anchor=(.5, 1.27), ncol=2, fontsize=10)
        head(fig, heading, subtitle)
        if key == "consequences":
            qualifier = "Este rasgo no tiene el cupo pedido para etiquetas temáticas. No distingue por sí mismo una amenaza de un cuidado ni una consecuencia imaginada de una consumada."
        else:
            qualifier = THEME_LIMIT + " El conteo no determina si cada aparición celebra, objeta o teme ese asunto."
        save(fig, name, heading, "Un punto por álbum y lector; etiqueta / denominador junto al punto. Los tramos verticales unen las dos lecturas de un mismo disco: no son intervalos de confianza. No se trazan valores entre años sin lanzamiento. " + qualifier)


def finitude_and_loss(albums):
    fig, axes = plt.subplots(2, 1, figsize=(16, 10.6)); fig.subplots_adjust(left=.09, right=.95, top=.78, bottom=.24, hspace=.48)
    for ax, key in zip(axes, ("mortality_time", "loss_separation")):
        temporal_axis(ax, albums, key)
        ax.set_title(THEMES[key], loc="left", fontsize=13, fontweight="bold", pad=18)
    reader_legend(axes[0], loc="upper center", bbox_to_anchor=(.5, 1.48), ncol=2, fontsize=10)
    head(fig, "La finitud estaba antes; la pérdida cambia de lugar", "Selecciones de dos asuntos: se pidieron hasta tres etiquetas por letra; cero no equivale a ausencia del asunto")
    save(fig, "story-finitude-loss", "Finitud y pérdida a través de los lanzamientos", "Misma escala de proporciones de selección en ambos paneles, con cuentas y lectores separados. " + THEME_LIMIT + " En 2023 la selección de finitud no alcanza su máximo; pérdida aumenta frente a 2017. No se identifica una madurez creciente. Carnavoyeur importa por cómo trata la finitud, aunque esa categoría no alcance un máximo por álbum.")


def paired_mechanisms(notes):
    pairs = notes["figure_pairs"]
    assert len(pairs) == 3
    fig = plt.figure(figsize=(18, 16.8)); axes = [fig.add_axes([.055, .625 - i * .24, .89, .215]) for i in range(3)]
    for ax, pair in zip(axes, pairs):
        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
        ax.text(0, 1.075, pair["title_es"], fontsize=14.3, fontweight="bold", va="top")
        for x, side, color in [(0, "left", TEAL), (.52, "right", RUST)]:
            c = pair[side]
            ax.add_patch(FancyBboxPatch((x + .01, .27), .445, .67, boxstyle="round,pad=.008,rounding_size=.018", facecolor="#eff3ef", edgecolor=color, linewidth=1.3))
            ax.text(x + .02, .87, f"{c['year']} · {c['title']}", fontsize=12.1, fontweight="bold", color=color, va="top")
            assert len(c["phases"]) == 2
            for phase_i, phase in enumerate(c["phases"]):
                yy = .705 - phase_i * .26
                ax.text(x + .02, yy, wrap(f"{phase_i + 1}. {phase['paraphrase_es']}", 50), fontsize=11, va="top", linespacing=1.4)
                ax.text(x + .02, yy - .125, " · ".join(phase["evidence_ids"]), fontsize=8.6, color=MUTED, va="top")
        ax.text(0, .215, wrap(pair["mechanism_es"], 155), fontsize=10.6, va="top", linespacing=1.55)
        ax.text(0, .055, wrap(pair["caution_es"], 155), fontsize=10, color=MUTED, va="top", linespacing=1.5)
    head(fig, "Un asunto que regresa no tiene que defender la misma posición", "Tres pares sugeridos por la vecindad semántica y revisados en sus pasajes · orden interno sin confundirlo con un desenlace")
    save(fig, "story-paired-mechanisms", "Tres pares de canciones y sus mecanismos", "Los recuadros presentan paráfrasis editoriales y sus IDs de línea; 1 y 2 indican su orden en cada canción. Los embeddings proponen los pares; no acreditan el contraste interpretativo. Son lecturas seleccionadas después de la recuperación y no estiman una tendencia de todo el catálogo. No se identifica un personaje o pareja continua entre discos ni una biografía. Una promesa, un permiso o un deseo no demuestran que su resultado ocurra.")


def embedding_bridges(bridges):
    fig = plt.figure(figsize=(18, 13.5)); ax = fig.add_axes([.055, .19, .89, .64]); ax.set_xlim(0, 1); ax.set_ylim(-.5, 6.6); ax.axis("off")
    for i, trans in enumerate(bridges["transitions"]):
        row = trans["top_six"][0]; y = 6 - i
        if i % 2 == 0: ax.add_patch(FancyBboxPatch((0, y - .42), 1, .84, boxstyle="round,pad=.008,rounding_size=.02", facecolor="#eff3ef", edgecolor="none"))
        ax.text(.02, y + .24, f"{trans['from']['year']} → {trans['to']['year']}", fontsize=10.5, color=MUTED, fontweight="bold")
        ax.text(.02, y - .02, wrap(row["left_title"], 33), fontsize=13, fontweight="bold", va="center")
        ax.plot([.34, .45], [y, y], color=LINE, linewidth=2, linestyle=(0, (2, 3)))
        ax.text(.48, y - .02, wrap(row["right_title"], 33), fontsize=13, fontweight="bold", va="center")
        ranks = "   ·   ".join(f"{r['encoder']}: {r['left_to_right_rank']} ↔ {r['right_to_left_rank']}" for r in row["ranks"])
        ax.text(.48, y - .28, ranks, fontsize=9.4, color=MUTED)
        ax.text(.96, y + .24, f"{trans['candidate_pairs']} pares candidatos", fontsize=8.8, color=MUTED, ha="right")
    head(fig, "Los embeddings proponen estos encuentros entre discos", "Una pareja priorizada por cada transición · posiciones de vecindad recíproca dentro de esos dos álbumes")
    save(fig, "story-embedding-bridges", "Siete encuentros sugeridos por las representaciones", "Pares ordenados después del análisis por media de rangos recíprocos simétricos. small/large: OpenAI text-embedding-3-small/large; e5: multilingual-e5-large-instruct. 1 ↔ 2: primer vecino desde la canción izquierda y segundo en la dirección inversa, dentro del otro disco. Se comparan rangos, no cosenos de escalas distintas. Siempre existe un vecino más cercano, incluso sin relación literaria convincente: los encuentros proponen una lectura, no continuidad de historia, voz o personaje.")


def two_refuges(notes):
    """Close reading supplied by the source audit, not model theme counts."""
    data = notes["figure_two_refuges"]
    fig = plt.figure(figsize=(17, 13))
    ax = fig.add_axes([.055, .18, .89, .65]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    for x, side, color in [(0, "fortress", TEAL), (.52, "hideaway", RUST)]:
        c = data[side]
        ax.add_patch(FancyBboxPatch((x + .008, .015), .463, .965, boxstyle="round,pad=.008,rounding_size=.014", facecolor="#eff3ef", edgecolor=color, linewidth=1.2))
        ax.text(x + .025, .95, f"{c['title']} · Villains (2017)", fontsize=16, fontweight="bold", color=color, va="top")
        for xx, label in [(x + .025, "Voz que habla"), (x + .327, "Destinatario")]:
            ax.add_patch(FancyBboxPatch((xx, .80), .12, .052, boxstyle="round,pad=.01,rounding_size=.01", facecolor=PAPER, edgecolor=LINE))
            ax.text(xx + .06, .826, label, fontsize=9.6, ha="center", va="center")
        ax.annotate("", (x + .315, .826), (x + .157, .826), arrowprops={"arrowstyle": "->", "color": color, "lw": 1.5})
        short_act = {"fortress": "Oferta y consejo", "hideaway": "Promesa y deuda"}[side]
        ax.text(x + .235, .855, short_act, fontsize=9.6, color=color, ha="center", va="bottom")
        assert len(c["rows"]) == 4
        for j, row in enumerate(c["rows"]):
            yy = .715 - j * .17
            ax.text(x + .025, yy, row["label_es"], fontsize=11.8, fontweight="bold", va="top")
            ax.text(x + .025, yy - .035, wrap(row["paraphrase_es"], 59), fontsize=11, va="top", linespacing=1.45)
            ax.text(x + .025, yy - .113, " · ".join(row["evidence_ids"]), fontsize=8.1, color=MUTED, va="top")
    head(fig, "Dos refugios en un disco; dos relaciones con el otro", "Fortress y Hideaway: la cercanía puede ofrecer amparo o exigir posesión. El asunto compartido no decide su valoración.")
    save(fig, "story-two-refuges", "Fortress y Hideaway: amparo, captura y condiciones", data["caption_es"] + " Las flechas señalan a quién se dirige el acto de habla, no una acción cumplida. Las paráfrasis y sus IDs pertenecen a pasajes de dos canciones del mismo disco; no resumen todas sus relaciones.")


def opening_promise(notes, bridges):
    """Opening example: verified adjacent songs, not a synthetic overview."""
    pair = next(p for p in notes["figure_pairs"] if p["transition_id"] == "T07")
    transition = next(t for t in bridges["transitions"] if t["from"]["year"] == 2017 and t["to"]["year"] == 2023)
    row = transition["top_six"][0]
    assert (row["left_id"], row["right_id"]) == (pair["left_song_id"], pair["right_song_id"])
    assert len(row["ranks"]) == 3 and all(r["left_to_right_rank"] == r["right_to_left_rank"] == 1 for r in row["ranks"])
    fig = plt.figure(figsize=(18, 6.5))
    fig.text(.055, .945, "Cuando la distancia deja de estar en el mapa", fontsize=25, fontweight="bold", va="top")
    fig.text(.055, .855, "Primer vecino mutuo en los tres encoders, al buscar entre estos dos discos. La lectura explica qué los acerca y qué los separa.", fontsize=12.3, color=MUTED, va="top")
    ax = fig.add_axes([.055, .20, .89, .60]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    for x, side, color in [(0, "left", TEAL), (.52, "right", RUST)]:
        song = pair[side]
        ax.add_patch(FancyBboxPatch((x + .01, .05), .445, .88, boxstyle="round,pad=.008,rounding_size=.02", facecolor="#eff3ef", edgecolor=color, linewidth=1.5))
        ax.text(x + .025, .865, f"{song['year']} · {song['title']}", fontsize=17, fontweight="bold", color=color, va="top")
        for j, phase in enumerate(song["phases"]):
            yy = .66 - j * .30
            ax.text(x + .025, yy, wrap(f"{j + 1}. {phase['paraphrase_es']}", 40), fontsize=16, va="top", linespacing=1.35)
            ax.text(x + .025, yy - .18, " · ".join(phase["evidence_ids"]), fontsize=10.2, color=MUTED, va="top")
    save(fig, "story-opening-promise", "De la distancia geográfica a la confianza dañada", "En una canción la geografía separa y se promete permanencia; en la otra se desconfía del otro y se rechaza oír amor. Son paráfrasis con IDs, no una pareja continua ni una promesa cumplida. El primer vecino se calcula dentro del álbum opuesto: OpenAI small, large y E5; no dentro del catálogo entero.")


def mobile_text(ops, y, text, *, font=14.5, width=39, color=INK, weight="normal", x=30, gap=0):
    """Lay out in physical points so font sizes stay legible near 400 CSS px."""
    value = wrap(text, width)
    ops.append({"kind": "text", "x": x, "y": y, "text": value,
                "font": font, "color": color, "weight": weight})
    return y + len(value.splitlines()) * font * 1.38 + gap


def save_mobile(ops, height, name):
    """Save a narrow variant without changing primary figures or captions."""
    width = 396  # 5.5 in; renders at essentially 1:1 font scale at 400 CSS px.
    fig = plt.figure(figsize=(width / 72, height / 72))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, width); ax.set_ylim(height, 0); ax.axis("off")
    for op in ops:
        if op["kind"] == "box":
            ax.add_patch(FancyBboxPatch((18, op["y"]), 360, op["height"], boxstyle="round,pad=0,rounding_size=9", facecolor="#eff3ef", edgecolor=op["color"], linewidth=1.25, zorder=0))
        elif op["kind"] == "speech":
            yy = op["y"]
            for xx, label in [(30, "Voz que habla"), (258, "Destinatario")]:
                ax.add_patch(FancyBboxPatch((xx, yy + 21), 108, 28, boxstyle="round,pad=0,rounding_size=5", facecolor=PAPER, edgecolor=LINE, linewidth=1))
                ax.text(xx + 54, yy + 35, label, ha="center", va="center", fontsize=11, color=INK)
            ax.annotate("", (250, yy + 35), (146, yy + 35), arrowprops={"arrowstyle": "->", "color": op["color"], "lw": 1.5})
            ax.text(198, yy, op["text"], fontsize=10.5, ha="center", va="top", color=op["color"])
        else:
            ax.text(op["x"], op["y"], op["text"], fontsize=op["font"], color=op["color"], fontweight=op["weight"], va="top", linespacing=1.38)
    OUT.mkdir(parents=True, exist_ok=True); QA.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.svg", facecolor=PAPER)
    fig.savefig(QA / f"{name}.png", facecolor=PAPER, dpi=140)
    fig.savefig(QA / f"{name}-400.png", facecolor=PAPER, dpi=400 / (width / 72))
    plt.close(fig)


def mobile_variants(notes, captions):
    """Same audited content, stacked songs; no new estimates or captions."""
    by_file = {c["file"]: c["caption_es"] for c in captions}
    pair = next(p for p in notes["figure_pairs"] if p["transition_id"] == "T07")
    ops = []; y = 24
    y = mobile_text(ops, y, "Cuando la distancia deja de estar en el mapa", font=21, width=29, weight="bold", gap=12)
    y = mobile_text(ops, y, "Primer vecino mutuo en los tres encoders, al buscar entre estos dos discos. La lectura explica qué los acerca y qué los separa.", font=12.4, width=45, color=MUTED, gap=22)
    for side, color in [("left", TEAL), ("right", RUST)]:
        song = pair[side]; start = y
        box = {"kind": "box", "y": start, "height": 0, "color": color}; ops.append(box)
        y = mobile_text(ops, y + 18, f"{song['year']} · {song['title']}", font=17, width=34, color=color, weight="bold", gap=17)
        for j, phase in enumerate(song["phases"]):
            y = mobile_text(ops, y, f"{j + 1}. {phase['paraphrase_es']}", gap=7)
            y = mobile_text(ops, y, " · ".join(phase["evidence_ids"]), font=9.5, width=49, color=MUTED, gap=18)
        box["height"] = y - start + 1; y += 24
    y = mobile_text(ops, y + 2, by_file["story-opening-promise.svg"], font=10.5, width=53, color=MUTED, gap=22)
    save_mobile(ops, y, "story-opening-promise-mobile")

    data = notes["figure_two_refuges"]
    ops = []; y = 24
    y = mobile_text(ops, y, "Dos refugios en un disco; dos relaciones con el otro", font=21, width=28, weight="bold", gap=12)
    y = mobile_text(ops, y, "Fortress y Hideaway: la cercanía puede ofrecer amparo o exigir posesión. El asunto compartido no decide su valoración.", font=12.4, width=45, color=MUTED, gap=22)
    for side, color, act in [("fortress", TEAL, "Oferta y consejo"), ("hideaway", RUST, "Promesa y deuda")]:
        song = data[side]; start = y
        box = {"kind": "box", "y": start, "height": 0, "color": color}; ops.append(box)
        y = mobile_text(ops, y + 18, f"{song['title']} · Villains (2017)", font=18, width=33, color=color, weight="bold", gap=15)
        ops.append({"kind": "speech", "y": y, "text": act, "color": color}); y += 78
        for row in song["rows"]:
            y = mobile_text(ops, y, row["label_es"], font=13.7, width=42, weight="bold", gap=5)
            y = mobile_text(ops, y, row["paraphrase_es"], gap=8)
            y = mobile_text(ops, y, " · ".join(row["evidence_ids"]), font=9.1, width=49, color=MUTED, gap=21)
        box["height"] = y - start; y += 24
    y = mobile_text(ops, y + 2, by_file["story-two-refuges.svg"], font=10.5, width=53, color=MUTED, gap=22)
    save_mobile(ops, y, "story-two-refuges-mobile")


def main():
    if "--mobile-only" in sys.argv:
        mobile_variants(load("album-close-readings.es.json"), json.loads((OUT / "captions.json").read_text()))
        print("2 mobile variants saved; primary figures and captions unchanged")
        return
    analysis = load("readings-analysis.json"); albums = analysis["albums"]
    assert len(albums) == 8 and sum(a["n_songs"] for a in albums) == 88
    assert [a["year"] for a in albums] == [1998, 2000, 2002, 2005, 2007, 2013, 2017, 2023]
    album_map(albums); adjacent_shifts(albums); temporal_figures(albums); finitude_and_loss(albums)
    close_readings = load("album-close-readings.es.json")
    bridges = load("album-bridges.json")
    paired_mechanisms(close_readings); embedding_bridges(bridges)
    if "figure_two_refuges" in close_readings: two_refuges(close_readings)
    opening_promise(close_readings, bridges)
    (OUT / "captions.json").write_text(json.dumps(CAPTIONS, ensure_ascii=False, indent=2) + "\n")
    mobile_variants(close_readings, CAPTIONS)
    print(f"{len(CAPTIONS)} catalogue-first figures: {OUT}")
    print(f"QA PNGs: {QA}")


if __name__ == "__main__": main()
