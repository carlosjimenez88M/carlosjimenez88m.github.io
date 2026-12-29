"""Render design-only diagrams from the frozen QOTSA manifest.

These are study-design illustrations, not embedding or lyric-analysis results.
SVG keeps text selectable. PNGs are private local visual-QA previews.
"""

from __future__ import annotations

from datetime import date
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "figures"
PREVIEW = Path("/private/tmp/qotsa-design-preview")
PAPER = "#fbfaf6"
INK = "#222f35"
MUTED = "#617078"
LINE = "#d9dfdc"
TEAL = "#147d7b"
ORANGE = "#ad5a32"
PALE = "#e8f3ef"

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "sans-serif"],
        "svg.fonttype": "none",
        "axes.facecolor": PAPER,
        "figure.facecolor": PAPER,
        "text.color": INK,
        "axes.labelcolor": MUTED,
        "xtick.color": MUTED,
        "ytick.color": INK,
        "font.size": 11,
    }
)


def load_inputs():
    albums = json.loads((ROOT / "albums.json").read_text())
    boundary = json.loads((ROOT / "release-boundary.json").read_text())
    tracks = [track for album in albums for track in album["tracks"]]
    counts = boundary["main_corpus"]
    assert len(albums) == counts["albums"]
    assert len(tracks) == counts["track_records"]
    assert sum(track["instrumental_candidate"] for track in tracks) == counts["instrumental_candidates"]
    assert sum(track["lyric_status"] != "not_acquired" for track in tracks) == counts["lyrics_acquired"]
    return albums, boundary


def save(fig, name):
    OUTPUT.mkdir(parents=True, exist_ok=True)
    PREVIEW.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT / f"{name}.svg", facecolor=PAPER)
    fig.savefig(PREVIEW / f"{name}.png", dpi=140, facecolor=PAPER)
    plt.close(fig)


def decimal_year(day: date) -> float:
    first = date(day.year, 1, 1)
    next_first = date(day.year + 1, 1, 1)
    return day.year + (day - first).days / (next_first - first).days


def corpus_timeline(albums, boundary):
    fig = plt.figure(figsize=(15, 10.5))
    fig.text(.045, .952, "El catálogo que podemos comparar", fontsize=25, fontweight="bold")
    fig.text(.045, .912, "QUEENS OF THE STONE AGE  /  DISEÑO DEL ESTUDIO  /  CORTE: 26 OCT 2026", fontsize=10, color=MUTED)
    counts = boundary["main_corpus"]
    metrics = [
        (str(counts["albums"]), "álbumes en el manifiesto"),
        (str(counts["track_records"]), "pistas documentadas"),
        (str(counts["candidate_lyrical_records"]), "posibles letras · por verificar"),
        (str(counts["lyrics_acquired"]), "letras adquiridas y analizadas"),
    ]
    for index, (number, label) in enumerate(metrics):
        x = .045 + index * .24
        fig.text(x, .851, number, fontsize=28, color=TEAL, fontweight="bold")
        fig.text(x + .046, .852, label, fontsize=10, va="bottom")
    ax = fig.add_axes([.285, .295, .675, .48])
    cutoff = date.fromisoformat(boundary["cutoff_date"])
    future = boundary["future_album"]
    future_date = date.fromisoformat(future["release_date"])
    cut_x = decimal_year(cutoff)
    ax.axvspan(cut_x, 2028, color="#f3e8df", alpha=.85)
    ax.axvline(cut_x, color=ORANGE, linewidth=1.3, linestyle=(0, (4, 4)))
    ax.text(cut_x - .15, 8.7, "corte", color=ORANGE, fontsize=9, ha="right")
    labels = []
    for index, album in enumerate(albums):
        y = len(albums) - index
        year = album["year"]
        known_date = album.get("release_date")
        x = decimal_year(date.fromisoformat(known_date)) if known_date else year + .5
        count = len(album["tracks"])
        instrumental = sum(track["instrumental_candidate"] for track in album["tracks"])
        ax.hlines(y, 1997.5, x, color=LINE, linewidth=1.1, zorder=1)
        ax.scatter(x, y, s=75, c=TEAL, edgecolors=PAPER, linewidths=1.2, zorder=3)
        if not known_date:
            # Only the year is established: the horizontal bar marks its precision.
            ax.plot([year, year + 1], [y, y], color=TEAL, linewidth=3, alpha=.45, zorder=2)
        ax.text(x + .38, y, f"{year}  ·  {count} pistas", fontsize=10, va="center")
        title = album["title"]
        suffix = f"  ·  {instrumental} posible instrumental" if instrumental else ""
        labels.append((y, title, suffix))
    ax.hlines(0, 1997.5, decimal_year(future_date), color=LINE, linewidth=1.1)
    ax.scatter(decimal_year(future_date), 0, s=85, facecolors=PAPER, edgecolors=ORANGE, linewidths=2, zorder=4)
    ax.text(2025.9, .28, "30 OCT 2026", fontsize=9, color=ORANGE, ha="right")
    labels.append((0, future["title"], "  ·  anunciado; fuera del análisis"))
    ax.set_xlim(1997.5, 2028)
    ax.set_ylim(-.45, 9)
    ax.set_xticks([1998, 2002, 2006, 2010, 2014, 2018, 2022, 2026])
    ax.set_yticks([])
    ax.tick_params(axis="x", labelsize=10, length=0, pad=9)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xlabel("Año de publicación · separación proporcional al tiempo transcurrido", fontsize=10, labelpad=15)
    for y, title, suffix in labels:
        fraction = (y + .45) / 9.45
        fig_y = .295 + .48 * fraction
        fig.text(.045, fig_y, title, fontsize=11, va="center", fontweight="bold" if y == 0 else "normal")
        if suffix:
            fig.text(.045, fig_y - .018, suffix.strip(" ·"), fontsize=8.2, color=ORANGE if y == 0 else MUTED, va="center")

    fig.text(.045, .235, "Qué representa el gráfico", fontsize=12, fontweight="bold")
    fig.text(.045, .210, "Metadatos de lanzamientos, no una evolución semántica ya medida.\nDos pistas son candidatas instrumentales: la elegibilidad de las 88 restantes\ny sus créditos todavía debe verificarse. Un año sin disco no es un dato lírico.", fontsize=10, linespacing=1.65, color=MUTED, va="top")

    inset = fig.add_axes([.64, .13, .30, .08])
    inset.plot([24, 31], [.5, .5], color=LINE, linewidth=2)
    inset.axvline(26, color=ORANGE, linestyle=(0, (3, 3)), linewidth=1)
    inset.scatter(30, .5, s=85, facecolors=PAPER, edgecolors=ORANGE, linewidths=2, zorder=4)
    inset.text(26, .82, "corte", ha="center", color=ORANGE, fontsize=8)
    inset.text(30, .82, "Perfecth", ha="center", color=ORANGE, fontsize=8)
    inset.set_xticks([24, 26, 28, 30])
    inset.set_xticklabels(["24 oct", "26 oct", "28 oct", "30 oct"], fontsize=8)
    inset.set_yticks([])
    inset.set_xlim(23, 31.5)
    inset.set_ylim(0, 1)
    inset.tick_params(axis="x", length=0)
    for spine in inset.spines.values():
        spine.set_visible(False)
    fig.text(.64, .225, "Ampliación del límite temporal · octubre de 2026", fontsize=9, color=MUTED)
    fig.text(.045, .09, "● Lanzamiento documentado    ━ Precisión de año cuando falta la fecha exacta    ○ Anunciado, no publicado al corte", fontsize=9, color=MUTED)
    fig.text(.045, .052, "Fuentes del manifiesto: QOTSA / Bandcamp e Interscope · Perfecth: QOTSA / Bandcamp y tienda oficial.\nEntrada: albums.json + release-boundary.json · Alive in the Catacombs (2025) se reserva como estrato de reinterpretaciones.", fontsize=8.3, color=MUTED, linespacing=1.55)
    save(fig, "corpus-timeline")


def card(ax, x, y, w, h, number, title, detail, completed=False):
    edge = TEAL if completed else "#b8c2c1"
    box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.015", linewidth=1.3, facecolor=PALE if completed else PAPER, edgecolor=edge, linestyle="solid" if completed else (0, (4, 3)))
    ax.add_patch(box)
    ax.text(x + .018, y + h - .037, f"{number:02d}", fontsize=13, fontweight="bold", color=TEAL if completed else MUTED, va="top")
    ax.text(x + .068, y + h - .037, title, fontsize=12, fontweight="bold", va="top", linespacing=1.45)
    ax.text(x + .018, y + .061, detail, fontsize=9.3, color=MUTED, va="bottom", linespacing=1.65)
    ax.text(x + .018, y + .020, "METADATOS REUNIDOS" if completed else "PLANIFICADO", fontsize=8, fontweight="bold", color=TEAL if completed else MUTED)


def arrow(ax, a, b):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=13, linewidth=1.3, color=MUTED, connectionstyle="arc3,rad=0"))


def workflow_design(albums, boundary):
    fig = plt.figure(figsize=(15, 11.5))
    fig.text(.045, .95, "De una vecindad a una interpretación verificable", fontsize=24, fontweight="bold")
    fig.text(.045, .911, "WORKFLOW PROPUESTO PARA LANGGRAPH  /  NO EJECUTADO SOBRE LETRAS", fontsize=10, color=MUTED)
    ax = fig.add_axes([.035, .13, .93, .72])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    w, h = .28, .235
    xs = [.025, .36, .695]
    top, middle, bottom = .70, .375, .065
    card(ax, xs[0], top, w, h, 1, "Metadatos y ediciones", "8 álbumes · 90 pistas\nFecha, versión, IDs y fuentes\nCréditos y elegibilidad pendientes", completed=True)
    card(ax, xs[1], top, w, h, 2, "Fuentes privadas\ny segmentación", "Adquirir y verificar letras\nConservar líneas, orden y voces\nControl de estribillos y versiones")
    card(ax, xs[2], top, w, h, 3, "Varias representaciones", "OpenAI · Google · modelo local\nMismo corpus y configuraciones\nGeometría original + PCA / UMAP")
    card(ax, xs[2], middle, w, h, 4, "Tópicos y tiempo", "Identidades globales de tópicos\nPresencia por canción y álbum\nDeriva y dispersión; sin interpolar")
    card(ax, xs[1], middle, w, h, 5, "Voz, modalidad\ny valoración", "Quién afirma, desea o rechaza\nObjeto, razones y consecuencias\nDesacuerdos entre lectores")
    card(ax, xs[0], middle, w, h, 6, "RAG: dos contextos", "A. Solo letras: lectura textual\nB. Documentos: contexto externo\nFuentes separadas + ablaciones")
    card(ax, xs[0], bottom, .95, .215, 7, "Contralectura, auditoría y exportación", "Buscar evidencia que contradiga el patrón · comprobar apoyo, citas y atribución de voces\nComparar encoders, lectores y variantes · cuaderno ejecutado, figuras y artículo con hallazgos delimitados")
    arrow(ax, (xs[0] + w + .013, top + h / 2), (xs[1] - .013, top + h / 2))
    arrow(ax, (xs[1] + w + .013, top + h / 2), (xs[2] - .013, top + h / 2))
    arrow(ax, (xs[2] + w / 2, top - .014), (xs[2] + w / 2, middle + h + .014))
    arrow(ax, (xs[2] - .014, middle + h / 2), (xs[1] + w + .014, middle + h / 2))
    arrow(ax, (xs[1] - .014, middle + h / 2), (xs[0] + w + .014, middle + h / 2))
    arrow(ax, (xs[0] + w / 2, middle - .014), (xs[0] + w / 2, bottom + .215 + .014))
    fig.text(.055, .128, "REALIZADO", fontsize=9, fontweight="bold", color=TEAL)
    fig.text(.145, .128, "Inventario de proveedores y probes con texto original; ninguna letra enviada.", fontsize=10, color=MUTED)
    fig.text(.055, .095, "PENDIENTE", fontsize=9, fontweight="bold", color=MUTED)
    fig.text(.145, .095, "0 letras adquiridas. Las flechas describen dependencias de diseño; no trazas de ejecución.", fontsize=10, color=MUTED)
    fig.text(.055, .045, "Estado: release-boundary.json + provider-inventory.json + provider-probes.json · 26 oct 2026.\nLangGraph organiza un proceso verificable; no demuestra por sí mismo una interpretación. Anthropic se propone como lector, no como encoder propio.", fontsize=8.5, color=MUTED, linespacing=1.65)
    save(fig, "workflow-design")


if __name__ == "__main__":
    albums, boundary = load_inputs()
    corpus_timeline(albums, boundary)
    workflow_design(albums, boundary)
    print(f"Design SVGs: {OUTPUT}")
    print(f"QA PNGs: {PREVIEW}")
