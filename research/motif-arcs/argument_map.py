"""Render a source-bound editorial argument map, without provider calls or lyrics.

Boxes and arrows are explanatory, manually arranged editorial readings. They are
not model outputs, embedding coordinates, causal estimates or gold annotations.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DEST = ROOT / "static/img/motif-arcs/convergence-argument-map.svg"
PREVIEW = Path("/private/tmp/motif-arcs-preview/convergence-argument-map.png")
GREEN = "#247F75"
RED = "#B64F54"
BLUE = "#477CAB"
INK = "#243247"
MUTED = "#596779"
BG = "#FCFCFA"
SHORT = {
    "present_first": "La voz quiere seguir con\nla persona amada.",
    "future_uncertainty": "No sabe cómo evolucionará\nel amor.",
    "present_return": "La voluntad de quedarse\nse mantiene.",
    "control_first": "Una fuerza se atribuye dominio\nsobre quien depende de ella.",
    "dependent_objection": "Reclama promesas incumplidas\ny pide reparación.",
    "control_return": "La afirmación de dominio regresa\ntras el reclamo.",
    "promise_first": "Promete cambiar sus hábitos\npara recuperar el vínculo.",
    "injury_reasons": "Recuerda abandono y cuestiona\nla propuesta de regreso.",
    "promise_return": "La oferta de compromiso vuelve\nen el mismo bloque.",
    "refusal_return": "La respuesta rechaza\nretomar la relación.",
}


def wrapped(s, width):
    return textwrap.fill(s, width, break_long_words=False, break_on_hyphens=False)


def node(ax, obj, x, y, w=.31, h=.32, color=GREEN):
    box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=.009,rounding_size=.012",
                         linewidth=1, edgecolor=color, facecolor="white", zorder=3)
    ax.add_patch(box)
    ax.text(x+.015, y+h-.027, obj["heading"], fontsize=11.4, color=INK,
            weight="bold", ha="left", va="top", zorder=4)
    ax.text(x+.015, y+h-.087, SHORT[obj["id"]],
            fontsize=9.2, color=INK, ha="left", va="top", linespacing=1.3, zorder=4)
    # These attributes make voice and modality visible rather than hiding them in a legend.
    role = obj["voice_short"]
    temporal = obj["time"]
    if len(temporal) > 29:
        temporal = {"Reclamo presente; promesas previas": "Reclamo actual / promesas previas",
                    "Daños previos; evaluación presente": "Daños previos / juicio actual",
                    "Decisión presente sobre el vínculo": "Decisión actual"}.get(temporal, temporal)
    ax.text(x+.015, y+.12, role, fontsize=8.7, color=color, weight="bold", va="bottom", zorder=4)
    ax.text(x+.015, y+.083, temporal, fontsize=8.1,
            color=MUTED, va="bottom", zorder=4)
    ax.text(x+.015, y+.049, obj["modality"], fontsize=8.1,
            color=MUTED, va="bottom", zorder=4)
    ids = ", ".join(obj["support_ids"])
    if len(ids) > 26:
        ids = "S032:B007, B008, B009" if ids.startswith("S032") else "S053:B006, B007, B011"
    ax.text(x+.015, y+.014, ids, fontsize=8.7, color=MUTED, fontfamily="monospace", va="bottom", zorder=4)
    return (x, y, w, h)


def edge(ax, start, end, text, color, label_xy, style="-", rad=0):
    arrow = FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=13,
                            linewidth=1.6, color=color, linestyle=style,
                            connectionstyle=f"arc3,rad={rad}", zorder=2)
    ax.add_patch(arrow)
    ax.text(*label_xy, text, ha="center", va="center", fontsize=9.7,
            color=color, weight="bold", bbox={"facecolor":BG,"edgecolor":"none","pad":2.5}, zorder=5)


def simple_panel(ax, case, color, counter):
    n = {x["id"]: x for x in case["nodes"]}
    ids = list(n)
    a, b, c = n[ids[0]], n[ids[1]], n[ids[2]]
    node(ax, a, .025, .48, color=color)
    node(ax, c, .665, .48, color=color)
    node(ax, b, .345, .035, color=BLUE if case["case_id"]=="love_uncertainty" else RED)
    ax.text(.025, .835, "PRIMERA APARICIÓN", fontsize=8.8, color=MUTED, weight="bold")
    ax.text(.665, .835, "RETORNO", fontsize=8.8, color=MUTED, weight="bold")
    ax.text(.345, .39, "CONTEXTO ENTRE AMBAS", fontsize=8.8, color=MUTED, weight="bold")
    edge(ax, (.345, .65), (.655, .65), "persistencia", GREEN, (.50, .705))
    relation = "compatible" if case["case_id"]=="love_uncertainty" else "objeción"
    relation_color = GREEN if relation=="compatible" else RED
    edge(ax, (.665, .23), (.823, .47), relation, relation_color, (.817, .25), style="--" if relation=="compatible" else "-")
    ax.text(.018, -.025, counter, fontsize=8.9, color=MUTED, va="top")


def puesto_panel(ax, case):
    n = {x["id"]: x for x in case["nodes"]}
    node(ax, n["promise_first"], .025, .50, w=.355, h=.32, color=GREEN)
    node(ax, n["promise_return"], .62, .50, w=.355, h=.32, color=GREEN)
    node(ax, n["injury_reasons"], .025, .025, w=.355, h=.32, color=BLUE)
    node(ax, n["refusal_return"], .62, .025, w=.355, h=.32, color=RED)
    ax.text(.025, .855, "PRIMERA APARICIÓN · B002", fontsize=8.8, color=MUTED, weight="bold")
    ax.text(.62, .855, "RETORNO · DOS VOCES EN B012", fontsize=8.8, color=MUTED, weight="bold")
    ax.text(.025, .39, "RAZONES INTERMEDIAS · B006/7/11", fontsize=8.8, color=MUTED, weight="bold")
    edge(ax, (.39, .66), (.61, .66), "persistencia", GREEN, (.5, .72))
    edge(ax, (.39, .18), (.61, .18), "razón para\nrechazo", BLUE, (.5, .235))
    edge(ax, (.80, .355), (.80, .49), "objeción", RED, (.885, .425))
    ax.text(.018, -.045, "Contra-lectura: separar las voces dentro de B012 exige una anotación más fina que estos bloques.",
            fontsize=8.9, color=MUTED, va="top")


def validate(data):
    cases = {c["case_id"]: c for c in json.loads((HERE/"extension-cases.json").read_text())}
    notes = {c["case_id"]: c for c in json.loads((HERE/"close-reading-notes.es.json").read_text())["cases"]}
    audit = {c["case_id"]: c for c in json.loads((HERE/"results/specialist-audit.json").read_text())["context_positions"]}
    for c in data["cases"]:
        known = {i for stage in notes[c["case_id"]]["stage_ids"] for i in stage}
        used = {i for n in c["nodes"] for i in n["support_ids"]}
        assert used <= known, (c["case_id"], used-known)
        assert cases[c["case_id"]]["first"] in used and cases[c["case_id"]]["return"] in used
        assert audit[c["case_id"]]["first"] == cases[c["case_id"]]["first"]
        assert audit[c["case_id"]]["return"] == cases[c["case_id"]]["return"]
        nodeids = {n["id"] for n in c["nodes"]}
        assert all(e["source"] in nodeids and e["target"] in nodeids for e in c["edges"])


def main():
    data = json.loads((HERE/"argument-relations.es.json").read_text())
    validate(data)
    plt.rcParams.update({"font.family":"sans-serif", "font.sans-serif":["DejaVu Sans","Arial","sans-serif"],
                         "svg.fonttype":"none", "svg.hashsalt":"motif-editorial-argument-map", "figure.facecolor":BG,
                         "axes.facecolor":BG, "text.color":INK})
    fig, axes = plt.subplots(3, 1, figsize=(12.4, 19.0))
    fig.subplots_adjust(left=.04, right=.97, top=.885, bottom=.08, hspace=.34)
    fig.text(.055, .975, "Parecerse, sostenerse, contradecirse", fontsize=23, weight="bold", va="top")
    fig.text(.055, .942, "Tres mapas para separar la continuidad de una postura y la respuesta de otra voz",
             fontsize=12, color=MUTED)
    fig.text(.055, .916, "Lecturas editoriales con fuentes · posiciones manuales · flechas = relaciones discursivas",
             fontsize=10, color=MUTED)
    for ax, case in zip(axes, data["cases"]):
        ax.set_xlim(0,1); ax.set_ylim(-.06,1)
        ax.axis("off")
        ax.text(.018, 1.055, case["title"], fontsize=16, weight="bold", va="bottom", transform=ax.transAxes)
        ax.text(.018, .995, wrapped(case["finding"], 118), fontsize=10.4, color=MUTED, va="bottom")
        if case["case_id"] == "puesto_reply":
            puesto_panel(ax, case)
        else:
            counter = ("Contra-lectura: el presente nunca garantizó el futuro; no se demuestra una promesa retirada."
                       if case["case_id"]=="love_uncertainty" else
                       "Contra-lectura: los roles se infieren del diálogo; el reclamo no demuestra una fuga ni la reforma del control.")
            simple_panel(ax, case, GREEN, counter)
    fig.text(.055, .037, "Verde: persistencia o compatibilidad    Rojo: objeción    Azul: razón para rechazar",
             fontsize=10, color=INK)
    fig.text(.055, .019, "Cada caja separa voz, tiempo, modalidad e IDs. Las relaciones son discutibles; no son inferencias de un algoritmo.",
             fontsize=9, color=MUTED)
    DEST.parent.mkdir(parents=True, exist_ok=True)
    PREVIEW.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(DEST, bbox_inches="tight", metadata={"Date": None, "Creator":"motif-arcs/argument_map.py"})
    fig.savefig(PREVIEW, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(json.dumps({"svg":str(DEST),"preview":str(PREVIEW),"panels":len(data["cases"]),
                      "nodes":sum(len(c["nodes"]) for c in data["cases"]),
                      "edges":sum(len(c["edges"]) for c in data["cases"]),
                      "editorial_json_sha256":hashlib.sha256((HERE/"argument-relations.es.json").read_bytes()).hexdigest()},ensure_ascii=False))


if __name__ == "__main__":
    main()
