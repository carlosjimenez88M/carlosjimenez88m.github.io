#!/usr/bin/env python3
"""Case-based subtopic trajectories and a separate census of model readings.

Only saved, source-audited inputs are read. Editorially selected passages are
never converted to frequencies; the quantitative view has its own exhaustive
reading input and keeps readers and uncertainty separate. No APIs are called.
"""
from __future__ import annotations

from functools import lru_cache
import hashlib
import json
from pathlib import Path
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_agg import RendererAgg
from matplotlib.font_manager import FontProperties
from matplotlib.patches import FancyBboxPatch
from matplotlib.patches import Rectangle
from matplotlib.transforms import Bbox

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
OUT = HERE / "subtopic_figures"
QA = Path("/private/tmp/qotsa-subtopic-qa")
PAPER, INK, MUTED, LINE = "#fbfaf6", "#24343a", "#5d6d72", "#d7dfda"
COLORS = ["#177d78", "#976038", "#7068a0", "#4d7690", "#8b6078", "#687b35"]
READER_NAMES = {"openai": "OpenAI · lectura A", "anthropic": "Anthropic · lectura B"}
CENSUS_WARNING = "Cada P es un juicio del modelo. La revisión de pasajes detectó sobreinclusión, incluso compartida."
MEASURE = RendererAgg(1400, 1400, 72)
CAPTIONS = []

plt.rcParams.update({
    "font.family": "DejaVu Sans", "svg.fonttype": "none",
    "figure.facecolor": PAPER, "axes.facecolor": PAPER,
    "text.color": INK, "axes.labelcolor": MUTED,
})


def load(name):
    return json.loads((RESULTS / name).read_text())


def validate_close_readings(data, albums):
    """Check addresses and catalogue identities, not interpretive correctness."""
    songs = {s["song_id"]: s for s in load("songs.json")}
    # Prepared line IDs are the actual annotation units. Metadata line_count
    # describes an earlier line representation and is not their upper bound.
    prepared = json.loads((HERE.parents[1] / ".research-cache/qotsa-evolution/prepared-songs.json").read_text())
    known_ids = {line["line_id"] for song in prepared for line in song["lines"]}
    album_ids = {a["id"] for a in albums}
    refs = []

    def check(ids, *, album_id=None, year=None):
        assert ids
        for address in ids:
            match = re.fullmatch(r"(Q\d{4}T\d{2})L(\d{3})", address)
            assert match and match.group(1) in songs, address
            song = songs[match.group(1)]
            assert address in known_ids, address
            if album_id is not None: assert song["album_id"] == album_id, address
            if year is not None: assert int(song["year"]) == int(year), address
            refs.append(address)

    assert [t["id"] for t in data["threads"]] == ["ST03", "ST04", "ST06"]
    for thread in data["threads"]:
        assert set(thread["cases_by_album"]) <= album_ids
        for album_id, case in thread["cases_by_album"].items():
            if case is not None: check(case["evidence_ids"], album_id=album_id)
    for pair in data["comparisons"]:
        for side in ("left", "right"):
            for passage in pair[side]["passages"]:
                check(passage["evidence_ids"], year=pair[side]["year"])
    return {"references": len(refs), "unique_references": len(set(refs)),
            "validation": "catalogue_ids_years_albums_and_prepared_addresses_only",
            "line_id_index_sha256": hashlib.sha256("\n".join(sorted(known_ids)).encode()).hexdigest()}


@lru_cache(maxsize=20000)
def text_width(text, font, weight):
    fp = FontProperties(family="DejaVu Sans", size=font, weight=weight)
    return MEASURE.get_text_width_height_descent(text, fp, ismath=False)[0]


def wrap_points(text, width, font=14, weight="normal"):
    """Wrap at measured font widths, retaining complete words and source IDs."""
    lines = []
    for block in str(text).split("\n"):
        line = ""
        for word in block.split():
            candidate = (line + " " + word).strip()
            if line and text_width(candidate, font, weight) > width:
                lines.append(line); line = word
            else:
                line = candidate
        lines.append(line)
    return "\n".join(lines)


def put(ops, x, y, text, width, *, font=14, weight="normal", color=INK, gap=0):
    value = wrap_points(text, width, font, weight)
    ops.append({"kind": "text", "x": x, "y": y, "text": value,
                "font": font, "weight": weight, "color": color})
    return y + len(value.splitlines()) * font * 1.38 + gap


def box(ops, x, y, width, height, *, color=LINE, face="#eff3ef"):
    op = {"kind": "box", "x": x, "y": y, "width": width,
          "height": height, "color": color, "face": face}
    ops.append(op)
    return op


def segment(ops, x0, y0, x1, y1, *, color=LINE, dashed=False, lw=1.5):
    ops.append({"kind": "line", "x0": x0, "x1": x1, "y0": y0,
                "y1": y1, "color": color, "dashed": dashed, "lw": lw})


def save(ops, width, height, name, title, caption, *, mobile=False):
    fig = plt.figure(figsize=(width / 72, height / 72))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, width); ax.set_ylim(height, 0); ax.axis("off")
    for op in ops:
        if op["kind"] == "box":
            ax.add_patch(FancyBboxPatch((op["x"], op["y"]), op["width"], op["height"], boxstyle="round,pad=0,rounding_size=7", facecolor=op["face"], edgecolor=op["color"], linewidth=1, zorder=1))
        elif op["kind"] == "rect":
            ax.add_patch(Rectangle((op["x"], op["y"]), op["width"], op["height"], facecolor=op["face"], edgecolor=op.get("color", PAPER), hatch=op.get("hatch"), linewidth=.8, zorder=1))
        elif op["kind"] == "line":
            ax.plot([op["x0"], op["x1"]], [op["y0"], op["y1"]], color=op["color"], linestyle=(0, (2, 4)) if op["dashed"] else "-", linewidth=op["lw"], zorder=0)
        else:
            ax.text(op["x"], op["y"], op["text"], fontsize=op["font"], fontweight=op["weight"], color=op["color"], va="top", linespacing=1.38, zorder=3)
    OUT.mkdir(parents=True, exist_ok=True); QA.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.svg", facecolor=PAPER)
    fig.savefig(QA / f"{name}.png", facecolor=PAPER, dpi=115)
    if mobile:
        dpi = 400 / (width / 72)
        fig.savefig(QA / f"{name}-400.png", facecolor=PAPER, dpi=dpi)
        if height > 1400:
            span = 1050
            fig.savefig(QA / f"{name}-400-top.png", facecolor=PAPER, dpi=dpi,
                        bbox_inches=Bbox.from_bounds(0, (height - span) / 72, width / 72, span / 72))
            fig.savefig(QA / f"{name}-400-bottom.png", facecolor=PAPER, dpi=dpi,
                        bbox_inches=Bbox.from_bounds(0, 0, width / 72, span / 72))
    plt.close(fig)
    CAPTIONS.append({"file": f"{name}.svg", "title": title, "caption_es": caption, "mobile": mobile})


def census_cell(album, provider):
    """Eligible-song denominator; missing readings never become absence."""
    r = album["providers"][provider]
    n = int(album["n"])
    p, u, a = (int(r[k]) for k in ("present", "ambiguous", "absent"))
    valid = p + u + a
    assert min(p, u, a) >= 0 and 0 <= valid <= n
    assert int(r["n"]) == valid
    return {"p": p, "u": u, "a": a, "m": n - valid, "n": n, "fraction": p / n}


def case_content(ops, x, y, case, width, color, *, mobile=False):
    if case is None:
        return put(ops, x, y, "Sin pasaje seleccionado aquí", width, font=12.5, color=MUTED, gap=5)
    y = put(ops, x, y, case["function_es"], width, font=14.5, weight="bold", gap=9)
    y = put(ops, x, y, case["title"], width, font=12.2, color=color, gap=7)
    if case.get("modality_es"):
        y = put(ops, x, y, case["modality_es"], width, font=11.2, color=MUTED, gap=7)
    return put(ops, x, y, " · ".join(case["evidence_ids"]), width, font=9.5, color=MUTED, gap=2)


def evolution_map(threads, albums):
    """Three editorial threads; every visible node is a specific selected case."""
    assert len(threads) == 3 and len(albums) == 8
    title = "Lo que vuelve cambia de función"
    caption = "Mapa editorial de tres hilos y pasajes seleccionados, distinto del censo de las seis categorías. Un caso documentado no mide prevalencia; un hueco significa que aquí no se eligió pasaje, no que el asunto esté ausente. Las líneas punteadas guían la lectura del hilo: no conectan a un mismo personaje, no representan canciones que migren de un álbum a otro ni prueban causalidad. Filas con separación por legibilidad y en orden de lanzamiento, sin estimar años intermedios. Los colores distinguen hilos, no lectores ni grados de madurez."
    ops = []; width = 1296
    y = put(ops, 30, 25, title, width - 60, font=26, weight="bold", gap=13)
    y = put(ops, 30, y, "Ocho discos; rastros, credibilidad y remedios vistos desde casos concretos. Se sigue qué hace el motivo, no solo si aparece.", width - 60, font=14, color=MUTED, gap=27)
    left, col_w = 244, (width - 274) / 3
    ends = []
    for j, thread in enumerate(threads):
        x = left + j * col_w
        end = put(ops, x + 21, y, f"{thread['id']} · {thread['title_es']}", col_w - 40, font=15.5, weight="bold", color=COLORS[j])
        ends.append(end)
    y = max(ends) + 26; track_start = y
    for album in albums:
        end = put(ops, 30, y + 11, str(album["year"]), 190, font=18, weight="bold", gap=7)
        end = put(ops, 30, end, album["title"], 190, font=14.2, weight="bold")
        row_end = end
        node_boxes = []
        for j, thread in enumerate(threads):
            x = left + j * col_w
            node = box(ops, x + 15, y, col_w - 29, 0, color=LINE)
            end = case_content(ops, x + 29, y + 14, thread["cases_by_album"].get(album["id"]), col_w - 58, COLORS[j])
            row_end = max(row_end, end + 13); node_boxes.append(node)
        for node in node_boxes: node["height"] = row_end - y
        y = row_end + 21
    for j in range(3):
        x = left + j * col_w + 6
        segment(ops, x, track_start, x, y - 21, color=COLORS[j], dashed=True, lw=1.6)
    y = put(ops, 30, y + 5, caption, width - 60, font=11.1, color=MUTED, gap=25)
    save(ops, width, y, "subtopic-evolution-map", title, caption)
    evolution_map_mobile(threads, albums, caption)


def evolution_map_mobile(threads, albums, caption):
    ops = []; width = 396
    y = put(ops, 26, 24, "Lo que vuelve cambia de función", 344, font=21, weight="bold", gap=12)
    y = put(ops, 26, y, "Tres hilos editoriales con casos. Pasaje elegido no equivale a prevalencia; sin pasaje elegido no significa ausencia.", 344, font=12.3, color=MUTED, gap=22)
    for album in albums:
        start = y; card = box(ops, 16, start, 364, 0)
        y = put(ops, 28, y + 17, f"{album['year']} · {album['title']}", 340, font=17, weight="bold", gap=18)
        for j, thread in enumerate(threads):
            y = put(ops, 28, y, f"{thread['id']} · {thread['title_es']}", 340, font=13.5, weight="bold", color=COLORS[j], gap=9)
            y = case_content(ops, 28, y, thread["cases_by_album"].get(album["id"]), 340, COLORS[j], mobile=True) + 21
        card["height"] = y - start; y += 25
    y = put(ops, 26, y, caption, 344, font=10.5, color=MUTED, gap=24)
    save(ops, width, y, "subtopic-evolution-map-mobile", "Lo que vuelve cambia de función", caption, mobile=True)


def comparison_side(ops, x, y, side, width, color, *, mobile=False):
    y = put(ops, x, y, f"{side['year']} · {side['title']}", width, font=17 if mobile else 16, weight="bold", color=color, gap=13)
    for passage in side["passages"]:
        y = put(ops, x, y, passage["reading_es"], width, font=14.5, gap=8)
        if passage.get("modality_es"):
            y = put(ops, x, y, passage["modality_es"], width, font=11.8, color=MUTED, gap=7)
        y = put(ops, x, y, " · ".join(passage["evidence_ids"]), width, font=9.7, color=MUTED, gap=14)
    return y


def close_comparisons(comparisons):
    assert 2 <= len(comparisons) <= 3
    title = "La diferencia está en lo que se intenta hacer"
    caption = "Comparaciones editoriales de pasajes nuevos, con referencias de línea y modalidades explícitas. Se contrasta la función del motivo; no se estima con estos casos un promedio del álbum ni un avance moral de la banda. Ofrecer, pedir, prometer o preparar una acción no equivale a que se cumpla; un cambio declarado pertenece a la voz del texto. Los colores distinguen los dos lados de cada comparación, no lectores ni puntuaciones."
    ops = []; width = 1296
    y = put(ops, 30, 25, title, width - 60, font=26, weight="bold", gap=13)
    y = put(ops, 30, y, "El asunto puede parecer próximo y cambiar de función, de destinatario o de condición. Las contralecturas también forman parte del resultado.", width - 60, font=14, color=MUTED, gap=28)
    for pair in comparisons:
        y = put(ops, 30, y, pair["title_es"], width - 60, font=18, weight="bold", gap=16)
        end = y
        cards = []
        for x, side, color in [(30, pair["left"], COLORS[0]), (670, pair["right"], COLORS[1])]:
            card = box(ops, x, y, 596, 0, color=color); cards.append(card)
            yy = comparison_side(ops, x + 18, y + 17, side, 560, color)
            end = max(end, yy + 5)
        for card in cards: card["height"] = end - y
        y = put(ops, 30, end + 17, pair["contrast_es"], width - 60, font=14, weight="bold", gap=10)
        y = put(ops, 30, y, pair["counterreading_es"], width - 60, font=12.3, color=MUTED, gap=12 if pair.get("relation_status_es") else 29)
        if pair.get("relation_status_es"):
            y = put(ops, 30, y, pair["relation_status_es"], width - 60, font=12.3, color=MUTED, gap=29)
    y = put(ops, 30, y + 2, caption, width - 60, font=11.1, color=MUTED, gap=25)
    save(ops, width, y, "subtopic-close-comparisons", title, caption)
    close_comparisons_mobile(comparisons, caption)


def close_comparisons_mobile(comparisons, caption):
    ops = []; width = 396
    y = put(ops, 26, 24, "La diferencia está en lo que se intenta hacer", 344, font=21, weight="bold", gap=12)
    y = put(ops, 26, y, "Pasajes y condiciones de realización. El caso ilustra una relación; no sustituye el censo del catálogo.", 344, font=12.3, color=MUTED, gap=24)
    for pair in comparisons:
        y = put(ops, 26, y, pair["title_es"], 344, font=17, weight="bold", gap=15)
        for side, color in [(pair["left"], COLORS[0]), (pair["right"], COLORS[1])]:
            start = y; card = box(ops, 16, start, 364, 0, color=color)
            y = comparison_side(ops, 28, y + 17, side, 340, color, mobile=True)
            card["height"] = y - start + 3; y += 23
        y = put(ops, 26, y, pair["contrast_es"], 344, font=14.2, weight="bold", gap=12)
        y = put(ops, 26, y, pair["counterreading_es"], 344, font=12.2, color=MUTED, gap=12 if pair.get("relation_status_es") else 29)
        if pair.get("relation_status_es"):
            y = put(ops, 26, y, pair["relation_status_es"], 344, font=12.2, color=MUTED, gap=29)
    y = put(ops, 26, y + 2, caption, 344, font=10.5, color=MUTED, gap=24)
    save(ops, width, y, "subtopic-close-comparisons-mobile", "La diferencia está en lo que se intenta hacer", caption, mobile=True)


def prevalence(data):
    subtopics = data["subtopics"]
    assert len(subtopics) == 6
    albums = subtopics[0]["albums"]
    assert len(albums) == 8 and sum(int(a["n"]) for a in albums) == 88
    assert all([a["album_id"] for a in s["albums"]] == [a["album_id"] for a in albums] for s in subtopics)
    decision_n = sum(int(a["n"]) for a in albums) * len(subtopics)
    present_a = sum(s["totals"]["openai"]["present"] for s in subtopics)
    present_b = sum(s["totals"]["anthropic"]["present"] for s in subtopics)
    has_missing = any(census_cell(a, r)["m"] for s in subtopics for a in s["albums"] for r in ("openai", "anthropic"))
    comparison_note = "B marca más casos P en esta pasada." if present_b > present_a else "A marca más casos P en esta pasada." if present_a > present_b else "Ambos anotan el mismo total de marcas P."
    overview = f"A asigna P a {present_a}/{decision_n} pares canción–subtema; B, a {present_b}/{decision_n}. {comparison_note}"
    missing_note = " M = lectura faltante o no resuelta, fuera del numerador." if has_missing else " No hay lecturas faltantes."
    caption = "Censo de una pasada exploratoria sin cupo: se anotaron seis subtemas en cada una de las 88 letras. P = clasificada presente; U = juicio ambiguo. El color muestra anotaciones P/N, con N igual a las letras elegibles del álbum; U queda fuera del numerador." + missing_note + " " + CENSUS_WARNING + " A y B se mantienen separados; sus coincidencias no verifican la interpretación. Las categorías se fijaron después de explorar el catálogo: estas cifras no estiman la prevalencia real de sus sentidos."
    title = "Qué anotaron los lectores en cada disco"
    ops = []; width = 1296
    y = put(ops, 30, 25, title, width - 60, font=25, weight="bold", gap=14)
    y = put(ops, 30, y, "Cada celda tiene dos mitades: A = OpenAI; B = Anthropic. P/N: presente / canciones del disco. U: ambiguo." + (" M: faltante." if has_missing else ""), width - 60, font=14, color=MUTED, gap=11)
    y = put(ops, 30, y, overview, width - 60, font=13.3, color=MUTED, gap=27)
    callout_y = y
    callout = box(ops, 30, callout_y, width - 60, 0, color="#9d937b", face="#f1f0e8")
    y = put(ops, 43, y + 12, CENSUS_WARNING, width - 86, font=14, weight="bold", gap=12)
    callout["height"] = y - callout_y; y += 27
    left, right = 268, width - 28
    cell_w = (right - left) / 8
    header_height = 0
    for j, a in enumerate(albums):
        xx = left + j * cell_w + 9
        yy = put(ops, xx, y, str(a["year"]), cell_w - 18, font=15, weight="bold", gap=5)
        yy = put(ops, xx, yy, a["album"], cell_w - 18, font=11.2, color=MUTED)
        header_height = max(header_height, yy - y)
    y += header_height + 17
    cmap = plt.get_cmap("Blues")
    row_h, half_h = 122, 61
    for i, s in enumerate(subtopics):
        sy = y + i * row_h
        put(ops, 30, sy + 17, f"{s['id']} · {s['label_es']}", 203, font=14, weight="bold")
        for k, reader in enumerate(("openai", "anthropic")):
            yy = sy + k * half_h
            put(ops, 241, yy + 15, "A" if reader == "openai" else "B", 20, font=15, weight="bold", color="#177d78" if reader == "openai" else "#b46139")
            for j, album in enumerate(s["albums"]):
                d = census_cell(album, reader); xx = left + j * cell_w
                face = cmap(.04 + .87 * d["fraction"])
                ops.append({"kind": "rect", "x": xx, "y": yy, "width": cell_w, "height": half_h, "face": face})
                color = "white" if d["fraction"] > .53 else INK
                put(ops, xx + 12, yy + 9, f"{d['p']}/{d['n']}", cell_w - 20, font=17, weight="bold", color=color)
                put(ops, xx + 12, yy + 35, f"U {d['u']}" + (f" · M {d['m']}" if d["m"] else ""), cell_w - 20, font=11.4, color=color)
    y += len(subtopics) * row_h + 26
    put(ops, 30, y + 1, "Color: P/N de cada lectura", 240, font=12, color=MUTED)
    for i in range(50):
        ops.append({"kind": "rect", "x": 268 + i * 7, "y": y, "width": 7.2, "height": 12, "face": cmap(.04 + .87 * i / 49), "color": cmap(.04 + .87 * i / 49)})
    for fraction in (0, .25, .5, .75, 1):
        put(ops, 264 + fraction * 350, y + 17, f"{int(fraction * 100)}%", 80, font=10.5, color=MUTED)
    y = put(ops, 30, y + 54, caption, width - 60, font=11.1, color=MUTED, gap=25)
    save(ops, width, y, "subtopic-prevalence", title, caption)
    prevalence_mobile(data, caption, overview, has_missing)


def prevalence_mobile(data, caption, overview, has_missing):
    ops = []; width = 396
    y = put(ops, 26, 24, "Qué anotaron los lectores en cada disco", 344, font=21, weight="bold", gap=12)
    y = put(ops, 26, y, "Sin cupo de etiquetas. A = OpenAI; B = Anthropic. P/N: presente / letras elegibles. U: ambiguo." + (" M: faltante." if has_missing else ""), 344, font=12.3, color=MUTED, gap=12)
    y = put(ops, 26, y, overview, 344, font=12.1, color=MUTED, gap=22)
    callout_y = y
    callout = box(ops, 16, callout_y, 364, 0, color="#9d937b", face="#f1f0e8")
    y = put(ops, 28, y + 13, CENSUS_WARNING, 340, font=13.8, weight="bold", gap=13)
    callout["height"] = y - callout_y; y += 24
    subtopics = data["subtopics"]
    for i, album in enumerate(subtopics[0]["albums"]):
        start = y; card = box(ops, 16, start, 364, 0)
        y = put(ops, 28, y + 16, f"{album['year']} · {album['album']}", 340, font=17, weight="bold", gap=13)
        put(ops, 220, y, "A · P/N", 68, font=11.5, weight="bold", color="#177d78")
        put(ops, 297, y, "B · P/N", 68, font=11.5, weight="bold", color="#b46139")
        y += 26
        for s in subtopics:
            yy = put(ops, 28, y, f"{s['id']} · {s['label_es']}", 178, font=12.8, weight="bold")
            for x, reader in [(220, "openai"), (297, "anthropic")]:
                d = census_cell(s["albums"][i], reader)
                q = put(ops, x, y, f"{d['p']}/{d['n']}", 68, font=14.5, weight="bold")
                q = put(ops, x, q + 1, f"U {d['u']}" + (f"; M {d['m']}" if d["m"] else ""), 68, font=9.8, color=MUTED)
                yy = max(yy, q)
            y = yy + 13
        card["height"] = y - start + 3; y += 25
    y = put(ops, 26, y + 2, caption, 344, font=10.5, color=MUTED, gap=24)
    save(ops, width, y, "subtopic-prevalence-mobile", "Qué anotaron los lectores en cada disco", caption, mobile=True)


AUDIT_COLORS = {"supported": "#177d78", "borderline": "#f0e1bf", "unsupported": "#dce0db"}
AUDIT_NAMES = {"supported": "Apoyo claro", "borderline": "Frontera", "unsupported": "No sostenido"}
AUDIT_FUNCTIONS = {
    2017: "Orden de ingerir · búsqueda de alivio · negación de una cura.",
    2023: "Autoayuda impugnada · lavado mental fallido · curación solicitada.",
}


def audit_stack(ops, row, x, y, width, *, mobile=False):
    xx = x; n = int(row["n"]); total = 0
    for status in ("supported", "borderline", "unsupported"):
        count = int(row["audit"][status]); total += count
        length = width * count / n
        op = {"kind": "rect", "x": xx, "y": y, "width": length, "height": 30,
              "face": AUDIT_COLORS[status], "color": "#976038" if status == "borderline" else PAPER}
        if status == "borderline": op["hatch"] = "///"
        ops.append(op)
        put(ops, xx + 8, y + 6, f"{count}/{n}", length - 12, font=12.2 if mobile else 15,
            weight="bold", color="white" if status == "supported" else INK)
        xx += length
    assert total == n


def raw_reader_bars(ops, row, x, y, width, *, mobile=False):
    for j, (provider, label) in enumerate((("openai", "A · OpenAI"), ("anthropic", "B · Anthropic"))):
        yy = y + j * 43
        put(ops, x, yy + 3, label, 100 if not mobile else 94, font=11.8)
        bx = x + (113 if not mobile else 99)
        bw = width - (168 if not mobile else 149)
        n, p = int(row["n"]), int(row["readers"][provider]["present"])
        ops.append({"kind": "rect", "x": bx, "y": yy, "width": bw, "height": 18, "face": "#e1e7e5"})
        ops.append({"kind": "rect", "x": bx, "y": yy, "width": bw * p / n, "height": 18, "face": "#4d7690"})
        put(ops, bx + bw + 9, yy - 1, f"{p}/{n}", 50, font=14 if mobile else 15, weight="bold")
        u = int(row["readers"][provider]["ambiguous"])
        if u: put(ops, bx + bw + 9, yy + 20, f"U {u}", 50, font=9.5, color=MUTED)


def audit_legend(ops, x, y, width, *, mobile=False):
    unit_w = width / 3
    for j, status in enumerate(("supported", "borderline", "unsupported")):
        xx = x + j * unit_w
        op = {"kind": "rect", "x": xx, "y": y, "width": 13, "height": 13,
              "face": AUDIT_COLORS[status], "color": "#976038" if status == "borderline" else LINE}
        if status == "borderline": op["hatch"] = "///"
        ops.append(op)
        put(ops, xx + 18, y, AUDIT_NAMES[status], unit_w - 20, font=10.8 if mobile else 11.5)


def clear_case_list(ops, cases, year, x, y, width, *, mobile=False):
    selected = [c for c in cases if int(c["year"]) == year and c["audit_support"] == "supported"]
    assert len(selected) == 3
    y = put(ops, x, y, "Los tres apoyos claros de esta revisión:", width, font=11.7, weight="bold", gap=8)
    for case in selected:
        y = put(ops, x, y, case["title"], width, font=13 if mobile else 12.6, weight="bold", gap=3)
        y = put(ops, x, y, " · ".join(case["audit_evidence"]), width, font=9.2, color=MUTED, gap=8)
    return y


def remedy_audit(data):
    audit = data["auditoria_semantica_ST06_dos_albumes"]
    rows = audit["resumen_por_album"]; cases = audit["casos"]
    assert len(cases) == 19 and [int(r["year"]) for r in rows] == [2017, 2023]
    for row in rows:
        subset = [c for c in cases if int(c["year"]) == int(row["year"])]
        assert len(subset) == int(row["n"])
        assert all(sum(c["audit_support"] == status for c in subset) == row["audit"][status] for status in AUDIT_NAMES)
    title = "Cuando crece la etiqueta, ¿crece también su apoyo?"
    caption = "ST06: remedio o intervención dirigida a modificar un estado interno, incluso pedida, negada o fallida. Izquierda: anotaciones P originales; derecha: revisión posterior de las 19 letras de dos discos elegidos tras observar el aumento. Apoyo claro, frontera y no sostenido son clases de esta lectura interpretativa; la frontera conserva su propia categoría. Se encontraron tres apoyos claros en cada disco, con funciones distintas. No se recodifican los primarios ni se evalúan las otras 69 letras. Las barras representan fracciones sobre N, sin intervalos estadísticos."
    ops = []; width = 1296
    y = put(ops, 30, 25, title, width - 60, font=25, weight="bold", gap=14)
    y = put(ops, 30, y, "ST06: remedio o intervención sobre el estado interno. Las marcas P aumentan; con el criterio localizado de esta revisión, se encuentran tres apoyos claros en cada disco.", width - 60, font=14, color=MUTED, gap=28)
    put(ops, 30, y, "Anotaciones originales de ST06", 610, font=17, weight="bold")
    put(ops, 700, y, "Revisión posterior de las 19 letras", 566, font=17, weight="bold")
    audit_legend(ops, 700, y + 34, 566)
    y += 86
    for row in rows:
        year = int(row["year"]); album = "Villains" if year == 2017 else "In Times New Roman…"
        put(ops, 30, y, f"{year} · {album} · N = {row['n']}", 610, font=16.5, weight="bold")
        raw_reader_bars(ops, row, 30, y + 44, 610)
        put(ops, 30, y + 150, "Funciones en los casos claros", 610, font=12.3, weight="bold")
        put(ops, 30, y + 178, AUDIT_FUNCTIONS[year], 570, font=14)
        put(ops, 700, y, f"{year} · N = {row['n']}", 566, font=16.5, weight="bold")
        audit_stack(ops, row, 700, y + 42, 566)
        end = clear_case_list(ops, cases, year, 700, y + 91, 566)
        y = max(y + 245, end + 30)
    y = put(ops, 30, y + 4, caption, width - 60, font=11.1, color=MUTED, gap=25)
    save(ops, width, y, "subtopic-remedy-audit", title, caption)
    remedy_audit_mobile(audit, caption)


def remedy_audit_mobile(audit, caption):
    ops = []; width = 396
    y = put(ops, 26, 24, "Cuando crece la etiqueta, ¿crece también su apoyo?", 344, font=21, weight="bold", gap=12)
    y = put(ops, 26, y, "ST06: se distingue una intervención para modificar el estado de una mención de dolor, fiebre o daño. Se revisaron las 19 letras de dos discos.", 344, font=12.3, color=MUTED, gap=24)
    y = put(ops, 26, y, "Lo que marcaron los lectores", 344, font=17, weight="bold", gap=20)
    for row in audit["resumen_por_album"]:
        year = int(row["year"])
        y = put(ops, 26, y, f"{year} · N = {row['n']}", 344, font=15.5, weight="bold", gap=11)
        raw_reader_bars(ops, row, 26, y, 344, mobile=True); y += 103
    y = put(ops, 26, y, "Lo que sostuvo esta revisión", 344, font=17, weight="bold", gap=18)
    audit_legend(ops, 26, y, 344, mobile=True); y += 43
    for row in audit["resumen_por_album"]:
        year = int(row["year"]); start = y; card = box(ops, 16, start, 364, 0)
        y = put(ops, 28, y + 17, f"{year} · N = {row['n']}", 340, font=16.5, weight="bold", gap=15)
        audit_stack(ops, row, 28, y, 340, mobile=True); y += 50
        y = put(ops, 28, y, AUDIT_FUNCTIONS[year], 340, font=14.2, gap=19)
        y = clear_case_list(ops, audit["casos"], year, 28, y, 340, mobile=True)
        card["height"] = y - start + 10; y += 33
    y = put(ops, 26, y, caption, 344, font=10.5, color=MUTED, gap=24)
    save(ops, width, y, "subtopic-remedy-audit-mobile", "Cuando crece la etiqueta, ¿crece también su apoyo?", caption, mobile=True)


def main():
    if "--census-only" in sys.argv:
        prevalence(load("subtopic-analysis.json"))
        (OUT / "captions-census.json").write_text(json.dumps(CAPTIONS, ensure_ascii=False, indent=2) + "\n")
        print("Saved census and mobile variant from actual readings.")
        return
    paths = [RESULTS / "subtopic-close-readings.es.json", RESULTS / "subtopic-analysis.json", RESULTS / "subtopic-method-audit.es.json", RESULTS / "songs.json", HERE / "subtopic-rubric.json", HERE / "albums.json", Path(__file__).resolve()]
    source_hashes = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    close_readings = load("subtopic-close-readings.es.json")
    albums = json.loads((HERE / "albums.json").read_text())
    address_validation = validate_close_readings(close_readings, albums)
    evolution_map(close_readings["threads"], albums)
    close_comparisons(close_readings["comparisons"])
    prevalence(load("subtopic-analysis.json"))
    remedy_audit(load("subtopic-method-audit.es.json"))
    (OUT / "captions.json").write_text(json.dumps(CAPTIONS, ensure_ascii=False, indent=2) + "\n")
    assert all(hashlib.sha256(p.read_bytes()).hexdigest() == source_hashes[p] for p in paths), "An input changed during rendering; rerun from the closed dataset."
    manifest = {"schema": "qotsa-subtopic-figures-v1", "n_main_figures": 4, "n_mobile_variants": 4,
                "inputs": [{"file": str(p.relative_to(HERE)), "sha256": source_hashes[p]} for p in paths],
                "warning_es": "Los casos editoriales y el censo de lecturas son unidades distintas; no se derivan frecuencias de los primeros.",
                "address_validation": address_validation,
                "artifacts": [r["file"] for r in CAPTIONS]}
    (OUT / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    print(f"Saved 4 main figures + 4 mobile variants: {OUT}")


if __name__ == "__main__":
    main()
