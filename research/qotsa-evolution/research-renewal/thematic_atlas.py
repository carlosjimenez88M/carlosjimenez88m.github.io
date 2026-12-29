#!/usr/bin/env python3
"""Draw the thematic atlas from saved song judgments and passage audits."""
from collections import Counter
from html import escape
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results"
OUT = HERE / "specialist_figures"
PAPER, INK, MUTED, RULE = "#fbfaf6", "#24343a", "#52666e", "#cdd8d4"
TEAL, EMPTY = "#17766c", "#e9eeea"
BLUE, RUST = "#305d8a", "#96522d"
PROVIDERS = ("openai", "anthropic")
TOPICS = {"ST01": "Retención", "ST02": "Amparo", "ST06": "Remedios"}
SHORT_ALBUMS = {
    1998: "Queens of the Stone Age", 2000: "Rated R",
    2002: "Songs for the Deaf", 2005: "Lullabies to Paralyze",
    2007: "Era Vulgaris", 2013: "…Like Clockwork",
    2017: "Villains", 2023: "In Times New Roman…",
}
REMEDY_FUNCTIONS = {
    "Q2017T05": "Prescripción grotesca",
    "Q2017T06": "Pide atención y busca alivio",
    "Q2017T09": "Niega una cura y pide salvación",
    "Q2023T01": "Impugna la intervención",
    "Q2023T07": "Intervención figurada que falla",
    "Q2023T10": "Pide curación",
}


def load(name):
    return json.loads((RESULTS / name).read_text())


class Figure:
    def __init__(self, width, height, title, description):
        self.width = width
        self.parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
            'role="img" aria-labelledby="title description">',
            f'<title id="title">{escape(title)}</title>',
            f'<desc id="description">{escape(description)}</desc>',
            '<g font-family="system-ui, sans-serif">',
        ]
        self.rect(0, 0, width, height, PAPER)

    def text(self, x, y, value, size=14, color=INK, weight=400, anchor="start"):
        self.parts.append(
            f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" '
            f'font-weight="{weight}" text-anchor="{anchor}">{escape(str(value))}</text>'
        )

    def rect(self, x, y, w, h, fill, rx=0, stroke="none", tooltip=None):
        opening = (f'<rect x="{x}" y="{y}" width="{w}" height="{h}" '
                   f'rx="{rx}" fill="{fill}" stroke="{stroke}"')
        if tooltip:
            self.parts.append(f'{opening}><title>{escape(tooltip)}</title></rect>')
        else:
            self.parts.append(f'{opening}/>')

    def rule(self, y, pad):
        self.rect(pad, y, self.width - 2 * pad, 1, RULE)

    def save(self, name, mobile):
        path = OUT / f'{name}{"-mobile" if mobile else ""}.svg'
        path.write_text("\n".join([*self.parts, "</g>", "</svg>", ""]))


def atlas_data():
    songs = load("songs.json")
    readings = load("subtopic-readings.json")["rows"]
    analysis = {topic["id"]: topic for topic in load("subtopic-analysis.json")["subtopics"]}
    judgments = {
        (row["song_id"], row["provider"], topic["id"]): topic["status"]
        for row in readings for topic in row["parsed"]["subtopics"]
    }
    assert len(songs) == 88 and len(judgments) == 88 * 2 * 6
    for year in SHORT_ALBUMS:
        album = sorted((song for song in songs if song["year"] == year),
                       key=lambda song: song["position"])
        tiles = {}
        for topic in TOPICS:
            tiles[topic] = [
                tuple(provider for provider in PROVIDERS
                      if judgments[song["song_id"], provider, topic] == "present")
                for song in album
            ]
            expected = next(row for row in analysis[topic]["albums"] if row["year"] == year)
            assert len(album) == expected["n"]
            assert tiles[topic].count(PROVIDERS) == expected["present_both"]
            assert sum(map(bool, tiles[topic])) == expected["present_either"]
        yield year, album, tiles


def draw_atlas(data, examples, mobile):
    width, height = (420, 840) if mobile else (930, 705)
    p = 22 if mobile else 34
    f = Figure(width, height, "Tres temas a lo largo de ocho discos",
               "Una casilla por canción en el orden del disco. El color indica cuáles "
               "lectores automáticos la marcaron presente. Dos casos de Villains ilustran "
               "funciones diferentes. Las casillas no expresan una adjudicación editorial.")
    f.text(p, 35, "01   ·   PRESENCIA TEMÁTICA", 12, TEAL, 700)
    f.text(p, 65, "Tres temas, ocho discos", 27 if mobile else 30, INK, 700)
    f.text(p, 88, "Una casilla por letra, en orden de pista.", 13, MUTED)
    legend = {
        PROVIDERS: (TEAL, "Ambos"),
        ("openai",): (BLUE, "Solo Mini"),
        ("anthropic",): (RUST, "Solo Haiku"),
        (): (EMPTY, "Ninguno"),
    }
    for i, (color, label) in enumerate(legend.values()):
        x = p + i * (91 if mobile else 106)
        f.rect(x, 104, 12, 12, color, 3, RULE if color == EMPTY else "none")
        f.text(x + 18, 115, label, 12, MUTED)

    left = 85 if mobile else 261
    step = 107 if mobile else 219
    for i, topic in enumerate(TOPICS.values()):
        f.text(left + i * step, 149, topic, 13 if mobile else 15, INK, 700)
    row_height = 57 if mobile else 46
    for row, (year, songs, tiles) in enumerate(data):
        y = 162 + row * row_height
        f.rule(y, p)
        f.text(p, y + 20, year, 14, INK, 700)
        f.text(p, y + (37 if mobile else 35),
               f'{len(songs)} letras' if mobile else SHORT_ALBUMS[year],
               10 if mobile else 12, MUTED)
        if not mobile:
            f.text(245, y + 20, f'n={len(songs)}', 11, MUTED, anchor="end")
        for col, (topic, values) in enumerate(tiles.items()):
            x = left + col * step
            per_line, stride, side = (7, 12, 9) if mobile else (14, 13, 10)
            for index, (song, providers) in enumerate(zip(songs, values, strict=True)):
                color, label = legend[providers]
                f.rect(x + index % per_line * stride, y + 9 + index // per_line * 11,
                       side, side, color, 2, RULE if not providers else "none",
                       f'{song["title"]} · {TOPICS[topic]} · {label}')
            f.text(x, y + (45 if mobile else 36),
                   f'{values.count(PROVIDERS)}/{len(songs)} en ambos',
                   10 if mobile else 11, MUTED)

    y = 162 + len(data) * row_height
    f.rule(y, p)
    f.text(p, y + 27, "2017   ·   Dos formas de ofrecer cercanía", 16, INK, 700)
    for i, (case, label) in enumerate(zip(examples, (
        "Ofrece refugio bajo una condición.",
        "Promete cercanía y reclama pertenencia.",
    ), strict=True)):
        x = p if mobile else p + i * 435
        yy = y + 56 + (i * 58 if mobile else 0)
        f.text(x, yy, case["title"], 15, TEAL, 700)
        f.text(x, yy + 20, label, 13)
        f.text(x, yy + 37, " · ".join(case["evidence_ids"]), 9.5, MUTED)
    f.text(p, y + (173 if mobile else 119),
           "Ambos lectores marcan amparo y retención en estas dos letras.",
           11 if mobile else 12, INK, 600)
    f.text(p, height - 17, "Las casillas son detecciones. Los dos casos son lecturas localizadas.",
           10.5 if mobile else 12, MUTED)
    f.save("thematic-atlas", mobile)


def draw_remedy(audit, mobile):
    width, height = (420, 874) if mobile else (930, 552)
    p = 22 if mobile else 34
    f = Figure(width, height, "Dos recuentos y una revisión de remedios",
               "Los dos lectores marcan más canciones en 2023 que en 2017. La auditoría "
               "editorial encuentra tres apoyos claros en cada disco. El contraste "
               "entre discos cambia de signo al incluir todos los casos de frontera. Los seis casos "
               "incluyen prescripción, búsqueda, negación, impugnación, fracaso y petición.")
    f.text(p, 35, "02   ·   AUDITORÍA DE PASAJES", 12, TEAL, 700)
    f.text(p, 65, "¿Aumentaron los remedios?", 25 if mobile else 30, INK, 700)
    f.text(p, 89, "Se revisaron las 19 letras de estos dos discos.", 13, MUTED)
    f.rule(109, p)

    for col, summary in enumerate(audit["resumen_por_album"]):
        year, n = summary["year"], summary["n"]
        cases = [case for case in audit["casos"] if case["year"] == year]
        assert Counter(case["audit_support"] for case in cases) == summary["audit"]
        assert len(cases) == n
        x = p if mobile else p + 440 * col
        y = 141 + (col * 327 if mobile else 0)
        f.text(x, y, f'{year} · {SHORT_ALBUMS[year]}', 16, INK, 700)
        rows = (
            ("Mini", summary["readers"]["openai"]["present"], 0, BLUE),
            ("Haiku", summary["readers"]["anthropic"]["present"], 0, RUST),
            ("Auditoría", summary["audit"]["supported"], summary["audit"]["borderline"], TEAL),
        )
        stride = 16 if mobile else 19
        for i, (label, present, border, color) in enumerate(rows):
            yy = y + 14 + i * 24
            f.text(x, yy + 11, label, 13, INK, 600 if i == 2 else 400)
            for j in range(n):
                fill = color if j < present else PAPER if j < present + border else EMPTY
                stroke = TEAL if present <= j < present + border else RULE if j >= present else "none"
                f.rect(x + 77 + stride * j, yy, 12, 12, fill, 2, stroke)
            suffix = f' + {border} frontera' if border else ""
            f.text(x + 77 + stride * 10 + 6, yy + 11, f'{present}/{n}{suffix}', 12, MUTED)
        f.text(x, y + 102, "Qué ocurre en los casos de apoyo claro", 13, INK, 700)
        supported = [case for case in cases if case["audit_support"] == "supported"]
        for i, case in enumerate(supported):
            yy = y + 131 + i * 54
            f.text(x, yy, case["title"], 14, TEAL, 700)
            f.text(x, yy + 18, REMEDY_FUNCTIONS[case["song_id"]], 13)
            f.text(x, yy + 33, " · ".join(case["audit_evidence"][:2]), 10, MUTED)
        if mobile and col == 0:
            f.rule(y + 297, p)

    footer = height - 34
    before, after = audit["resumen_por_album"]
    assert (before["year"], after["year"]) == (2017, 2023)
    strict = 100 * (after["strict_supported_fraction"] - before["strict_supported_fraction"])
    broad = 100 * (after["including_all_borderline_fraction"]
                   - before["including_all_borderline_fraction"])
    strict_pp = f"{strict:+.1f}".replace(".", ",").replace("-", "−")
    broad_pp = f"{broad:+.1f}".replace(".", ",").replace("-", "−")
    agreed = [case for case in audit["casos"] if case["year"] == after["year"]
              and all(case["reader_judgments"][provider]["status"] == "present"
                      for provider in PROVIDERS)]
    agreed_borderline = sum(case["audit_support"] == "borderline" for case in agreed)
    f.rule(footer - 83, p)
    f.text(p, footer - 63, "Cambio de 2017 a 2023 según el criterio", 13, INK, 700)
    f.text(p, footer - 41,
           f"Apoyo claro  {strict_pp} pp  ·  Incluidas todas las fronteras  {broad_pp} pp",
           12, TEAL, 700)
    f.rule(footer - 19, p)
    f.text(p, footer, "Casilla delineada = caso de frontera en la auditoría.", 11, MUTED)
    f.text(p, footer + 17,
           f"En {after['year']}, {agreed_borderline} de {len(agreed)} acuerdos fueron casos de frontera.",
           11, MUTED)
    f.save("remedy-audit", mobile)


def main():
    data = list(atlas_data())
    cases = {case["case_id"]: case for case in load("subtopic-close-readings.es.json")["case_notes"]}
    audit = load("subtopic-method-audit.es.json")["auditoria_semantica_ST06_dos_albumes"]
    examples = [cases["A02"], cases["A03"]]
    _, villains, villains_tiles = next(row for row in data if row[0] == 2017)
    positions = {song["song_id"]: i for i, song in enumerate(villains)}
    assert all(villains_tiles[topic][positions[example["song_id"]]] == PROVIDERS
               for example in examples for topic in ("ST01", "ST02"))
    for summary in audit["resumen_por_album"]:
        year, n = summary["year"], summary["n"]
        statuses = summary["audit"]
        cases_by_year = [case for case in audit["casos"] if case["year"] == year]
        assert summary["strict_supported_fraction"] == statuses["supported"] / n
        assert summary["including_all_borderline_fraction"] == (
            statuses["supported"] + statuses["borderline"]) / n
        for provider in PROVIDERS:
            status_counts = Counter(case["reader_judgments"][provider]["status"]
                                    for case in cases_by_year)
            assert status_counts == Counter(summary["readers"][provider])
    assert set(REMEDY_FUNCTIONS) == {
        case["song_id"] for case in audit["casos"] if case["audit_support"] == "supported"
    }
    for mobile in (False, True):
        draw_atlas(data, examples, mobile)
        draw_remedy(audit, mobile)


if __name__ == "__main__":
    main()
