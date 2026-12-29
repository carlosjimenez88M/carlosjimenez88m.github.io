"""Render observed margins on the frozen, original semantic controls.

No lyrics, inference requests, model outputs, or control definitions are changed.
Each encoder has its own horizontal scale; only preference signs are directly
summarized across the three panels. SVG text remains selectable.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "figures" / "original-controls.svg"
PREVIEW = Path("/private/tmp/qotsa-design-preview/original-controls.png")
PAPER = "#fbfaf6"
INK = "#222f35"
MUTED = "#617078"
TEAL = "#147d7b"
ORANGE = "#b05832"

LABELS = {
    "negation_promise_scope": "No prometer marcharse\nvs. prometer no marcharse",
    "negation_quantifier_scope": "No todos confían\nvs. nadie confía",
    "participant_persuasion": "Quién persuade\na quién",
    "participant_blame": "Quién acusa\na quién",
    "time_relative_past_future": "Reparación de ayer\nvs. reparación de mañana",
    "time_absolute_past_future": "Cierre del puente en 2020\nvs. cierre en 2030",
    "modality_tank_possibility": "Contenido posible\nvs. contenido afirmado",
    "modality_valve_cause": "Causa posible\nvs. causa afirmada",
    "promise_compass_return": "Prometer devolver\nvs. haber devuelto",
    "promise_reimbursement_pending": "Pago pendiente\nvs. compromiso cumplido",
    "valuation_working_alone": "Trabajar a solas: libertad\nvs. aislamiento",
    "valuation_quiet_streets": "Calles tranquilas: paz\nvs. abandono",
}


def main():
    control_bytes = (ROOT / "semantic-controls.json").read_bytes()
    controls = json.loads(control_bytes)
    results = json.loads((ROOT / "control-results.json").read_text())
    assert hashlib.sha256(control_bytes).hexdigest() == results["control_sha256"]
    ids = [row["id"] for row in controls["controls"]]
    assert len(ids) == 12 and len(set(ids)) == 12
    assert set(ids) == set(LABELS)

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "sans-serif"],
            "svg.fonttype": "none",
            "figure.facecolor": PAPER,
            "axes.facecolor": PAPER,
            "text.color": INK,
            "axes.labelcolor": MUTED,
            "xtick.color": MUTED,
            "ytick.color": INK,
            "font.size": 11,
        }
    )
    fig = plt.figure(figsize=(16, 12))
    fig.text(.045, .955, "Compartir palabras no garantiza conservar la idea", fontsize=25, fontweight="bold")
    fig.text(.045, .915, "12 TRIPLETAS ORIGINALES EN INGLÉS  /  36 FRASES  /  CONTROLES FIJADOS ANTES DE EJECUTAR", fontsize=10, color=MUTED)
    fig.text(.045, .877, "Cada punto compara una paráfrasis con una modificación de significado que conserva gran parte del léxico.", fontsize=12)

    headers = [
        ("TF–IDF", "palabras y bigramas · 327 variables"),
        ("OpenAI small", "text-embedding-3-small · 1024 dim."),
        ("OpenAI large", "text-embedding-3-large · 1024 dim."),
    ]
    positions = [.30, .525, .75]
    for index, entry in enumerate(results["results"]):
        by_id = {row["test_id"]: row for row in entry["rows"]}
        assert set(by_id) == set(ids)
        rows = [by_id[key] for key in ids]
        positives = sum(row["margin"] > 0 for row in rows)
        assert positives == entry["preference_count"]
        assert all(abs(row["margin"] - (row["cos_preserving"] - row["cos_changing"])) < 1e-12 for row in rows)
        x = positions[index]
        fig.text(x, .824, headers[index][0], fontsize=16, fontweight="bold")
        fig.text(x, .799, headers[index][1], fontsize=8.6, color=MUTED)
        fig.text(x, .771, f"{positives}/12 favorecen la paráfrasis", fontsize=11, fontweight="bold", color=TEAL)
        ax = fig.add_axes([x, .255, .20, .49])
        margins = [row["margin"] for row in rows]
        low, high = min(margins), max(margins)
        span = high - low
        # Independent axes: margins are not assumed calibrated between encoders.
        ax.set_xlim(low - .18 * span, high + .24 * span)
        ax.set_ylim(11.6, -.6)
        for group in range(6):
            if group % 2 == 0:
                ax.axhspan(group * 2 - .5, group * 2 + 1.5, color="#eaf0ed", alpha=.58, zorder=0)
        ax.axvline(0, color=INK, linestyle=(0, (3, 3)), linewidth=1, zorder=1)
        for y, row in enumerate(rows):
            margin = row["margin"]
            color = TEAL if margin > 0 else ORANGE
            ax.plot([0, margin], [y, y], color=color, linewidth=2.3, alpha=.75, zorder=2)
            ax.scatter(margin, y, s=40, color=color, edgecolors=PAPER, linewidth=.7, zorder=3)
            suffix = "*" if 0 < abs(margin) < .002 else ""
            label = f"{margin:+.4f}{suffix}"
            offset = .025 * span
            ax.text(margin + (offset if margin >= 0 else -offset), y, label, ha="left" if margin >= 0 else "right", va="center", fontsize=8.6, color=color)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4, symmetric=False))
        ax.tick_params(axis="x", labelsize=9, length=0, pad=7)
        ax.tick_params(axis="y", length=0)
        ax.set_yticks(range(12))
        if index == 0:
            ax.set_yticklabels([LABELS[key] for key in ids], fontsize=10.3, linespacing=1.4)
            ax.tick_params(axis="y", pad=22)
        else:
            ax.set_yticklabels([])
        ax.set_xlabel("Margen de coseno\nescala propia del panel", fontsize=10, labelpad=10, linespacing=1.5)
        for spine in ax.spines.values():
            spine.set_visible(False)

    handles = [
        Line2D([0], [0], marker="o", color=TEAL, linewidth=2, label="Positivo: prefirió la paráfrasis"),
        Line2D([0], [0], marker="o", color=ORANGE, linewidth=2, label="Negativo: prefirió la modificación"),
    ]
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(.038, .16), frameon=False, ncol=2, fontsize=11, columnspacing=3)
    fig.text(.045, .14, "Margen = cos(ancla, paráfrasis) − cos(ancla, modificación). El cero marca un empate; se cuenta solo margen > 0.", fontsize=10, color=MUTED)
    fig.text(.045, .113, "* Dos preferencias de small son muy pequeñas: +0,0007 y +0,0017. El signo observado no demuestra robustez a otras formulaciones.", fontsize=10, color=MUTED)
    fig.text(.045, .081, "Alcance: 12 casos construidos; no es exactitud general, comprensión narrativa ni un resultado sobre el catálogo de QOTSA.", fontsize=10.3, fontweight="bold")
    fig.text(.045, .055, "Comparar qué alternativa ganó en cada caso; las magnitudes de paneles distintos no constituyen una escala universal de comprensión.", fontsize=10, color=MUTED)
    fig.text(.045, .026, "Datos: semantic-controls.json + control-results.json · ejecución: 26 oct 2026 · versión de controles: SHA256 ddda62b8a9a1…", fontsize=8.5, color=MUTED)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    PREVIEW.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT, facecolor=PAPER)
    fig.savefig(PREVIEW, dpi=140, facecolor=PAPER)
    plt.close(fig)
    print(OUTPUT)
    print(PREVIEW)


if __name__ == "__main__":
    main()
