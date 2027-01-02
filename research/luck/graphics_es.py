"""Draw the luck essays' figures with Spanish labels (files ending in -es).

It reuses the drawing code in graphics.py and applied_case.py, so the numbers
come from the same saved results. Only the text changes. It doesn't touch the
English files or anything in results/.

Run: MPLCONFIGDIR=/tmp/luck-mpl python3 research/luck/graphics_es.py
"""
from pathlib import Path
import json
import re
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
import applied_case
import graphics

ROOT = Path(__file__).resolve().parents[2]
FIG = ROOT / "static/img/luck"
FONTS = "'DejaVu Sans', Verdana, Arial, sans-serif"

TEXT = {
    "Probability": "Probabilidad",
    "Successes in 20 independent attempts": "Aciertos en 20 intentos independientes",
    "Orange bars: the same observed threshold, 15 or more successes.":
        "Barras naranjas: el mismo umbral observado, 15 aciertos o más.",
    "Fixed p = 13/22": "p fija = 13/22",
    "p ∼ Beta(13, 9)": "p ∼ Beta(13; 9)",
    "Successes in the new batch of 20 attempts": "Éxitos en el lote nuevo de 20 ensayos",
    "Both means = 11.82. Only the second prediction retains uncertainty about p.":
        "Media de las dos: 11,82. Solo la segunda conserva la duda sobre p.",
    "Independent: p = 0.60": "Independientes: p = 0,60",
    "Shared batch: ρ = 0.20": "Lote compartido: ρ = 0,20",
    "Successes in 20 attempts": "Éxitos en 20 ensayos",
    "Both means = 12. Shared batch conditions make extreme counts more common.":
        "Media de las dos: 12. Compartir entorno hace más frecuentes los extremos.",
    "Expected under\nthe reference": "Esperado según\nla referencia",
    "Unexpected under\nthe reference": "Inesperado según\nla referencia",
    "Within\npractical control": "Dentro del\ncontrol práctico",
    "Outside\npractical control": "Fuera del\ncontrol práctico",
    "A chosen configuration\nwith known effects": "Una configuración elegida\nde efectos conocidos",
    "A chosen configuration;\nits effect was underestimated": "Una configuración elegida;\nse subestimó su efecto",
    "Inherited access to tools\nknown before the trial": "Herramientas heredadas,\nconocidas antes de la prueba",
    "An unanticipated\nshared outage": "Una caída compartida\nque nadie previó",
    "Illustrative inputs, not classifications of complete outcomes.":
        "Ejemplos de causas, no clasificaciones de resultados completos.",
    "Practical control depends on the actor and time horizon.":
        "El control práctico depende de quién actúa y en qué plazo.",
    "Control of an action does not imply control of every consequence.":
        "Controlar una acción no es controlar todas sus consecuencias.",
    "Winning observed score": "Puntuación ganadora",
    "Winner's latent mean": "Media latente del ganador",
    "Independent repeat": "Repetición independiente",
    "Population mean: 70": "Media de la población: 70",
    "Candidates inspected before selecting the winner": "Candidatos examinados antes de elegir al ganador",
    "Mean score (synthetic units)": "Puntuación media (sintética)",
    "Selection optimism": "Optimismo de la selección",
    "Independent draws: fixed p = 0.50": "Extracciones independientes: p fija = 0,50",
    "Reinforced urn: equal initial weights (1, 1)": "Urna reforzada: pesos iniciales iguales (1; 1)",
    "Final share of A after 500 draws": "Proporción final de A tras 500 extracciones",
    "Every count from 0 to 500 is equally likely": "Todos los conteos de 0 a 500 son igual de probables",
    "Exact model probabilities. The reinforced count is uniform: 1/501 per count.":
        "Probabilidades exactas del modelo. En la urna, 1/501 por conteo.",
    "Mean paired score difference (synthetic units)": "Diferencia media pareada (unidades sintéticas)",
    "40 independent user averages": "40 promedios de usuario independientes",
    "480 rows treated as independent": "480 filas tratadas como independientes",
    "Dashed line: known effect = 0.0200. Correct sampling units preserve uncertainty.":
        "Línea discontinua: el efecto verdadero, 0,0200.",
    "Berkeley 1973 · six departments · 4,526 applications": "Berkeley 1973 · seis departamentos · 4.526 solicitudes",
    "Male (recorded label)": "Hombres (etiqueta Male)",
    "Female (recorded label)": "Mujeres (etiqueta Female)",
    "Observed\ndepartment mix": "Mezcla real de\ndepartamentos",
    "Common pooled\ndepartment weights": "Pesos comunes\npor departamento",
    "Admission rate": "Tasa de admisión",
    "Department": "Departamento",
    "Female − male admission rate (percentage points)": "Tasa de mujeres − hombres (puntos porcentuales)",
    "Within-department contrasts remain heterogeneous": "Dentro de cada departamento, los signos varían",
    "Common weights change the question, not the historical outcomes.":
        "Los pesos comunes cambian la pregunta, no lo que se decidió.",
    "Descriptive rates; no causal attribution or sampling model is imposed.":
        "Tasas descriptivas, sin atribución causal ni modelo de muestreo.",
}
PATTERNS = [
    (r"^Known p = ", "p conocida = "),
    (r"^Variance = ", "Varianza = "),
    (r"^95% CI: (\S+) to (\S+)$", r"IC del 95%: \1 a \2"),
    (r"^Same estimate: (\S+)\. Different claims about independence\.$",
     r"La misma estimación, \1, con dos supuestos de independencia."),
    (r"^Female − male: (\S+) pp$", r"Mujeres − hombres: \1 pp"),
]
missing = set()


def spanish(text):
    if text in TEXT:
        return TEXT[text]
    for pattern, replacement in PATTERNS:
        text, hits = re.subn(pattern, replacement, text)
        if hits:
            break
    else:
        if re.search(r"[A-Za-z]{2,}", text):
            missing.add(text)
    text = re.sub(r"(\d)\.(\d)", r"\1,\2", text)
    text = re.sub(r"(?<![\w])-(?=\d)", "−", text)
    return re.sub(r"(\d)%", "\\1\u202f%", text)


def translate(fig):
    fig.canvas.draw()
    for ax in fig.axes:
        for axis, limits in ((ax.xaxis, ax.get_xlim()), (ax.yaxis, ax.get_ylim())):
            low, high = sorted(limits)
            pairs = [(t.get_loc(), t.label1.get_text()) for t in axis.get_major_ticks()
                     if low <= t.get_loc() <= high]
            if any(label for _, label in pairs):
                axis.set_ticks([p for p, _ in pairs], [spanish(label) for _, label in pairs])
            axis.label.set_text(spanish(axis.label.get_text()))
        for text in ax.texts:
            text.set_text(spanish(text.get_text()))
        if ax.get_legend():
            for text in ax.get_legend().get_texts():
                text.set_text(spanish(text.get_text()))
    for text in fig.texts:
        text.set_text(spanish(text.get_text()))


def save(fig, name):
    translate(fig)
    svg = FIG / f"{name}-es.svg"
    fig.savefig(svg, bbox_inches="tight", pad_inches=.14, facecolor="white", metadata={"Date": None})
    content = "\n".join(line.rstrip() for line in svg.read_text().splitlines()) + "\n"
    svg.write_text(content.replace("'DejaVu Sans'", FONTS))
    fig.savefig(FIG / f"{name}-es.png", dpi=190, bbox_inches="tight", pad_inches=.14, facecolor="white")
    plt.close(fig)


def main():
    graphics.setup()
    graphics.save = save
    result = json.loads((ROOT / "research/luck/results/summary.json").read_text())
    graphics.reference_distributions()
    graphics.posterior_predictive()
    graphics.shared_environment()
    graphics.prediction_and_control()
    graphics.selection_and_regression(result)
    graphics.reinforcement()
    graphics.evaluation_units(result)

    # applied_case.render() saves on its own, so its figure is caught before closing.
    close, savefig = plt.close, matplotlib.figure.Figure.savefig
    caught = []
    plt.close = caught.append
    matplotlib.figure.Figure.savefig = lambda self, path, **kw: None
    fig_path, applied_case.FIG = applied_case.FIG, Path("/tmp/luck-unused/figure")
    applied_case.FIG.parent.mkdir(parents=True, exist_ok=True)
    applied_case.FIG.with_suffix(".svg").write_text("")
    applied_case.render(json.loads((ROOT / "research/luck/results/applied-case.json").read_text()))
    plt.close, matplotlib.figure.Figure.savefig = close, savefig
    applied_case.FIG = fig_path
    save(caught[0], "reference-class-case")
    if missing:
        raise SystemExit(f"Untranslated: {sorted(missing)}")


if __name__ == "__main__":
    main()
