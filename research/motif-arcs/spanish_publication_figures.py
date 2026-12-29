"""Rebuild six publication figures in Spanish, using the frozen results.

The counterpart of english_publication_figures.py: the original plot functions
supply the same values, artists and coordinates, and only the text is replaced
before SVG/PNG rendering, so labels remain selectable. The figures are written
to static/img/motif-arcs/es; every existing asset is untouched.
No provider calls or additional annotations are made.
"""
from __future__ import annotations

import re

import matplotlib
matplotlib.use("Agg")
from matplotlib.figure import Figure
from matplotlib.text import Text

import figures as f
import convergence_figures
import extension_figures

# Complete artist-level strings of each figure, before Matplotlib splits multiline SVG text.
# Long footers and row labels are wrapped here: tight bounding boxes would otherwise widen the figure.
TRANSLATIONS = {
    "pca-variance.svg": {
        "A 2-D view compresses most of the variation away": "Una vista en 2D deja fuera la mayor parte de la variación",
        "Explained variance after PCA of the normalized 1,024-dimensional vectors.": "Varianza explicada tras el PCA de los vectores normalizados de 1.024 dimensiones.",
        "Cumulative variance explained": "Varianza explicada acumulada",
        "PCs 1–2": "PC 1–2",
        "PCs 1–3": "PC 1–3",
        "PCs 1–10": "PC 1–10",
        "UMAP is useful for inspecting neighborhoods, not for preserving global variance.": "UMAP sirve para inspeccionar vecindarios, no para conservar la varianza global.",
    },
    "targeted-langgraph-workflow.svg": {
        "LangGraph: bind the question before interpreting the return": "LangGraph: fijar el par de pasajes antes de interpretar el retorno",
        "Executed v2 workflow · every branch records its evidence addresses · generation uses a 1,000-token output cap": "Flujo v2, tal como se ejecutó · cada rama registra los identificadores de su evidencia · tope de 1.000 tokens por respuesta",
        "1 · Retrieve candidates": "1 · Recuperar candidatos",
        "Motif description → small embedding\nTop 2 original lyric blocks\nNo annotation-card index": "Descripción del motivo → embedding (small)\nDos primeros bloques de la letra original\nSin índice de fichas anotadas",
        "2 · Apply evidence policy": "2 · Aplicar la política de evidencia",
        "Dense top 2 / selected endpoints /\nall retained song blocks\nUnequal input budgets": "Dos bloques densos / extremos seleccionados /\ntodos los bloques conservados\nPresupuestos de entrada desiguales",
        "3 · Bind the pair": "3 · Vincular el par",
        "Specify earlier and return IDs\nKeep original presentation order\nMissing target permits abstention": "Se indican los ID de ambos pasajes\nSe mantiene el orden original\nSi falta un objetivo, puede abstenerse",
        "4 · Interpret separately": "4 · Interpretar por separado",
        "OpenAI and Anthropic\nFunction + target-voice continuity\nContextual reason + counterreading": "OpenAI y Anthropic\nFunción + continuidad de la voz objetivo\nRazón contextual + contralectura",
        "5 · Check the record": "5 · Comprobar el registro",
        "Schema, exposed citation addresses,\nrequired-target binding\nNo automated literary verdict": "Esquema, ID citados entre los expuestos\ny vinculación de los objetivos\nSin veredicto literario automático",
        "6 · Offline comparison": "6 · Comparación separada",
        "Same evidence across providers\nCompare relation and voice fields\nInspect disagreement in the sources": "La misma evidencia para ambos proveedores\nSe comparan los campos de relación y voz\nLos desacuerdos se revisan en las fuentes",
        "What the graph guarantees": "Qué garantiza el grafo",
        "An auditable path from question to exposed evidence to answer. Endpoint retention in two policies is a design choice.\nChronology within the fictional world, voice identity, and interpretive entailment still require critical reading.": "Un recorrido auditable de la pregunta a la evidencia expuesta y a la respuesta. Que dos políticas conserven los extremos es una decisión de diseño.\nLa cronología del mundo narrado, la identidad de la voz y que el texto respalde la interpretación siguen pidiendo una lectura crítica.",
    },
    "return-evidence-exposure.svg": {
        "Recover the return, then inspect what surrounds it": "Recuperar el retorno y mirar después lo que lo rodea",
        "Each dot is a supplied six-line block. Gold rings mark the selected earlier and returning passages.": "Cada punto de color es un bloque de seis líneas que se suministró.\nLos anillos dorados marcan los dos pasajes elegidos, el primero y el que vuelve.",
        "Dense 2": "Dos\nbloques\ndensos",
        "Endpoints": "Extremos",
        "All blocks": "Todos los\nbloques",
        "Block position within the song": "Posición del bloque dentro de la canción",
        "Dense retrieval retains both designated targets in 3 of 8 cases. The other policies preserve them by construction; coverage is not a literary accuracy score.": "La búsqueda densa conserva los dos pasajes objetivo en 3 de 8 casos. Las otras políticas los conservan por construcción;\nla cobertura no es un puntaje de exactitud literaria.",
    },
    "targeted-rag-comparison.svg": {
        "The target pair is fixed; the evidence changes": "El par de pasajes es el mismo; la evidencia cambia",
        "Raw relation and target-voice labels · 48 policy/provider cells, 42 distinct input conditions": "Etiquetas de relación y de voz sin procesar · 48 celdas de política y proveedor, 42 entradas distintas",
        "Dense top 2": "Dos bloques densos",
        "Selected endpoints": "Extremos seleccionados",
        "All retained song blocks": "Todos los bloques conservados",
        "stable": "estable",
        "new context": "recontextualizado",
        "voice contrast": "contraste de voces",
        "insufficient": "insuficiente",
        "same voice": "misma voz",
        "distinct voice": "voz distinta",
        "unclear voice": "voz sin resolver",
        "Red frame: source checks failed. Endpoint retention is designed in. Blocks exclude one-word lines. Input budgets differ; these are not accuracy scores.": "Marco rojo: fallaron las comprobaciones de la fuente. Los extremos se conservan por diseño. Los bloques omiten las líneas de una palabra.\nLos presupuestos de entrada difieren; no son puntajes de exactitud.",
    },
    "embeddings-to-rag.svg": {
        "From semantic proximity to a defensible reading": "De la cercanía semántica a una lectura defendible",
        "Embeddings find candidate passages; order and attributed evidence determine what can be claimed.": "Los embeddings encuentran pasajes candidatos; el orden y la evidencia atribuida determinan qué se puede afirmar.",
        "1 · Lyric blocks": "1 · Bloques de letra",
        "Ordered, repeated\npassages stay addressable": "En orden; cada repetición\nconserva su identificador",
        "Cosine similarity ranks\npossible evidence": "La similitud coseno ordena\nla evidencia posible",
        "3 · Retrieval": "3 · Recuperación",
        "Lexical or dense;\nthen bounded expansion": "Léxica o densa; después,\nexpansión acotada",
        "4 · Chronology": "4 · Cronología",
        "Restore album order;\nkeep voice boundaries": "Se restaura el orden del disco\ny se separan las voces",
        "5 · Arc hypothesis": "5 · Hipótesis de arco",
        "Repetition, contrast,\nturn, or unresolved": "Repetición, contraste,\ngiro o sin resolver",
        "6 · Audit": "6 · Auditoría",
        "Check cited text,\nrole, and sequence": "Se comprueban el texto citado,\nel rol y la secuencia",
        "UMAP / PCA: inspect geometry": "UMAP / PCA: inspeccionar la geometría",
        "A projection is not an argument map.": "Una proyección no es un mapa de argumentos.",
        "Candidate links": "Enlaces candidatos",
        "A model proposal needs source-level review.": "La propuesta de un modelo debe revisarse en la fuente.",
        "The experiment measures retrieval exposure and response stability; it does not turn semantic similarity into literary truth.": "El experimento mide qué evidencia se expuso y cuán estables fueron las respuestas; no convierte la similitud semántica en verdad literaria.",
    },
    "convergence-agreement.svg": {
        # convergence_figures draws an older Spanish wording;
        # these strings say what the published English figure says.
        "Acuerdo exacto OpenAI–Anthropic en ocho parejas fijas · mismos casos, dos contextos · no mide precisión": "Acuerdo exacto OpenAI–Anthropic en ocho pares fijos · mismos casos, dos contextos · no mide exactitud",
        "¿Se conserva o se recontextualiza?": "¿Estable o recontextualizado?",
        "¿Qué clase de cambio se afirma?": "¿Qué clase de suceso se afirma?",
        "Parejas con la misma etiqueta": "Pares con la misma etiqueta",
        "Sólo los dos pasajes": "Solo los\ndos pasajes",
        "Todos los bloques": "Todos los bloques\nconservados",
        "La variable «suceso» necesita dos preguntas separadas": "El campo del suceso necesita dimensiones separadas",
        "Realización: ¿ocurrió, se desea o se imagina?\nPresentación: ¿se cuenta, se cita o se recuerda?": "Realización: ¿se cuenta como ocurrido?\nTiempo: ¿presente, pasado o futuro?",
        "El esquema original exigía una sola etiqueta:\nactual / hypothetical / quoted / recalled / none.": "Modalidad: ¿afirmación, deseo o posibilidad?\nDiscurso: ¿narración, cita o recuerdo?",
        "Algo ocurrido puede estar recordado o citado. El desacuerdo mezcla diferencias de lectura con una clasificación que obliga a elegir entre ejes compatibles.": "Un suceso puede haber ocurrido y, a la vez, ser recordado o citado.\nEl desacuerdo junta diferencias de lectura con categorías que mezclan dimensiones compatibles.",
        "La coincidencia 8/8 no valida una interpretación literaria. Estos casos fueron elegidos después del piloto; no son ocho pruebas independientes de generalización.": "Coincidir en 8/8 no valida una lectura literaria. Los casos se eligieron después del piloto;\nno son ocho pruebas independientes de generalización.",
    },
}

# Heights of the texts that need more room in Spanish, in each artist's own
# coordinates: wrapped lines grow upwards from the baseline of the last one.
HEIGHTS = {
    "return-evidence-exposure.svg": {
        "Each dot is a supplied six-line block. Gold rings mark the selected earlier and returning passages.": .935,
        "Dense retrieval retains both designated targets in 3 of 8 cases. The other policies preserve them by construction; coverage is not a literary accuracy score.": .011,
    },
    "targeted-rag-comparison.svg": {
        "Dense top 2": -1.21, "Selected endpoints": -1.21, "All retained song blocks": -1.21,
    },
}

UNCHANGED = {
    "And I Love Her", "I'm Happy Just to Dance with You", "Something", "You Never Give Me Your Money",
    "Master of Puppets", "Welcome Home (Sanitarium)", "HP", "Puesto Pa' Ti",
    "OpenAI", "Anthropic", "text-embedding-3-small", "text-embedding-3-large",
    "PC 1", "2 · Embeddings", "!",
    "Coincidir en la relación no resuelve toda la interpretación", "Relación del retorno",
    "Voz de los pasajes", "Etiqueta del suceso", "¿Habla el mismo papel o uno distinto?",
}


def translate(source: str, translations: dict[str, str]) -> str | None:
    """Return the Spanish text, or None when the string is not a known one."""
    if source in translations:
        return translations[source]
    if re.fullmatch(r"\d+\.\d+%?", source):
        return source.replace(".", ",").replace("%", " %")
    if (not source or source in UNCHANGED or source in translations.values()
            or re.fullmatch(r"\d+(/\d+|,\d+( %)?)?", source)):
        return source
    return None


def translate_figure(fig: Figure, name: str):
    translations = TRANSLATIONS[name]
    heights = HEIGHTS.get(name, {})
    # Matplotlib formatters can restore their original tick strings at draw
    # time. Replace those label sources, rather than only the Text artists.
    for ax in fig.axes:
        for coordinate in ("x", "y"):
            labels = getattr(ax, f"get_{coordinate}ticklabels")()
            source = [label.get_text() for label in labels]
            translated = [translate(label, translations) or label for label in source]
            if translated != source:
                ticks = getattr(ax, f"get_{coordinate}ticks")()
                if len(ticks) != len(translated):
                    raise ValueError(f"Tick-label length mismatch in {name}")
                getattr(ax, f"set_{coordinate}ticks")(ticks, translated)
    unknown = set()
    for artist in fig.findobj(match=lambda x: isinstance(x, Text)):
        source = artist.get_text()
        target = translate(source, translations)
        if target is None:
            unknown.add(source)
        elif target != source:
            artist.set_text(target)
            if source in heights:
                artist.set_y(heights[source])
    if unknown:
        raise ValueError(f"Untranslated text in {name}: {sorted(unknown)}")
    if name == "convergence-agreement.svg":
        fig.text(.055, .174,
                 "Etiquetas originales, de opción única: actual / hypothetical / quoted / recalled / none / unclear.",
                 fontsize=9, color=f.MUTED)


def main():
    original_save = f.save

    def spanish_save(fig, name):
        translate_figure(fig, name)
        original_save(fig, "es/" + name)

    f.save = spanish_save
    f.set_style()
    try:
        f.pca_variance()
        f.embedding_rag_diagram()
        extension_figures.workflow()
        extension_figures.exposure()
        extension_figures.retrieval_readings()
        convergence_figures.agreement()
    finally:
        f.save = original_save
    print("Six Spanish figures rebuilt from frozen inputs; existing figures unchanged.")


if __name__ == "__main__":
    main()
