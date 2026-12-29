"""Rebuild the six convergence figures in English, using the frozen results.

This is a presentation-only translation: the original plot functions supply
the same values, artists and coordinates. Text is translated before SVG/PNG
rendering, so labels remain selectable. Original Spanish assets are untouched.
No provider calls or additional annotations are made.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
from matplotlib.figure import Figure
from matplotlib.text import Text

import figures as f
import convergence_figures
import argument_map

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DEST = ROOT / "static/img/motif-arcs/en"
PREVIEW = Path("/private/tmp/motif-arcs-preview/en")

# Complete artist-level strings, before Matplotlib splits multiline SVG text.
TRANSLATIONS = {
    "Reafirmación del afecto": "Affection reaffirmed",
    "Coseno con el primer pasaje": "Cosine to the first passage",
    "El afecto se reconoce explícitamente": "Affection explicitly acknowledged",
    "Apego presente; futuro incierto": "Present attachment; uncertain future",
    "Cambia la valoración de una condición": "The same condition is revalued",
    "Persiste el mandato; aparece el reclamo": "The command persists; a protest emerges",
    "Persiste la petición; cambia su contexto": "The plea persists; its context changes",
    "Autonomía atribuida; oferta del observador": "Attributed autonomy; an observer's offer",
    "Compromiso y negativa entre voces": "Commitment and refusal across voices",
    "Posición del bloque dentro de la canción": "Block position within the song",
    "¿Cuánto se parece cada bloque al primer pasaje elegido?": "How similar is each block to the first selected passage?",
    "Ocho canciones · referencia fija dentro de cada canción · similitud coseno en el espacio original": "Eight songs · a fixed reference within each song · cosine similarity in the original embedding space",
    "Menor similitud con la referencia no equivale a oposición de ideas. El primer pasaje siempre tiene coseno 1 consigo mismo.": "Lower similarity to the reference does not mean opposing ideas. The first passage always has cosine 1 with itself.",
    "Bloques de hasta seis líneas retenidas; omiten líneas de una palabra. Las curvas no son arcos emocionales ni un test causal del orden.": "Blocks contain up to six retained lines; single-word lines are omitted. These curves are neither emotional arcs nor a causal test of order.",
    "Pasajes elegidos": "Selected passages",
    "Coseno entre los pasajes elegidos · cada modelo conserva su escala": "Cosine between selected passages · each model retains its own scale",
    "Una misma cercanía puede acompañar ideas distintas": "Similar proximity can accompany different ideas",
    "Dos pasajes por canción · el mecanismo de lectura se muestra junto a la geometría, sin convertirlo en otro puntaje": "Two passages per song · the interpretive mechanism sits beside the geometry, without becoming another score",
    "Los mecanismos son lecturas editoriales de casos seleccionados; no son una referencia independiente para medir precisión.": "These mechanisms are editorial readings of selected cases, not independent reference labels for measuring accuracy.",
    "Los bloques pueden reunir varias proposiciones o voces. Una similitud alta no identifica qué proposición se mantiene ni quién la sostiene.": "A block can contain several propositions or voices. High similarity does not identify which proposition persists or who holds it.",
    "¿Se conserva o se recontextualiza?": "Stable or recontextualized?",
    "Parejas con la misma etiqueta": "Pairs receiving the same label",
    "Sólo los dos pasajes": "Two passages only",
    "Todos los bloques": "All retained blocks",
    "Relación del retorno": "Return relationship",
    "¿Habla el mismo papel o uno distinto?": "The same speaking role or a different one?",
    "Voz de los pasajes": "Passage voice",
    "¿Qué clase de cambio se afirma?": "What kind of event is claimed?",
    "Etiqueta del suceso": "Event label",
    "Coincidir en la relación no resuelve toda la interpretación": "Agreement on the relationship does not settle the interpretation",
    "Acuerdo exacto OpenAI–Anthropic en ocho parejas fijas · mismos casos, dos contextos · no mide precisión": "Exact OpenAI–Anthropic agreement on eight fixed pairs · same cases, two contexts · not an accuracy measure",
    "La variable «suceso» necesita dos preguntas separadas": "The event field needs separate dimensions",
    "Realización: ¿ocurrió, se desea o se imagina?\nPresentación: ¿se cuenta, se cita o se recuerda?": "Realization: reported as having occurred?\nTime reference: present, past or future?",
    "El esquema original exigía una sola etiqueta:\nactual / hypothetical / quoted / recalled / none.": "Modality: assertion, desire or possibility?\nDiscourse: narration, quotation or recollection?",
    "Algo ocurrido puede estar recordado o citado. El desacuerdo mezcla diferencias de lectura con una clasificación que obliga a elegir entre ejes compatibles.": "An event can be both actual and recalled or quoted. Disagreement combines interpretive differences with categories that mix compatible dimensions.",
    "La coincidencia 8/8 no valida una interpretación literaria. Estos casos fueron elegidos después del piloto; no son ocho pruebas independientes de generalización.": "An 8/8 match does not validate a literary reading. Cases were selected after the pilot; these are not eight independent tests of generalization.",
    "Unión / N": "Union / N",
    "Canciones del disco · el número dentro de cada tramo es un recuento": "Songs on the album · numbers inside each segment are counts",
    "Vínculo": "Bond",
    "Autonomía": "Autonomy",
    "¿Los dos lectores seleccionan el mismo tema en las mismas canciones?": "Do both readers select the same theme in the same songs?",
    "Intersección y diferencias dentro de tres categorías fijas · una canción puede contribuir a varias categorías": "Overlap and differences across three fixed categories · a song may contribute to several categories",
    "Jaccard = canciones seleccionadas por ambos / canciones seleccionadas por al menos uno. Sólo se cuentan motivos con direcciones de apoyo válidas.": "Jaccard = songs selected by both / songs selected by at least one. Only motifs with valid supporting source addresses are counted.",
    "No seleccionar ≠ ausencia del tema. Se pidieron motivos salientes; el gráfico mide coincidencia de selección, no verdad ni calidad de un proveedor.": "Non-selection ≠ absence of a theme. Readers selected salient motifs; this measures selection overlap, not truth or provider quality.",
    "Ambos": "Both",
    "Sólo OpenAI": "OpenAI only",
    "Sólo Anthropic": "Anthropic only",
    "Margen": "Margin",
    "Coseno con la afirmación de partida": "Cosine to the base statement",
    "Permanecer · ES": "Staying · ES",
    "Aceptar una disculpa · ES": "Accepting an apology · ES",
    "Permitir la salida · ES": "Permission to leave · ES",
    "Volver al pueblo · ES": "Returning to town · ES",
    "Parecerse más no equivale a decir lo mismo": "Greater similarity does not mean saying the same thing",
    "Control escrito para el estudio: cuatro situaciones, cada una en español e inglés; 1.024 dimensiones.": "Author-written control: four situations, each in Spanish and English; 1,024 dimensions.",
    "Un margen negativo indica que la negación quedó más cerca que la paráfrasis. No se ajustó ningún umbral.\nLa negación conserva más palabras: esta prueba expone ese contraste, no lo elimina. No son ocho ensayos independientes.": "A negative margin means the negation was closer than the paraphrase. No threshold was fitted.\nNegation retains more words: this test exposes that contrast rather than controlling it away. These are not eight independent trials.",
    "Paráfrasis de la afirmación": "Paraphrase of the statement",
    "Negación de la afirmación": "Negation of the statement",
    "Dos afirmaciones compatibles: la voluntad de permanecer ahora no exige saber cuánto crecerá el amor.": "Two compatible claims: wanting to stay now does not require knowing how love will grow.",
    "Quiero permanecer": "I want to stay",
    "La voz quiere seguir con\nla persona amada.": "The voice wants to remain\nwith the loved person.",
    "Voz afectiva": "Affectionate voice",
    "Presente": "Present",
    "Deseo afirmado": "Desire asserted",
    "El apego continúa": "Attachment continues",
    "La voluntad de quedarse\nse mantiene.": "The wish to stay\npersists.",
    "Misma voz inferida": "Same voice, inferred",
    "Deseo reafirmado": "Desire reaffirmed",
    "No sé si crecerá": "Will it grow? I do not know",
    "No sabe cómo evolucionará\nel amor.": "The voice does not know\nhow love will develop.",
    "Futuro": "Future",
    "Incertidumbre explícita": "Uncertainty stated",
    "PRIMERA APARICIÓN": "FIRST APPEARANCE",
    "RETORNO": "RETURN",
    "CONTEXTO ENTRE AMBAS": "INTERVENING CONTEXT",
    "persistencia": "persistence",
    "Contra-lectura: el presente nunca garantizó el futuro; no se demuestra una promesa retirada.": "Counterreading: the present never guaranteed the future; no withdrawn promise has been established.",
    "El mandato persiste. Una voz dependiente cuestiona su autoridad; el controlador no se transforma en quien protesta.": "The command persists. A dependent voice challenges its authority; the controller does not become the protester.",
    "El control se afirma": "Control is asserted",
    "Una fuerza se atribuye dominio\nsobre quien depende de ella.": "A force claims power over\nthe person who depends on it.",
    "Rol controlador": "Controlling role",
    "Presente del mandato": "Command in the present",
    "Afirmación de dominio": "Claim of control",
    "Vuelve el mandato": "The command returns",
    "La afirmación de dominio regresa\ntras el reclamo.": "The claim of control returns\nafter the protest.",
    "Dominio reafirmado": "Control reaffirmed",
    "Se reclama reparación": "Redress is demanded",
    "Reclama promesas incumplidas\ny pide reparación.": "The voice protests broken\npromises and asks for redress.",
    "Rol dependiente inferido": "Dependent role, inferred",
    "Reclamo actual / promesas previas": "Present protest / past promises",
    "Queja y petición": "Complaint and request",
    "objeción": "objection",
    "Contra-lectura: los roles se infieren del diálogo; el reclamo no demuestra una fuga ni la reforma del control.": "Counterreading: roles are inferred from dialogue; protest establishes neither escape nor a change in the controller.",
    "Una promesa y una negativa pueden compartir el bloque de retorno sin pertenecer a una misma voz ni afirmar lo mismo.": "A promise and a refusal can share the return block without belonging to the same voice or making the same claim.",
    "Se ofrece compromiso": "Commitment offered",
    "Promete cambiar sus hábitos\npara recuperar el vínculo.": "The voice promises to change\nto restore the relationship.",
    "Voz que ofrece volver": "Voice offering a return",
    "Futuro ofrecido": "Future offered",
    "Promesa, no hecho probado": "Promise; not a proven event",
    "La promesa se retoma": "The promise returns",
    "La oferta de compromiso vuelve\nen el mismo bloque.": "The offer of commitment\nreturns in the same block.",
    "Compromiso reiterado": "Commitment repeated",
    "Se recuerdan los daños": "Past harm recalled",
    "Recuerda abandono y cuestiona\nla propuesta de regreso.": "The voice recalls neglect and\nquestions the proposed return.",
    "Voz que objeta volver": "Voice objecting to a return",
    "Daños previos / juicio actual": "Past harm / present judgment",
    "Reproche y evaluación": "Reproach and appraisal",
    "La otra voz rechaza": "The other voice refuses",
    "La respuesta rechaza\nretomar la relación.": "The reply refuses to\nresume the relationship.",
    "Decisión actual": "Present decision",
    "Negativa": "Refusal",
    "PRIMERA APARICIÓN · B002": "FIRST APPEARANCE · B002",
    "RETORNO · DOS VOCES EN B012": "RETURN · TWO VOICES IN B012",
    "RAZONES INTERMEDIAS · B006/7/11": "INTERVENING REASONS · B006/7/11",
    "razón para\nrechazo": "reason for\nrefusal",
    "Contra-lectura: separar las voces dentro de B012 exige una anotación más fina que estos bloques.": "Counterreading: separating the voices within B012 requires finer annotation than these blocks provide.",
    "Parecerse, sostenerse, contradecirse": "Similarity, persistence, opposition",
    "Tres mapas para separar la continuidad de una postura y la respuesta de otra voz": "Three maps distinguishing a persistent stance from another voice's response",
    "Lecturas editoriales con fuentes · posiciones manuales · flechas = relaciones discursivas": "Source-linked editorial readings · manually positioned nodes · arrows = discourse relationships",
    "Verde: persistencia o compatibilidad    Rojo: objeción    Azul: razón para rechazar": "Green: persistence or compatibility    Red: objection    Blue: reason for refusal",
    "Cada caja separa voz, tiempo, modalidad e IDs. Las relaciones son discutibles; no son inferencias de un algoritmo.": "Each box separates voice, time, modality and source IDs. Relationships are contestable editorial readings, not algorithmic inferences.",
}

UNCHANGED = {
    "And I Love Her", "I'm Happy Just to Dance with You", "I'm Happy Just to Dance with\nYou",
    "Something", "You Never Give Me Your Money", "Master of Puppets", "Welcome Home (Sanitarium)",
    "HP", "Puesto Pa' Ti", "Puesto Pa’ Ti", "A Hard Day's Night · 1964", "Abbey Road · 1969",
    "Master of Puppets · 1986", "11:11 · 2019", "Control", "Jaccard", "compatible",
    "text-embedding-3-small", "text-embedding-3-large", "Staying · EN", "Accepting an apology · EN",
    "Permission to leave · EN", "Returning to town · EN",
}


def translate_figure(fig: Figure, name: str):
    if getattr(fig, "_publication_english", False):
        return
    # Matplotlib formatters can restore their original tick strings at draw
    # time. Replace those label sources, rather than only the Text artists.
    for ax in fig.axes:
        for coordinate in ("x", "y"):
            labels = getattr(ax, f"get_{coordinate}ticklabels")()
            source = [label.get_text() for label in labels]
            translated = [TRANSLATIONS.get(label, label) for label in source]
            if translated != source:
                ticks = getattr(ax, f"get_{coordinate}ticks")()
                if len(ticks) != len(translated):
                    raise ValueError(f"Tick-label length mismatch in {name}")
                getattr(ax, f"set_{coordinate}ticks")(ticks, translated)
    unknown = set()
    for artist in fig.findobj(match=lambda x: isinstance(x, Text)):
        source = artist.get_text()
        if not source:
            continue
        if source in TRANSLATIONS:
            artist.set_text(TRANSLATIONS[source])
        elif source in UNCHANGED or source in TRANSLATIONS.values() or re.fullmatch(r"[\d.+−–%/\-]+", source) or source.startswith("S0"):
            continue
        else:
            unknown.add(source)
    if unknown:
        raise ValueError(f"Untranslated text in {name}: {sorted(unknown)}")
    if name == "convergence-agreement.svg":
        fig.text(.055, .174,
                 "Original single-choice labels: actual / hypothetical / quoted / recalled / none.",
                 fontsize=9, color=f.MUTED)
    fig._publication_english = True


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    PREVIEW.mkdir(parents=True, exist_ok=True)
    original_save = f.save

    def english_save(fig, name):
        translate_figure(fig, name)
        original_save(fig, "en/" + name)

    f.save = english_save
    f.set_style()
    convergence_figures.trajectories()
    convergence_figures.endpoints()
    convergence_figures.agreement()
    convergence_figures.theme_overlap()

    spec = importlib.util.spec_from_file_location("convergence_control", HERE / "convergence-control.py")
    control = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(control)
    control.figures()

    # The argument-map builder has its own saving function; intercept only
    # rendering, leaving the editorial JSON and all node/edge coordinates intact.
    original_savefig = Figure.savefig

    def english_savefig(fig, filename, *args, **kwargs):
        translate_figure(fig, "convergence-argument-map.svg")
        return original_savefig(fig, filename, *args, **kwargs)

    argument_map.DEST = DEST / "convergence-argument-map.svg"
    argument_map.PREVIEW = PREVIEW / "convergence-argument-map.png"
    Figure.savefig = english_savefig
    try:
        argument_map.main()
    finally:
        Figure.savefig = original_savefig
        f.save = original_save
    print("Six English figures rebuilt from frozen inputs; Spanish figures unchanged.")


if __name__ == "__main__":
    main()
