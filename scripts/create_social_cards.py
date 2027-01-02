"""Generate the blog's typographic sharing cards (requires Pillow).

Run from any directory. Cards are designed at 1200 x 630 pixels; they contain
editorial titles, not charts or claimed experimental results.
"""
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "static/img/social"


def font(size, serif=False):
    candidates = (
        ["/System/Library/Fonts/Supplemental/Georgia.ttf",
         "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf"] if serif else
        ["/System/Library/Fonts/Supplemental/Arial.ttf",
         "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]
    )
    for path in candidates:
        if Path(path).is_file():
            return ImageFont.truetype(path, size)
    raise RuntimeError("Install Georgia/Arial or DejaVu fonts before rendering cards.")


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    cards = {
        "mlops-drift-check": ("MLOPS · MONITORING", ["The drift check compares", "the dataset with itself."], "The requests never get saved."),
        "memory-is-not-context": ("AGENT MEMORY · EVALUATION", ["Thirteen model calls", "for one question."], "What an agent's memory costs, from the first call to the last."),
        "carlos-daniel-jimenez": ("MUSIC · LITERATURE · AI", ["I look for the idea", "that carries a song."], "And test whether AI can find it."),
        "album-memory": ("MUSIC · AGENT MEMORY", ["An agent saw only the", "end of Abbey Road."], "It answered anyway. Four kinds of memory, four albums."),
        "prompts-release-artifacts": ("AI ENGINEERING · EVALUATION", ["A perfect score, one of", "three replies wrong."], "What to read before a prompt ships."),
        "what-happens-if-you-intervene": ("STATISTICS · CAUSAL INFERENCE", ["Predicting sales doesn't", "say what to cut."], "200 markets, two regressions, and the question neither one answers."),
        "aquamosh": ("MUSIC · MULTILINGUAL RETRIEVAL", ["Plastilina Mosh switches", "languages mid-line."], "An exploratory embedding study of Aquamosh."),
        "mana-tell-ask": ("MUSIC · LYRICS · EMBEDDINGS", ["In Maná's songs,", "the past recedes."], "94 songs, verb by verb, and what embeddings miss."),
        "qotsa-loop-to-arc": ("MUSIC · LYRICS · EMBEDDINGS", ["Queens of the Stone Age,", "backwards."], "25 years of lyrics, and a measure that reads both ways the same."),
        "two-opposite-queries": ("EMBEDDINGS · RERANKERS · EVALUATION", ["Two opposite queries,", "one answer."], "210 pairs of sentences with the same words, and a test for your own model."),
        "four-tests-retriever": ("RAG · RETRIEVAL · EVALUATION", ["Four tests for a RAG that", "cites what it hasn't read."], "Checks an average relevance score is not built to show."),
        "literary-mapping": ("LITERATURE · EMBEDDINGS", ["Christmas novels and", "two price lists."], "Five authors on an embedding map, and what it can't say."),
        "threshold-sets-number": ("MUSIC · EMBEDDINGS", ["Pink Floyd's lead", "fits inside “Eclipse.”"], "Abbey Road, The Dark Side of the Moon, and the repeated lines."),
        "statistical-learning": ("STATISTICS · MACHINE LEARNING", ["More data, when the", "petals are missing."], "Before you ask for more data, find out which error you have."),
        "inference-hardware": ("AI ENGINEERING · HARDWARE", ["When AI writes, memory", "is usually the limit."], "CPU, GPU, TPU, or edge, and what each one runs out of."),
        "beatles-detectable": ("MUSIC · LYRICS · EMBEDDINGS", ["Do the Beatles' four", "eras show? Barely."], "Four Beatles albums in embedding space, 1965–1969."),
        "mlops-part-1": ("ANATOMY OF AN MLOPS PIPELINE · PART 1", ["One algorithm won,", "another got registered."], "Two steps, two models, and an error of 20.40%."),
        "mlops-part-2": ("ANATOMY OF AN MLOPS PIPELINE · PART 2", ["The last link from price", "to data didn't match."], "Following an API response back through MLflow."),
        "mlops-part-3": ("ANATOMY OF AN MLOPS PIPELINE · PART 3", ["The same price for", "880 rooms as for 80."], "Same model, five times the error, and the test that would have caught it."),
        "mlflow-projects": ("MLOPS · MLFLOW", ["An artifact is a contract", "between two steps."], "Code contracts with argparse and MLflow Projects."),
        "edge-computing": ("EDGE AI · HARDWARE", ["Similar watts,", "different jobs."], "Raspberry Pi 5 or Jetson Nano, and what each one is for."),
        "mlflow-genai": ("LLMOPS · MLFLOW", ["A judge that says yes", "to everything."], "Tracing, evaluation, and versioning for generative AI."),
        "mlops-raspberry-pi": ("EDGE AI · MLOPS", ["A Raspberry Pi 5", "behind the iPad."], "VS Code, MLflow, and Docker."),
        "mlops-guide": ("MLOPS · GUIDES", ["Where to start", "with MLOps."], "A reading order, if you're coming from a notebook."),
        "raspberry-pi-server": ("EDGE AI · LOCAL LLMS", ["What fits on a 16 GB", "Raspberry Pi 5."], "Language models, and how to time them."),
        "tensorflow-pytorch": ("MACHINE LEARNING · FRAMEWORKS", ["The TensorFlow I met", "in Géron's book."], "How it lost ground to PyTorch, 2020 to 2025."),
    }
    for name, (label, lines, subtitle) in cards.items():
        image = Image.new("RGB", (1200, 630), "#f6f4ee")
        draw = ImageDraw.Draw(image)
        draw.rectangle((0, 0, 12, 630), fill="#2465a4")
        draw.text((66, 47), "CARLOS DANIEL JIMÉNEZ", fill="#242424", font=font(24))
        draw.line((66, 99, 1134, 99), fill="#cdd0cc", width=2)
        draw.text((66, 145), label, fill="#2465a4", font=font(22))
        for i, line in enumerate(lines):
            assert draw.textbbox((0, 0), line, font=font(72, True))[2] < 1050
            draw.text((62, 207 + i * 91), line, fill="#202d37", font=font(72, True))
        draw.text((66, 440), subtitle, fill="#525c64", font=font(25))
        draw.line((66, 528, 1134, 528), fill="#cdd0cc", width=2)
        draw.text((66, 559), "carlosdanieljimenez.com", fill="#2465a4", font=font(22))
        draw.text((891, 559), "Essays & experiments", fill="#525c64", font=font(20))
        image.save(DEST / f"{name}.png", optimize=True)
    print(f"Generated {len(cards)} sharing cards in {DEST}")


if __name__ == "__main__":
    main()
