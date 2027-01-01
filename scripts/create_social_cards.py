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
        "probability-engine": ("MUSIC · MEANING · AI", ["Music, meaning,", "and reliable AI."], "Research and engineering by Carlos Daniel Jiménez"),
        "mlops-drift-check": ("MLOPS · MONITORING", ["A drift check that", "never sees production."], "It compares the dataset with itself. The requests never get saved."),
        "memory-is-not-context": ("AGENT MEMORY · EVALUATION", ["Memory is not", "context."], "Follow the evidence. Account for the whole trajectory."),
        "carlos-daniel-jimenez": ("AI ENGINEERING · MUSIC · TALKS", ["I test AI with songs", "and with my own code."], "To find where it loses the thread."),
        "album-memory": ("MUSIC · AGENT MEMORY", ["What should an", "agent remember?"], "An experiment across four album narratives."),
        "prompts-release-artifacts": ("AI ENGINEERING · EVALUATION", ["Prompts are", "release artifacts."], "From an observed failure to a controlled change."),
        "what-happens-if-you-intervene": ("STATISTICS · CAUSAL INFERENCE", ["Predicting well doesn't", "say what to change."], "200 markets, two regressions, and the question neither one answers."),
        "aquamosh": ("MUSIC · MULTILINGUAL RETRIEVAL", ["When lyrics", "change language."], "An exploratory embedding study of Aquamosh."),
        "mana-tell-ask": ("MUSIC · LYRICS · EMBEDDINGS", ["In Maná's songs,", "the past recedes."], "94 songs, verb by verb, and what embeddings miss."),
        "qotsa-loop-to-arc": ("MUSIC · LYRICS · EMBEDDINGS", ["When the refrain", "drops out."], "25 years of Queens of the Stone Age, in 88 lyrics."),
        "two-opposite-queries": ("EMBEDDINGS · RERANKERS · EVALUATION", ["Two opposite queries,", "one answer."], "210 pairs of sentences with the same words, and a test for your own model."),
        "four-tests-retriever": ("RAG · RETRIEVAL · EVALUATION", ["Four tests before you", "trust a retriever."], "Checks an average relevance score is not built to show."),
        "literary-mapping": ("LITERATURE · EMBEDDINGS", ["A map that tells you", "where to read."], "Christmas novels in embedding space: books, not themes."),
        "threshold-sets-number": ("MUSIC · EMBEDDINGS", ["The threshold", "sets the number."], "The Beatles, Pink Floyd, and two embedding models."),
        "statistical-learning": ("STATISTICS · MACHINE LEARNING", ["What a model's error", "is made of."], "Bias, variance, and the art of estimation, with Python."),
        "inference-hardware": ("AI ENGINEERING · HARDWARE", ["Choosing hardware", "for AI inference."], "CPU, GPU, TPU, or edge."),
        "beatles-detectable": ("MUSIC · LYRICS · EMBEDDINGS", ["Detectable,", "not separable."], "Four Beatles albums in embedding space, 1965–1969."),
        "mlops-part-1": ("ANATOMY OF AN MLOPS PIPELINE · PART 1", ["Pipeline and", "orchestration."], "Seven steps, and what each one leaves in writing."),
        "mlops-part-2": ("ANATOMY OF AN MLOPS PIPELINE · PART 2", ["From a price", "back to its data."], "Following an API response back through MLflow."),
        "mlops-part-3": ("ANATOMY OF AN MLOPS PIPELINE · PART 3", ["Same model, five", "times the error."], "Training/serving skew, and the test that would have caught it."),
        "mlflow-projects": ("MLOPS · MLFLOW", ["Artifacts and", "pipelines."], "An introduction to MLflow Projects."),
        "edge-computing": ("EDGE AI · HARDWARE", ["Raspberry Pi 5", "or Jetson Nano?"], "A brief introduction to edge computing and edge ML."),
        "mlflow-genai": ("LLMOPS · MLFLOW", ["MLflow for generative", "AI systems."], "Tracing, evaluation, and versioning: an earlier overview."),
        "mlops-raspberry-pi": ("EDGE AI · MLOPS", ["MLOps on a", "Raspberry Pi 5."], "MLflow, Docker, and VS Code from an iPad."),
        "mlops-guide": ("MLOPS · GUIDES", ["MLOps guides:", "where to start."], "Pipelines, MLflow, and Raspberry Pi."),
        "raspberry-pi-server": ("EDGE AI · LOCAL LLMS", ["A Raspberry Pi 5", "as a home server."], "16 GB for MLOps and local language models."),
        "tensorflow-pytorch": ("MACHINE LEARNING · FRAMEWORKS", ["Why TensorFlow lost", "ground to PyTorch."], "Two frameworks, 2020 to 2025."),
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
