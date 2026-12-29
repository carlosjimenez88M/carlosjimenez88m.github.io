"""Texto de las letras: vive solo en local (ignorado por git), nunca en el repo público."""
from pathlib import Path

import pandas as pd

CORPUS = Path("outputs/exports/corpus_lines.parquet")


def load_corpus() -> pd.DataFrame:
    if not CORPUS.exists():
        raise SystemExit(
            f"Falta {CORPUS}. Las letras no se distribuyen con este repositorio: "
            "genera el archivo con aquamosh_analysis.ipynb (requiere el token de Genius) "
            "o cópialo en local, y ejecuta el script desde tidytuesday/aquamosh-analysis/."
        )
    return pd.read_parquet(CORPUS)


def load_line_texts(lines: pd.DataFrame) -> list[str]:
    """Texto de cada fila de `lines`, en el mismo orden."""
    keys = ["track_num", "line_num"]
    merged = lines[keys].merge(load_corpus()[keys + ["line_text"]], on=keys,
                               how="left", validate="one_to_one")
    if merged["line_text"].isna().any():
        raise SystemExit(f"{CORPUS} no coincide con corpus_lines_v2.parquet: faltan líneas.")
    return merged["line_text"].astype(str).tolist()
