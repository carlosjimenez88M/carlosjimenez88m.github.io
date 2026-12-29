"""Access to the full-lyrics corpus, which lives only in data/local/ (ignored by git)."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

LOCAL = Path(__file__).resolve().parent / "data" / "local"


def load_with_lyrics(name: str) -> pd.DataFrame:
    path = LOCAL / f"{name}.parquet"
    if not path.exists():
        raise SystemExit(
            f"Missing {path}. Song lyrics are not distributed with this repository: "
            "run collect_lyrics.py (needs GENIUS_API_TOKEN) or supply the file locally."
        )
    return pd.read_parquet(path)
