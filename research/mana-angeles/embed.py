"""OpenAI embeddings for unique stanzas (cached privately) and pre-registered anchor axes."""
import json, os
from pathlib import Path
import numpy as np
from dotenv import load_dotenv
from openai import OpenAI
ROOT = Path(__file__).resolve().parents[2]; CACHE = ROOT / '.research-cache/mana-angeles'
load_dotenv(ROOT / '.env'); client = OpenAI()
MODEL = 'text-embedding-3-large'
rows = [r for r in json.loads((CACHE / 'stanzas.json').read_text()) if r['repeat_of'] is None]
# Anchors written before looking at axis scores; deliberately not lyric paraphrases.
ANCHORS = {
  'naturaleza': ['el aire, el agua, los ríos y el mar', 'la tierra, los bosques y los animales', 'la naturaleza herida por la contaminación'],
  'deseo':      ['el deseo físico entre dos amantes', 'besos, caricias y piel', 'la pasión de un romance'],
  'perdida':    ['la ausencia de alguien que se fue', 'lo que falta y ya no vuelve', 'vivir sin lo que necesitas'],
  'sociedad':   ['la gente, la ciudad y la crítica social', 'el mundo que construimos y destruimos', 'la responsabilidad colectiva'],
}
def emb(texts):
    out = []
    for i in range(0, len(texts), 64):
        out += [d.embedding for d in client.embeddings.create(model=MODEL, input=texts[i:i+64]).data]
    return np.array(out, dtype=np.float32)
E = emb([r['text'] for r in rows])
A = {k: emb(v).mean(0) for k, v in ANCHORS.items()}
np.save(CACHE / 'stanza_emb.npy', E)
json.dump([{k: r[k] for k in ('album', 'n', 'title', 'stanza', 'start')} for r in rows], open(CACHE / 'stanza_emb_index.json', 'w'), ensure_ascii=False)
np.save(CACHE / 'anchors.npy', np.stack([A[k] for k in ANCHORS])); json.dump(list(ANCHORS), open(CACHE / 'anchors.json', 'w'))
json.dump(ANCHORS, open(Path(__file__).parent / 'anchors.json', 'w'), ensure_ascii=False, indent=1)
print(E.shape, 'anchors', list(ANCHORS))
