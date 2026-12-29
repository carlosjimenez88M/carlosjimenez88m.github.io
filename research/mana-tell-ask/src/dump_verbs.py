"""Lista de infinitivos del lematizador de spaCy (es_dep_news_trf) -> private/infinitivos.json, que lee features.py. No lee las letras.
Uso: .venv-ud/bin/python src/dump_verbs.py"""
import json, os
import spacy

indice = spacy.load('es_dep_news_trf').get_pipe('lemmatizer').lookups.get_table('lemma_index')
V = sorted(set(indice['verb']))
os.makedirs('private', exist_ok=True)
json.dump(V, open('private/infinitivos.json', 'w'), ensure_ascii=False)
print(len(V), 'infinitivos')
