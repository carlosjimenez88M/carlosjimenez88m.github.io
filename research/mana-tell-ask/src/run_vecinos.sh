#!/bin/zsh
# Morfología de los textos en prosa (vecinos.py medir calcula los embeddings de cada frase). Uso: run_vecinos.sh <carpeta> [...]
cd "${0:A:h:h}"
export OMP_NUM_THREADS=4 HF_HOME=$PWD/hf
for d in "$@"; do
  nice -n 5 .venv-ud/bin/python -c "
import sys; sys.path.insert(0,'src'); import tags, ud, corpus as C
C.PRE.update({'Biografía': 'bio', 'Carta': 'car', 'Discurso': 'dis', 'Artículo': 'art'}); ud.run(C.load('$d/lyrics.json'), '$d/ud.json')"
done
