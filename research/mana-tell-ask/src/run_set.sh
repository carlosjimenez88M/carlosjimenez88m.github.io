#!/bin/zsh
# Morfología y embeddings de uno o más conjuntos. Uso: run_set.sh [--lector] <carpeta> [<carpeta> ...]      --lector añade el segundo codificador
cd "${0:A:h:h}"
export OMP_NUM_THREADS=4 HF_HOME=$PWD/hf
lector=0; [[ $1 == --lector ]] && { lector=1; shift }
for d in "$@"; do
  nice -n 10 .venv-ud/bin/python -c "
import sys; sys.path.insert(0,'src'); import tags, ud, corpus as C
ud.run(C.load('$d/lyrics.json'), '$d/ud.json')"
  nice -n 5 .venv/bin/python -c "
import sys; sys.path.insert(0,'src'); import tags, embed as M, corpus as C
T = M.texts_of(C.load('$d/lyrics.json')); print(len(T), 'textos')
for n in M.MODELS: M.encode(T, n, '$d')"
  [[ $lector == 1 ]] && HF_HUB_OFFLINE=1 nice -n 5 .venv/bin/python -c "
import sys, json; sys.path.insert(0,'src'); import tags, coder2 as K, corpus as C
K.run(C.load('$d/lyrics.json'), json.load(open('$d/ud.json')), '$d/coder2.json')"
  echo "LISTO $d"
done
