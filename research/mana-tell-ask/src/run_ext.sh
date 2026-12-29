#!/bin/zsh
# uso: run_ext.sh <carpeta con lyrics.json>
cd "${0:A:h:h}"; export OMP_NUM_THREADS=4 HF_HOME=$PWD/hf; d=$1
nice -n 10 .venv-ud/bin/python -c "
import sys; sys.path.insert(0,'src'); import ud, corpus as C; ud.run(C.load('$d/lyrics.json'), '$d/ud.json')"
source .venv/bin/activate
nice -n 5 python src/embed.py $d/lyrics.json $d
nice -n 5 python src/coder2.py $d $d/lyrics.json
echo LISTO
