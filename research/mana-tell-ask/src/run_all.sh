#!/bin/zsh
# Los análisis, en orden y con los argumentos del estudio. Sobrescribe out/, data/ y las figuras; después, `git diff --stat` dice qué salió distinto.
# Necesita los pasos 1 a 3 del README. No corre los tres scripts del audio (acople_control.py, acople_umbral.py y voz_giro.py): sus resultados son los publicados.
set -e
cd "${0:A:h:h}"; source .venv/bin/activate; export OMP_NUM_THREADS=4 HF_HOME=$PWD/hf

# Temas y predicciones
python src/temas.py
c() { python src/confirm.py private/$1 private/$1/lyrics.json out/temas_$2.json out/$3.json }
c ext ext confirmacion; c m94 94 total94; c alt 94 total94_alt
python src/confirm2.py out/confirmacion2.json private/ext
python src/confirm2.py out/confirmacion2_sin_cover.json private/ext cam-10

# Contar y pedir
python src/tiempos.py out/tiempos_alt.json out/total94_alt_canciones.csv private/alt
python src/contraste.py out/contraste.json
python src/tempranos.py out/tempranas.json private/tem
python src/eje_giro.py medir out/eje_giro.json
python src/eje_giro2.py out/eje_giro2.json
python src/remate.py verbo
python src/remate.py deriva
python src/ordenes.py out/ordenes.json
python src/partes.py out/partes.json
python src/peticion.py out/peticion.json

# Finales, canciones sociales, «nosotros» y lluvia
python src/final.py mana out/final_mana.json
python src/final.py rock out/final_rock.json
python src/social.py out/social.json
python src/nosotros.py medir out/nosotros.json
python src/nosotros2.py out/nosotros2.json
python src/lluvia.py out/lluvia.json

# Biografías, cartas y discursos
python src/vecinos.py medir out/vecinos.json
python src/vecinos2.py medir out/vecinos2.json
python src/ocupa.py out/ocupa.json
python src/cartas_autor.py out/cartas_autor.json
python src/nota_largo.py out/nota_largo.json
python src/secciones.py out/secciones.json

# Las cuentas de la corrección: discos de 2011 y 2015, p a dos colas, conteos por azar, relectura de los verbos
python src/revision.py out/revision.json

# Redes
python src/redes_pruebas.py out/redes_pruebas_94.json private/base private/ext
python src/export_net.py net_94 base ext
Rscript src/redes.R private/net_94 out/redes_94
Rscript src/redes_post.R private/base/tidy_lemmas.csv private/net_94 out/redes_94_canciones_nodos.csv out/redes_post.json
python src/check_exceso.py
python src/alcance.py out/alcance.json

# Tablas, figuras y comprobación de las cifras del artículo
python src/tabla.py private/tabla
python src/export_public.py data private/tabla/canciones.csv
python src/comprobaciones.py data/songs.csv out/comprobaciones.json
python figures.py
python src/cifras.py
python src/candados.py
