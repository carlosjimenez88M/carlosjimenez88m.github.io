---
translationKey: "mlops-anatomy-2"
title: "Anatomía de un Pipeline MLOps - Parte 2: Deployment e Infraestructura"
date: 2026-01-13
draft: false
tags: ["mlops", "ci-cd", "docker", "fastapi", "github-actions", "wandb", "mlflow"]
categories: ["MLOps", "Engineering"]
author: "Carlos Daniel Jiménez"
description: "Parte 2: CI/CD con GitHub Actions, comparación W&B vs MLflow, containerización con Docker y un servicio con FastAPI, incluido lo que todavía le falta para producción."
series: ["Anatomía de un Pipeline MLOps"]
readerGuide:
  summary: "Este pipeline revisa el código, registra los modelos, construye la imagen y levanta el API, y aun así el API devuelve precios equivocados con un código 200. El recorrido mira qué deja comprobar cada pieza (GitHub Actions, W&B, MLflow, Docker y FastAPI) y propone la prueba que falta."
  scope: "Un solo proyecto, el de California Housing de esta serie, con su RandomForest guardado y los archivos de la rama `cap2-end_to_end` de su repositorio a febrero de 2026 (commit `22f75b5`). El API no tiene tráfico real ni prueba de carga, y los ejemplos con Cloud Run son un punto de partida que necesita configuración propia."
---

> **Serie MLOps Completo:** [← Parte 1: Pipeline](/es/post/anatomia-pipeline-mlops-parte-1/) | **Parte 2 (actual)** | [Parte 3: Producción →](/es/post/anatomia-pipeline-mlops-parte-3/)

Los datos censales de un distrito junto a la bahía de San Francisco entran por el API de este proyecto y salen convertidos en un precio: 352.009,54 dólares. El código de la respuesta es 200 y el JSON está bien formado. El mismo modelo, con esos datos preparados como en el entrenamiento, da 405.361,77, y el valor que trae el dataset es 452.600.

Alrededor de ese número casi todo está en orden. El código pasa por un linter y por tests antes de entrenar, el modelo tiene una versión, sus métricas y el ID del sweep del que salió, la imagen de Docker arranca y el servidor dice que está sano. ¿Cuál de esas piezas tendría que haber avisado?

Un pipeline de MLOps se arma para que otra persona, o tú dentro de seis meses, pueda averiguar qué pasó sin preguntarle a quien lo escribió. El de esta serie lo consigue en varios puntos y se queda corto en otros, y casi siempre se puede señalar la línea donde deja de mirar. El código es el de la rama `cap2-end_to_end` a febrero de 2026 (commit `22f75b5`).

<a name="github-actions"></a>
## Cada cambio en el código se revisa; entrenar hay que pedirlo

Un solo workflow, `.github/workflows/mlops-complete-pipeline.yml`, cubre todo el recorrido. Las validaciones baratas corren con cada cambio en el código del pipeline. Lo caro, que es GCP, W&B y un sweep, corre cuando alguien lo pide:

```
Pull request / push                 Ejecución manual (workflow_dispatch)
        ↓                                       ↓
┌───────────────────────────────────────────────────────────────┐
│ QUALITY GATE (siempre)                                        │
│   uv sync --frozen → ruff → pytest → tests API → smoke MLflow │
└───────────────────────────────────────────────────────────────┘
                                ↓  solo si run_training_pipeline
              ┌───────────────────────────────────┐
              │ TRAIN, SWEEP AND REGISTER         │
              │   steps 01-07 en un mlflow run    │
              │   sube training-run-artifacts     │
              └───────────────────────────────────┘
                  ↓                           ↓
   ┌─────────────────────────────┐  ┌──────────────────────┐
   │ PROMOTE TO PRODUCTION       │  │ DOCKER API SMOKE     │
   │ solo si                     │  │ build, run, /health  │
   │ promote_to_production       │  │                      │
   │ límites: R² mín., MAPE máx. │  │                      │
   └─────────────────────────────┘  └──────────────────────┘
                  ↓                           ↓
              ┌───────────────────────────────────┐
              │ SUMMARY (siempre)                 │
              └───────────────────────────────────┘
```

Una versión anterior separaba cada step en su propio job, y de ella son las dos capturas de esta sección. La actual corre los siete dentro de uno solo.

![Ejecución número 10 de GitHub Actions con una versión anterior del workflow, en curso: terminaron setup, linting, tests y los steps 1 a 4, y está corriendo el step 5, selección de modelo](/mlops/img/action.png)

*Ejecución #10, capturada mientras seguía en curso, con la versión anterior de un job por step.*

Con un pull request o un push corren el quality gate y un resumen final. La ruta manual pasa primero por ese mismo gate. Si pides entrenar, también prueba Docker, y la promoción tiene su propia casilla:

```yaml
on:
  pull_request:
    branches: [main, master, cap2-end_to_end]
    paths:
      - "cap2-end_to_end/**"
      - ".github/workflows/mlops-complete-pipeline.yml"
      - ".github/workflows/mlops-model-monitoring.yml"
  push:
    branches: [main, master, cap2-end_to_end]
    paths:
      - "cap2-end_to_end/**"
      - ".github/workflows/mlops-complete-pipeline.yml"
      - ".github/workflows/mlops-model-monitoring.yml"
  workflow_dispatch:
    inputs:
      run_training_pipeline:
        description: "Run full 7-step pipeline in GCP/W&B"
        required: true
        type: boolean
        default: false
      sweep_count:
        description: "W&B Bayesian sweep runs (step 06)"
        required: true
        type: string
        default: "20"
      promote_to_production:
        description: "Promote latest Staging model to Production after registration"
        required: true
        type: boolean
        default: false
      min_r2:
        description: "Promotion guardrail: minimum r2 tag"
        required: true
        type: string
        default: "0.40"
      max_mape:
        description: "Promotion guardrail: maximum mape tag"
        required: true
        type: string
        default: "30.0"
```

GitHub pone una condición que es fácil olvidar: `workflow_dispatch` solo funciona si el archivo del workflow existe en la rama por defecto. En mi repo el archivo vive en `cap2-end_to_end` y la rama por defecto es `master`, de modo que la ruta manual necesita primero que el archivo esté ahí. Al segundo workflow, `mlops-model-monitoring.yml`, que revisa el data drift cada lunes, le pasa lo mismo.

```yaml
env:
  WORKING_DIR: "cap2-end_to_end"
  PYTHON_VERSION: "3.12"
  WANDB_PROJECT: "housing-mlops-gcp"

concurrency:
  group: mlops-${{ github.workflow }}-${{ github.ref }}
  cancel-in-progress: true
```

La versión de Python se cambia aquí y vale para todo el archivo. El directorio de trabajo, casi: el job de Docker todavía lleva la ruta escrita a mano. `concurrency` cancela la ejecución en curso cuando llega otro push a la misma rama, que es lo que quieres para unas validaciones y lo que no quieres para un entrenamiento manual. Mientras corra uno, no hagas push a esa rama.

### El quality gate revisa un precio inventado

```yaml
quality-gate:
  name: Quality Gate
  runs-on: ubuntu-latest

  steps:
    # checkout, setup-python y setup-uv (con su caché activada)

    - name: Install dependencies
      working-directory: ${{ env.WORKING_DIR }}
      run: uv sync --extra dev --extra api --frozen

    - name: Ruff lint
      working-directory: ${{ env.WORKING_DIR }}
      run: uv run ruff check src tests api streamlit_app

    - name: Ruff format check
      working-directory: ${{ env.WORKING_DIR }}
      run: uv run ruff format --check src tests api streamlit_app

    - name: Run pipeline tests
      working-directory: ${{ env.WORKING_DIR }}
      run: uv run pytest tests -q

    - name: Run API tests
      working-directory: ${{ env.WORKING_DIR }}
      run: uv run --extra api pytest api/tests -q

    - name: MLflow smoke test
      working-directory: ${{ env.WORKING_DIR }}
      env:
        GCP_PROJECT_ID: "ci-project"
        GCS_BUCKET_NAME: "ci-bucket"
        WANDB_API_KEY: "ci-key"
        WANDB_PROJECT: "ci-project"
      run: |
        uv run mlflow run . --env-manager local -P hydra_overrides="main.execute_steps=[]"
```

`uv sync --frozen` instala exactamente lo que dice `uv.lock` y se niega a cambiarlo. Ningún comando lleva `|| true`, así que un error de lint o un test que falla tumba el job, y como todos los demás dependen de él, nada se entrena encima de código roto. El smoke test de MLflow arranca el orquestador con una lista vacía de steps y credenciales falsas: comprueba que la configuración carga y que el entry point funciona, sin tocar GCP.

Con eso, quien revisa un pull request sabe que el código está limpio, que los tests pasan y que el pipeline arranca. También sabe que el API devolvió un precio, y ese precio es inventado. El test del API envía justo el distrito con el que empieza este post, con sus 880 habitaciones, a un modelo simulado que contesta 250.000 dólares para cualquier distrito. El preprocesamiento real nunca corre, y el test solo pide que la respuesta tenga la forma correcta y que el precio sea mayor que cero.

El check tampoco obliga a nadie por sí solo. En rojo bloquea el merge únicamente si la rama tiene una regla de protección que lo exija, y eso se configura en el repositorio, fuera del YAML. Y hay que arreglar una cosa antes de que todo esto funcione: el `.gitignore` del repo tiene una regla `models/` que también excluye `api/app/models/schemas.py`. Sin ese archivo el API no se puede importar y sus tests se quedan ahí, en tu máquina y en CI, que parte del mismo clon. El contenido está [más abajo](#api-architecture).

### Entrenar desde CI empieza con el registry vacío

```yaml
train-register:
  name: Train, Sweep and Register
  needs: quality-gate
  if: github.event_name == 'workflow_dispatch' && inputs.run_training_pipeline
  runs-on: ubuntu-latest

  steps:
    # checkout, setup-python, setup-uv y uv sync --frozen

    - name: Authenticate to Google Cloud
      uses: google-github-actions/auth@v3
      with:
        credentials_json: ${{ secrets.GCP_SA_KEY }}

    - name: Run full pipeline with MLflow
      working-directory: ${{ env.WORKING_DIR }}
      env:
        GCP_PROJECT_ID: ${{ secrets.GCP_PROJECT_ID }}
        GCS_BUCKET_NAME: ${{ secrets.GCS_BUCKET_NAME }}
        WANDB_API_KEY: ${{ secrets.WANDB_API_KEY }}
        WANDB_ENTITY: ${{ secrets.WANDB_ENTITY }}
        WANDB_PROJECT: ${{ env.WANDB_PROJECT }}
        WANDB_CONSOLE: wrap
        WANDB__SERVICE_WAIT: "300"
      run: |
        uv run mlflow run . --env-manager local -P hydra_overrides="sweep.sweep_count=${{ inputs.sweep_count }}"

    - name: Validate registration outputs
      working-directory: ${{ env.WORKING_DIR }}
      run: |
        test -f src/model/06_sweep/best_params.yaml
        test -f configs/model_config.yaml
        test -f models/trained/housing_price_model.pkl

    - name: Upload pipeline artifacts
      uses: actions/upload-artifact@v6
      with:
        name: training-run-artifacts
        path: |
          ${{ env.WORKING_DIR }}/mlruns
          ${{ env.WORKING_DIR }}/mlflow.db
          ${{ env.WORKING_DIR }}/models/trained
          ${{ env.WORKING_DIR }}/configs/model_config.yaml
          ${{ env.WORKING_DIR }}/src/model/06_sweep/best_params.yaml
          ${{ env.WORKING_DIR }}/artifacts
        if-no-files-found: error
        retention-days: 30
```

El `if` pide dos cosas, el disparo manual y la casilla marcada, para que un push no lance un sweep por accidente. `sweep_count` pasa del formulario a Hydra: un número pequeño para comprobar que todo conecta, uno mayor para buscar en serio. Al terminar, tres líneas `test -f` buscan los archivos que el sweep y el registro tenían que dejar.

Dos no prueban nada, porque esos YAML ya están en el repo. La tercera busca el pickle en `models/trained/`, y el step 07 lo escribe dentro de su propia carpeta, en `src/model/07_registration/models/trained/`. Según el código, aunque el gate pase, en un checkout limpio el job se detiene ahí, y la promoción y Docker no llegan a empezar. El paso que falta ya se conocía: `README_FINAL.md` te pide copiar el pickle de una carpeta a la otra con `cp`, en una línea que lee una persona y el workflow no.

`GCP_SA_KEY` es una clave de service account de larga duración, guardada en los secretos de Actions. GitHub la oculta en los logs, pero si la imprimes ya transformada se puede colar, así que cuidado con `cat` y `echo`. La misma action `auth` admite Workload Identity Federation, que evita guardar una clave, y el workflow ya pide el permiso que necesita ese método, `id-token: write`.

A este job le falta una variable. Como no define `MLFLOW_TRACKING_URI`, MLflow escribe en un archivo SQLite dentro del runner. Cada ejecución encuentra un registry vacío y vuelve a numerar desde 1. Para conservar una sola historia hay que apuntar esa variable a un [tracking server](#docker-mlflow).

![Ejecución número 13 de GitHub Actions con la misma versión anterior, en curso: los siete steps del pipeline terminaron y está corriendo el job Docker Build and Test](/mlops/img/action2.png)

*Ejecución #13, también en curso y también con la versión anterior: los siete steps terminados y el job de Docker todavía corriendo.*

### Los límites por defecto dejan pasar un modelo mediocre

```yaml
promote-to-production:
  name: Promote Model to Production
  needs: train-register
  if: github.event_name == 'workflow_dispatch' && inputs.run_training_pipeline && inputs.promote_to_production
  runs-on: ubuntu-latest
  environment:
    name: production

  steps:
    # checkout, Python, uv, dependencias y descarga de artifacts

    - name: Promote model version with guardrails
      working-directory: ${{ env.WORKING_DIR }}
      env:
        MLFLOW_TRACKING_URI: sqlite:///${{ github.workspace }}/cap2-end_to_end/mlflow.db
      run: |
        uv run python scripts/promote_model.py \
          --model-name "${{ needs.train-register.outputs.model_name }}" \
          --from-stage Staging \
          --to-stage Production \
          --min-r2 "${{ inputs.min_r2 }}" \
          --max-mape "${{ inputs.max_mape }}" \
          --archive-existing-production \
          --report-path artifacts/promotion/promotion_report.json
```

El script busca la versión que tiene el alias `staging`, lee sus tags `r2` y `mape` y los compara con los dos límites. Si ambos pasan, mueve a ella el alias `production`. Si uno falla, escribe el motivo y termina con código 1, lo que hace fallar el job. En una prueba contra un registry local, donde la versión 3 tenía las métricas del RandomForest de esta serie, la promocionó con los límites por defecto. Con `--max-mape 15.0` la rechazó y dejó este reporte:

```json
{
  "promoted": false,
  "model_name": "housing_price_model",
  "from_stage": "Staging",
  "to_stage": "Production",
  "candidate_version": "3",
  "reason": "mape guardrail failed (20.4000 > 15.0000)",
  "r2": 0.7834,
  "mape": 20.4,
  "promoted_at": "2026-12-29T17:32:47.118493+00:00"
}
```

Ese archivo le contesta a quien pregunte mañana por qué no se promocionó el modelo: la versión, los números, el límite y la hora. En CI se pierde. El mismo código 1 que hace fallar el job se salta el paso siguiente, el que sube el reporte, porque no lleva `if: always()`.

Los límites, además, son laxos. Un R² mínimo de 0,40 y un MAPE máximo de 30 % frenan un modelo roto y dejan pasar uno mediocre; sácalos del modelo que ya tienes en producción. Si quieres que también lo apruebe una persona, agrega revisores obligatorios al environment `production` en GitHub, porque sin ellos el job simplemente corre.

Los dos tags los calcula el step 07 sobre el conjunto de test, con los datos preparados como en el entrenamiento. El script no le pregunta nada al API.

### El job de Docker acepta un API sin modelo

```yaml
docker-api-smoke:
  name: Docker API Smoke Test
  needs: train-register
  if: github.event_name == 'workflow_dispatch' && inputs.run_training_pipeline
  runs-on: ubuntu-latest

  steps:
    # checkout, descarga de artifacts y setup de Buildx

    - name: Build API image
      uses: docker/build-push-action@v6
      with:
        context: ./cap2-end_to_end/api
        push: false
        load: true
        tags: housing-mlops-api:test

    - name: Run API container and health check
      run: |
        docker run -d --name housing-api-test \
          -p 8080:8080 \
          -v "${PWD}/cap2-end_to_end/models/trained:/app/models/trained" \
          -e LOCAL_MODEL_PATH="/app/models/trained/housing_price_model.pkl" \
          housing-mlops-api:test

        for _ in $(seq 1 30); do
          if curl -fsS http://localhost:8080/health > /tmp/health.json; then
            break
          fi
          sleep 2
        done

        # después lee /tmp/health.json, imprime los logs y elimina el container
```

Agregas una librería al API, actualizas `pyproject.toml`, pruebas en local y funciona. La imagen instala desde `requirements.txt`, que olvidaste tocar, así que se construye sin la librería y el servidor se cae al importarla. Con este job te enteras aquí y no en producción. `load: true` hace falta porque Buildx construye en su propio contenedor, y sin esa línea `docker run` no encuentra `housing-mlops-api:test`. El `-p 8080:8080` tiene que apuntar al puerto en el que escucha el API, o el `curl` nunca recibe respuesta.

El final del job, resumido en el fragmento, acepta `healthy` o `degraded` como estado, y `/health` devuelve `degraded` cuando no hay modelo cargado. El verde dice entonces que la imagen se construye y que el servidor contesta. Para que diga algo del modelo hay que exigir `healthy` o mandarle una predicción de verdad.

Para llegar hasta aquí, la ruta manual necesita `schemas.py` en Git y el pickle donde CI lo busca. Después le faltan otros dos arreglos. `upload-artifact` toma como raíz la carpeta común de todas las rutas, aquí `cap2-end_to_end`, y la quita de los nombres. Los jobs de promoción y de Docker descargan en `path: .`, y los archivos terminan fuera de la carpeta donde los buscan; con `path: ${{ env.WORKING_DIR }}` vuelven a su lugar. Y el job de Docker llama a `uv run` sin haber instalado `uv`: agrégale el paso de setup o usa `python3` directamente.

```yaml
summary:
  name: Summary
  runs-on: ubuntu-latest
  if: always()
  needs:
    - quality-gate
    - train-register
    - promote-to-production
    - docker-api-smoke

  steps:
    - name: Publish run summary
      run: |
        echo "## MLOps CI/CD Summary" >> "$GITHUB_STEP_SUMMARY"
        echo "" >> "$GITHUB_STEP_SUMMARY"
        echo "| Job | Status |" >> "$GITHUB_STEP_SUMMARY"
        echo "|---|---|" >> "$GITHUB_STEP_SUMMARY"
        echo "| quality-gate | ${{ needs.quality-gate.result }} |" >> "$GITHUB_STEP_SUMMARY"
        echo "| train-register | ${{ needs.train-register.result }} |" >> "$GITHUB_STEP_SUMMARY"
        echo "| promote-to-production | ${{ needs.promote-to-production.result }} |" >> "$GITHUB_STEP_SUMMARY"
        echo "| docker-api-smoke | ${{ needs.docker-api-smoke.result }} |" >> "$GITHUB_STEP_SUMMARY"
```

El resumen corre siempre, incluso cuando algo falló. Un segundo paso, «Enforce final status», marca la ejecución como fallida si falló el gate, o si un job que pediste no terminó bien. En un push normal los demás jobs aparecen como `skipped`, y está bien. Ninguno despliega: la imagen se construye con `push: false` y nada la publica en Cloud Run. Para volver atrás tampoco sirve un `git revert`: se [mueve un alias](#wandb-vs-mlflow) y se reinicia el API.

### El workflow también corre código ajeno

| Action | Versión | Propósito |
|--------|---------|-----------|
| `actions/checkout` | `@v6` | Clonar el repositorio |
| `actions/setup-python` | `@v6` | Instalar Python |
| `astral-sh/setup-uv` | `@v7` | Instalar uv y cachear sus descargas |
| `actions/upload-artifact` | `@v6` | Subir artifacts de un job |
| `actions/download-artifact` | `@v7` | Descargarlos en otro job |
| `google-github-actions/auth` | `@v3` | Autenticación en GCP |
| `docker/setup-buildx-action` | `@v3` | Configurar Docker Buildx |
| `docker/build-push-action` | `@v6` | Construir la imagen del API |

Cada fila es código de otros, y la columna de la versión dice cuánto confías en ellos. Con una rama (`@main`) recibes siempre lo último, incluido el cambio incompatible que te rompe el pipeline a las 3 de la mañana. Con una versión mayor (`@v6`) te llegan las correcciones y los cambios incompatibles esperan a la siguiente, aunque el tag se puede mover. Con el SHA completo de un commit el código no cambia sin que lo sepas, y es lo que recomienda la guía de seguridad de GitHub, a cambio de actualizar a mano o con Dependabot. Este pipeline usa versiones mayores, un equilibrio razonable aquí. Para un workflow con credenciales de producción es más seguro el SHA.

Una versión mayor nueva de `auth` puede dejarte sin acceso a la nube, y una de las de artifacts puede cambiar cómo quedan los archivos, de modo que lee las notas y prueba en una rama:

```bash
# Crear la rama
git checkout -b chore/update-actions

# Editar .github/workflows/mlops-complete-pipeline.yml
# y subir una action a la vez

# Push, abrir un pull request y mirar el quality gate
git push origin chore/update-actions
```

El gate solo usa tres de estas actions. Las demás se prueban con una ejecución manual desde la rama.

### A los treinta días no queda con qué reconstruir el modelo

Un modelo desplegado hace ocho meses empieza a comportarse raro. ¿Puedes recrearlo? Solo con este workflow, no. GitHub borra los artifacts a los 30 días, y con ellos se van el registry en SQLite y el archivo del modelo. Para poder hacerlo hay que guardar cuatro cosas en un lugar que dure más que el runner:

1. El commit, que recupera el código, `config.yaml` y `uv.lock`.
2. Los hiperparámetros y la semilla, en un registry con su propio tracking server.
3. Los archivos Parquet exactos con los que se entrenó, por ejemplo con Object Versioning en el bucket.
4. El ID del sweep, `f73ao31m` en nuestro caso, para ver qué más se probó.

Con las cuatro puedes reentrenar y comparar las métricas nuevas con las viejas. Sin la tercera, entrenas la misma receta con otros datos.

<a name="mlops-value-proposition"></a>
## El registro dice qué modelo es, no por qué se eligió

«¿Por qué debería invertir tiempo en todo esto cuando puedo entrenar un modelo en un notebook en 30 minutos?» Es la pregunta que todo MLOps engineer ha escuchado, y para un modelo que entrenas una vez, el notebook puede bastar. El problema empieza cuando hay que volver a entrenarlo, tú u otra persona, y lo único que quedó es el notebook.

### En el notebook, un logaritmo de más no deja rastro

```python
# notebook.ipynb

# Cell 1
import numpy as np
import pandas as pd
df = pd.read_csv('housing.csv')

# Cell 2
df['median_income'] = np.log(df['median_income'])

# Cell 3
from sklearn.ensemble import RandomForestRegressor
model = RandomForestRegressor(n_estimators=100)
model.fit(X_train, y_train)

# Cell 4
import pickle
pickle.dump(model, open('model.pkl', 'wb'))

# Cell 5
# Espera, ¿transformé la columna correcta?
# Vuelvo a correr la celda 2... oh no, la corrí dos veces
# Ahora es el logaritmo de un logaritmo, y nada falló
```

Mira la última celda. Alguien ejecutó dos veces la segunda, la columna quedó convertida en el logaritmo de un logaritmo y nada falló. Quien reciba ese `model.pkl` no tiene cómo saberlo. El step 07 de este pipeline hace el mismo trabajo dejando constancia:

```python
# src/model/07_registration/main.py (simplificado)

# Datos desde GCS (single source of truth)
train_df = repository.download_dataframe(config.gcs_train_path)
test_df = repository.download_dataframe(config.gcs_test_path)
x_train, y_train = prepare_data(train_df, config.target_column)
x_test, y_test = prepare_data(test_df, config.target_column)

# Hiperparámetros del archivo del sweep, no escritos a mano
best_params = load_best_params(config.best_params_path)

with mlflow.start_run(run_name="model_registration"):
    model = train_final_model(
        x_train=x_train,
        y_train=y_train,
        params=best_params.hyperparameters,
        model_type=best_params.model_type,
    )
    metrics = evaluate_model(model=model, x_test=x_test, y_test=y_test)

    # Todo lo necesario para auditarlo después
    mlflow.log_params(best_params.hyperparameters)
    mlflow.log_metrics(metrics)
    mlflow.log_param("sweep_id", best_params.sweep_id)
    mlflow.sklearn.log_model(model, "model")
```

Los datos salen de una ruta conocida y los hiperparámetros, del archivo que escribió el sweep. Junto al modelo quedan los parámetros, las métricas y el `sweep_id`. Como es un archivo de Python, se puede probar y sus cambios se leen en un `git diff`. Y cuando algo falla, buscas en la carpeta de ese step, sin leer las 300 líneas de un notebook para encontrar las 20 que importan:

```bash
# Bug está en preprocessing → solo editas src/data/02_preprocessing_and_imputation/
# Lo compruebas → pytest tests/
# Fixeas → reejecutas solo steps 02-07, no 01
```

### Cada step deja un archivo que otro puede abrir

```
models/
├── model_v1.pkl
├── model_v2.pkl
├── model_final.pkl
├── model_final_FINAL.pkl
├── model_final_REAL.pkl
├── model_production_2024_01_15.pkl  # ¿Este es el de producción?
└── model_old_backup.pkl  # ¿Puedo borrarlo?
```

¿Con qué hiperparámetros se entrenó `model_final_REAL.pkl`? ¿Con qué datos? El nombre no lo dice. Aquí los datos y los modelos tienen una ruta fija en el bucket:

```
gs://bucket-name/
├── data/
│   ├── 01-raw/housing.parquet
│   ├── 02-processed/housing_processed.parquet
│   ├── 03-features/housing_features.parquet
│   └── 04-split/
│       ├── train/train.parquet
│       └── test/test.parquet
└── models/
    ├── 05-selection/                             # Candidato del step 05
    └── 07-registration/housing_price_model.pkl   # Modelo registrado
```

Los steps leen `01-raw/` y nunca lo editan, así que siempre se puede volver a empezar desde ahí, y todo el equipo trabaja con los mismos datos sin mandarse un CSV por Slack. La ruta fija tiene su otra cara: una ejecución nueva sobrescribe la anterior, a menos que actives Object Versioning en el bucket.

Fíjate en lo que no está en ese árbol, el imputer y el scaler ya ajustados. El pipeline guarda los datos transformados y no los objetos que los transformaron. De ese hueco sale el [precio equivocado](#api-architecture) del principio.

Partir el trabajo en steps permite además reejecutar solo lo que cambió. En un script único, un fallo en `train_model()` obliga a empezar otra vez por la descarga, que es lenta:

```python
# run_all.py (500 líneas)

def main():
    # Download data
    df = download_data()

    # Preprocess
    df = preprocess(df)

    # Feature engineering
    df = add_features(df)

    # Train model
    model = train_model(df)

    # Deploy
    deploy_model(model)
```

```bash
# Ejecutar todo
make run-pipeline

# Ejecutar solo preprocessing
make run-preprocessing

# Ejecutar desde feature engineering en adelante
python main.py 'main.execute_steps=[03_feature_engineering,04_segregation,05_model_selection]'

# Debugging: ejecutar solo el step que falló
python main.py 'main.execute_steps=[03_feature_engineering]'
```

Cada step lee de una ruta de GCS, escribe en otra y registra lo que hizo. Con ese contrato se puede probar por separado, o reemplazar sin tocar los demás:

```python
# Step 03: Feature Engineering (simplificado)
def run(config):
    # Input
    df = load_from_gcs(config.gcs_input_path)

    # Transform
    df_transformed = apply_feature_engineering(df)

    # Output
    save_to_gcs(df_transformed, config.gcs_output_path)

    # Side effects
    wandb.log({"optimized_n_clusters": 2})
```

Al final, el modelo queda en MLflow y cada intento del sweep, en W&B:

```python
# El step 07 registra tres cosas de forma explícita
mlflow.log_params(params)      # n_estimators=128, max_depth=23, ...
mlflow.log_metrics(metrics)    # mape=20.4002, r2=0.78339, ...
mlflow.sklearn.log_model(model, "model")

# Cargar la versión que tiene el alias "production"
model = mlflow.sklearn.load_model("models:/housing_price_model@production")
```

```python
# Cada run del sweep loggea sus hiperparámetros y métricas.
# Estos son los valores del run que registra esta serie:
wandb.log({
    "n_estimators": 128,
    "max_depth": 23,
    "mape": 20.4002,
    "r2": 0.78339,
    # ... el resto de las métricas y las 10 features más importantes
})

# W&B dashboard:
# - Tabla con una fila por run
# - Filtrar y ordenar por cualquier métrica
# - Parallel coordinates plot: hiperparámetros contra la métrica
# - Comparar varios runs side-by-side
```

`log_model` guarda el modelo y sus dependencias. Los hiperparámetros y las métricas están ahí porque el código los registra. Si lo olvidas, nadie lo hace por ti.

### Primero se contiene el error y después se entiende

Si un modelo en producción empieza a dar predicciones incorrectas y no hay registro, hay que averiguar qué código y qué datos se usaron, encontrar el pickle anterior, si alguien lo guardó, y copiarlo al servidor por SSH. Con el registry se puede empezar por el final: apuntas el alias `production` a la versión anterior, reinicias el API y después investigas, con los hiperparámetros, las métricas y el ID del sweep a la vista.

El proyecto no mide cuánto toma cada camino, así que no hay una cifra de horas ahorradas. Para tener la tuya, cronometra dos cosas antes y después: cuánto tardas en reproducir un modelo y cuánto en volver a la versión anterior.

### GradientBoosting salió mejor, y el repo no dice por qué quedó RandomForest

«Usé Random Forest con `n_estimators=100` porque eso es lo que hace todo el mundo.» El pipeline permite contestar mejor que eso. Para imputar `total_bedrooms` comparó mediana, media, KNN e IterativeImputer, escondiendo valores conocidos y prediciéndolos. IterativeImputer ganó con un RMSE de 48,80 habitaciones; KNN tuvo 65,48 y la mediana, 450,53. Para los clusters geográficos probó K de 2 a 20 y se quedó con 2, que tuvo el silhouette más alto (0,7562). El sweep bayesiano `f73ao31m` buscó el MAPE más bajo, y de su mejor run, `5q1840qa`, salen los hiperparámetros de este modelo: `n_estimators=128, max_depth=23, min_samples_split=9, min_samples_leaf=9, max_features=log2`.

También comparó algoritmos, en el step 05 y con el mismo split. GradientBoosting obtuvo un MAPE de 16,98 % y un R² de 0,8378. El RandomForest que sigue esta serie da 20,40 % y 0,7834. En enero, el sweep ajustó el bosque directamente, sin mirar ese resultado, y el repo no registra por qué.

En febrero eso cambió. El step 06 lee ahora al ganador del archivo que escribe el step 05, y un sweep posterior, `aadnfqki`, llevó GradientBoosting a un MAPE de 16,55 %.

Cuando alguien pregunte dentro de seis meses «¿por qué usamos este modelo?», podrás mostrarle qué se comparó y por cuánto, y los números le dirán que mire el otro. El motivo hay que escribirlo el día en que se decide. La descripción de la versión del modelo es un buen lugar.

<a name="wandb-vs-mlflow"></a>
## W&B muestra la búsqueda; MLflow dice qué modelo está en uso

W&B es el laboratorio y MLflow, la cadena de producción. En el laboratorio corren decenas de runs y casi todos se descartan, así que necesitas compararlos. En la cadena hay pocas versiones, y necesitas saber cuál tiene que cargar el API.

### El sweep deja ver lo que se probó

```python
# src/model/06_sweep/main.py (simplificado)

# En el repo esto vive en sweep_config.yaml
sweep_config = {
    "method": "bayes",
    "metric": {
        "name": "wmape",
        "goal": "minimize"
    },
    "early_terminate": {
        "type": "hyperband",
        "min_iter": 10,
        "eta": 3,
        "s": 2
    },
    "parameters": {
        "n_estimators": {"min": 50, "max": 500},
        "max_depth": {"min": 5, "max": 30},
        "min_samples_split": {"min": 2, "max": 20},
        "min_samples_leaf": {"min": 1, "max": 10},
        "max_features": {"values": ["sqrt", "log2"]}
    }
}

# Inicializar sweep
sweep_id = wandb.sweep(sweep=sweep_config, project="housing-mlops-gcp")

# Función de training que el agente de W&B llama una vez por run
def train():
    run = wandb.init()  # W&B asigna los hiperparámetros

    params = dict(wandb.config)
    model = RandomForestRegressor(**params, random_state=42)
    model.fit(X_train, y_train)

    metrics = evaluate_model(model, X_test, y_test)

    # La métrica debe llamarse igual que en sweep_config: "wmape"
    wandb.log({**params, **metrics})

    run.finish()

# config.yaml pide 60 runs
wandb.agent(sweep_id, function=train, count=60)
```

La configuración del repo minimiza `wmape`. `f73ao31m`, el sweep del modelo de esta serie, corrió antes de ese cambio y minimizó `mape`. W&B construye un modelo probabilístico con los runs previos y lo usa para elegir los próximos hiperparámetros.

La configuración también pide Hyperband, que detiene los runs que van mal en ciertos puntos de control, y aquí no hace nada. Hyperband cuenta cuántas veces un run registra la métrica, y cada uno de los nuestros la registra una sola vez, al final, cuando el bosque ya está entrenado. Le serviría a una red neuronal, que reporta avance en cada epoch.

Hay un problema más serio en ese código. El sweep elige al ganador con el conjunto de test, y las métricas que reportamos son de ese mismo conjunto, así que salen un poco optimistas. Lo correcto es elegir con cross-validation o con un split de validación y tocar el test una sola vez.

![Gráfico de coordenadas paralelas de W&B de un sweep de RandomForest: cada línea es un run que cruza los ejes max_depth, min_samples_leaf, max_features, MAE y RMSE, con color según el RMSE, de 50.000 a 74.000](/mlops/img/optimization.png)

*Un sweep de RandomForest de este proyecto en W&B. La captura no muestra el ID del sweep, así que no se puede vincular con `f73ao31m`.*

Cada línea es un run y su color es el RMSE. Casi todos los que tienen el RMSE más bajo pasan por valores pequeños de `min_samples_leaf`, de 1 a 3, y los peores por 5 o más; `max_depth` los separa mucho menos. Es una pista de dónde seguir buscando. En `f73ao31m`, que buscaba el MAPE más bajo, el ganador tenía `min_samples_leaf=9` y `max_depth=23`.

El gráfico se puede mirar mientras el sweep corre. Te vas por un café, desde el teléfono ves que los mejores runs comparten un `min_samples_leaf` bajo, detienes el sweep y lo vuelves a lanzar con un rango más estrecho. El entrenamiento no espera a la red, porque `wandb.log()` escribe en un archivo local y un proceso aparte lo sube.

El ganador queda escrito en `best_params.yaml`:

```bash
# Ejecutar el sweep
make run-sweep

# En W&B ves:
# - Una fila por run
# - Parallel coordinates plot
# - El mejor run: 5q1840qa (dry-sweep-5)
```

```yaml
sweep_id: f73ao31m  # Link a W&B
best_run_id: 5q1840qa
best_run_name: dry-sweep-5
hyperparameters:
  n_estimators: 128
  max_depth: 23
  min_samples_split: 9
  min_samples_leaf: 9
  max_features: log2
  random_state: 42
metrics:
  mape: 20.4002
  rmse: 53277.02271
  r2: 0.78339
  within_10pct: 36.2
```

El step 06 lo deja en `src/model/06_sweep/`, donde ya no está: lo sobrescribió `aadnfqki`, otra vez por la ruta fija. Este se conserva porque el repo guarda el del RandomForest en `src/model/07_registration/`.

W&B tampoco almacena el modelo que gana la selección del step 05. Registra su dirección `gs://...`, y el archivo se queda en GCS, para no pagar dos veces por guardarlo:

```python
# src/model/05_model_selection/main.py (simplificado)

# Upload modelo a GCS
model_gcs_uri = upload_model_to_gcs(model, f"models/05-selection/{model_name}_best.pkl")

# Log referencia en W&B (NO sube el pickle, solo el URI)
artifact = wandb.Artifact(
    name="best_model_selection",
    type="model",
    description=f"Best model selected: {model_name}"
)
artifact.add_reference(model_gcs_uri, name="best_model.pkl")  # Solo el URI
run.log_artifact(artifact)
```

### Volver atrás es mover un alias y reiniciar

```python
# src/model/07_registration/main.py (simplificado)

with mlflow.start_run(run_name="model_registration") as run:
    # Log params y métricas
    mlflow.log_params({
        "n_estimators": 128,
        "max_depth": 23,
        "min_samples_split": 9,
        "min_samples_leaf": 9,
        "max_features": "log2",
        "random_state": 42
    })
    mlflow.log_metrics({
        "mape": 20.4002,
        "rmse": 53277.02,
        "mae": 36119.02,
        "r2": 0.78339
    })
    mlflow.log_param("sweep_id", "f73ao31m")  # El camino de vuelta a W&B

    # Log modelo
    mlflow.sklearn.log_model(model, "model")

    client = MlflowClient()

    # Crear modelo registrado (el repo ignora el error si ya existe)
    client.create_registered_model(
        name="housing_price_model",
        description="Housing price prediction model using RandomForest"
    )

    # Crear nueva versión
    model_version = client.create_model_version(
        name="housing_price_model",
        source=f"runs:/{run.info.run_id}/model",
        run_id=run.info.run_id
    )
    # En nuestra ejecución: versión 3

    # Apuntarle el alias
    client.set_registered_model_alias(
        name="housing_price_model",
        alias="staging",
        version=model_version.version
    )
```

El step 07 registra el modelo con un número correlativo, la versión 3 en nuestra ejecución, y le pone el alias `staging`. Los tutoriales más viejos lo moverían por `None → Staging → Production → Archived`; MLflow marcó esos stages como obsoletos y los va a eliminar. Un alias es un nombre que apunta a una versión, y lo mueves cuando quieras. (La configuración del repo todavía dice `Staging` y `Production`, y el código los convierte en `staging` y `production`.) Con él cargas el modelo sin saber dónde está ni qué número tiene:

   ```
   v2  ← production   (la que carga el API)
   v3  ← staging      (validándose)
   ```

   ```python
   model = mlflow.sklearn.load_model("models:/housing_price_model@production")
   ```

Revertir es una sola llamada:

   ```python
   from mlflow import MlflowClient

   client = MlflowClient()

   # Problema: la v3 en producción tiene un bug. Volver a la v2:
   client.set_registered_model_alias("housing_price_model", "production", "2")
   ```

Después reinicia el API, que carga el modelo al arrancar y no vigila el registry. En una prueba con tres versiones en un registry local, después de mover el alias de la v3 a la v2, el modelo que ya estaba en memoria siguió respondiendo como v3, y una carga nueva respondió como v2.

El camino completo, del archivo del sweep a producción y de vuelta, tiene cuatro pasos:

```bash
# Step 07 lee best_params.yaml
python main.py 'main.execute_steps=[07_registration]'

# Step 07:
# 1. Entrena el modelo con best_params
# 2. Lo registra como versión 3 de housing_price_model
# 3. Le pone el alias "staging"
# 4. Guarda la metadata (incluyendo sweep_id)
```

```bash
# El API carga la versión con el alias "staging"
docker run -p 8080:8080 \
  -e MLFLOW_TRACKING_URI=https://mlflow.example.com \
  -e MLFLOW_MODEL_NAME=housing_price_model \
  -e MLFLOW_MODEL_STAGE=Staging \
  housing-api:latest

# Correr tests, validar métricas, revisar predicciones
```

```python
from mlflow import MlflowClient

client = MlflowClient()

candidate = client.get_model_version_by_alias("housing_price_model", "staging")
client.set_registered_model_alias("housing_price_model", "production", candidate.version)

# Reiniciar el API para que cargue la versión nueva
```

```python
# Volver a la versión anterior, y reiniciar el API
client.set_registered_model_alias("housing_price_model", "production", "2")
```

En el repo la promoción no se hace a mano: `scripts/promote_model.py` revisa antes los límites. Anota qué versión estaba en producción antes de promocionar, porque MLflow mueve el alias y no te guarda uno «anterior».

Cada versión lleva también tags y una descripción:

   ```python
   # Tags que puedes buscar, y que lee el script de promoción
   for key, value in {"algorithm": "RandomForest", "r2": "0.7834", "mape": "20.40"}.items():
       client.set_model_version_tag("housing_price_model", version, key, value)

   # Description en Markdown
   client.update_model_version(
       name="housing_price_model",
       version=version,
       description="""
   # Housing Price Prediction Model

   **Algorithm:** RandomForest
   **Metrics:** MAPE 20.40%, R² 0.7834
   """
   )
   ```

El script de promoción lee los tags. La descripción la lee una persona, y le falta el motivo: por qué este modelo y no el GradientBoosting.

### Los steps aparecen como runs separados

```python
# main.py (simplificado)

@hydra.main(config_path="conf", config_name="config", version_base="1.3")
def go(config: DictConfig) -> None:
    # MLflow lanza cada step como un proyecto

    # Step 01: Download
    mlflow.run(
        uri="src/data/01_download_data",
        entry_point="main",
        env_manager="local",
        parameters={
            "file_url": config.download_data.file_url,
            "gcs_output_path": config.download_data.gcs_output_path,
            # ...
        }
    )

    # Step 02: Preprocessing
    mlflow.run(
        uri="src/data/02_preprocessing_and_imputation",
        entry_point="main",
        env_manager="local",
        parameters={
            "gcs_input_path": config.preprocessing.gcs_input_path,
            # ...
        }
    )

    # ... Steps 03-07
```

MLflow también lanza el pipeline, y cada step queda como un run propio, con los parámetros que recibió. `main.py` no los agrupa, así que aparecen uno tras otro en la lista. Para ver la ejecución completa como un árbol, abre un run padre alrededor de las llamadas:

```python
with mlflow.start_run(run_name="end_to_end_pipeline"):
    ...  # aquí van las llamadas mlflow.run(...), que aparecen como runs hijos
```

### Casi todo lo podría hacer la otra

| Responsabilidad | Usamos | ¿Podría hacerlo la otra? |
|-----------------|--------|--------------------------|
| **Búsqueda bayesiana de hiperparámetros** | W&B Sweeps | Sí, MLflow con Optuna |
| **Dashboards mientras corre el sweep** | W&B | Sí, la UI de MLflow, si alojas el servidor |
| **Coordenadas paralelas** | W&B | Sí |
| **Model registry** | MLflow | Sí, W&B Registry |
| **Cargar el modelo en el API** | MLflow | Sí, descargando un artifact de W&B |
| **Rollback** | Aliases de MLflow | Sí, aliases de W&B |
| **Lanzar los steps del pipeline** | MLflow Projects | En parte, W&B Launch |
| **Guardar los datos** | Ninguna: GCS | — |
| **Logs de predicciones del API** | W&B | Sí |

Con W&B solo habría que cambiar cómo carga el modelo el API y lanzar los steps de otra forma. Con MLflow solo, reemplazar el sweep con Optuna o algo parecido, registrar cada prueba y alojar el tracking server si el equipo quiere verlo desde cualquier lugar. MLflow no trae el servicio alojado que reparte los hiperparámetros a cada agente, y para eso está W&B. El registry se queda en MLflow porque la misma herramienta ya lanza el pipeline y porque puedes alojarla tú.

Tener las dos cuesta dos lugares donde mirar y dos juegos de credenciales. W&B ofrece un plan gratuito y planes de pago por usuario, con límites y precios que cambian. MLflow es open source, y lo que pagas es un servidor, una base de datos, el almacenamiento y el tiempo de mantenerlos, que casi nunca aparece en la comparación. Si en tu equipo hay alguien que mantiene servidores, sale barato; si no, puede que lo barato sea el servicio alojado. Partiendo de cero, empieza con una y agrega la otra cuando la eches de menos.

<a name="docker-mlflow"></a>
## El historial vive en el contenedor y se borra con él

El proyecto tiene tres Dockerfiles: uno entrena, otro sirve las predicciones y el tercero muestra el formulario. La misma imagen corre en tu laptop, en CI y en producción. Si la reconstruyes sin fijar las versiones y la imagen base, tendrás otra distinta.

### La imagen de entrenamiento lleva compiladores por si acaso

```dockerfile
# =================================================================
# Dockerfile for MLOps Pipeline Execution
# Purpose: Run the complete training pipeline in containerized environment
# =================================================================

FROM python:3.12-slim

LABEL maintainer="danieljimenez88m@gmail.com"
LABEL description="Housing Price Prediction - MLOps Pipeline"

# Set working directory
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    gcc \
    g++ \
    git \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first for better caching
COPY pyproject.toml ./
COPY requirements.txt* ./

# Install Python dependencies
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir uv && \
    uv pip install --system -e .

# Copy application code
COPY . .

# Set environment variables
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1

# Create necessary directories
RUN mkdir -p mlruns outputs models

# Default command runs the pipeline
CMD ["python", "main.py"]
```

```dockerfile
RUN apt-get install -y gcc g++ git curl
```

`gcc` y `g++` están ahí para los paquetes que compilan código C o C++ al instalarse. Los grandes (numpy, scipy, scikit-learn) publican wheels ya compilados para Linux, así que con `python:3.12-slim` en una arquitectura común muchas veces sobran. Prueba a quitarlos. Si el build pasa, no los necesitas.

```dockerfile
# Copy requirements first for better caching
COPY pyproject.toml ./
COPY requirements.txt* ./
RUN pip install ...

# Copy application code AFTER
COPY . .
```

Las dependencias se copian antes que el código para aprovechar la caché. Mientras solo cambie tu Python, Docker reutiliza la capa de instalación, que es la lenta.

```dockerfile
RUN mkdir -p mlruns outputs models
```

Las carpetas dejan claro dónde montar volúmenes. MLflow crearía `mlruns/` por su cuenta, `outputs/` guarda gráficos y análisis intermedios, y `models/`, los modelos antes de subirlos a GCS.

### Sin un volumen, el registry dura lo que dura el contenedor

```python
# main.py (simplificado)
import os
from pathlib import Path

import mlflow

PROJECT_ROOT = Path(__file__).parent

# Si MLFLOW_TRACKING_URI está configurado, usar ese server
tracking_uri = os.getenv("MLFLOW_TRACKING_URI")
if not tracking_uri:
    tracking_uri = f"sqlite:///{(PROJECT_ROOT / 'mlflow.db').resolve()}"
    os.environ["MLFLOW_TRACKING_URI"] = tracking_uri  # Los steps la heredan

mlflow.set_tracking_uri(tracking_uri)
```

```bash
docker run --env-file .env housing-pipeline:latest

# MLflow escribe en /app/mlflow.db dentro del container
```

Si no defines `MLFLOW_TRACKING_URI`, los runs, las métricas y el registry van a un archivo SQLite, `mlflow.db`, junto al código. Cuando borras el contenedor pierdes el historial y las versiones registradas, justo lo que alguien querría consultar después. En una sola máquina basta con montar dos carpetas, la de la base de datos y la de los artifacts. Montar solo `mlruns/` no alcanza, porque el historial está en la base:

```bash
# Build
docker build -t housing-pipeline:latest .

# Run, conservando el historial de MLflow en tu máquina
mkdir -p mlflow-data mlruns
docker run \
  --env-file .env \
  -e MLFLOW_TRACKING_URI=sqlite:////app/mlflow-data/mlflow.db \
  -v "$(pwd)/mlflow-data:/app/mlflow-data" \
  -v "$(pwd)/mlruns:/app/mlruns" \
  housing-pipeline:latest

# Run con steps específicos
docker run \
  --env-file .env \
  housing-pipeline:latest \
  python main.py 'main.execute_steps=[03_feature_engineering,05_model_selection]'

# Ver logs en tiempo real
docker logs -f <container-id>
```

Un equipo necesita un servidor aparte. El repo tiene uno en `deployment/mlflow-docker-compose.yaml`, separado del Compose principal y con el mismo problema: no monta un volumen, así que su base de datos se va con el contenedor. Esta es una forma de agregarlo al principal y conservar el historial:

```yaml
# docker-compose.yaml
services:
  mlflow:
    image: ghcr.io/mlflow/mlflow:v3.8.1
    container_name: mlflow-server
    ports:
      - "127.0.0.1:5000:5000"
    volumes:
      - mlflow-data:/mlflow
    command: >
      mlflow server
      --backend-store-uri sqlite:////mlflow/mlflow.db
      --artifacts-destination /mlflow/artifacts
      --host 0.0.0.0
      --port 5000
      --allowed-hosts "mlflow:5000,localhost:*"

  pipeline:
    build: .
    environment:
      - MLFLOW_TRACKING_URI=http://mlflow:5000
      - GCP_PROJECT_ID=${GCP_PROJECT_ID}
      - GCS_BUCKET_NAME=${GCS_BUCKET_NAME}
      - WANDB_API_KEY=${WANDB_API_KEY}
      - WANDB_PROJECT=${WANDB_PROJECT}
    depends_on:
      - mlflow

volumes:
  mlflow-data:
```

La versión 3.8.1 es la del `uv.lock`. Mantén cerca el cliente y el servidor: el Dockerfile del pipeline instala desde `pyproject.toml`, que solo pide `mlflow>=2.10.0`, así que fíjala ahí también. Sin `--allowed-hosts`, MLflow 3.8.1 responde `403 Invalid Host header` a quien lo llame `mlflow:5000`, que es justo el nombre que usa el pipeline. El puerto va atado a `127.0.0.1` porque el servidor no tiene login, y así solo tu máquina puede abrir la UI. Si prefieres guardar los artifacts en GCS, cambia `--artifacts-destination` a `gs://your-bucket/mlflow` y construye una imagen con `google-cloud-storage`, que la oficial no trae.

El mismo servidor puede vivir en Cloud Run. El repo no lo hace, y esto es un punto de partida:

```bash
# IMAGE es tuya: la oficial más google-cloud-storage y psycopg2-binary
gcloud run deploy mlflow-server \
  --image "$IMAGE" \
  --region us-central1 \
  --port 5000 \
  --no-allow-unauthenticated \
  --service-account "$MLFLOW_SERVICE_ACCOUNT" \
  --set-secrets "MLFLOW_BACKEND_STORE_URI=mlflow-db-uri:latest" \
  --command mlflow \
  --args "server,--host=0.0.0.0,--port=5000,--artifacts-destination=gs://your-bucket/mlflow,--allowed-hosts=*"
```

Con un MLflow público, cualquiera que tenga la URL puede leer tus experimentos y mover el alias `production`; `--no-allow-unauthenticated` deja el acceso en manos de IAM. La dirección de la base de datos lleva una contraseña, y por eso entra desde Secret Manager con `--set-secrets`. La base tiene que ser externa, como PostgreSQL, porque el disco de Cloud Run desaparece con cada instancia y SQLite se iría con él. `--allowed-hosts=*` es aceptable solo porque IAM ya filtra quién entra; cuando sepas la URL del servicio, pon ese host. Los clientes se identifican con un token:

```bash
export MLFLOW_TRACKING_URI=$(gcloud run services describe mlflow-server \
  --region us-central1 --format 'value(status.url)')
export MLFLOW_TRACKING_TOKEN=$(gcloud auth print-identity-token)
```

Ese token vence, así que un pipeline largo tiene que renovarlo.

### `/health` responde 200 aunque no haya modelo

```dockerfile
# =================================================================
# Dockerfile for Housing Price Prediction API
# Purpose: Production-ready FastAPI service for Cloud Run deployment
# =================================================================

FROM python:3.12-slim

LABEL maintainer="danieljimenez88m@gmail.com"
LABEL description="Housing Price Prediction API - FastAPI Service"

WORKDIR /app

# Install system dependencies (solo curl para healthcheck)
RUN apt-get update && apt-get install -y \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first for better caching
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY app/ ./app/

# Create models directory
RUN mkdir -p models

# Set environment variables
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1
ENV PORT=8080

# Expose port
EXPOSE 8080

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=40s --retries=3 \
    CMD curl -f http://localhost:8080/health || exit 1

# Run the application
CMD exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT}
```

La imagen del API no instala compiladores ni `git`, y el único paquete del sistema es `curl`, para el health check. Hay menos que descargar y menos software que mantener al día, aunque la factura de Cloud Run no baja: pagas la CPU y la memoria que le asignas al servicio, y según Google el tamaño de la imagen no cuenta para la memoria ni para el tiempo de arranque. La última línea lee el puerto que inyecta Cloud Run en `PORT`, 8080 por defecto, y con `exec` uvicorn reemplaza al shell, recibe directamente el SIGTERM y puede cerrar en orden:

```dockerfile
ENV PORT=8080
CMD exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT}
```

¿Y quién vigila que el API esté bien? Docker, con esta instrucción, y Cloud Run o Kubernetes, que la ignoran y usan sus propios probes. El repo los configura en `api/cloudrun.yaml`:

```dockerfile
HEALTHCHECK --interval=30s --timeout=10s --start-period=40s --retries=3 \
    CMD curl -f http://localhost:8080/health || exit 1
```

```yaml
startupProbe:
  httpGet:
    path: /health
    port: 8080
  initialDelaySeconds: 30
  periodSeconds: 10
  timeoutSeconds: 5
  failureThreshold: 3
livenessProbe:
  httpGet:
    path: /health
    port: 8080
  periodSeconds: 30
  timeoutSeconds: 5
  failureThreshold: 3
```

Docker marca el contenedor como «unhealthy» después de 3 fallos seguidos, sin contar los de los primeros 40 segundos, que son para cargar el modelo. Lo ves en `docker ps`, y Compose puede usarlo para ordenar el arranque. No lo reinicia por eso: `restart: unless-stopped` solo reacciona cuando el proceso termina.

Todos preguntan en `/health`, y ahí la respuesta engaña. Cuando el modelo no carga, el cuerpo dice `degraded` y el código sigue siendo 200, que para un probe es un contenedor sano. Si no quieres recibir tráfico sin modelo, devuelve un 503 en ese caso.

### El frontend espera a que el API arranque, no a que esté listo

```dockerfile
# =================================================================
# Dockerfile for Streamlit Frontend
# Purpose: Interactive web interface for housing price predictions
# =================================================================

FROM python:3.12-slim

LABEL maintainer="danieljimenez88m@gmail.com"
LABEL description="Housing Price Prediction - Streamlit Frontend"

WORKDIR /app

RUN apt-get update && apt-get install -y curl && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

COPY app.py .

# Create .streamlit directory for config
RUN mkdir -p .streamlit

# Streamlit configuration
RUN echo '\
[server]\n\
port = 8501\n\
address = "0.0.0.0"\n\
headless = true\n\
enableCORS = false\n\
enableXsrfProtection = true\n\
\n\
[browser]\n\
gatherUsageStats = false\n\
\n\
[theme]\n\
primaryColor = "#FF4B4B"\n\
backgroundColor = "#FFFFFF"\n\
secondaryBackgroundColor = "#F0F2F6"\n\
textColor = "#262730"\n\
font = "sans serif"\n\
' > .streamlit/config.toml

ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=10s --start-period=40s --retries=3 \
    CMD curl -f http://localhost:8501/_stcore/health || exit 1

CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
```

La configuración de Streamlit se genera al construir la imagen: escuchar en `0.0.0.0`, no abrir un navegador y los colores del tema. Una línea sobra: Streamlit no acepta `enableCORS = false` junto con `enableXsrfProtection = true` y vuelve a activar la protección CORS, lo que para esta app está bien. Su health check, `/_stcore/health`, viene incluido y devuelve 200 si la app está corriendo:

```dockerfile
RUN echo '...' > .streamlit/config.toml
```

```toml
[theme]
primaryColor = "#FF4B4B"
backgroundColor = "#FFFFFF"
secondaryBackgroundColor = "#F0F2F6"
textColor = "#262730"
```

```dockerfile
HEALTHCHECK CMD curl -f http://localhost:8501/_stcore/health || exit 1
```

La app busca el API en la dirección que le des con `API_URL`:

```python
# streamlit_app/app.py (simplificado)

import os
from typing import Any, Dict, Optional

import requests
import streamlit as st

# Read API URL from environment variable
API_URL = os.getenv("API_URL", "http://localhost:8080")
API_PREDICT_ENDPOINT = f"{API_URL}/api/v1/predict"

def make_prediction(features: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Call API to get prediction."""
    payload = {"instances": [features]}

    try:
        response = requests.post(
            API_PREDICT_ENDPOINT,
            json=payload,
            timeout=10
        )
        response.raise_for_status()
        return response.json()
    except requests.exceptions.RequestException as e:
        st.error(f"API Error: {e}")
        return None

# Streamlit UI
st.title("Housing Price Prediction")

with st.form("prediction_form"):
    longitude = st.number_input("Longitude", value=-122.23)
    latitude = st.number_input("Latitude", value=37.88)
    # ... más inputs

    submitted = st.form_submit_button("Predict")

    if submitted:
        features = {
            "longitude": longitude,
            "latitude": latitude,
            # ... los nueve campos que exige el API
        }

        result = make_prediction(features)

        if result:
            prediction = result["predictions"][0]["predicted_price"]
            st.success(f"Predicted Price: ${prediction:,.2f}")
```

```bash
# Docker Compose: Usa service name
docker-compose up
# Streamlit automáticamente recibe API_URL=http://api:8080

# Local development: Usa localhost
API_URL=http://localhost:8080 streamlit run app.py

# Production: Usa Cloud Run URL
API_URL=https://housing-api-xyz.run.app streamlit run app.py
```

Compose levanta los dos servicios que se quedan encendidos. El de entrenamiento no está, porque corre, deja un modelo y termina:

```yaml
# docker-compose.yaml (resumido)
services:
  api:
    build:
      context: ./api
      dockerfile: Dockerfile
    container_name: housing-price-api
    ports:
      - "8080:8080"
    environment:
      - PORT=8080
      - LOCAL_MODEL_PATH=/app/models/trained/housing_price_model.pkl
      - WANDB_API_KEY=${WANDB_API_KEY}
    volumes:
      - ./models:/app/models:ro
    restart: unless-stopped
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:8080/health"]
      interval: 30s
      timeout: 10s
      retries: 3
    networks:
      - mlops-network

  streamlit:
    build:
      context: ./streamlit_app
      dockerfile: Dockerfile
    container_name: housing-streamlit
    ports:
      - "8501:8501"
    environment:
      - API_URL=http://api:8080
    depends_on:
      - api
    restart: unless-stopped
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:8501/_stcore/health"]
      interval: 30s
      timeout: 10s
      retries: 3
    networks:
      - mlops-network

networks:
  mlops-network:
    driver: bridge
    name: housing-mlops-network
```

```yaml
networks:
  - mlops-network
```

```yaml
volumes:
  - ./models:/app/models:ro
```

```yaml
depends_on:
  - api
```

En la red compartida, Streamlit llama al API por el nombre del servicio, `http://api:8080`. El modelo se monta en solo lectura (`:ro`) para que un atacante que entre al contenedor no pueda sobrescribirlo. Aquí importa más de lo normal, porque es un pickle, y cargar un pickle ejecuta código.

`depends_on`, escrito así, espera a que el contenedor del API inicie. Para que espere a que responda, pídele el healthcheck que ya existe:

```yaml
depends_on:
  api:
    condition: service_healthy
```

Ese healthcheck pregunta en el mismo `/health`, de modo que un API sin modelo también cuenta como listo.

Cuidado con el paso 2 de estos comandos. El contenedor que entrena deja el pickle en la carpeta del step 07, fuera de la que montas, y hasta que eso se arregle el API arranca sin modelo:

```bash
# 1. Build de las imágenes del API y de Streamlit
docker-compose build

# 2. Entrenar el modelo (su imagen no está en Compose)
docker build -t housing-pipeline:latest .
docker run --env-file .env -v "$(pwd)/models:/app/models" housing-pipeline:latest

# 3. Iniciar API + Streamlit
docker-compose up -d

# 4. Verificar health
curl http://localhost:8080/health
curl http://localhost:8501/_stcore/health

# 5. Ver logs
docker-compose logs -f

# 6. Detener todo
docker-compose down
```

![Formulario de Streamlit con los campos de un distrito: edad mediana 18, 880 habitaciones, un mapa de California con la ubicación y el botón Predict House Price](/mlops/img/app1.png)

![Resultado en Streamlit: un valor predicho de 337.393,51 dólares, un gráfico de radar que compara el distrito con valores típicos y la tabla con los datos enviados](/mlops/img/app2.png)

*El frontend antes y después de pedir una predicción. Los datos no son los del distrito del principio, por eso el precio es distinto.*

<a name="api-architecture"></a>
## El API contesta 200 con un precio equivocado

El precio equivocado sale de un proyecto pequeño, repartido en capas. `routers` recibe los nueve campos, y `core` carga el modelo y prepara los datos, que es donde algo sale mal:

```
api/
├── app/
│   ├── main.py                    # FastAPI app + lifespan management
│   ├── core/
│   │   ├── config.py              # Pydantic Settings (env vars)
│   │   ├── model_loader.py        # Multi-source model loading
│   │   ├── wandb_logger.py        # Prediction logging
│   │   └── preprocessor.py        # Features crudas → columnas del modelo
│   ├── routers/
│   │   └── predict.py             # Prediction endpoints
│   └── models/
│       └── schemas.py             # Pydantic request/response models
├── requirements.txt
├── Dockerfile
└── tests/
```

### El modelo entra una vez, de la primera fuente que conteste

```python
# BAD: Cargar modelo en cada request
@app.post("/predict")
def predict(features):
    model = pickle.load(open("model.pkl", "rb"))  # En cada request
    return model.predict(features)
```

Así, cada request abre el pickle, y diez al mismo tiempo son diez copias del modelo en memoria. El API lo carga una sola vez, antes de empezar a atender, y se lo entrega al router y a `/health`:

```python
# api/app/main.py (simplificado)

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Lifecycle manager for the FastAPI application.
    Loads the model on startup and cleans up on shutdown.
    """
    logger.info("Starting up API...")

    # STARTUP: Cargar modelo UNA VEZ
    wandb_logger = WandBLogger(project=settings.WANDB_PROJECT, enabled=True)
    predict.set_wandb_logger(wandb_logger)

    model_loader = ModelLoader(
        local_model_path=settings.LOCAL_MODEL_PATH,
        gcs_bucket=settings.GCS_BUCKET or None,
        gcs_model_path=settings.GCS_MODEL_PATH if settings.GCS_BUCKET else None,
        mlflow_model_name=settings.MLFLOW_MODEL_NAME or None,
        mlflow_model_stage=settings.MLFLOW_MODEL_STAGE,
        mlflow_tracking_uri=settings.MLFLOW_TRACKING_URI or None,
    )

    try:
        logger.info("Loading model...")
        model_loader.load_model()
        logger.info(f"Model loaded: {model_loader.model_version}")

        # Pasar el loader al router: sin esta línea, /predict devuelve 500
        predict.set_model_loader(model_loader)

        # Y guardarlo en el app state, donde lo busca /health
        app.state.model_loader = model_loader
        app.state.wandb_logger = wandb_logger

    except Exception as e:
        logger.error(f"Failed to load model: {str(e)}")
        logger.warning("API will start but predictions will fail")

    yield  # API corre aquí

    # SHUTDOWN: Cleanup
    logger.info("Shutting down API...")
    wandb_logger.close()


# Usar lifespan en FastAPI
app = FastAPI(
    title=settings.PROJECT_NAME,
    version=settings.VERSION,
    lifespan=lifespan  # CRÍTICO
)

app.include_router(predict.router)
```

A cambio tarda más en arrancar, y un modelo nuevo no entra hasta que lo reinicias. El repo no incluye una prueba de carga, así que no hay un tiempo de respuesta que citar.

De dónde sale el modelo lo deciden las variables de entorno. Pydantic las convierte y las valida al arrancar: si agregas `PORT: int` y alguien escribe `PORT=abc`, el API no levanta. Un `MLFLOW_MODEL_NAME` vacío significa «salta MLflow».

```python
# api/app/core/config.py

from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    PROJECT_NAME: str = "Housing Price Prediction API"
    VERSION: str = "1.0.0"
    API_V1_STR: str = "/api/v1"

    # Model - MLflow (priority 1)
    MLFLOW_MODEL_NAME: str = ""
    MLFLOW_MODEL_STAGE: str = "Production"
    MLFLOW_TRACKING_URI: str = ""

    # Model - GCS (priority 2)
    GCS_BUCKET: str = ""
    GCS_MODEL_PATH: str = "models/trained/housing_price_model.pkl"

    # Model - Local (priority 3, fallback)
    LOCAL_MODEL_PATH: str = "models/trained/housing_price_model.pkl"

    # Weights & Biases
    WANDB_API_KEY: str = ""
    WANDB_PROJECT: str = "housing-mlops-api"

    model_config = SettingsConfigDict(
        env_file=".env",      # Lee de .env automáticamente
        case_sensitive=True,  # MLFLOW_MODEL_NAME != mlflow_model_name
        extra="ignore",       # Otras variables en .env no lo rompen
    )
```

```python
from app.core.config import Settings

settings = Settings()  # Lee env vars + .env

if settings.MLFLOW_MODEL_NAME:  # Type-safe check
    model = load_from_mlflow(settings.MLFLOW_MODEL_NAME)
```

Hay tres fuentes, y se prueban en orden. La misma imagen sirve para producción, staging y desarrollo sin un `if ENVIRONMENT == "production"` en el código:

```
1. MLflow Registry   si MLFLOW_MODEL_NAME está definido
        ↓ falla
2. GCS               si GCS_BUCKET está definido
        ↓ falla
3. Archivo local     LOCAL_MODEL_PATH
```

```
Intenta cargar de:
1. MLflow Registry (si MLFLOW_MODEL_NAME está configurado)
   ↓ Si falla
2. GCS (si GCS_BUCKET está configurado)
   ↓ Si falla
3. Local filesystem (último recurso)
   ↓ Si falla
4. API inicia pero `/predict` retorna 500 y `/health` dice "degraded"
```

```bash
# Producción (.env.production)
MLFLOW_MODEL_NAME=housing_price_model
MLFLOW_MODEL_STAGE=Production
MLFLOW_TRACKING_URI=https://mlflow.company.com
# GCS_BUCKET queda vacío → se salta GCS

# Staging (.env.staging)
MLFLOW_MODEL_NAME=housing_price_model
MLFLOW_MODEL_STAGE=Staging
# Mismo setup, diferente alias

# Desarrollo local (.env.local)
LOCAL_MODEL_PATH=models/trained/housing_price_model.pkl
# Sin MLflow ni GCS → carga de local directo
```

```bash
# Producción: Cargar desde MLflow (el alias "production")
docker run -p 8080:8080 \
  -e MLFLOW_TRACKING_URI=https://mlflow.example.com \
  -e MLFLOW_MODEL_NAME=housing_price_model \
  -e MLFLOW_MODEL_STAGE=Production \
  housing-api:latest

# Staging: Cargar desde GCS
docker run -p 8080:8080 \
  -e GCS_BUCKET=my-bucket \
  -e GCS_MODEL_PATH=models/trained/housing_price_model.pkl \
  housing-api:latest

# Desarrollo: Cargar desde local
docker run -p 8080:8080 \
  -v $(pwd)/models:/app/models \
  -e LOCAL_MODEL_PATH=/app/models/trained/housing_price_model.pkl \
  housing-api:latest
```

El loader es esa cascada escrita en Python:

```python
# api/app/core/model_loader.py (simplificado)

class ModelLoader:
    """Handles loading ML models from various sources."""

    def __init__(
        self,
        local_model_path: Optional[str] = None,
        gcs_bucket: Optional[str] = None,
        gcs_model_path: Optional[str] = None,
        mlflow_model_name: Optional[str] = None,
        mlflow_model_stage: Optional[str] = None,
        mlflow_tracking_uri: Optional[str] = None
    ):
        self.local_model_path = local_model_path
        self.gcs_bucket = gcs_bucket
        self.gcs_model_path = gcs_model_path
        self.mlflow_model_name = mlflow_model_name
        self.mlflow_model_stage = mlflow_model_stage
        self.mlflow_tracking_uri = mlflow_tracking_uri
        self._model: Optional[Any] = None  # Cacheado en memoria
        self._model_version: str = "unknown"
        self._preprocessor = HousingPreprocessor()

    def load_from_mlflow(self, name: str, stage: str, tracking_uri: Optional[str]) -> Any:
        """Resuelve el alias y carga el modelo."""
        if tracking_uri:
            mlflow.set_tracking_uri(tracking_uri)

        alias = stage.strip().lower()  # "Production" → "production"
        model_uri = f"models:/{name}@{alias}"
        model = mlflow.sklearn.load_model(model_uri)
        self._model_version = model_uri
        return model

    # load_from_gcs y load_from_local descargan o abren el pickle,
    # y usan el nombre del archivo como versión

    def load_model(self) -> Any:
        """Load model with cascade fallback strategy."""
        if self._model is not None:
            return self._model  # Ya cargado: no vuelve a consultar el registry

        # Priority 1: MLflow Registry
        if self.mlflow_model_name:
            try:
                logger.info(f"Attempting MLflow load: {self.mlflow_model_name}/{self.mlflow_model_stage}")
                self._model = self.load_from_mlflow(
                    self.mlflow_model_name,
                    self.mlflow_model_stage,
                    self.mlflow_tracking_uri
                )
                return self._model
            except Exception as e:
                logger.warning(f"MLflow load failed: {str(e)}, trying GCS...")

        # Priority 2: GCS
        if self.gcs_bucket and self.gcs_model_path:
            try:
                logger.info(f"Attempting GCS load: gs://{self.gcs_bucket}/{self.gcs_model_path}")
                self._model = self.load_from_gcs(self.gcs_bucket, self.gcs_model_path)
                return self._model
            except Exception as e:
                logger.warning(f"GCS load failed: {str(e)}, trying local...")

        # Priority 3: Local filesystem
        if self.local_model_path and Path(self.local_model_path).exists():
            logger.info(f"Attempting local load: {self.local_model_path}")
            self._model = self.load_from_local(self.local_model_path)
            return self._model

        # All strategies failed
        raise RuntimeError(
            "Could not load model from any source. "
            "Check MLflow/GCS/local configuration."
        )

    def predict(self, features: pd.DataFrame) -> np.ndarray:
        """Make predictions with preprocessing."""
        if not self.is_loaded:
            raise RuntimeError("Model not loaded")

        # One-hot encoding, etiqueta de cluster y orden de columnas.
        # NO escala las features como lo hace el entrenamiento
        processed_features = self._preprocessor.transform(features)

        # Predict
        predictions = self._model.predict(processed_features)

        return predictions

    @property
    def model_version(self) -> str:
        """De dónde salió el modelo cargado."""
        return self._model_version

    @property
    def is_loaded(self) -> bool:
        """Check if model is loaded."""
        return self._model is not None
```

MLflow va primero porque resuelve el alias, sin importar dónde esté guardado el archivo, y porque la versión llega con sus dependencias, sus métricas y sus tags. Las otras dos fuentes devuelven un pickle y nada más:

```python
# MLflow load
model = mlflow.sklearn.load_model("models:/housing_price_model@production")
```

```python
# GCS load
from google.cloud import storage
client = storage.Client()
bucket = client.bucket("my-bucket")
blob = bucket.blob("models/trained/housing_price_model.pkl")
model_bytes = blob.download_as_bytes()
model = pickle.loads(model_bytes)
```

```python
# Local load
with open("models/trained/housing_price_model.pkl", "rb") as f:
    model = pickle.load(f)
```

El archivo de GCS es siempre «el último», y nada dice si es staging o producción. Puede bastar si tienes un solo modelo y no quieres alojar MLflow. El local queda para desarrollar, para depurar, para el smoke test de CI y para Compose, que en este repo lo usa como fuente principal.

La cascada también puede esconder un error. `LOCAL_MODEL_PATH` siempre tiene un valor, así que si MLflow falla en producción y la imagen trae un pickle viejo en esa ruta, el API lo sirve y solo deja un warning en los logs. Después de cada despliegue revisa `model_version` en la respuesta, o `/api/v1/model/info`.

### Pydantic detiene una longitud de −200

```python
# BAD: Validación manual propensa a errores
@app.post("/predict")
def predict(request: dict):
    if "longitude" not in request:
        return {"error": "missing longitude"}
    if not isinstance(request["longitude"], (int, float)):
        return {"error": "longitude must be number"}
    if request["longitude"] < -180 or request["longitude"] > 180:
        return {"error": "longitude out of range"}
    # ... 50 líneas más de validación manual
```

Validar a mano es repetir eso campo por campo, con mensajes que no coinciden entre sí. Con Pydantic, las reglas van en una clase. (Este es el archivo que deja fuera el `.gitignore`. Si clonaste el repo, créalo con las clases de esta sección.)

```python
# api/app/models/schemas.py

from typing import List, Optional

from pydantic import BaseModel, Field, field_validator

class HousingFeatures(BaseModel):
    """Input features for housing price prediction."""

    longitude: float = Field(
        ...,  # Required
        description="Longitude coordinate",
        ge=-180,  # greater or equal
        le=180    # less or equal
    )
    latitude: float = Field(..., description="Latitude coordinate", ge=-90, le=90)
    housing_median_age: float = Field(..., description="Median age of houses", ge=0)
    total_rooms: float = Field(..., description="Total number of rooms", ge=0)
    total_bedrooms: float = Field(..., description="Total number of bedrooms", ge=0)
    population: float = Field(..., description="Block population", ge=0)
    households: float = Field(..., description="Number of households", ge=0)
    median_income: float = Field(..., description="Median income", ge=0)
    ocean_proximity: str = Field(..., description="Proximity to ocean")

    @field_validator('ocean_proximity')
    @classmethod
    def validate_ocean_proximity(cls, v: str) -> str:
        """Validate ocean proximity values."""
        valid_values = ['<1H OCEAN', 'INLAND', 'ISLAND', 'NEAR BAY', 'NEAR OCEAN']
        if v.upper() not in valid_values:
            raise ValueError(
                f"ocean_proximity must be one of: {', '.join(valid_values)}"
            )
        return v.upper()  # Normaliza a uppercase

    model_config = {
        "json_schema_extra": {
            "examples": [{
                "longitude": -122.23,
                "latitude": 37.88,
                "housing_median_age": 41.0,
                "total_rooms": 880.0,
                "total_bedrooms": 129.0,
                "population": 322.0,
                "households": 126.0,
                "median_income": 8.3252,
                "ocean_proximity": "NEAR BAY"
            }]
        }
    }
```

Un texto donde va un número, una longitud de −200 o un `ocean_proximity` desconocido no llegan al modelo:

   ```json
   {"longitude": "not a number"}  // Rechazado: 422
   ```

   ```json
   {"longitude": -200}  // Rechazado: 422, "Input should be greater than or equal to -180"
   ```

   ```json
   {"ocean_proximity": "INVALID"}  // Rechazado: 422, "ocean_proximity must be one of: ..."
   ```

De la misma clase sale la página de `/docs`, con los campos, los ejemplos y un formulario para probar. Dentro del código, cada campo llega con su tipo:

   ```python
   features = HousingFeatures(**request_json)
   features.longitude  # Type: float (no Optional[Any])
   ```

Una request puede traer varios distritos. Son menos llamadas HTTP, y el bosque predice toda la tabla de una vez:

```python
class PredictionRequest(BaseModel):
    """Request model for single or batch predictions."""

    instances: List[HousingFeatures] = Field(
        ...,
        description="List of housing features for prediction",
        min_length=1  # Al menos una instancia
    )
```

```json
{
  "instances": [
    {"longitude": -122.23, ...},  // Predict house 1
    {"longitude": -118.45, ...},  // Predict house 2
    {"longitude": -121.89, ...}   // Predict house 3
  ]
}
```

Un batch muy grande tarda más, usa más memoria y puede llegar a un timeout. El repo no pone límite; agrégale uno:

```python
instances: List[HousingFeatures] = Field(
    ...,
    min_length=1,
    max_length=100  # Elige el tuyo midiendo
)
```

La respuesta y los errores también tienen su clase:

```python
class PredictionResult(BaseModel):
    """Individual prediction result."""
    predicted_price: float = Field(..., description="Predicted median house value")
    confidence_interval: Optional[dict] = Field(
        None,
        description="Confidence interval (if available)"
    )

class PredictionResponse(BaseModel):
    """Response model for predictions."""
    predictions: List[PredictionResult] = Field(..., description="List of predictions")
    model_version: str = Field(..., description="Model version used")

    model_config = {
        "json_schema_extra": {
            "examples": [{
                "predictions": [{
                    "predicted_price": 352009.54,
                    "confidence_interval": None
                }],
                "model_version": "housing_price_model"
            }]
        }
    }


class ErrorResponse(BaseModel):
    """Cuerpo de los errores 400 y 500."""
    error: str
    detail: Optional[str] = None


class HealthResponse(BaseModel):
    """Lo que devuelve /health."""
    status: str
    model_loaded: bool
    version: str
```

`confidence_interval` siempre es `null`, porque el API no calcula ninguno. `model_version` dice menos de lo que promete. Si el modelo vino de un archivo, es el nombre del archivo (`housing_price_model`); si vino de MLflow, es la dirección con el alias (`models:/housing_price_model@production`), y el alias se mueve. Con ninguno de los dos sabes el número de versión. Para saber cuál respondió, resuelve el alias al cargar el modelo y devuelve el número.

### Un 422 nunca llega a nuestro código

```python
# api/app/routers/predict.py

from fastapi import APIRouter, HTTPException, status

router = APIRouter(prefix="/api/v1", tags=["predictions"])

# Global instances (set by main.py)
model_loader: ModelLoader = None
wandb_logger: WandBLogger = None

def set_model_loader(loader: ModelLoader) -> None:
    """Se llama desde el lifespan, cuando el modelo ya está cargado."""
    global model_loader
    model_loader = loader

def set_wandb_logger(logger_instance: WandBLogger) -> None:
    global wandb_logger
    wandb_logger = logger_instance
```

```
/api/v1/predict  ← Versión 1 del API
/api/v2/predict  ← Versión 2 (breaking changes)
```

El prefijo `/api/v1` deja publicar una v2 incompatible y mantener la v1 hasta que nadie la use. Este es el endpoint principal:

```python
@router.post(
    "/predict",
    response_model=PredictionResponse,
    status_code=status.HTTP_200_OK,
    responses={
        400: {"model": ErrorResponse, "description": "Invalid input data"},
        500: {"model": ErrorResponse, "description": "Prediction failed"},
    },
    summary="Predict housing prices",
    description="Make predictions for housing prices based on input features"
)
def predict(request: PredictionRequest) -> PredictionResponse:
    """
    Predict housing prices for given features.
    """
    # 1. Check model loaded
    if model_loader is None or not model_loader.is_loaded:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Model not loaded"
        )

    start_time = time.time()

    try:
        # 2. Convert Pydantic models to DataFrame
        features_list = [instance.model_dump() for instance in request.instances]
        df = pd.DataFrame(features_list)

        # 3. Make predictions
        predictions = model_loader.predict(df)

        # 4. Calculate metrics
        response_time_ms = (time.time() - start_time) * 1000

        # 5. Format response
        results = [
            PredictionResult(predicted_price=float(pred))
            for pred in predictions
        ]

        # 6. Log to W&B
        if wandb_logger:
            wandb_logger.log_prediction(
                features=features_list,
                predictions=[float(p) for p in predictions],
                model_version=model_loader.model_version,
                response_time_ms=response_time_ms
            )

        return PredictionResponse(
            predictions=results,
            model_version=model_loader.model_version
        )

    except ValueError as e:
        # El preprocessing no pudo con los datos
        if wandb_logger:
            wandb_logger.log_error("validation_error", str(e), features_list)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid input data: {str(e)}"
        )

    except Exception as e:
        # Unexpected error (ej: modelo corrupto, OOM)
        if wandb_logger:
            wandb_logger.log_error("prediction_error", str(e))
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Prediction failed: {str(e)}"
        )
```

| Código | Quién lo devuelve | Cuándo |
|---|---|---|
| **422** | FastAPI, antes de entrar a la función | El cuerpo no cumple el schema: falta un campo, un error de tipo o de rango, un `ocean_proximity` inválido |
| **400** | Nuestro `except ValueError` | Los datos pasaron el schema pero el preprocessing los rechazó |
| **500** | Nuestro `except Exception`, o no hay modelo cargado | Algo se rompió de nuestro lado |

El 400 y el 422 son culpa del cliente, y enviar lo mismo otra vez no ayuda. El 500 es nuestro, y el cliente puede reintentar. W&B registra el 400 y el 500 que salen de la predicción. El 422 lo devuelve FastAPI antes de entrar a la función, así que si un cliente envía `ocean_proximity="INVALID"` mil veces, W&B no se entera. Para contarlos agrega un handler de `RequestValidationError` o mira los access logs.

El fragmento cambia algo del repo, que declara la función con `async def`. `model.predict()` mantiene ocupada la CPU y no tiene ningún `await`, así que ahí bloquea el event loop: mientras corre una predicción, el API no le responde a nadie más, ni siquiera a `/health`. Con un `def` normal, FastAPI la ejecuta en un hilo aparte.

### Sin el scaler, el error pasa de 20 % a 107 %

Esta es la petición del principio, con el recorrido que hace por dentro y la respuesta real, obtenida con el modelo cargado desde un archivo local:

```bash
curl -X POST http://localhost:8080/api/v1/predict \
  -H "Content-Type: application/json" \
  -d '{
    "instances": [{
      "longitude": -122.23,
      "latitude": 37.88,
      "housing_median_age": 41,
      "total_rooms": 880,
      "total_bedrooms": 129,
      "population": 322,
      "households": 126,
      "median_income": 8.3252,
      "ocean_proximity": "NEAR BAY"
    }]
  }'
```

```
1. FastAPI recibe la request
   └─ Router match: POST /api/v1/predict

2. Pydantic validation (si falla aquí, devuelve 422)
   ├─ Parse JSON → PredictionRequest object
   ├─ Validar tipos y rangos (longitude: -122.23, dentro de [-180, 180] ✓)
   └─ Custom validator (ocean_proximity: "NEAR BAY" → válido ✓)

3. Endpoint handler: predict()
   ├─ Check model_loader.is_loaded
   ├─ Convertir Pydantic → DataFrame
   ├─ Preprocessing
   │   ├─ One-hot encode de ocean_proximity
   │   ├─ Asignar cluster_label con el KMeans sintético
   │   └─ Poner las columnas en el orden del entrenamiento (sin escalar)
   ├─ RandomForest.predict(processed_features)
   ├─ Formatear la respuesta
   └─ Log a W&B

4. FastAPI serializa la respuesta
   └─ PredictionResponse → JSON
```

```json
{
  "predictions": [
    {
      "predicted_price": 352009.5380420117,
      "confidence_interval": null
    }
  ],
  "model_version": "housing_price_model"
}
```

![Swagger UI después de ejecutar una predicción: el cuerpo de la request, el comando curl equivalente y una respuesta 200 con predicted_price 352009.5380420117, confidence_interval null y model_version housing_price_model](/mlops/img/api.png)

*El mismo endpoint desde `/docs`. Esta captura envía 80 habitaciones en lugar de 880, y el precio sale idéntico.*

Que 80 y 880 habitaciones den el mismo precio, hasta el último decimal, ya es raro. La explicación está en el paso 3, que prepara los datos antes de predecir:

```python
self._preprocessor = HousingPreprocessor()

def predict(self, features: pd.DataFrame) -> np.ndarray:
    processed_features = self._preprocessor.transform(features)
    predictions = self._model.predict(processed_features)
    return predictions
```

El cliente envía 9 campos y el modelo espera 14 columnas en un orden fijo. `HousingPreprocessor` convierte `ocean_proximity` en 5 columnas, calcula `cluster_label` con un KMeans de 10 clusters, ajustado al arrancar con 1.000 puntos sintéticos repartidos por California, y ordena todo como en el entrenamiento. Le falta un paso. El entrenamiento pasa las 8 columnas numéricas por un `StandardScaler`, y el API las envía sin escalar. El modelo aprendió a dividir en valores como 0,5 o −1,2 y recibe 880 habitaciones. Recibir 80 le da igual, porque las dos cifras quedan muy por encima de cualquier umbral que conoce.

Con las 4.128 filas del conjunto de test, la medición dio esto:

| Lo que recibe el modelo | MAPE |
|---|---:|
| Features exactamente como en el entrenamiento | 20,40 % |
| Escaladas, pero con el cluster sintético del API | 20,44 % |
| Lo que envía hoy el API (sin escalar) | 107,01 % |

El cluster inventado casi no influye. Sin el scaler, en cambio, el error es, en promedio, mayor que el valor que el modelo tenía que predecir, y el API no sirve para ninguna decisión real. Se llama **training-serving skew**, y la [Parte 3](/es/post/anatomia-pipeline-mlops-parte-3/#production-patterns) explica de dónde viene, cómo detectarlo y cómo se arregla: guardando el preprocesamiento ajustado junto con el modelo.

¿Cuál de las piezas tendría que haber avisado? Ninguna comparó ese precio con nada. El gate envió este mismo distrito y aceptó los 250.000 del modelo simulado. La promoción lee los resultados del step 07, donde los datos sí estaban bien preparados. El smoke test pregunta si el servidor responde, y Pydantic, si las habitaciones son un número que no sea negativo.

¿Y si preparara los datos el cliente?

```python
# Cliente envía raw features
{"ocean_proximity": "NEAR BAY", "longitude": -122.23, ...}

# API aplica preprocessing
processed = preprocessor.transform(raw_features)

# Modelo recibe features procesadas
predictions = model.predict(processed)
```

```python
# Cliente debe saber exact preprocessing
processed = client_side_preprocessing(raw_features)  # ¿Qué hace esto?

# API solo hace inference
predictions = model.predict(processed)
```

El API quedaría más simple, y cada cliente tendría que repetir los pasos del entrenamiento sin equivocarse. En un API público el preprocesamiento va siempre de este lado, porque los clientes no deben conocer los detalles internos del modelo. En uno interno podría hacerlo otro servicio que controles, y entonces tienes dos lugares donde se puede desviar.

### El log guarda el precio sin saber si es correcto

```python
# api/app/core/wandb_logger.py (simplificado)

class WandBLogger:
    def __init__(self, project: str = "housing-mlops-api", enabled: bool = True):
        self.project = project
        self.enabled = enabled and bool(os.getenv("WANDB_API_KEY"))

        if self.enabled:
            self._run = wandb.init(
                project=self.project,
                job_type="api-inference",  # Distinguir de training runs
                config={
                    "environment": os.getenv("ENVIRONMENT", "production"),
                    "model_version": os.getenv("MODEL_VERSION", "unknown")
                },
                reinit=True  # Permite múltiples init() en mismo proceso
            )

    def log_prediction(
        self,
        features: List[Dict],
        predictions: List[float],
        model_version: str,
        response_time_ms: float
    ) -> None:
        if not self.enabled:
            return

        # Métricas agregadas
        wandb.log({
            "prediction/count": len(predictions),
            "prediction/mean": sum(predictions) / len(predictions),
            "prediction/min": min(predictions),
            "prediction/max": max(predictions),
            "performance/response_time_ms": response_time_ms,
            "model/version": model_version,
            "timestamp": datetime.now().isoformat()
        })

        # Detalle por casa, solo en requests de hasta 100
        if len(features) <= 100:
            for i, (feat, pred) in enumerate(zip(features, predictions)):
                wandb.log({
                    f"features/instance_{i}/median_income": feat["median_income"],
                    f"predictions/instance_{i}": pred
                })
```

Los logs de uvicorn dicen qué endpoint se llamó, con qué código y cuánto tardó. W&B guarda además los precios que se dieron y, distrito por distrito, el ingreso y la antigüedad de las casas que envió el cliente. Si alguien reporta que «las predicciones están muy altas últimamente», puedes ver que subió `prediction/mean` y también el `median_income` de las peticiones. Quizá el modelo es el mismo y los clientes están consultando zonas más caras.

El detalle por distrito solo se guarda en requests de hasta 100. De las más grandes quedan la cantidad, la media, el mínimo y el máximo. `wandb.log()` no espera a la red, aunque tampoco es gratis: una request con 100 distritos hace 101 llamadas. `job_type="api-inference"` separa estas predicciones de los runs de entrenamiento, y `reinit=True` permite iniciar otro run en el mismo proceso. Si tu modelo recibe datos personales, decide antes qué le envías a un tercero.

| Métrica | Qué es | Qué buscar |
|---|---|---|
| `prediction/count` | Casas en cada request (no requests por minuto) | Un cambio en cómo usan el API los clientes |
| `prediction/mean` | Precio medio en la request | Un salto sin cambios en los datos de entrada |
| `performance/response_time_ms` | Tiempo de preprocessing y predicción | Una subida lenta, o picos con batches grandes |
| `error/type` | Errores dentro de la predicción | Cualquier repetición |

La tabla no trae umbrales de alerta porque este API no tiene tráfico real del cual sacarlos. Déjalo correr unos días, mira qué es normal para ti y defínelos desde ahí. Las requests por minuto y la latencia total están en las métricas de Cloud Run o de tu load balancer.

Sin el scaler, este tablero mostraría precios estables, creíbles y equivocados. Para saber si aciertan hay que compararlos con precios reales.

### CORS no protege el API

```python
# api/app/main.py

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",     # Frontend local
        "http://localhost:8080",
        "http://127.0.0.1:3000",
        "http://127.0.0.1:8080",
    ],
    allow_credentials=False,  # No cookies
    allow_methods=["GET", "POST"],  # Solo métodos necesarios
    allow_headers=["Content-Type", "Authorization"],
    max_age=3600,  # Cache preflight requests por 1 hora
)
```

CORS le dice al navegador qué otros sitios web pueden leer las respuestas de este API desde su JavaScript. `curl`, un script u otro servidor lo ignoran por completo, así que no impide que alguien gaste tu cuota, envíe basura o intente una denegación de servicio. Nuestro Streamlit tampoco lo necesita, porque llama al API desde el servidor.

Lo que sí lo protegería todavía no está: autenticación (IAM en Cloud Run o una API key), rate limiting en un gateway o un load balancer, y un máximo de distritos por batch y de instancias. Falta también una prueba de carga. Cada request es independiente, de modo que puedes agregar instancias sin cambiar el código, y esa prueba te diría cuántas.

## La prueba que falta es un distrito con el precio conocido

Cuando el pickle recién entrenado llegue al smoke test, faltará mandarle el distrito de la bahía y comparar la respuesta con el precio que da el pipeline cuando prepara esos mismos datos. Con el RandomForest de esta serie serían 352.009,54 contra 405.361,77, y el job se pondría en rojo.

Y la promoción tiene que esperar esa respuesta. Los dos jobs dependen solo del entrenamiento y corren en paralelo, así que el alias `production` se puede mover mientras el smoke test está fallando. Basta un cambio: que `promote-to-production` tenga también a `docker-api-smoke` en su `needs`.

Lo demás da más trabajo. El precio esperado cambia con cada modelo, así que el step 07 tendría que calcularlo y guardarlo con la versión. Y un distrito habría bastado para detectar este error en este RandomForest, pero otro modelo podría dar el mismo precio con y sin scaler en esa fila. Por eso sigue haciendo falta la comparación con todo el conjunto de test, que está en la [Parte 3](/es/post/anatomia-pipeline-mlops-parte-3/#production-patterns).

Los otros huecos se cierran con menos código. El registry y los datos tienen que vivir fuera del runner, o dentro de ocho meses no habrá con qué reconstruir el modelo. El motivo de haber elegido RandomForest va en la descripción de la versión, y mientras el repo no lo tenga, quien mire las métricas hará bien en preguntar por GradientBoosting. Y al lado de cada check, escribe una línea que diga qué mira, para que quien llegue después y encuentre todo en verde sepa qué le falta comprobar.

---

**[← Parte 1: Pipeline y Orquestación](/es/post/anatomia-pipeline-mlops-parte-1/)** | **[Parte 3: Testing, Training/Serving Skew y Preparación para Producción →](/es/post/anatomia-pipeline-mlops-parte-3/)**
