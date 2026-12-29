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
  summary: "Del pipeline de entrenamiento a un servicio que se puede desplegar. Esta parte cubre automatización, seguimiento de experimentos, containers y una interfaz con FastAPI, y conecta las decisiones de deployment con la reproducibilidad y la operación."
  scope: "Los ejemplos necesitan configuración y pruebas propias de cada entorno; no demuestran la fiabilidad de un despliegue nuevo."
---

> **Serie MLOps Completo:** [← Parte 1: Pipeline](/es/post/anatomia-pipeline-mlops-parte-1/) | **Parte 2 (actual)** | [Parte 3: Producción →](/es/post/anatomia-pipeline-mlops-parte-3/)


<a name="github-actions"></a>
## 8. CI/CD con GitHub Actions: La Filosofía del MLOps Automatizado

### El Fundamento: Por Qué Automatizar No Es Opcional

Antes de entrar en el YAML, vamos a la pregunta de fondo: **¿por qué automatizamos pipelines de ML?**

La respuesta ingenua es "para ahorrar tiempo". La respuesta real es más profunda: **porque la memoria humana falla, los procesos manuales no escalan y los sistemas en producción exigen reproducibilidad.**

Piensa en este escenario: entrenaste un modelo hace 6 meses. Está en producción. Ahora hay un bug. Tienes que reentrenar con exactamente la misma configuración. ¿Puedes hacerlo?

- **Sin un registro:** Buscas en mensajes de Slack, notebooks locales, código comentado. Encuentras 3 conjuntos distintos de hiperparámetros. No sabes cuál es el verdadero. Adivinas. Te equivocas. El modelo se comporta distinto. Producción se rompe.

- **Con un registro:** El commit fija el código, el lockfile fija las dependencias, y el registry guarda los hiperparámetros, las métricas y el sweep del que salieron. Reentrenas a partir de eso, no de memoria.

**Esto no es comodidad. Es rigor de ingeniería.**

### El Pipeline Completo: Del Commit a una Imagen Probada

Este proyecto implementa **un solo workflow**, `.github/workflows/mlops-complete-pipeline.yml`, que cubre las validaciones de cada cambio y, cuando lo pides, el entrenamiento. Vamos a desarmarlo.

#### La Arquitectura: 4 Jobs y un Resumen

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

**La idea clave:** Las validaciones baratas corren en cada cambio. La parte cara (GCP, W&B, un sweep) corre solo cuando alguien la pide.

Una versión anterior de este workflow separaba cada step del pipeline en su propio job, y las dos capturas de esta sección son de esa versión. La actual ejecuta los siete steps dentro de un solo job, así que no hay que pasar artifacts de un step a otro.

![Ejecución número 10 de GitHub Actions con una versión anterior del workflow, en curso: terminaron setup, linting, tests y los steps 1 a 4, y está corriendo el step 5, selección de modelo](/mlops/img/action.png)

*Ejecución #10, capturada mientras seguía en curso, con la versión anterior de un job por step.*

### Anatomía del Workflow

Veamos las secciones críticas. Los fragmentos de abajo salen de ese archivo, sin los pasos de setup que se repiten.

#### 1. Triggers: ¿Cuándo Se Ejecuta?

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

**Dos formas de entrar:**

1. **Pull request o push:** solo corre el quality gate. Nunca entrena.
2. **Manual (`workflow_dispatch`):** primero corre el quality gate; el entrenamiento, la promoción y la prueba de Docker dependen de los inputs que elijas.

Una regla de GitHub que conviene recordar: `workflow_dispatch` solo funciona si el archivo del workflow existe en la **rama por defecto** del repositorio. En mi repo el archivo vive en `cap2-end_to_end` y la rama por defecto es `master`, así que la ruta manual necesita primero que el archivo esté ahí. Lo mismo pasa con el segundo workflow, `mlops-model-monitoring.yml`, que revisa el data drift cada lunes: las ejecuciones programadas solo arrancan desde la rama por defecto.

**Filosofía:** Automatizar no significa "ejecutar todo siempre". Significa "que sea trivial ejecutarlo todo cuando hace falta".

#### 2. Variables de Entorno: Una Sola Fuente de Verdad

```yaml
env:
  WORKING_DIR: "cap2-end_to_end"
  PYTHON_VERSION: "3.12"
  WANDB_PROJECT: "housing-mlops-gcp"

concurrency:
  group: mlops-${{ github.workflow }}-${{ github.ref }}
  cancel-in-progress: true
```

**¿Por qué definirlas globalmente?**

- **Versión de Python:** La cambias una vez y aplica en todos lados.
- **Directorio de trabajo:** Si cambia la estructura del repo, casi todos los jobs se adaptan. El job de Docker todavía tiene la ruta escrita a mano, así que revisa ese también.
- **`concurrency`:** Un push nuevo a la misma rama cancela la ejecución en curso. Para las validaciones es lo que quieres. También aplica a un entrenamiento manual en esa rama, así que no hagas push mientras corre uno.

**Esto no es DRY por el gusto de ser DRY. Es una defensa contra el configuration drift.**

#### 3. Job 1: Quality Gate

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

**¿Qué pasa aquí?**

1. **`uv sync --frozen`:** instala exactamente lo que dice `uv.lock` y se niega a cambiarlo. Mismo lockfile, mismas dependencias.
2. **Sin `|| true`:** un error de lint o un test que falla hace fallar el job. Todos los demás jobs dependen de este, así que nada se entrena encima de código roto.
3. **Smoke test de MLflow:** arranca el orquestador con una lista vacía de steps y credenciales falsas. Comprueba que la configuración carga y que el entry point funciona, sin tocar GCP.

**¿Significa que nadie puede saltarse los tests?** No. El gate corre solo, pero un check en rojo únicamente bloquea el merge si la rama tiene una regla de protección que lo exija. Eso se configura en el repositorio; el YAML no puede imponerlo.

**Algo que tienes que arreglar si clonas el repo:** su `.gitignore` tiene una regla `models/` que también excluye `api/app/models/schemas.py`. Sin ese archivo el API no se puede importar, y los tests del API se quedan ahí. Su contenido está en la [sección 10.5](#api-architecture).

#### 4. Job 2: Entrenar, Hacer el Sweep y Registrar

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

**Patrones críticos:**

1. **Ejecución condicional:** el `if` exige un disparo manual y la casilla marcada. Un push no puede lanzar un sweep por accidente.

2. **Manejo de secretos:** `${{ secrets.GCP_SA_KEY }}`
   - Los secretos se configuran en GitHub Settings → Secrets and variables → Actions
   - GitHub los oculta en los logs, pero cuidado con `cat` o `echo`: un valor transformado puede no quedar oculto
   - Este es una **clave de service account de larga duración**. La misma action `auth` soporta Workload Identity Federation, que evita guardar una clave. El workflow ya pide `id-token: write`, el permiso que necesita ese método.

3. **Parámetros dinámicos:** `sweep.sweep_count=${{ inputs.sweep_count }}` pasa el valor del formulario a Hydra. Un número pequeño para comprobar que todo conecta, uno mayor para una búsqueda de verdad.

4. **Verificación de artifacts:** tres líneas `test -f` comprueban que el sweep y el registro dejaron sus archivos. Los fallos silenciosos son los peores.

5. **Subida de artifacts:** GitHub guarda este paquete **30 días**. Después desaparece, así que sirve para pasar archivos entre jobs y como respaldo corto, no como archivo de modelos.

**Un detalle del registry:** el job no define `MLFLOW_TRACKING_URI`, así que MLflow escribe en un archivo SQLite dentro del runner. Cada ejecución empieza con un registry vacío, y los números de versión vuelven a empezar en 1. Para conservar una sola historia entre ejecuciones, apunta esa variable a un tracking server ([sección 10](#docker-mlflow)).

![Ejecución número 13 de GitHub Actions con la misma versión anterior, en curso: los siete steps del pipeline terminaron y está corriendo el job Docker Build and Test](/mlops/img/action2.png)

*Ejecución #13, también en curso y también con la versión anterior: los siete steps terminados y el job de Docker todavía corriendo.*

#### 5. Job 3: Promoción con Límites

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

El script busca la versión que tiene el alias `staging`, lee sus tags `r2` y `mape`, y los compara con los dos límites. Si ambos pasan, mueve el alias `production` a esa versión. Si uno falla, escribe el motivo y termina con código 1, lo que hace fallar el job.

Al ejecutarlo contra un registry local donde la versión 3 tiene las métricas del RandomForest de esta serie, el script la promociona con los límites por defecto. Con `--max-mape 15.0` no, y escribe este reporte:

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

**Fíjate en esos valores por defecto:** un R² mínimo de 0.40 y un MAPE máximo de 30% son laxos. Frenan un modelo roto, no uno mediocre. Defínelos a partir del modelo que ya tienes en producción.

**`environment: production`:** si en GitHub le agregas revisores obligatorios a ese environment, el job espera a que una persona lo apruebe. Sin esa configuración, simplemente corre.

#### 6. Job 4: Smoke Test del API en Docker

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

**¿Por qué probar Docker en CI?**

**Escenario:** Agregas una dependencia de Python. Actualizas `pyproject.toml`. Pruebas en local. Funciona. El build de Docker falla porque la imagen del API instala desde `requirements.txt` y olvidaste actualizarlo.

**Con la prueba de Docker en CI:** Te enteras aquí, no en producción.

**Dos líneas que importan:**

- **`load: true`:** Buildx construye en su propio container, así que por defecto la imagen no aparece en el Docker local. Sin esta línea, `docker run` no encuentra `housing-mlops-api:test`.
- **`-p 8080:8080`:** el puerto en el que escucha el API. Si mapeas otro, el check nunca recibe respuesta.

**Qué demuestra y qué no:** el job acepta `healthy` o `degraded` como estado, y `/health` devuelve `degraded` cuando no hay modelo cargado. Entonces un check en verde significa que la imagen se construye y el servidor responde. Para probar también el modelo, exige `healthy` o envía una predicción real.

**Antes de confiar en la ruta manual, hay que arreglar dos cosas más:**

1. **Dónde caen los artifacts.** `upload-artifact` toma como raíz la carpeta común de todas las rutas, aquí `cap2-end_to_end`, y la quita de los nombres. Los jobs 3 y 4 descargan en `path: .`, así que los archivos terminan fuera de esa carpeta, donde no los buscan ni la promoción ni el volumen de Docker. Con `path: ${{ env.WORKING_DIR }}` vuelven a su lugar.
2. **`uv` en el job de Docker.** Llama a `uv run` para leer el archivo de health, pero nunca instala `uv`, a diferencia de los otros jobs. Agrega el paso de setup o usa `python3` directamente.

#### 7. Resumen del Pipeline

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

`if: always()` hace que corra incluso cuando algo falló. Un segundo paso, "Enforce final status", marca la ejecución como fallida si falló el gate, o si pediste entrenamiento o promoción y no terminó bien. En un push normal los demás jobs aparecen como `skipped`, y está bien.

**Es la "torre de control" de tu pipeline.**

### Manejo de Versiones: Cuándo Actualizar las GitHub Actions

Seguro notaste tags de versión como `@v6`, `@v7`, `@v3`. Veámoslo con un poco de filosofía.

#### Las Actions Que Usamos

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

#### La Filosofía de Fijar Versiones

**Tres opciones:**

1. **Una rama (`@main`)**
   - **A favor:** Siempre lo último
   - **En contra:** Un breaking change puede romper tu pipeline a las 3 AM

2. **Una versión mayor (`@v6`)**
   - **A favor:** Recibes correcciones, y los breaking changes esperan a la siguiente mayor
   - **En contra:** El tag se puede mover, así que confías en quien lo controla

3. **Un SHA de commit completo**
   - **A favor:** El código no puede cambiar sin que lo sepas. Es lo que recomienda la guía de seguridad de GitHub
   - **En contra:** Actualizas a mano, o dejas que lo haga Dependabot

**Este pipeline usa versiones mayores.** Es un equilibrio razonable aquí. Para un workflow con credenciales de producción, es más seguro fijar por SHA.

#### Cuándo Actualizar

**Actualiza de inmediato:**
1. **Se anuncia una vulnerabilidad** (te avisa GitHub Dependabot)
2. **Una action queda obsoleta** (GitHub muestra avisos en la UI de Actions)
3. **Un bug afecta tu workflow** (revisa los Issues de la action)

**Nunca actualices a ciegas:** una versión mayor nueva de `auth` puede romper tu acceso a la nube, y una de las actions de artifacts puede cambiar cómo quedan los archivos. Lee las notas de la versión y prueba en una rama:

```bash
# Crear la rama
git checkout -b chore/update-actions

# Editar .github/workflows/mlops-complete-pipeline.yml
# y subir una action a la vez

# Push, abrir un pull request y mirar el quality gate
git push origin chore/update-actions
```

El quality gate solo usa tres de estas actions. Para probar las demás, lanza una ejecución manual desde la rama.

### Lo Que CI/CD Resuelve en MLOps

**Sin CI/CD:**
- El síndrome de "funciona en mi máquina"
- Tests inconsistentes (alguien se salta pytest para ahorrar tiempo)
- No hay historial de qué se validó y cuándo
- Cada persona del equipo tiene su propio ritual

**Con este workflow:**
- Las mismas validaciones corren en cada pull request
- Entrenar desde CI usa el mismo comando que en tu laptop
- Un modelo solo recibe el alias `production` si pasa los límites
- Cada ejecución deja sus inputs, logs y resultados en la UI de Actions

**Lo que no hace:** desplegar. Construye y prueba la imagen del API con `push: false`, y nada aquí la publica en Cloud Run. Volver a un modelo anterior tampoco es un `git revert`: mueves el alias en el registry y reinicias el API ([sección 9.5](#wandb-vs-mlflow)).

### El Valor Real: Reconstruir un Modelo Viejo

Esta es la prueba definitiva de un sistema de MLOps:

**Escenario:** Un modelo desplegado hace 8 meses se comporta raro. Tienes que investigarlo.

**Pregunta:** ¿Puedes recrearlo?

**Lo que te da este workflow por sí solo:** no alcanza. Los artifacts se borran a los 30 días, y con ellos el registry en SQLite y el archivo del modelo.

**Lo que tienes que guardar en un lugar permanente:**
1. **El commit:** recupera el código, `config.yaml` y `uv.lock`
2. **Los hiperparámetros y la semilla:** en el registry, en un tracking server que sobreviva al runner
3. **Los datos de entrenamiento:** los archivos Parquet exactos, por ejemplo con Object Versioning en el bucket
4. **El ID del sweep:** `f73ao31m` en nuestro caso, para ver qué más se probó

Con esas cuatro cosas puedes reentrenar y comparar las métricas nuevas con las viejas. Sin la tercera, entrenas la misma receta con otros datos.

**Sin esto:** Buscas en Slack, archivos locales, notebooks viejos. Adivinas. Te equivocas. Te rindes.

### Filosofía Final: Automatiza Todo Lo Que Lamentarás Hacer a Mano

**Una buena regla:**

Si una tarea:
1. Se hace más de dos veces, Y
2. Tiene más de 3 pasos, Y
3. Sus fallos cuestan caro (modelo equivocado en producción, deployment roto)

**→ Automatízala.**

Este workflow automatiza:
- Linting, formato y tests
- Los siete steps del pipeline, de la descarga al registro
- La promoción, con límites en las métricas
- El build de Docker y un health check básico

**Lo que no automatiza:**
- El deployment a producción
- El etiquetado de datos (sigue necesitando criterio humano)
- El análisis de interpretabilidad (es exploratorio, no determinista)

**La línea entre lo automático y lo manual no es arbitraria: está donde terminan los procesos deterministas y empieza el criterio humano.**

---

<a name="mlops-value-proposition"></a>
## 9. El Valor de MLOps: Por Qué Esto Importa

### La Pregunta Central

"¿Por qué debería invertir tiempo en todo esto cuando puedo entrenar un modelo en un notebook en 30 minutos?"

Esta es la pregunta que todo MLOps engineer ha escuchado. La respuesta corta: **porque el notebook no escala.**

La respuesta larga es lo que cubre esta sección.

### El Problema Real: Research Code vs Production Code

#### Research Code (Notebook)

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

**Problemas:**
- No reproducible (orden de ejecución importa)
- No testeable
- No versionable (git diffs son ilegibles)
- No escalable (qué pasa con 100GB de datos?)
- No auditable (qué params usaste?)

#### Production Code (Este Pipeline)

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

**Beneficios:**
- Reproducible (mismos datos, config, dependencias y semilla)
- Testeable (funciones puras, mocking)
- Versionable (git diff legible)
- Portable (el mismo comando corre en una laptop o en CI)
- Auditable (MLflow tracking)

### Valor #1: Modularización de Código

#### Por Qué Importa

**Escenario:** Tu modelo tiene bug en preprocessing. En notebook, el preprocessing está mezclado con feature engineering, entrenamiento y evaluación en 300 líneas.

**En este pipeline:**

```bash
# Bug está en preprocessing → solo editas src/data/02_preprocessing_and_imputation/
# Lo compruebas → pytest tests/
# Fixeas → reejecutas solo steps 02-07, no 01
```

**Lo que te ahorras:** Leer 300 líneas para encontrar las 20 que importan, y descargar los datos otra vez.

#### Separation of Concerns

Este pipeline separa:

1. **Data steps (01-04):** Producen artifacts reutilizables
2. **Model steps (05-07):** Consumen artifacts, producen modelos
3. **API:** Consume modelos, produce predicciones
4. **Frontend:** Consume API, produce UX

**Beneficio:** Equipos pueden trabajar en paralelo. El data scientist modifica feature engineering sin tocar el API. El frontend engineer modifica UI sin entender Random Forests.

### Valor #2: Working with Artifacts

#### El Problema: "¿Dónde está el model_final_v3.pkl?"

Sin artifact management:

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

**Problemas:**
- No sabes qué hiperparámetros usa cada uno
- No sabes qué métricas logró
- No sabes con qué datos se entrenó
- Rollback = buscar el archivo correcto

#### La Solución: Artifact Storage + Metadata

**1. Google Cloud Storage para datos:**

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

**Beneficios:**
- **Separación:** Los steps siguientes leen `01-raw/` y nunca lo editan, así que siempre puedes reejecutar el pipeline desde ahí
- **Rutas conocidas:** Cada step lee y escribe en una ruta fija. La otra cara es que una ejecución nueva sobrescribe la anterior: activa Object Versioning en el bucket si quieres conservar ambas
- **Compartir:** Todo el equipo accede a los mismos datos, no "envíame el CSV por Slack"

**Lo que falta en ese árbol:** el imputer y el scaler ya ajustados. El pipeline guarda los datos transformados, no los objetos que los transformaron, y eso tiene consecuencias cuando el API debe repetir los mismos pasos ([sección 10.5](#api-architecture)).

**2. MLflow para modelos:**

```python
# El step 07 registra tres cosas de forma explícita
mlflow.log_params(params)      # n_estimators=128, max_depth=23, ...
mlflow.log_metrics(metrics)    # mape=20.4002, r2=0.78339, ...
mlflow.sklearn.log_model(model, "model")

# Cargar la versión que tiene el alias "production"
model = mlflow.sklearn.load_model("models:/housing_price_model@production")
```

`log_model` guarda el modelo y sus dependencias. Los hiperparámetros y las métricas están ahí porque el código los registra: si lo olvidas, nadie lo hace por ti.

**Beneficios:**
- **Versiones incrementales:** v1, v2, v3, con aliases (`staging`, `production`) que apuntan a una de ellas
- **Metadata rica:** Sabes exactamente qué es cada versión
- **Rollback simple:** Apuntas `production` a la versión anterior y reinicias el API
- **Comparación:** MLflow UI muestra una tabla que compara las versiones

**3. W&B para experimentos:**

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

**Beneficios:**
- **Visualización:** Plots interactivos de cómo cada hiperparámetro afecta métricas
- **Colaboración:** Tu equipo ve tus experimentos en real-time
- **Trazabilidad:** Cada run tiene su propia página con su configuración y sus resultados

### Valor #3: Pipeline Architecture

#### Por Qué Un Pipeline, No Un Script

**Script único (run_all.py):**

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

**Problemas:**
- Si falla en train_model(), reejecutas TODO (incluyendo download lento)
- No puedes ejecutar solo feature engineering para experimentar
- No puedes reutilizar la salida de un step que sí terminó
- No hay checkpoints intermedios

**Pipeline modular:**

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

**Beneficios:**
- **Ejecución selectiva:** Solo reejecutas lo que cambió
- **Debugging rápido:** Testeas un step aislado
- **Checkpointing:** Si falla step 05, steps 01-04 ya están hechos

#### El Contrato Entre Steps

Cada step:
- **Input:** Path a artifact en GCS (ejemplo: `data/02-processed/housing_processed.parquet`)
- **Output:** Path a nuevo artifact en GCS (ejemplo: `data/03-features/housing_features.parquet`)
- **Side effects:** Logs a MLflow/W&B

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

Este **contrato** permite que cada step sea:
- Testeado independientemente
- Desarrollado por diferentes personas
- Reemplazado sin afectar otros steps

### Valor #4: Production-Ready vs Research Code

#### Checklist de Production-Ready

| Feature | Research Code | Este Pipeline |
|---------|---------------|---------------|
| **Versionamiento** | Git (mal, notebooks) | Git + GCS + MLflow |
| **Testing** | Manual ("lo corrí una vez") | pytest + CI |
| **Configuración** | Hardcoded | YAML versionado |
| **Secretos** | Expuestos en código | .env + GitHub Secrets |
| **Logs** | print() statements | Logging estructurado |
| **Monitoring** | "Espero que funcione" | Logs de predicciones en W&B + revisión de drift en GitHub Actions |
| **Deployment** | Copiar un pickle | Imagen probada en CI, publicada a mano |
| **Rollback** | Panic debugging | Mover un alias en MLflow y reiniciar |
| **Documentación** | README desactualizado | Código autodocumentado + Markdown en MLflow |
| **Colaboración** | "Ejecuta estas 10 celdas en orden" | `make run-pipeline` |

#### El Costo Real de No Hacer MLOps

**Escenario:** Un modelo en producción tiene bug que causa predicciones incorrectas.

**Sin MLOps (Research Code):**
1. **Detectarlo:** lo reporta un usuario
2. **Reproducirlo:** buscar qué código y qué datos se usaron
3. **Contenerlo:** encontrar el pickle anterior, si alguien lo guardó
4. **Fixearlo:** correr el notebook en local
5. **Desplegarlo:** SSH, copiar el pickle, reiniciar el server, probar a mano

**Con MLOps (Este Pipeline):**
1. **Detectarlo:** los logs de predicciones y la revisión de drift te dan la oportunidad de verlo primero
2. **Contenerlo:** apuntar el alias `production` a la versión anterior y reiniciar el API
3. **Reproducirlo:** el registry tiene los hiperparámetros, las métricas y el ID del sweep
4. **Fixearlo:** cambias un step, y el quality gate lo valida
5. **Desplegarlo:** una ejecución manual del workflow ya construyó la imagen y comprobó que arranca

El proyecto no mide cuánto toma cada camino, así que no hay una cifra honesta de horas ahorradas. La diferencia que importa es el orden: con un registry puedes contener el problema **antes** de entenderlo.

### Valor #5: Decisiones Respaldadas por Datos

#### El Anti-Pattern

"Usé Random Forest con `n_estimators=100` porque eso es lo que hace todo el mundo."

**Problema:** No tienes evidencia de que es la mejor opción.

#### Este Pipeline

Cada decisión tiene métricas cuantificables:

**1. Imputación:**
- Comparó 4 estrategias (mediana, media, KNN, IterativeImputer) ocultando valores conocidos de `total_bedrooms` y prediciéndolos
- IterativeImputer ganó con un RMSE de 48.80 habitaciones, contra 450.53 de la mediana y 65.48 de KNN

**2. Feature Engineering:**
- Probó K de 2 a 20 para los clusters geográficos
- K=2 tuvo el silhouette score más alto (0.7562), así que el pipeline lo eligió

**3. Selección de modelo:**
- El step 05 comparó los candidatos con el mismo split, y **GradientBoosting obtuvo mejores resultados**: MAPE de 16.98% y R² de 0.8378
- El modelo que sigue esta serie es el RandomForest: MAPE de 20.40% y R² de 0.7834
- El repo no registra por qué se mantuvo RandomForest. Es un hueco: la comparación está, el motivo no

**4. Hyperparameter Tuning:**
- Sweep bayesiano `f73ao31m`, minimizando MAPE (la configuración del repo pasó a wMAPE después)
- Mejor run, `5q1840qa`: `n_estimators=128, max_depth=23, min_samples_split=9, min_samples_leaf=9, max_features=log2`

**Beneficio:** Seis meses después, cuando el stakeholder pregunta "¿por qué usamos este modelo?", puedes mostrar qué se comparó y por cuánto. Y el tercer punto es la lección: las métricas no responden solas esa pregunta. **Escribe también el motivo**, en la descripción de la versión del modelo.

### El ROI de MLOps

**Inversión inicial:**
- Setup de GCS, MLflow, W&B y CI/CD
- Refactoring del código de notebook a un pipeline modular

**Retorno:**
- Menos tiempo buscando qué código, datos y parámetros produjeron un modelo
- Menos pasos manuales entre un cambio y una imagen probada
- Los engineers nuevos empiezan por `make run-pipeline`, no por la memoria de alguien
- Confianza del equipo: "Espero que funcione" → "Sé qué validé"

**¿Se paga solo?** Depende de cada cuánto reentrenas, cuántas personas tocan el código y cuánto te cuesta una mala predicción. Para un modelo que entrenas una vez, un notebook puede bastar. Mide tu propio antes y después: el tiempo para reproducir un modelo y el tiempo para volver a la versión anterior son dos buenos puntos de partida.

### La Lección Final Para MLOps Engineers

**No es sobre las herramientas.** Puedes reemplazar:
- GCS → S3 → Azure Blob
- MLflow → Neptune → Comet
- W&B → TensorBoard → MLflow
- GitHub Actions → GitLab CI → Jenkins

**Es sobre los principios:**

1. **Modularización:** Código en módulos testeables, no notebooks monolíticos
2. **Artifact Management:** Datos y modelos versionados, no `model_final_v3.pkl`
3. **Automatización:** CI/CD elimina toil
4. **Observabilidad:** Logs, métricas, tracking
5. **Reproducibilidad:** Mismos datos, código y semilla → mismo modelo
6. **Decisiones data-driven:** Cada elección respaldada por métricas, y con su motivo escrito

**Cuando entiendes esto, eres un MLOps engineer. Cuando lo implementas, eres un buen MLOps engineer.**

---

<a name="wandb-vs-mlflow"></a>
## 9.5. W&B vs MLflow: Por Qué Ambos, No Uno u Otro

### La Pregunta Incómoda

"¿Por qué tienes Weights & Biases Y MLflow? ¿No son lo mismo?"

Esta pregunta revela un malentendido fundamental sobre lo que hace cada herramienta. No son competidores—son **aliados con responsabilidades diferentes**. Entender esto separa un data scientist que experimenta de un MLOps engineer que construye sistemas.

La respuesta corta: **W&B es tu laboratorio de investigación. MLflow es tu cadena de producción.**

La respuesta larga es lo que cubre esta sección, con ejemplos del código real de este proyecto.

---

### El Problema Real: Experimentación vs Governance

#### Fase 1: Experimentación (muchos runs, casi todos descartables)

Cuando estás en fase de experimentación:
- Corres decenas de sweep runs probando combinaciones de hiperparámetros
- Necesitas ver **en tiempo real** cómo evoluciona cada run
- Quieres comparar visualmente 20 runs simultáneos
- Necesitas ver plots de convergencia, distribuciones de features, confusion matrices
- El logging no puede frenar el entrenamiento

**Lo que usa este proyecto:** Weights & Biases

#### Fase 2: Governance y Deployment (pocos modelos, cada uno importa)

Cuando subes un modelo a producción:
- Necesitas versiones numeradas (v1, v2, v3)
- Necesitas marcar cuál está en staging y cuál en producción
- Necesitas metadata rica (¿qué hiperparámetros? ¿qué datos? ¿qué commit?)
- Necesitas un API para cargar modelos (`models:/housing_price_model@production`)
- Necesitas un rollback simple (apuntar `production` a la v2)

**Lo que usa este proyecto:** MLflow Model Registry

**La verdad incómoda:** Hoy cada herramienta puede hacer parte del trabajo de la otra. W&B tiene un registry, y MLflow funciona con optimizadores como Optuna. Así que esto es una elección, no una obligación.

---

### Cómo Este Proyecto Usa W&B

#### 1. Hyperparameter Sweep (Step 06): Bayesian Optimization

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

**Esta es la configuración actual del repo.** `f73ao31m`, el sweep del modelo de esta serie, corrió antes del cambio de métrica: minimizó `mape`.

**Una advertencia sobre este diseño:** el sweep elige al ganador con el conjunto de test, y reportamos las métricas en ese mismo conjunto. Son un poco optimistas. Lo correcto es elegir con cross-validation o con un split de validación, y tocar el test una sola vez.

**Lo que W&B nos da aquí:**

1. **Bayesian Optimization**: W&B construye un modelo probabilístico con los runs previos y lo usa para elegir los próximos hiperparámetros. No es random ni es una grilla.

2. **Early Termination (Hyperband)**: W&B puede detener un run que va mal en ciertos puntos de control. La configuración lo pide, pero **aquí no hace nada**: Hyperband cuenta cuántas veces un run registra la métrica, y cada uno de los nuestros la registra una sola vez, al final, cuando el bosque ya está entrenado. Tiene sentido en modelos que reportan avance, como una red neuronal por epochs.

3. **Parallel Coordinates Plot**: Una vista interactiva de qué combinaciones de hiperparámetros van con qué resultado.

![Gráfico de coordenadas paralelas de W&B de un sweep de RandomForest: cada línea es un run que cruza los ejes max_depth, min_samples_leaf, max_features, MAE y RMSE, con color según el RMSE, de 50,000 a 74,000](/mlops/img/optimization.png)

*Un sweep de RandomForest de este proyecto en W&B. La captura no muestra el ID del sweep, así que no se puede vincular con `f73ao31m`: tómala como un ejemplo del gráfico.*

   **Cómo leerlo:** cada línea es un run, y su color es el RMSE. En esta captura, casi todos los runs con el RMSE más bajo pasan por valores pequeños de `min_samples_leaf` (1 a 3), y los peores por 5 o más. `max_depth` los separa mucho menos. Es una pista de dónde seguir buscando, no la prueba de un óptimo.

4. **Logging que no espera a la red**: `wandb.log()` escribe en un archivo local, y un proceso aparte lo sube.

**¿Y MLflow?** Cubre buena parte de esto: registra búsquedas de Optuna, su UI también tiene coordenadas paralelas, y sus llamadas de logging aceptan `synchronous=False`. Lo que no te da es el servicio alojado que reparte los hiperparámetros a cada agente. Para eso usamos W&B.

---

#### 2. Real-Time Monitoring: Ver Runs Mientras Corren

En el dashboard web de W&B puedes:
- Ver todos los runs del sweep en una tabla interactiva
- Filtrar por una métrica y quedarte solo con los runs que te interesan
- Comparar unos cuantos runs side-by-side
- Revisar si el mejor resultado sigue mejorando o ya se estancó

**Cuándo sirve:** lanzas un sweep y te vas por un café. Desde el teléfono ves que los mejores runs comparten un rango estrecho de `max_depth`. Detienes el sweep, ajustas el rango y lo vuelves a lanzar.

**Valor:** Retroalimentación inmediata sin SSH al server, sin leer logs en terminal. La experimentación es **interactiva**, no batch.

---

#### 3. Artifact Tracking Ligero (Referencias a GCS)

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

**W&B no almacena el modelo**—solo guarda el URI `gs://...`. El modelo vive en GCS.

**Ventaja:** No pagas doble storage (GCS + W&B). W&B es el índice, GCS es el almacén.

---

### Cómo Este Proyecto Usa MLflow

#### 1. Model Registry (Step 07): Versiones y Aliases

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

**¿Por qué aliases y no stages?** Los tutoriales más viejos mueven un modelo por `None → Staging → Production → Archived`. MLflow marcó esos stages como obsoletos y los va a eliminar. Un **alias** es un nombre que apunta a una versión, y lo mueves cuando quieras. En este repo la configuración todavía dice `Staging` y `Production`, pero el código los convierte en los aliases `staging` y `production`.

**Lo que MLflow nos da aquí:**

1. **Versiones incrementales**: Cada modelo es la versión 1, 2, 3 de `housing_price_model`. No son IDs aleatorios.

2. **Aliases**: Ves de un vistazo qué hace cada versión. Por ejemplo:

   ```
   v2  ← production   (la que carga el API)
   v3  ← staging      (validándose)
   ```

3. **Una sola dirección para cargarlo**:

   ```python
   model = mlflow.sklearn.load_model("models:/housing_price_model@production")
   ```

   **No necesitas saber:**
   - Dónde está el modelo físicamente
   - Qué versión es (MLflow resuelve el alias)

4. **Rollback en una llamada**:

   ```python
   from mlflow import MlflowClient

   client = MlflowClient()

   # Problema: la v3 en producción tiene un bug. Volver a la v2:
   client.set_registered_model_alias("housing_price_model", "production", "2")
   ```

   **Después reinicia el API.** Carga el modelo una vez, al arrancar, y no vigila el registry. En una prueba con tres versiones en un registry local, después de mover el alias de la v3 a la v2, el modelo que ya estaba en memoria seguía respondiendo como v3, y una carga nueva respondió como v2.

5. **Metadata con Tags y Description**:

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

   **Resultado:** 6 meses después, cuando un stakeholder pregunta "¿qué modelo está en producción?", abres MLflow UI y está ahí, no en un hilo de Slack perdido. También es el lugar para el motivo que el repo no registra: por qué este modelo y no el GradientBoosting.

**¿Y W&B?** También tiene su propio Registry, con versiones, aliases y lineage. Aquí funcionaría. Lo que inclina la balanza hacia MLflow en este proyecto es que la misma herramienta ya lanza el pipeline, y que puedes alojarla tú.

---

#### 2. Pipeline Orchestration (main.py)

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

**Cada step es su propio run de MLflow**, con los parámetros que recibió. Si quieres ver toda la ejecución como un árbol, abre un run padre alrededor de las llamadas y MLflow vincula los steps con él:

```python
with mlflow.start_run(run_name="end_to_end_pipeline"):
    ...  # aquí van las llamadas mlflow.run(...), que aparecen como runs hijos
```

El `main.py` actual no lo hace, así que los steps aparecen uno tras otro en la lista.

**W&B tiene su propia forma de lanzar jobs** (Launch), pero aquí solo hace tracking: el que lanza es MLflow.

---

### La División del Trabajo en Este Proyecto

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

---

### El Flujo Completo: W&B → MLflow

**1. Experimentación (W&B)**

```bash
# Ejecutar el sweep
make run-sweep

# En W&B ves:
# - Una fila por run
# - Parallel coordinates plot
# - El mejor run: 5q1840qa (dry-sweep-5)
```

**Output:** `best_params.yaml`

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

El step 06 escribe este archivo en `src/model/06_sweep/`. El de aquí es el del RandomForest, que el repo guarda en `src/model/07_registration/`: la copia de `06_sweep/` la sobrescribió un sweep posterior de GradientBoosting. Otra vez el problema de las rutas fijas.

**2. Registration (MLflow)**

```bash
# Step 07 lee best_params.yaml
python main.py 'main.execute_steps=[07_registration]'

# Step 07:
# 1. Entrena el modelo con best_params
# 2. Lo registra como versión 3 de housing_price_model
# 3. Le pone el alias "staging"
# 4. Guarda la metadata (incluyendo sweep_id)
```

**3. Validación en Staging**

```bash
# El API carga la versión con el alias "staging"
docker run -p 8080:8080 \
  -e MLFLOW_TRACKING_URI=https://mlflow.example.com \
  -e MLFLOW_MODEL_NAME=housing_price_model \
  -e MLFLOW_MODEL_STAGE=Staging \
  housing-api:latest

# Correr tests, validar métricas, revisar predicciones
```

**4. Promoción a Producción**

```python
from mlflow import MlflowClient

client = MlflowClient()

candidate = client.get_model_version_by_alias("housing_price_model", "staging")
client.set_registered_model_alias("housing_price_model", "production", candidate.version)

# Reiniciar el API para que cargue la versión nueva
```

En el repo no lo haces a mano: `scripts/promote_model.py` revisa antes los límites de la sección 8.

**5. Si algo falla:**

```python
# Volver a la versión anterior, y reiniciar el API
client.set_registered_model_alias("housing_price_model", "production", "2")
```

Anota qué versión estaba en producción antes de promocionar. MLflow mueve el alias, pero no te guarda uno "anterior".

---

### Por Qué Ambos, en Este Proyecto

**Pregunta:** "¿Puedo usar solo W&B?"

**Respuesta:** Sí. W&B Registry cubriría las versiones y los aliases. Tendrías que:
- Cambiar cómo carga el modelo el API
- Lanzar los steps de otra forma, porque aquí lo hace `mlflow.run()`

**Pregunta:** "¿Puedo usar solo MLflow?"

**Respuesta:** Sí. Tendrías que:
- Reemplazar el sweep con Optuna o algo parecido, y registrar cada prueba
- Alojar tú el tracking server si el equipo quiere verlo desde cualquier lugar

**Entonces, ¿por qué ambos?** Porque cada uno nos ahorra construir algo. El precio son dos lugares donde mirar y dos juegos de credenciales. Si empiezas de cero, empieza con uno y agrega el otro cuando lo eches de menos.

---

### El Costo Real

**W&B:**
- Un servicio alojado, con un plan gratuito y planes de pago por usuario. Revisa los límites y el precio en su página antes de decidir: cambian

**MLflow:**
- Open source, gratis
- Pagas el hosting: un servidor, una base de datos y el storage de los artifacts
- Y el tiempo de mantenerlo, que casi nunca aparece en la comparación

**Cómo compararlos:** no empieces por la suscripción. Empieza por lo que tu equipo ya opera. Si tienes a alguien que mantiene servidores, MLflow sale barato. Si no, puede que lo barato sea el servicio alojado.

---

### La Lección Para MLOps Engineers

**No elijas herramientas por hype o popularidad.** Elige por **responsabilidades claras**:

1. **Experimentación rápida e interactiva:** W&B, Neptune, Comet
2. **Registry y deployment:** MLflow, W&B Registry, Seldon, BentoML
3. **Artifact storage:** GCS, S3, Azure Blob (no herramientas de tracking)

**Este proyecto usa:**
- **W&B:** Para el sweep bayesiano y los logs de predicciones
- **MLflow:** Para el registry y para lanzar los steps
- **GCS:** Para los datos y los modelos

**Hay algo de redundancia. Lo que importa es saber qué recibes a cambio.**

Cuando entiendes esto, dejas de preguntar "¿W&B o MLflow?" y empiezas a preguntar "¿qué problema estoy resolviendo?"

**Esa es la diferencia entre usar herramientas y construir sistemas.**

---

<a name="docker-mlflow"></a>
## 10. Docker y MLflow: Containerización del Ecosistema Completo

### La Arquitectura de Tres Containers

Este proyecto utiliza **tres Dockerfiles distintos**, cada uno optimizado para su propósito específico:

1. **Pipeline Container (`Dockerfile`)**: Ejecuta el pipeline completo de entrenamiento con MLflow tracking
2. **API Container (`api/Dockerfile`)**: Sirve predicciones con FastAPI en producción
3. **Streamlit Container (`streamlit_app/Dockerfile`)**: Proporciona interfaz web interactiva

Esta separación no es accidental—es una decisión arquitectónica que refleja los diferentes requisitos de cada componente.

---

### 1. Pipeline Container: Entrenamiento con MLflow Tracking

#### Dockerfile del Pipeline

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

#### Decisiones Técnicas Críticas

**1. Por Qué `gcc` y `g++`**

```dockerfile
RUN apt-get install -y gcc g++ git curl
```

Están ahí para los paquetes que tienen que compilar código C/C++ al instalarse. Los grandes (numpy, scipy, scikit-learn) publican wheels ya compilados para Linux, así que con `python:3.12-slim` en una arquitectura común muchas veces no los necesitas. Importan cuando una dependencia no tiene wheel para tu plataforma o tu versión de Python.

**Trade-off:** Una imagen más grande a cambio de no quedarte atascado en "error: command 'gcc' failed". Prueba a quitarlos: si el build pasa, no los necesitas.

**2. Layer Caching Strategy**

```dockerfile
# Copy requirements first for better caching
COPY pyproject.toml ./
COPY requirements.txt* ./
RUN pip install ...

# Copy application code AFTER
COPY . .
```

Docker cachea layers. Si cambias código Python pero no dependencias, Docker reutiliza la layer de instalación, que es la lenta, y solo recopia el código.

**Sin esta optimización:** Cada cambio de código requiere reinstalar todas las dependencias.

**3. Directory Creation for MLflow**

```dockerfile
RUN mkdir -p mlruns outputs models
```

MLflow usa `mlruns/` para los artifacts cuando no hay un servidor remoto. La carpeta no tiene que existir antes, MLflow la crea. Tenerla en la imagen deja claro dónde montar el volumen.

**`outputs/`**: Para plots y análisis intermedios
**`models/`**: Para checkpoints de modelos antes de subir a GCS

#### Cómo Habilitar MLflow Tracking

**Opción 1: MLflow Local (Default)**

Si no defines `MLFLOW_TRACKING_URI`, `main.py` usa un archivo SQLite, `mlflow.db`, junto al código. Ahí van los runs, las métricas y el registry:

```bash
docker run --env-file .env housing-pipeline:latest

# MLflow escribe en /app/mlflow.db dentro del container
```

**Limitación:** Ese archivo vive en el container. Cuando borras el container, pierdes el historial y las versiones registradas.

**Opción 2: MLflow Remote Tracking Server**

Para persistir runs, configura un servidor MLflow separado:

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

El `docker-compose.yaml` del repo no incluye este servidor; esta es una forma de agregarlo. Tres detalles:

- **La versión:** 3.8.1 es la del `uv.lock` del proyecto. Mantén el cliente y el servidor cerca: el Dockerfile del pipeline instala desde `pyproject.toml`, que solo pide `mlflow>=2.10.0`, así que fíjala ahí también.
- **`--allowed-hosts`:** sin esto, MLflow 3.8.1 responde `403 Invalid Host header` a quien lo llame `mlflow:5000`, que es justo el nombre que usa el pipeline.
- **`127.0.0.1` en el puerto:** el servidor no tiene login. Así solo tu máquina puede abrir la UI.

Para guardar los artifacts en GCS y no en el volumen, cambia `--artifacts-destination` a `gs://your-bucket/mlflow` y construye una imagen con `google-cloud-storage` instalado: la oficial no lo trae.

**Configuración en el código:**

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

**Opción 3: MLflow en Cloud (Producción)**

Puedes alojar ese mismo servidor en Cloud Run. Esto es un punto de partida, no algo que incluya el repo:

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

**Lo que no deberías saltarte:**

- **`--no-allow-unauthenticated`:** con un MLflow público, cualquiera que tenga la URL puede leer tus experimentos y mover el alias `production`. Deja el acceso en manos de IAM.
- **`--set-secrets`:** la dirección de la base de datos lleva una contraseña. Va en Secret Manager, no en el comando ni en una variable de entorno visible.
- **Una base de datos externa:** el disco de Cloud Run desaparece con cada instancia, así que SQLite no sirve aquí. PostgreSQL sí.
- **`--allowed-hosts=*`:** aceptable aquí solo porque IAM ya filtra quién entra. Cuando sepas la URL del servicio, pon ese host.

Los clientes necesitan un identity token para entrar. Para una prueba desde tu máquina:

```bash
export MLFLOW_TRACKING_URI=$(gcloud run services describe mlflow-server \
  --region us-central1 --format 'value(status.url)')
export MLFLOW_TRACKING_TOKEN=$(gcloud auth print-identity-token)
```

Ese token vence, así que un pipeline largo tiene que renovarlo.

#### Ejecución del Pipeline Container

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

**Volume Mounts (`-v`)**: El primero conserva la base de datos con los runs y el registry; el segundo, los artifacts. Montar solo `mlruns/` no alcanza, porque el historial está en la base de datos.

---

### 2. API Container: Inference en Producción

#### Dockerfile del API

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

#### Decisiones Técnicas Críticas

**1. Menos Paquetes del Sistema**

Comparado con el pipeline container:
- **No instala `gcc`/`g++`**: Sus dependencias vienen como wheels ya compilados
- **No instala `git`**: No clona repos
- **Solo `curl`**: Para el healthcheck

**Por qué importa:** Menos que descargar en cada build y push, y menos software que mantener actualizado. Lo que no hace es bajar la factura de Cloud Run: pagas la CPU y la memoria que le **asignas** al servicio, y según Google el tamaño de la imagen no cuenta para la memoria ni para el tiempo de arranque.

**2. Health Check Nativo**

```dockerfile
HEALTHCHECK --interval=30s --timeout=10s --start-period=40s --retries=3 \
    CMD curl -f http://localhost:8080/health || exit 1
```

Docker marca el container como "unhealthy" si el endpoint `/health` falla 3 veces consecutivas. Lo ves en `docker ps`, y Compose puede usarlo para ordenar el arranque. Docker no reinicia el container por eso: `restart: unless-stopped` solo reacciona cuando el proceso termina.

**Cloud Run y Kubernetes no usan esta instrucción.** Tienen sus propios probes, y se configuran aparte. El repo lo hace en `api/cloudrun.yaml`:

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

**start-period=40s**: Durante los primeros 40 segundos los fallos no cuentan. Le da tiempo al API para cargar el modelo.

**Una trampa de este `/health`:** cuando el modelo no carga, responde `degraded` pero con un código 200. Para los probes, ese container está sano. Si no quieres recibir tráfico sin modelo, devuelve un 503 en ese caso.

**3. Port Configuration Flexible**

```dockerfile
ENV PORT=8080
CMD exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT}
```

Cloud Run inyecta `PORT` como env var (8080 por defecto, pero puedes cambiarlo). El API debe leer este valor, no hardcodearlo.

**`exec`**: Reemplaza el shell process con uvicorn, permitiendo que Docker envíe signals (SIGTERM) directamente a uvicorn para graceful shutdown.

#### Cómo el API Carga el Modelo

El API tiene **tres estrategias de carga de modelo** con fallback automático:

```
1. MLflow Registry   si MLFLOW_MODEL_NAME está definido
        ↓ falla
2. GCS               si GCS_BUCKET está definido
        ↓ falla
3. Archivo local     LOCAL_MODEL_PATH
```

El código está en la [sección 10.5](#api-architecture). Desde afuera, lo único que eliges son las variables de entorno.

**Configuración con env vars:**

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

---

### 3. Streamlit Container: Frontend Interactivo

#### Dockerfile de Streamlit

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

#### Decisiones Técnicas Críticas

**1. Configuración Embedded**

```dockerfile
RUN echo '...' > .streamlit/config.toml
```

En un container, Streamlit tiene que escuchar en `0.0.0.0` y no intentar abrir un navegador (headless mode). En lugar de commitear un archivo `config.toml` al repo, lo generamos en build time.

**Ventajas:**
- Un archivo menos en el repo
- Configuración versionada con el Dockerfile

**Ojo con una línea:** el archivo pide `enableCORS = false` junto con `enableXsrfProtection = true`. Streamlit no acepta esa pareja y vuelve a activar la protección CORS. Para esta app está bien, así que puedes borrar la línea.

**2. Health Check de Streamlit**

```dockerfile
HEALTHCHECK CMD curl -f http://localhost:8501/_stcore/health || exit 1
```

Streamlit expone `/_stcore/health` automáticamente. Este endpoint retorna 200 si la app está running.

**3. Tema Personalizado**

```toml
[theme]
primaryColor = "#FF4B4B"
backgroundColor = "#FFFFFF"
secondaryBackgroundColor = "#F0F2F6"
textColor = "#262730"
```

El tema define los colores de botones, backgrounds, etc. Esto da consistencia visual sin necesidad de CSS custom en cada componente.

#### Cómo Streamlit Se Conecta al API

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

**Configuración de la URL del API:**

```bash
# Docker Compose: Usa service name
docker-compose up
# Streamlit automáticamente recibe API_URL=http://api:8080

# Local development: Usa localhost
API_URL=http://localhost:8080 streamlit run app.py

# Production: Usa Cloud Run URL
API_URL=https://housing-api-xyz.run.app streamlit run app.py
```

---

### Docker Compose: El API y el Frontend Juntos

El container de entrenamiento no está aquí: corre, termina y deja un modelo. Compose mantiene los dos servicios que se quedan encendidos.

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

**Decisiones Críticas:**

**1. Network Isolation**

```yaml
networks:
  - mlops-network
```

Ambos containers están en la misma red Docker, permitiendo que Streamlit llame al API usando `http://api:8080` (service name como hostname).

**Sin esto:** Tendrías que usar `http://host.docker.internal:8080` (solo funciona en Docker Desktop) o la IP del host.

**2. Volume Mount Read-Only**

```yaml
volumes:
  - ./models:/app/models:ro
```

El API monta `models/` en **read-only mode (`:ro`)**. El container puede leer el modelo pero no modificarlo.

**Por qué:** Seguridad. Si el container es comprometido, un atacante no puede sobrescribir ese archivo desde adentro. Aquí importa más de lo normal porque el modelo es un pickle, y cargar un pickle ejecuta código.

**3. Dependency Order**

```yaml
depends_on:
  - api
```

Docker Compose inicia el container del API antes que el de Streamlit.

**Limitación:** Escrito así, `depends_on` solo espera a que el container **inicie**, no a que el API esté **listo**. Como el API ya tiene un healthcheck, puedes pedirlo:

```yaml
depends_on:
  api:
    condition: service_healthy
```

Este es el frontend, antes y después de pedir una predicción:

![Formulario de Streamlit con los campos de un bloque: edad mediana 18, 880 habitaciones, un mapa de California con la ubicación y el botón Predict House Price](/mlops/img/app1.png)

![Resultado en Streamlit: un valor predicho de $337,393.51, un gráfico de radar que compara el bloque con valores típicos y la tabla con los datos enviados](/mlops/img/app2.png)

*Los datos de esta captura no son los del ejemplo con `curl` de la sección 10.5, por eso el precio es distinto.*

---

### Comando Completo de Ejecución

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

---

### Lo Que Esta Arquitectura Resuelve

**Sin containers:**
- "Funciona en mi máquina" syndrome
- Dependencias conflictivas (Python 3.9 vs 3.12)
- Setup manual en cada ambiente (dev, staging, prod)

**Con esta arquitectura:**
- **Reproducibilidad:** La misma imagen corre en tu laptop, en CI y en producción. Si la reconstruyes, fija las versiones y la imagen base, o tendrás otra distinta
- **Isolation:** API no interfiere con Streamlit, pipeline no interfiere con API
- **Deployment:** `docker push` → `gcloud run deploy`
- **Rollback:** Desplegar el tag de la imagen anterior. Para el modelo, mover el alias
- **Observability:** Un endpoint de health y los logs en un solo lugar

**El valor real:** No tienes que configurar virtual environments, systemd o nginx en cada servidor. Docker no elimina el resto del trabajo: secretos, permisos, redes y monitoreo siguen siendo tuyos.

---

<a name="api-architecture"></a>
## 10.5. Arquitectura del API: FastAPI en Producción

### Por Qué Esta Sección Importa

Has visto pipelines de entrenamiento, sweep de hiperparámetros, y model registry. Pero **un modelo pasa la mayor parte de su vida sirviendo predicciones, no entrenando.**

Un API mal diseñado es el cuello de botella entre un modelo excelente y un producto útil. Esta sección desmenuza cómo este proyecto construye su API, y señala lo que todavía le falta.

---

### La Arquitectura General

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

**Decisión arquitectónica:** Separation of concerns por capas:

1. **Core**: Lógica de negocio (cargar modelo, logging, config)
2. **Routers**: Endpoints HTTP (rutas, validación de requests)
3. **Models**: Schemas de datos (Pydantic)

**Por qué no todo en `main.py`?** Porque cuando el API crece (agregar autenticación, rate limiting, múltiples modelos), cada capa se extiende independientemente sin tocar el resto.

---

### 1. Lifespan Management: El Patrón Que Evita Latencia en Primera Request

#### El Problema Que Resuelve

**Anti-pattern común:**

```python
# BAD: Cargar modelo en cada request
@app.post("/predict")
def predict(features):
    model = pickle.load(open("model.pkl", "rb"))  # En cada request
    return model.predict(features)
```

**Problemas:**
- La primera request espera a que cargue el modelo
- Todas las demás también (no hay caching)
- 10 requests concurrentes → 10 copias del modelo en memoria

#### La Solución: asynccontextmanager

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

**Lo que hace:**

1. **Startup (antes de `yield`):**
   - Carga el modelo en memoria, **una sola vez**
   - Inicializa el W&B logger
   - Pasa ambos al router y los guarda en `app.state`

2. **Running (mientras está detenido en `yield`):**
   - Todas las requests usan el modelo que ya está en memoria

3. **Shutdown (después de `yield`):**
   - Cierra el run de W&B, que envía lo que quede pendiente

**Trade-off:** El API tarda más en arrancar, y un modelo nuevo no entra hasta que lo reinicias. A cambio, ninguna request paga la carga del modelo.

**¿Qué tan rápido es?** El repo no incluye una prueba de carga, así que no hay un número que citar. Mide el tuyo con tu modelo y tu máquina: el tamaño del bosque y la CPU lo cambian mucho.

---

### 2. Configuration Management: Pydantic Settings con Prioridades

#### El Pattern: Settings-as-Code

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

**Por qué Pydantic Settings:**

1. **Type Safety**: `settings.VERSION` es `str`, no `Optional[Any]`
2. **Validation**: Los valores se convierten y se validan al arrancar, no en la primera request. Si agregas `PORT: int` y alguien escribe `PORT=abc`, el API no arranca
3. **Auto .env loading**: No tienes que llamar a `load_dotenv()`
4. **Default values**: `LOCAL_MODEL_PATH` tiene uno, y un `MLFLOW_MODEL_NAME` vacío significa "salta MLflow"

**Uso en código:**

```python
from app.core.config import Settings

settings = Settings()  # Lee env vars + .env

if settings.MLFLOW_MODEL_NAME:  # Type-safe check
    model = load_from_mlflow(settings.MLFLOW_MODEL_NAME)
```

#### La Estrategia de Prioridades (Cascade Fallback)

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

**Configuración por ambiente:**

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

**Valor:** Un solo codebase, múltiples ambientes. No hay `if ENVIRONMENT == "production"` en el código.

**Cuidado con un fallback silencioso:** `LOCAL_MODEL_PATH` siempre tiene un valor. Si MLflow falla en producción y la imagen tiene un pickle viejo en esa ruta, el API lo sirve y solo deja un warning en los logs. Revisa `model_version` en la respuesta, o `/api/v1/model/info`, después de cada despliegue.

---

### 3. Model Loader: Multi-Source con Fallback Inteligente

#### La Arquitectura del Loader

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

#### Decisiones Técnicas Críticas

**1. Por Qué MLflow Es Priority 1**

```python
# MLflow load
model = mlflow.sklearn.load_model("models:/housing_price_model@production")
```

**Ventajas sobre GCS/Local:**
- **Model URI abstrae storage**: El modelo puede estar en S3, GCS, HDFS—MLflow lo resuelve
- **Alias resolution**: `production` resuelve a la versión a la que lo apuntaste
- **Metadata incluida**: Junto al modelo, MLflow guarda su `requirements.txt`, y la versión tiene sus métricas y tags
- **Rollback simple**: Mueves el alias, reinicias el API

**2. GCS Como Fallback (No Primary)**

```python
# GCS load
from google.cloud import storage
client = storage.Client()
bucket = client.bucket("my-bucket")
blob = bucket.blob("models/trained/housing_price_model.pkl")
model_bytes = blob.download_as_bytes()
model = pickle.loads(model_bytes)
```

**Por qué no primary:**
- **No hay versiones del modelo:** `models/trained/housing_price_model.pkl` es siempre el "latest"—no puedes cargar v1 vs v2 sin cambiar el path
- **No metadata:** Solo obtienes el pickle, sin sus métricas ni su origen
- **No aliases:** Nada dice qué archivo es staging y cuál es producción

**Cuándo usar GCS como primary:**
- MLflow no está disponible (outage)
- Setup simple (solo un modelo, no necesitas registry)
- Budget constraint (evitar hosting de MLflow)

**3. Local Como Last Resort**

```python
# Local load
with open("models/trained/housing_price_model.pkl", "rb") as f:
    model = pickle.load(f)
```

**Solo para:**
- Desarrollo local (no quieres depender de GCS/MLflow)
- Debugging (modelo roto en GCS, testeas con una copia local)
- CI/CD (el smoke test de Docker monta el modelo que acaba de entrenar)
- Docker Compose, que en este repo lo usa como fuente principal

**En producción es mejor no depender de él**: nada te dice qué versión es ese archivo.

**4. Preprocessing Dentro del API**

```python
self._preprocessor = HousingPreprocessor()

def predict(self, features: pd.DataFrame) -> np.ndarray:
    processed_features = self._preprocessor.transform(features)
    predictions = self._model.predict(processed_features)
    return predictions
```

**Por qué crítico:** El modelo espera 14 columnas en un orden fijo. El cliente envía 9. `HousingPreprocessor` hace tres cosas para pasar de unas a otras:

1. **One-hot encoding** de `ocean_proximity`: 5 columnas
2. **`cluster_label`:** un KMeans con 10 clusters, ajustado al arrancar con 1,000 puntos **sintéticos** repartidos por California
3. **Orden de columnas:** el mismo que en el entrenamiento

**Lo que no hace es la parte importante.** El entrenamiento pasa las 8 columnas numéricas por un `StandardScaler`, y el API las envía **sin escalar**. El modelo aprendió a dividir en valores como 0.5 o -1.2 y recibe 880 habitaciones. No falla: responde con un precio, y el precio está mal.

Medido con las 4,128 filas del conjunto de test:

| Lo que recibe el modelo | MAPE |
|---|---|
| Features exactamente como en el entrenamiento | 20.40% |
| Escaladas, pero con el cluster sintético del API | 20.44% |
| Lo que envía hoy el API (sin escalar) | 107.01% |

El cluster sintético casi no influye. La falta del scaler deja el API inservible para decisiones reales. Se llama **training-serving skew**, y la [Parte 3](/es/post/anatomia-pipeline-mlops-parte-3/#production-patterns) explica de dónde viene y cómo se arregla: guardando el preprocesamiento ajustado junto con el modelo.

**Opciones de implementación:**

**A) Preprocessing en el API (este proyecto):**
```python
# Cliente envía raw features
{"ocean_proximity": "NEAR BAY", "longitude": -122.23, ...}

# API aplica preprocessing
processed = preprocessor.transform(raw_features)

# Modelo recibe features procesadas
predictions = model.predict(processed)
```

**B) Preprocessing en el cliente (mal para APIs públicos):**
```python
# Cliente debe saber exact preprocessing
processed = client_side_preprocessing(raw_features)  # ¿Qué hace esto?

# API solo hace inference
predictions = model.predict(processed)
```

**Trade-offs:**

| Approach | Ventaja | Desventaja |
|----------|---------|------------|
| **Preprocessing en API** | Cliente no necesita saber preprocessing | El API debe repetir exactamente los pasos del entrenamiento |
| **Preprocessing en cliente** | API simple | Cada cliente debe repetirlos exactamente |

**Para APIs públicos:** Siempre preprocessing en el API. Los clientes no deben conocer detalles internos del modelo.

**Para APIs internos:** Depende. Si el cliente es otro servicio que controlas, puedes hacer preprocessing ahí, pero entonces tienes dos lugares donde se puede desviar.

---

### 4. Request/Response Validation: Pydantic Schemas

#### El Anti-Pattern: Validación Manual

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

**Problemas:**
- Código repetitivo y frágil
- Errores inconsistentes (`"missing longitude"` vs `"longitude is required"`)
- No hay documentación automática (OpenAPI)
- Difícil de testear

#### La Solución: Pydantic Schemas

Este es el archivo que deja fuera el `.gitignore` del repo. Si lo clonaste, créalo con las clases de esta sección.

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

**Lo que esto da automáticamente:**

1. **Validación de tipos:**
   ```json
   {"longitude": "not a number"}  // Rechazado: 422
   ```

2. **Validación de rangos:**
   ```json
   {"longitude": -200}  // Rechazado: 422, "Input should be greater than or equal to -180"
   ```

3. **Validación custom:**
   ```json
   {"ocean_proximity": "INVALID"}  // Rechazado: 422, "ocean_proximity must be one of: ..."
   ```

4. **Documentación automática en `/docs`:**
   - Swagger UI muestra todos los fields
   - Descriptions, constraints, ejemplos
   - Try-it-out funciona out-of-the-box

5. **Serialización type-safe:**
   ```python
   features = HousingFeatures(**request_json)
   features.longitude  # Type: float (no Optional[Any])
   ```

#### Batch Predictions Support

```python
class PredictionRequest(BaseModel):
    """Request model for single or batch predictions."""

    instances: List[HousingFeatures] = Field(
        ...,
        description="List of housing features for prediction",
        min_length=1  # Al menos una instancia
    )
```

**Uso:**

```json
{
  "instances": [
    {"longitude": -122.23, ...},  // Predict house 1
    {"longitude": -118.45, ...},  // Predict house 2
    {"longitude": -121.89, ...}   // Predict house 3
  ]
}
```

**Por qué soportar batch:**
- **Menos llamadas HTTP:** Una request con 100 casas en lugar de 100 requests, cada una con sus headers y su validación
- **Inference eficiente:** El bosque predice toda la tabla en una llamada

**Trade-off:** Un batch muy grande tarda más, usa más memoria y puede llegar a un timeout. El repo no pone límite; conviene agregar uno:

```python
instances: List[HousingFeatures] = Field(
    ...,
    min_length=1,
    max_length=100  # Elige el tuyo midiendo
)
```

#### Response Schema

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

`confidence_interval` siempre es `null`: el API no calcula ninguno. El campo está ahí para cuando lo haga.

**`model_version` en response:** Crucial para debugging, pero mira qué contiene. Si el modelo vino de un archivo, es el nombre del archivo (`housing_price_model`). Si vino de MLflow, es la dirección con el alias (`models:/housing_price_model@production`). **Ninguno te dice el número de versión**, y el alias se mueve. Si necesitas saber cuál respondió, resuelve el alias al cargar el modelo y devuelve el número.

---

### 5. Router Pattern: Endpoints y Error Handling

#### La Estructura del Router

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

**Por qué `prefix="/api/v1"`:**

```
/api/v1/predict  ← Versión 1 del API
/api/v2/predict  ← Versión 2 (breaking changes)
```

Puedes correr ambas versiones simultáneamente durante migración:
- Clientes legacy usan `/api/v1/`
- Clientes nuevos usan `/api/v2/`
- Retiras v1 cuando ya nadie la usa

**Sin versionamiento:** Breaking change → todos los clientes se rompen al mismo tiempo.

#### El Endpoint Principal: POST /api/v1/predict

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

**Por qué `def` y no `async def`:** El repo lo declara con `async def`, y conviene cambiarlo. `model.predict()` mantiene ocupada la CPU y no tiene ningún `await`, así que dentro de un `async def` bloquea el event loop: mientras corre una predicción, el API no le responde a nadie más, ni siquiera a `/health`. Con un `def` normal, FastAPI lo ejecuta en un hilo aparte.

**Decisiones de error handling:**

| Código | Quién lo devuelve | Cuándo |
|---|---|---|
| **422** | FastAPI, antes de entrar a la función | El cuerpo no cumple el schema: falta un campo, un error de tipo o de rango, un `ocean_proximity` inválido |
| **400** | Nuestro `except ValueError` | Los datos pasaron el schema pero el preprocessing los rechazó |
| **500** | Nuestro `except Exception`, o no hay modelo cargado | Algo se rompió de nuestro lado |

**Por qué distinguirlos:**
- **400 y 422:** Culpa del cliente. Enviar lo mismo otra vez no ayuda.
- **500:** Culpa del servidor. El cliente puede reintentar.

**Qué queda registrado en W&B:** El 400 y el 500 que salen de la predicción. El 422 **nunca llega a nuestro código**, así que si un cliente envía `ocean_proximity="INVALID"` mil veces, W&B no se entera. Para contarlos, agrega un handler de `RequestValidationError` o mira los access logs.

---

### 6. W&B Logging: Observability en Producción

#### Por Qué Loguear Predicciones

**Pregunta:** "¿Para qué loguear cada predicción si ya tengo logs de uvicorn?"

**Respuesta:** Los logs de uvicorn te dicen:
- Qué endpoint se llamó
- HTTP status code
- Cuánto tardó

Los logs de W&B te dicen:
- **Qué features** se usaron
- **Qué predicción** se hizo
- **Distribución de predicciones** (¿están todas en el mismo rango? ¿hay outliers?)
- **Tiempo de respuesta** de cada request
- **Errores** dentro de la predicción

**Ejemplo:** Un stakeholder reporta "las predicciones están muy altas últimamente". Abres W&B y ves que `prediction/mean` subió, y que también subió el `median_income` que envían los clientes.

**Conclusión posible:** No cambió el modelo; cambiaron las preguntas. Los clientes están consultando zonas más caras. Sin los datos de entrada junto a las predicciones, empezarías buscando un bug en el código.

#### La Implementación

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

**Por qué `job_type="api-inference"`:** En W&B puedes filtrar por job type, así las predicciones de producción no se mezclan con los runs de entrenamiento. El step de registro, por ejemplo, usa `registration`.

**Por qué `reinit=True`:** Permite iniciar otro run de W&B en el mismo proceso, por ejemplo cuando los tests arrancan la aplicación varias veces.

**Qué pasa con las requests grandes:** Con más de 100 casas solo registra los agregados: cantidad, media, mínimo y máximo. **No es una muestra de las primeras 100**: el detalle no se guarda. Si quieres una muestra, recorre `features[:100]` y quita el `if`.

**¿Frena la respuesta?** `wandb.log()` escribe en un archivo local y un proceso aparte lo sube, así que no espera a la red. Tampoco es gratis: una request con 100 casas hace 101 llamadas.

**Antes de registrar datos de usuarios:** aquí son características de un bloque. Si tu modelo recibe datos personales, decide qué le envías a un tercero antes de activar esto.

#### Qué Mirar en el Dashboard

| Métrica | Qué es | Qué buscar |
|---|---|---|
| `prediction/count` | Casas en cada request (no requests por minuto) | Un cambio en cómo usan el API los clientes |
| `prediction/mean` | Precio medio en la request | Un salto sin cambios en los datos de entrada |
| `performance/response_time_ms` | Tiempo de preprocessing y predicción | Una subida lenta, o picos con batches grandes |
| `error/type` | Errores dentro de la predicción | Cualquier repetición |

Aquí no hay umbrales de alerta porque este API no tiene tráfico real del cual sacarlos. Déjalo correr unos días, mira qué es normal para ti y defínelos desde ahí. Para las requests por minuto y la latencia total, usa las métricas de Cloud Run o de tu load balancer.

Y recuerda el skew: con el scaler ausente, este dashboard mostraría precios estables, creíbles y equivocados. **Registrar predicciones no te dice si son correctas.** Para eso tienes que compararlas con precios reales.

---

### 7. CORS y Security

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

**Lo que hace CORS:** Le dice al **navegador** qué otros sitios web pueden leer las respuestas de este API desde su JavaScript. Si tienes un frontend web, agrega su dominio a la lista y deja fuera a los demás.

**Lo que CORS no hace:** Proteger el API. `curl`, un script u otro servidor lo ignoran por completo. No impide que alguien gaste tu cuota, envíe basura o intente una denegación de servicio. Nuestro Streamlit tampoco lo necesita, porque llama al API desde el servidor, no desde el navegador.

**Lo que sí lo protege, y este proyecto todavía no tiene:**
- **Autenticación:** IAM en Cloud Run, o una API key
- **Rate limiting:** en un gateway o un load balancer
- **Límites:** un tamaño máximo de batch y un número máximo de instancias

**Por qué `allow_credentials=False`:** Este API no usa cookies ni sesiones, así que no hay motivo para que el navegador las envíe.

---

### 8. El Flujo Completo de Una Request

**Request:**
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

**El viaje interno:**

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

**Response** (con el modelo cargado desde un archivo local):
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

**No te fíes de ese precio.** Es la respuesta real del API, y está sesgada por la falta del scaler. Con las features escaladas como en el entrenamiento, el mismo modelo da **405,361.77 dólares** para este bloque, y el valor en el dataset es **452,600**. Por eso 80 y 880 habitaciones pueden dar la misma respuesta: sin escalar, ambas quedan muy por encima de cualquier umbral que aprendió el modelo.

Un código 200, un JSON válido y un número creíble. Eso es lo que hace peligroso este tipo de error, y la [Parte 3](/es/post/anatomia-pipeline-mlops-parte-3/#production-patterns) trata de cómo detectarlo.

---

### 9. Lo Que Esta Arquitectura Logra

**Sin esta arquitectura (API naive):**
- Cargar modelo en cada request
- Validación manual propensa a errores
- Sin observability (debugging es adivinar)
- Sin versionamiento de API (breaking changes rompen clientes)

**Con esta arquitectura:**
- **Arranque:** El modelo se carga una vez, y las requests lo encuentran en memoria
- **Validación:** Pydantic rechaza las requests mal formadas antes de que lleguen al modelo
- **Observability:** W&B guarda los datos de entrada, las predicciones y los errores
- **Maintainability:** Separation of concerns (core/routers/models)
- **Versionamiento:** `/api/v1/` permite evolucionar el API sin romper clientes

**Lo que falta antes de una producción real:**
- Aplicar el scaler del entrenamiento, que es lo primero que hay que arreglar
- Autenticación y rate limiting
- Una prueba de carga, para saber cuánto aguanta cada instancia
- Un `/health` que falle cuando no hay modelo

**El valor real:** Cada request es independiente, así que puedes agregar instancias detrás de un load balancer sin cambiar el código. Cuántas necesitas te lo dirá una prueba de carga, no la arquitectura.

---

## Navegación

**[← Parte 1: Pipeline y Orquestación](/es/post/anatomia-pipeline-mlops-parte-1/)** | **[Parte 3: Testing, Training/Serving Skew y Preparación para Producción →](/es/post/anatomia-pipeline-mlops-parte-3/)**

En la Parte 3 cubriremos:
- Estrategias de selección de modelos y parámetros
- Testing: Fixtures, mocking y coverage real
- Patrones de producción (Transform Pattern, Data Drift, Feature Stores)
- Checklist de Production Readiness

