---
translationKey: "mlops-anatomy-2"
title: "El último eslabón entre un precio y sus datos no coincidía"
date: 2026-01-13
lastmod: 2027-01-01
draft: false
tags: ["mlops", "mlflow", "optuna", "uv", "docker", "fastapi", "github-actions"]
categories: ["MLOps", "Engineering"]
author: "Carlos Daniel Jiménez"
description: "Parte 2: una API devuelve un precio y el rastro lleva hasta la versión del modelo, la búsqueda de hiperparámetros y los datos, todo en MLflow. Qué eslabón se rompió al probarlo y qué sigue sin comprobar nadie."
series: ["Anatomía de un Pipeline MLOps"]
editorialNote:
  date: "29 de diciembre de 2026"
  text: "Este artículo se reescribió. La versión anterior describía el proyecto en febrero de 2026, con la búsqueda en Weights & Biases y una API que preparaba mal los datos. Ahora todo queda en MLflow, la API está corregida y las cifras vienen de una corrida nueva. Las Partes 1, 3 y 4 siguen describiendo el repositorio de febrero."
images: ["/img/social/mlops-part-2.png"]
socialImageAlt: "El último eslabón entre un precio y sus datos no coincidía"
gist:
  holds: "Desde la línea `model_version` de una respuesta se puede volver a las 60 pruebas y a los datos de entrenamiento, y la API da los mismos 4.128 precios que el entrenamiento, con diferencias de menos de una millonésima de dólar."
  fails: "Que cualquier cambio futuro se note. La huella de los datos solo mira las primeras 10.000 filas, y el paso 5 todavía elige el algoritmo con los datos de test."
  who: "El proyecto es mío. La mayoría de los commits de diciembre de 2026 en el código se escribieron con Claude, y esos commits lo dicen. El que arregla el preprocesamiento de la API no menciona a Claude."
readerGuide:
  summary: "A partir de un precio que devuelve la API se puede llegar a la versión del modelo, a las 60 pruebas entre las que se eligió y a los datos con los que se entrenó. Al recorrer ese camino por primera vez, el último eslabón no coincidía, y al poner un servidor de por medio, la API no arrancaba. Ninguna de las dos cosas hizo fallar el pipeline."
  scope: "Un solo proyecto, el de California Housing de esta serie, con una corrida completa del 29 de diciembre de 2026 en un portátil y con un emulador de Google Cloud Storage. La API no tiene tráfico real ni prueba de carga, y el despliegue en Cloud Run no se probó."
  resources:
    - label: "Los 73 runs de la corrida, exportados de MLflow (JSON)"
      url: "/research/mlops-part-2/runs.json"
---

> **La serie:** [← Parte 1: ganó gradient boosting y se registró un random forest](/es/post/anatomia-pipeline-mlops-parte-1/) | **Parte 2 (actual)** | [Parte 3: el mismo precio con 880 habitaciones que con 80 →](/es/post/anatomia-pipeline-mlops-parte-3/) | [Parte 4: el chequeo de drift compara el dataset consigo mismo →](/es/post/anatomia-pipeline-mlops-parte-4/)

Un distrito junto a la bahía de San Francisco entra por la API de este proyecto y sale convertido en 445.521,63 dólares. El valor que trae el dataset es 452.600. Junto al precio viene una línea más:

```json
{
  "predictions": [{"predicted_price": 445521.6260711843, "confidence_interval": null}],
  "model_version": "models:/housing_price_model/1"
}
```

Supongamos que dentro de seis meses alguien pregunta de dónde salió ese número. ¿Con qué datos se entrenó el modelo? ¿Contra qué otros compitió? ¿Quién decidió que era el mejor, y mirando qué?

La respuesta debería estar escrita, y para encontrarla tendría que bastar esa última línea. Cuando la seguí por primera vez, llegué hasta el final y el último eslabón no coincidía.

<a name="wandb-vs-mlflow"></a>
## Un solo lugar donde mirar

Hasta hace poco este proyecto guardaba su historia en dos sitios. Weights & Biases tenía la búsqueda de hiperparámetros y los registros de la API; MLflow, las versiones del modelo. Para ir de una versión a la búsqueda que la produjo había que copiar un identificador de una herramienta y pegarlo en la otra, con dos juegos de credenciales. La primera versión de esta parte defendía ese reparto: W&B para experimentar y MLflow para gobernar los modelos.

Ahora todo queda en MLflow. Una corrida del pipeline es un árbol: un run padre, un hijo por cada uno de los siete pasos y, dentro de los pasos 5 y 6, un run (el registro que hace MLflow de una ejecución) por cada modelo que se probó. La del 29 de diciembre tiene 73 y tardó 57 minutos, de los que 40 se fueron en comparar algoritmos y 16 en la búsqueda.

```
end_to_end_pipeline
├── 01_download_data
├── 02_preprocessing_and_imputation
├── 03_feature_engineering
├── 04_segregation              huella de train y de test
├── 05_model_selection
│   ├── RandomForest            y otros cuatro algoritmos
│   └── ...
├── 06_sweep                    ganador: trial-059
│   ├── trial-000
│   └── ...                     60 pruebas
└── 07_registration             versión 1, alias staging
```

El cambio tiene un costo. W&B te da la página alojada y puedes mirar la búsqueda desde el teléfono. Con MLflow ese servidor lo pones tú y lo mantienes tú. Para un equipo sin nadie que cuide servidores, W&B puede seguir siendo la opción barata. Aquí pesó más poder responder la pregunta sin cambiar de herramienta.

<a name="mlops-value-proposition"></a>
## Del precio a los datos

`models:/housing_price_model/1` es un nombre y un número. Con eso, el cliente de MLflow recorre el resto:

```python
from mlflow import MlflowClient

client = MlflowClient()

version = client.get_model_version("housing_price_model", "1")
registration = client.get_run(version.run_id)
sweep = client.get_run(registration.data.params["sweep_id"])
winner = client.get_run(sweep.data.tags["best_run_id"])

for entry in registration.inputs.dataset_inputs:
    print(entry.dataset.name, entry.dataset.digest)
```

La versión lleva al run que la registró. Ese run guarda el identificador de la búsqueda, y la búsqueda, el de la prueba ganadora. `dataset_inputs` trae la huella de los datos: un resumen corto que MLflow calcula a partir de su contenido. El paso 4, que separa los datos en entrenamiento y test, anota la suya. Si las dos coinciden, el modelo se entrenó con ese reparto y no con otro.

Este fue el resultado:

```
version       1 ['staging'] GradientBoosting wMAPE 14.52
registration  6c300ed2 commit efc7f8c
sweep         e2f05f14 60 trials, winner trial-059
train data    ebedb5e0 same as step 04: False
```

`False`. El paso 4 había anotado `59a58052` para el mismo archivo.

Los datos eran los mismos, fila por fila. Al repartirlos, las filas quedan desordenadas y cada una conserva su número original. El paso 4 calculaba la huella con esos números, y el archivo Parquet se guarda sin ellos. Los pasos siguientes leían el archivo, con filas numeradas de nuevo desde cero, y obtenían otra huella. El arreglo es renumerar las filas antes de guardar, y con él los tres pasos anotan `ebedb5e0`.

Me interesa el error por lo callado que era. Los dos registros existían, los dos eran correctos a su manera y nada fallaba. Sin comparar uno con otro, habría escrito aquí que el modelo se podía rastrear hasta sus datos. Ahora lo comprueba un test, que guarda un reparto, lo vuelve a leer y exige la misma huella.

La huella también tiene límites. Para una tabla de pandas, MLflow 3.8.1 mira solo las primeras 10.000 filas, además del número de filas y los nombres de las columnas. El conjunto de entrenamiento tiene 16.512, así que un cambio en la última pasaría inadvertido. Y la huella reconoce los datos, no los guarda: el archivo vive en una ruta fija del bucket, y la próxima corrida lo sobrescribe si no activas el versionado de objetos.

<a name="model-choice"></a>
## Quién eligió este modelo, y mirando qué

El paso 5 compara cinco algoritmos. El error es el MAPE, el porcentaje promedio en que se equivoca cada predicción, medido en los 4.128 distritos de test:

| Algoritmo | MAPE en test | Tiempo |
|---|---:|---:|
| GradientBoosting | 16,98 % | 18 min |
| RandomForest | 17,59 % | 22 min |
| DecisionTree | 20,76 % | 5 s |
| Ridge | 28,87 % | menos de 1 s |
| Lasso | 28,87 % | menos de 1 s |

Los tiempos son de un portátil que hacía otras cosas a la vez, y sirven solo para comparar órdenes de magnitud.

El paso 6 toma al ganador y busca mejores hiperparámetros con [Optuna](https://optuna.org/), que usa las pruebas anteriores para proponer la siguiente. Aquí cambió algo más importante que la herramienta. En febrero, la búsqueda elegía al ganador con los datos de test, y después reportaba el error en esos mismos datos. Ahora cada candidato se evalúa por validación cruzada, solo con los datos de entrenamiento, y el test se usa una vez, al final, con el ganador:

```python
# src/model/06_sweep/main.py (simplificado)
def objective(trial):
    params = suggest_params(trial, search_space)
    scores = []
    with mlflow.start_run(run_name=f"trial-{trial.number:03d}", nested=True):
        mlflow.log_params(params)
        for fold, (fit, validation) in enumerate(folds.split(x_train)):
            model = train_model(x_train.iloc[fit], y_train.iloc[fit], params)
            scores.append(wmape(model, x_train.iloc[validation], y_train.iloc[validation]))
            trial.report(np.mean(scores), step=fold)
            if fold + 1 < cv_folds and trial.should_prune():
                raise optuna.TrialPruned()
        mlflow.log_metric("cv_wmape", np.mean(scores))
    return np.mean(scores)
```

La búsqueda minimiza el wMAPE, una variante que no castiga tanto los errores en los distritos baratos. La mejor prueba, `trial-059`, obtuvo 15,00 en validación cruzada y 14,52 en test. Su MAPE es 16,64 %.

En febrero, la búsqueda anterior había llegado a 16,55 %. Es un número mejor, y me fío más del nuevo: aquel se eligió mirando la respuesta. De todos modos, la diferencia es de una décima y las dos búsquedas exploraron de forma distinta, así que no dice nada sobre qué herramienta busca mejor.

Tampoco conviene exagerar lo que ganó la búsqueda. Pasó de 16,98 % a 16,64 % en 16 minutos. La mejor prueba fue además la última de las 60, de modo que puede haber algo mejor un poco más allá.

El código de arriba también descarta pronto a los candidatos malos: si después de la primera de tres particiones uno va peor que la mediana, se abandona. Ocho de las 60 pruebas terminaron así. En la configuración anterior había un mecanismo parecido que nunca actuó, porque cada prueba informaba su resultado una sola vez, al final. Aquí actúa y ahorra poco: esas ocho gastaron 28 segundos, y completarlas habría costado, según calculo, cerca de un minuto más.

Queda un hueco. El paso 5 todavía elige el algoritmo con los datos de test, y el paso 3 ajusta el escalado con todos los distritos, incluidos los de test. El 16,64 % sigue siendo, por eso, algo optimista.

<a name="docker-mlflow"></a>
## El servidor que nadie había puesto en medio

Todo lo anterior funciona con una base SQLite y una carpeta en el mismo disco. En cuanto la API vive en otra máquina, o en un contenedor, hace falta un servidor:

```bash
mlflow server --host 0.0.0.0 --port 5000 \
  --backend-store-uri sqlite:////data/mlflow.db \
  --artifacts-destination /data/artifacts \
  --allowed-hosts 'localhost:*,host.docker.internal:*'
```

La base de datos guarda los runs y las versiones, y la otra carpeta, los modelos. Las dos tienen que sobrevivir al proceso: si el servidor corre en un contenedor sin un volumen, el historial se borra con él. `--allowed-hosts` lleva los nombres con los que lo van a llamar, porque MLflow rechaza los demás. Este servidor no pide contraseña y escucha en toda la red, así que no lo expongas sin algo delante que controle quién entra.

Con ese servidor en medio, la API dejó de arrancar. El pipeline había registrado el modelo sin una queja, y el contenedor llevaba 45 segundos intentando descargarlo sin dar un error.

La causa era la dirección. El paso 7 registraba el modelo como `runs:/<run_id>/model`, su lugar de siempre dentro del run. MLflow 3 guarda los modelos aparte. Con archivos locales encuentra el camino igual. A través del servidor, la descarga respondía 500 y el cliente volvía a intentarlo. `log_model` devuelve la dirección correcta, y bastaba con usarla:

```python
# src/model/07_registration/main.py (simplificado)
logged = mlflow.sklearn.log_model(pipeline, name="model")
version = client.create_model_version(
    name="housing_price_model",
    source=logged.model_uri,      # antes: f"runs:/{run_id}/model"
    run_id=run_id,
    model_id=logged.model_id,
)
client.set_registered_model_alias("housing_price_model", "staging", version.version)
```

Con el cambio, la API arrancó en 3 segundos. Las versiones ya registradas conservan la dirección vieja, y hay que registrarlas de nuevo.

### Las mismas versiones en todas partes

La imagen de la API llegó a instalar MLflow 3.19.0 mientras el entrenamiento usaba 3.8.1. Cada imagen resolvía sus propias dependencias, y el `requirements.txt` de la API no fijaba la versión de MLflow. Ahora las tres imágenes, los tests y el portátil instalan desde el mismo `uv.lock`, y cada imagen toma solo el grupo de dependencias que necesita:

```dockerfile
COPY --from=ghcr.io/astral-sh/uv:0.12.17 /uv /bin/uv
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-install-project --only-group serve
```

`--frozen` obliga a usar lo que dice el archivo, sin resolver nada de nuevo. Como el `uv.lock` está en la raíz del proyecto, la imagen se construye desde ahí: `docker build -f api/Dockerfile .`

<a name="api-architecture"></a>
## La API ya no prepara los datos por su cuenta {#el-api-ya-no-prepara-los-datos-por-su-cuenta}

En febrero, este mismo distrito recibía 352.009,54 dólares de la API y 405.361,77 si los datos se preparaban como en el entrenamiento. La API tenía su propia versión del preprocesamiento, sin el escalado, y respondía con un código 200, el de una petición que salió bien. La [Parte 3](/es/post/anatomia-pipeline-mlops-parte-3/#production-patterns) mide ese error y explica de dónde sale.

Ahora lo que se registra es un solo objeto, con el preprocesamiento ajustado y el modelo dentro. La API le pasa los nueve campos tal como llegan. Para comprobarlo, envié los 4.128 distritos de test al contenedor y comparé cada precio con el que da el modelo durante el entrenamiento. Son iguales en todos, salvo diferencias por debajo de una millonésima de dólar. El MAPE es 16,64 % por los dos caminos.

La línea `model_version` también cambió. Antes devolvía el alias, `models:/housing_price_model@production`, y un alias es una etiqueta que se pasa de una versión a otra. Ahora la API averigua a qué número apunta cuando carga el modelo, y responde con el número.

Volver a una versión anterior es mover el alias y reiniciar:

```python
client.set_registered_model_alias("housing_price_model", "production", "1")
```

El reinicio no es opcional. Moví `staging` de la versión 1 a la 2 con la API encendida, y siguió contestando `models:/housing_price_model/1`. Después de reiniciar, contestó la 2. Al menos lo dice: cada respuesta lleva la versión que la calculó, aunque el registro ya apunte a otra.

### La API también deja su rastro {#el-api-también-deja-su-rastro}

Con una dirección de MLflow en `MLFLOW_TRACKING_URI`, la API abre un run cada vez que arranca, en un experimento aparte, `housing-api-predictions`, y le pone como etiqueta la versión que cargó. Por cada petición anota cuántos precios dio, la media, el mínimo y el máximo, el ingreso medio de los distritos y cuánto tardó. No guarda los datos de cada distrito. Si la variable está vacía, que es como viene en el repositorio, no anota nada.

Sirve para ver que los precios subieron, y si también subió el ingreso de los distritos consultados. No dice si los precios son correctos. Para eso hace falta el valor real, que casi siempre llega más tarde, o nunca.

Hay otra respuesta que tranquiliza más de la cuenta. Si el modelo no carga, la API arranca igual y `/health` contesta `{"status": "degraded", "model_loaded": false}` con un código 200. Un orquestador que solo mira el código lo da por sano. Si no quieres enviarle tráfico en ese estado, tiene que devolver un 503.

<a name="github-actions"></a>
## Lo que GitHub Actions no comprueba

Cada pull request instala las dependencias del `uv.lock`, pasa el linter y corre los tests. Uno de ellos entrena un modelo pequeño con datos sintéticos, lo sirve y exige que los precios coincidan. El error de febrero ya no pasaría por ahí.

Entrenar, promocionar y probar la imagen solo corre cuando alguien lo pide, y ese camino todavía tiene huecos:

- **No hay un servidor de MLflow.** Cada ejecución empieza con un registro vacío y numera desde 1. El fallo de la dirección del modelo no lo habría visto.
- **Busca el modelo donde no está.** El paso 7 lo escribe dentro de su propia carpeta, y el workflow lo espera en `models/trained/`.
- **La prueba de Docker acepta `degraded`.** Una imagen que no carga ningún modelo la pasa.
- **Promocionar no espera a esa prueba.** Las dos tareas dependen solo del entrenamiento, y el alias `production` puede moverse mientras la imagen falla.
- **Los límites son amplios.** Por defecto se aprueba cualquier modelo con un R² de 0,40 y un MAPE de hasta 30 %. Ridge y Lasso, los dos peores de la tabla, los cumplen.

El cuarto se arregla con una línea, y el tercero, exigiendo `healthy`. El primero pide decidir dónde va a vivir el registro, y de esa decisión depende casi todo lo demás de este artículo.

## Recorrer el camino al revés

Los dos fallos de esta corrida tienen algo en común. El pipeline terminó bien, los tests estaban en verde y los registros, completos. Aparecieron al usar esos registros para lo que se guardan: tomar un precio y tratar de volver hasta los datos, cargar el modelo desde otra máquina.

Pero ese camino se recorrió conociendo el proyecto. Falta tomar una respuesta cualquiera de la API, darle la línea `model_version` a alguien que no participó y ver hasta dónde llega. Y aunque llegue al final, allí lo espera una huella que miró 10.000 de las 16.512 filas de entrenamiento.

El código está en la [rama `cap2-end_to_end`](https://github.com/carlosjimenez88M/mlops-hand-on-ML-and-pytorch/tree/cap2-end_to_end/cap2-end_to_end) del repositorio, y los dos arreglos, en el [pull request 4](https://github.com/carlosjimenez88M/mlops-hand-on-ML-and-pytorch/pull/4).

---

**[← Parte 1: ganó gradient boosting y se registró un random forest](/es/post/anatomia-pipeline-mlops-parte-1/)** | **[Parte 3: el mismo precio con 880 habitaciones que con 80 →](/es/post/anatomia-pipeline-mlops-parte-3/)**
