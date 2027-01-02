---
translationKey: "mlops-anatomy-4"
title: "El chequeo de drift compara el dataset consigo mismo"
date: 2026-12-29T08:00:00-06:00
lastmod: 2027-01-01
draft: false
tags: ["mlops", "production", "data-drift", "monitoring"]
categories: ["MLOps", "Engineering"]
author: "Carlos Daniel Jiménez"
description: "Parte 4: Qué vigilar cuando un modelo ya está en producción. El drift con PSI y Kolmogorov-Smirnov, el error por segmento, cómo puede arrancar la API sin MLflow y por qué guardar cada request desde el primer día."
series: ["Anatomía de un Pipeline MLOps"]
images: ["/img/social/mlops-drift-check.png"]
socialImageAlt: "El chequeo de drift compara el dataset consigo mismo"
editorialNote:
  date: "29 de diciembre de 2026"
  text: "Este artículo describe el proyecto en febrero de 2026, cuando la API registraba sus cifras en Weights & Biases. El error de la API ya se arregló ([pull request 1](https://github.com/carlosjimenez88M/mlops-hand-on-ML-and-pytorch/pull/1)) y esas cifras van ahora a MLflow, con el número de versión del modelo cuando lo carga del registry. Lo que propone esta parte seguía pendiente el 29 de diciembre de 2026: el chequeo de drift compara los mismos dos archivos y la API no guarda los requests. La [Parte 2](/es/post/anatomia-pipeline-mlops-parte-2/) cuenta el paso a MLflow, con una corrida nueva."
gist:
  holds: "Tal como viene, el chequeo de drift compara dos partes del mismo dataset, así que no puede decir nada de producción. Con una subida simulada del 40 % en los ingresos, el PSI pasa de 0,003 a 0,468."
  fails: "Que el umbral de 0,2 sirva para tu caso, o que las alertas funcionen en producción. El drift es simulado y la API no tiene tráfico."
  who: "El proyecto es mío. Algunos commits de enero y varios de los de diciembre se escribieron con Claude, y esos commits lo dicen. El que arregla el preprocesamiento de la API no menciona a Claude. Las cifras se midieron en local en diciembre de 2026, con el pipeline corregido de la Parte 3. Las correcciones del 1 de enero de 2027 las hizo un agente de IA (Claude)."
readerGuide:
  summary: "La API de este proyecto puede registrar su predicción media, y nada la compara con la del test set. El chequeo semanal de drift no está activo, y lo que compararía son dos partes del mismo dataset. Para saber si un modelo desplegado sigue funcionando hacen falta los requests que recibió, cada uno con su predicción y la versión exacta que respondió."
  scope: "Un solo proyecto, con el dataset de California Housing y sin tráfico real: el drift es simulado y el dashboard es un boceto. Las cifras son mediciones locales sobre el test set. El repositorio se describe como estaba en febrero de 2026 (commit 22f75b5), y los umbrales de alerta son puntos de partida que dependen de tu aplicación."
---

> **La serie:** [← Parte 1: ganó gradient boosting y se registró un random forest](/es/post/anatomia-pipeline-mlops-parte-1/) | [← Parte 2: el último eslabón entre un precio y sus datos no coincidía](/es/post/anatomia-pipeline-mlops-parte-2/) | [← Parte 3: el mismo precio con 880 habitaciones que con 80](/es/post/anatomia-pipeline-mlops-parte-3/) | **Parte 4 (actual)**

El modelo de este proyecto valora los distritos de su test set en 205.502 dólares de promedio. Si esos mismos distritos se preparan como los preparaba su API, el promedio sube a 313.737. La [Parte 3](/es/post/anatomia-pipeline-mlops-parte-3/) mide ese error y lo corrige.

Si pasara en producción, ¿quién se daría cuenta?

La Parte 3 pregunta si el modelo que responde es el mismo que evaluaste. Aquí la pregunta es si sigue funcionando cuando llegan requests reales.

## La API puede registrar la pista, pero nada la compara {#el-api-puede-registrar-la-pista-pero-nada-la-compara}

El logger de Weights & Biases de este proyecto (`api/app/core/wandb_logger.py`) guarda unas cuantas cifras de cada request si le das una API key:

```python
wandb.log({
    "prediction/count": len(predictions),
    "prediction/mean": sum(predictions) / len(predictions),
    "prediction/min": min(predictions),
    "prediction/max": max(predictions),
    "performance/response_time_ms": response_time_ms,
    "model/version": model_version,
    # ...
})
```

Ahí se vería el error. En todos esos distritos, la predicción media sería de 313.737 dólares, y nada en el repo la compara con los 205.502 del test set.

En los requests de hasta 100 distritos, el logger guarda también cada precio predicho con dos de los nueve campos del distrito, el ingreso y la antigüedad de las viviendas. Con eso no alcanza para volver a pasar la fila por el modelo.

## El chequeo de drift compara el dataset consigo mismo {#drift}

**Data drift** es cuando la distribución de tus features en producción cambia con respecto al entrenamiento. El repo incluye un script que calcula PSI (`scripts/monitor_drift.py`) y un workflow semanal, cuyo horario no se activa porque el archivo no está en la rama por defecto. Tal como vienen, comparan `train.parquet` contra `test.parquet`, y los dos salen de la misma división del mismo dataset, así que ese chequeo no puede encontrar drift. La pieza que falta es guardar los requests reales de la API y comparar esos.

Huyen distingue tres cambios en el capítulo 8 de *Designing Machine Learning Systems*, y no todos se notan en el mismo lugar. Imagina que suben los ingresos, pero a cada ingreso le sigue correspondiendo el mismo precio. Eso es *covariate shift*, y se ve en las entradas. (Los valores de entrenamiento de estos ejemplos son reales, del censo de 1990 del que viene el dataset; los de producción son hipotéticos.)

```python
# Datos de training (censo de 1990), median_income en decenas de miles de dólares
#   media = 3,88

# Datos de producción hipotéticos, tras años de subidas salariales
#   media = 5,50

# El modelo recibe muchos más distritos de ingresos altos que los que vio en training
```

Si lo que sube son los precios, se mueve la distribución de lo que quieres predecir, y se llama *label shift*:

```python
# Datos de training (censo de 1990)
#   media de median_house_value = 207.195

# Datos de producción hipotéticos, tras un boom inmobiliario
#   media de median_house_value = 400.000

# Un RandomForest promedia precios que ya vio:
# no puede predecir por encima del más alto de training
```

En el *concept drift*, el mismo distrito deja de valer lo mismo aunque sus features no hayan cambiado:

```python
# Hipotético: con el trabajo remoto, estar cerca del mar deja
# de subir el precio tanto como en 1990

# Lo que el modelo aprendió sobre 'NEAR OCEAN' queda obsoleto,
# aunque los inputs se vean iguales
```

La medición de más abajo solo mueve `median_income`, así que es un ejemplo del primero. El tercero no se ve mirando las entradas; para eso hacen falta precios reales.

Para las entradas hay dos herramientas habituales. Kolmogorov-Smirnov (KS) es un test estadístico. El Population Stability Index (PSI), muy usado en banca, compara la proporción de datos en cada intervalo. Por debajo de 0,1 se suele leer como que no hay drift significativo; entre 0,1 y 0,2, como drift moderado; y desde 0,2, como drift significativo, que hay que investigar y que puede pedir un reentrenamiento.

El ejemplo usa `housing_imputed.parquet`, del Step 02, y `test_raw.parquet`, de [la corrección de la Parte 3](/es/post/anatomia-pipeline-mlops-parte-3/#de-10701--a-2040--con-un-solo-archivo). Las filas de entrenamiento son la referencia y las de test hacen de producción, con una subida de ingresos simulada para que haya algo que detectar:

```python
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp


def calculate_psi(expected, actual, bins=10, eps=1e-6):
    # Los bordes salen de la referencia; los extremos quedan abiertos para
    # que también cuenten los valores nunca vistos en training.
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf

    expected_pct = np.histogram(expected, edges)[0] / len(expected) + eps
    actual_pct = np.histogram(actual, edges)[0] / len(actual) + eps
    return np.sum((actual_pct - expected_pct) * np.log(actual_pct / expected_pct))


income = pd.read_parquet("housing_imputed.parquet")["median_income"]
current = pd.read_parquet("test_raw.parquet")["median_income"]
reference = income.drop(current.index)

for name, sample in [("test set, untouched", current),
                     ("simulated +10% income", current * 1.10),
                     ("simulated +40% income", current * 1.40)]:
    p_value = ks_2samp(reference, sample).pvalue
    print(f"{name:22s} PSI={calculate_psi(reference, sample):.4f}  KS p-value={p_value:.2g}")
```

```
test set, untouched    PSI=0.0030  KS p-value=0.096
simulated +10% income  PSI=0.0325  KS p-value=1.2e-19
simulated +40% income  PSI=0.4680  KS p-value=8.7e-249
```

Mira la segunda fila. Con una subida del 10 %, KS da p = 1,2e-19, una señal clarísima, y el PSI se queda en 0,03, muy por debajo de su primer umbral. Con miles de filas, KS detecta diferencias reales pero pequeñas, y una alerta con `p < 0.05` sonaría a cada rato. Por eso usaría PSI para la alerta y KS para investigar.

Si no quieres escribir cada test, Evidently elige uno por columna y arma el reporte (este es su API a partir de la versión 0.7):

```python
import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset

current = pd.read_parquet("test_raw.parquet").drop(columns="training_prediction")
reference = pd.read_parquet("housing_imputed.parquet").drop(current.index)
current["median_income"] *= 1.40  # cambio simulado

result = Report([DataDriftPreset()]).run(current, reference)
result.save_html("drift_report.html")
print("drifted columns:", result.dict()["metrics"][0]["value"])
```

```
drifted columns: {'count': 1.0, 'share': 0.1}
```

Es una columna de diez, la del cambio simulado. El HTML muestra el test usado, el score y las distribuciones de cada columna.

Las alertas pueden esperar a que cada intervalo tenga datos suficientes y a que la gente deje de probar la API con distritos inventados. Como regla general, actívalas cuando tengas varias semanas de tráfico real, cuando el MAPE (el error porcentual absoluto medio) en producción supere el 20,40 % del test set o cuando el modelo lleve meses sin reentrenar:

```python
# W&B logger extension (lo que agregarías a wandb_logger.py)
class WandBLogger:
    def log_drift_alert(self, feature_name, psi_value, threshold=0.2):
        if psi_value >= threshold:
            wandb.alert(
                title=f"DATA DRIFT: {feature_name}",
                text=f"PSI={psi_value:.3f} exceeds threshold {threshold}",
                level=wandb.AlertLevel.WARN
            )

            # Log to metrics
            wandb.log({
                f"drift/{feature_name}": psi_value,
                "drift/timestamp": datetime.now()
            })
```

Con un chequeo semanal sobre datos reales, un cambio que pase el umbral aparece esa misma semana. Sin él, te enteras por la queja de un cliente o cuando te pones a calcular el MAPE de las predicciones viejas.

## El 20,40 % esconde a los distritos del interior {#segments}

El precio real suele llegar después que la predicción. Cuando llega, ya se puede medir el error en producción, y esta alerta salta cuando menos del 30 % de las predicciones cae a menos de un 10 % del valor real (en el test set, el modelo llega al 36,2 %):

```python
# ¿Cuántas predicciones están "muy mal"?
errors = np.abs(y_true - y_pred) / y_true
within_10pct = (errors < 0.10).mean()

wandb.log({
    "business/predictions_within_10pct": within_10pct,
    "business/predictions_within_20pct": (errors < 0.20).mean(),
    "business/mean_absolute_error_dollars": np.mean(np.abs(y_true - y_pred))
})

# Alert si la calidad cae
if within_10pct < 0.30:  # este modelo logra 36.2% en el test set
    send_alert("Model quality degraded: only {:.1%} within 10%".format(within_10pct))
```

Ese error hay que partirlo por segmentos. Con el pipeline ya corregido de la Parte 3 y su test set (para cargarlo, Python tiene que encontrar el `features.py` de esa parte):

```python
import joblib
import numpy as np
import pandas as pd

test = pd.read_parquet("test_raw.parquet").drop(columns="training_prediction")
y = test.pop("median_house_value")
errors = np.abs(joblib.load("housing_pipeline.joblib").predict(test) - y) / y * 100

print(errors.groupby(test["ocean_proximity"]).agg(["mean", "count"]).round(2)
      .rename(columns={"mean": "MAPE", "count": "houses"}))
```

```
                  MAPE  houses
ocean_proximity               
<1H OCEAN        17.94    1795
INLAND           23.08    1324
ISLAND           50.45       1
NEAR BAY         22.10     436
NEAR OCEAN       20.57     572
```

El promedio global, 20,40 %, esconde un rango. En los distritos a menos de una hora del mar (`<1H OCEAN`) el error es del 17,94 %, y en el interior, del 23,08 %. Junto a la bahía es casi igual de alto, 22,10 %. Y mira `ISLAND`: el 50,45 % alarma hasta que ves que es una sola fila. Publica siempre el conteo junto al error.

Algunos fallos se pueden detectar antes de que lleguen los precios reales. Si las predicciones casi no varían, puede que el modelo esté roto o que las features lleguen mal. También merece un aviso una entrada muy por encima del máximo del entrenamiento. Y la latencia, lo que tarda cada request, hay que mirarla en percentiles, porque en un promedio se pierden los más lentos. El percentil 99 (p99) es el tiempo que no superan 99 de cada 100 requests. La mitad no supera el p50.

```python
# ¿Está el modelo prediciendo siempre el mismo valor?
# (señal de un modelo roto o de features que llegan mal)

prediction_std = np.std(predictions)
prediction_range = np.max(predictions) - np.min(predictions)

wandb.log({
    "prediction/std": prediction_std,
    "prediction/range": prediction_range,
    "prediction/median": np.median(predictions)
})

# Red flag: Si std es muy bajo
if prediction_std < 10000:  # $10k
    alert("Model predictions have very low variance - model may be broken")
```

```python
# ¿Estás recibiendo inputs fuera de training range?

for feature in NUMERIC_FEATURES:
    feature_values = [pred[feature] for pred in prediction_batch]

    wandb.log({
        f"input/{feature}/mean": np.mean(feature_values),
        f"input/{feature}/p95": np.percentile(feature_values, 95),
        f"input/{feature}/p05": np.percentile(feature_values, 5)
    })

    # Alert si hay outliers extremos
    if np.max(feature_values) > TRAINING_MAX[feature] * 2:
        alert(f"Extreme outlier detected in {feature}")
```

```python
# El logger actual guarda el tiempo de cada request
# Pero necesitas percentiles para detectar outliers

response_times = [...]  # últimos 100 requests

wandb.log({
    "latency/p50": np.percentile(response_times, 50),
    "latency/p95": np.percentile(response_times, 95),
    "latency/p99": np.percentile(response_times, 99),
    "latency/max": np.max(response_times)
})

# Alert si p99 excede threshold
if np.percentile(response_times, 99) > 200:  # 200ms
    alert("API latency p99 exceeds 200ms")
```

Todo eso cabe en un dashboard de W&B o Grafana. Este es un diseño ilustrativo, no una captura: los espacios en blanco se llenan con datos de producción, y las referencias son las reales del test set.

```
┌──────────────────────────────────────────────┐
│ MODEL HEALTH DASHBOARD (ilustrativo)         │
├──────────────────────────────────────────────┤
│ PREDICTIONS (last 24h)                       │
│   Total:        ____                         │
│   Within 10%:   ____   (test set: 36.2%)     │
│   MAPE:         ____   (test set: 20.40%)    │
├──────────────────────────────────────────────┤
│ DRIFT DETECTION (alerta si PSI >= 0.2)       │
│   median_income:     ____                    │
│   total_rooms:       ____                    │
│   ocean_proximity:   ____                    │
├──────────────────────────────────────────────┤
│ LATENCY                                      │
│   p50:   ____                                │
│   p95:   ____                                │
│   p99:   ____   (alerta si > 200 ms)         │
└──────────────────────────────────────────────┘
```

## La API arranca aunque MLflow esté caído {#fallback}

Esta parte de la API sí funciona. Al arrancar, la API busca el modelo en varios lugares, en orden, hasta que encuentra uno. Así lo hace el `ModelLoader` de `api/app/core/model_loader.py` (simplificado):

```python
def load_model(self) -> Any:
    """Load model with cascading fallback."""

    if self._model is not None:  # ya está cargado: no lo busca de nuevo
        return self._model

    # Priority 1: MLflow Registry (producción)
    if self.mlflow_model_name:
        try:
            self._model = self.load_from_mlflow(...)
            return self._model
        except Exception as e:
            logger.warning(f"MLflow load failed, trying GCS: {e}")

    # Priority 2: GCS (staging)
    if self.gcs_bucket and self.gcs_model_path:
        try:
            self._model = self.load_from_gcs(...)
            return self._model
        except Exception as e:
            logger.warning(f"GCS load failed, trying local: {e}")

    # Priority 3: Local (desarrollo/fallback)
    if self.local_model_path:
        self._model = self.load_from_local(self.local_model_path)
        return self._model

    raise ValueError("No model path configured")
```

Yo lo llamo fallback en cascada. No lo confundas con el patrón *Cascade* de *Machine Learning Design Patterns*, que es otra cosa: dividir un problema en varios modelos encadenados.

Si MLflow está caído al arrancar, la API carga el modelo desde Google Cloud Storage (GCS), y si GCS no responde, usa el local, siempre que los hayas configurado. Con el modelo ya en memoria, los dos pueden caerse sin afectar las predicciones. El mismo código sirve además para tres ambientes, y solo cambian las variables:

```bash
# Producción
docker run -e MLFLOW_MODEL_NAME=housing_price_model \
           -e MLFLOW_MODEL_STAGE=Production \
           housing-api

# Staging
docker run -e GCS_BUCKET=staging-bucket \
           -e GCS_MODEL_PATH=models/trained/housing_price_model.pkl \
           housing-api

# Local development
docker run -v $(pwd)/models:/app/models \
           -e LOCAL_MODEL_PATH=/app/models/housing_price_model.pkl \
           housing-api
```

El costo se parece al problema de la Parte 3. Las tres fuentes pueden guardar versiones distintas, y la API arrancaría con un modelo viejo sin quejarse. Por eso cada respuesta debería registrarse con una versión exacta. El `model_version` que registra la API de febrero muchas veces no es exacto. Con la configuración de producción de arriba es el alias, `models:/housing_price_model@production`, que puede pasar a otra versión. Cuando el modelo viene de GCS o del disco, es solo el nombre del archivo.

### Cuando la red falla, arrancar puede tomar minutos

El loader no configura ningún timeout, así que rigen los valores por defecto de MLflow: 120 segundos por request HTTP y hasta 7 reintentos. Con el servidor caído, tu API puede tardar minutos en arrancar antes de probar con GCS. Se cambia sin tocar el código:

```bash
docker run -e MLFLOW_HTTP_REQUEST_TIMEOUT=10 \
           -e MLFLOW_HTTP_REQUEST_MAX_RETRIES=2 \
           -e MLFLOW_MODEL_NAME=housing_price_model \
           housing-api
```

GCS también tiene fallos transitorios, y un reintento que espera cada vez un poco más evita que uno de ellos tumbe el arranque:

```python
from tenacity import retry, stop_after_attempt, wait_exponential

@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=2, max=10)
)
def load_from_gcs(self, bucket_name, blob_path):
    """
    Retry con backoff exponencial:
    - Intento 1: inmediato
    - Intento 2: espera 2s
    - Intento 3: espera 4s
    """
    storage_client = storage.Client()
    bucket = storage_client.bucket(bucket_name)
    blob = bucket.blob(blob_path)
    return pickle.loads(blob.download_as_bytes())
```

La API ya tiene `/health`, que dice si el modelo está cargado. Falta uno que además revise las dependencias (`settings` y `model_loader` son los de la propia API):

```python
from fastapi import APIRouter
from google.cloud import storage
from mlflow.tracking import MlflowClient

router = APIRouter()


def check(probe):
    try:
        probe()
        return "healthy"
    except Exception as e:
        return f"unavailable: {type(e).__name__}"


@router.get("/health/deep")
def deep_health_check():
    dependencies = {
        "mlflow": check(lambda: MlflowClient(settings.MLFLOW_TRACKING_URI)
                        .search_experiments(max_results=1)),
        "gcs": check(lambda: storage.Client().bucket(settings.GCS_BUCKET).exists()),
    }
    all_healthy = all(state == "healthy" for state in dependencies.values())
    return {
        "status": "healthy" if all_healthy else "degraded",
        "model_loaded": model_loader.is_loaded,
        "model_version": model_loader.model_version,
        "dependencies": dependencies,
    }
```

Con MLflow caído, sin credenciales de GCS y con un modelo simulado ya cargado, responde:

```json
{
  "status": "degraded",
  "model_loaded": true,
  "model_version": "models:/housing_price_model@production",
  "dependencies": {
    "mlflow": "unavailable: MlflowException",
    "gcs": "unavailable: DefaultCredentialsError"
  }
}
```

Eso te dice a ti, que estás de guardia, qué está roto. Para Cloud Run o Kubernetes sigue usando `/health`, porque una API «degraded» con el modelo en memoria sigue funcionando y no quieres que la reinicien porque se cayó MLflow.

Un circuit breaker, en cambio, aquí no protegería nada: la API carga el modelo una sola vez y no consulta MLflow en cada predicción. Tendría sentido si agregaras una tarea que revise cada cierto tiempo si hay una versión nueva. Sin el breaker, cada revisión contra un MLflow caído espera el timeout completo. Con él, tras cinco fallos deja de intentarlo por 60 segundos, y la API sigue sirviendo el modelo que ya tiene.

```python
from circuitbreaker import circuit

@circuit(failure_threshold=5, recovery_timeout=60)
def find_production_version(model_name, tracking_uri):
    """
    Si MLflow falla 5 veces consecutivas, el circuito se abre
    y durante 60 segundos las llamadas fallan sin tocar la red.
    """
    client = MlflowClient(tracking_uri)
    return client.get_model_version_by_alias(model_name, "production").version
```

## Guarda cada request con su predicción desde el día 1

Es decir, la fila tal como llegó, lo que respondió el modelo y la versión exacta que respondió. Es barato, y sin eso no habrá nada que comparar. También hace falta una forma de unir esa respuesta con el precio real, que llega más tarde. Lo demás puede esperar a que haya tráfico, precios reales o una segunda persona de guardia:

| Qué | Por qué | Costo | Cuándo |
|---|---|---|---|
| Drift sobre los inputs reales en lugar de `test.parquet` | El modelo falla sin avisar | Medio | Los requests, desde el día 1; las alertas, con tráfico |
| Seguimiento del error en producción | No sabes si el modelo se degrada | Bajo | En cuanto tengas precios reales, con una alerta si el MAPE supera con claridad el 20,40 % |
| Dashboards con Grafana y Prometheus | Se depura mejor | Medio | Cuando haya más de una persona de guardia |
| Circuit breaker | Poco impacto: el modelo se carga una vez | Bajo | Si consultas MLflow mientras sirves |

`/health/deep`, los timeouts y los reintentos van justo después de [los tests](/es/post/anatomia-pipeline-mlops-parte-3/#testing). Cuando el PSI pase de 0,2, investiga primero y reentrena después.

## Vigilar las entradas tampoco habría mostrado este error

Pon requests reales en el lugar de `test.parquet` y un chequeo de drift sobre las entradas seguirá sin ver el error de la Parte 3. Los distritos llegaban intactos a la API y se estropeaban dentro. Con esos mismos 4.128 distritos, el PSI del ingreso se queda en 0,003, como si no pasara nada, mientras el precio medio sube de 205.502 a 313.737 dólares. Lo que lo delataba era la respuesta. El logger ya podía guardar esa cifra, y nada la comparaba.

Con cada fila guardada junto a su predicción, los dos casos se distinguen. El día que el promedio se mueva, pasas esas filas por el pipeline que evaluaste. Si las predicciones coinciden, el cambio vino de fuera: otros distritos, o las mismas columnas en otras unidades. Si no coinciden, la API no está sirviendo lo que evaluaste, que es lo que pasó aquí.

Quedan dos cosas abiertas. El umbral de 0,2 solo se probó con una subida de ingresos simulada, y con una del 10 % no dijo nada. Y el 29 de diciembre de 2026 la API seguía sin guardar los requests, y el chequeo seguía comparando los mismos dos archivos. La pregunta del principio era quién se daría cuenta. Por ahora, el chequeo de drift no.

## Referencias y recursos

- Huyen, C. (2022). *Designing Machine Learning Systems*. O'Reilly. El capítulo 8 trata del drift y el monitoreo.
- Lakshmanan, V., Robinson, S. y Munn, M. (2020). *Machine Learning Design Patterns*. O'Reilly. De ahí viene el patrón *Cascade*.
- [Evidently AI](https://evidentlyai.com/) para el reporte de drift, [Weights & Biases](https://wandb.ai/) para lo que registraba la API y [MLflow](https://mlflow.org/) para el registry.
- El código de febrero de 2026: [`wandb_logger.py`](https://github.com/carlosjimenez88M/mlops-hand-on-ML-and-pytorch/blob/22f75b5aa8745f2413b020ab8452cf6977b1623a/cap2-end_to_end/api/app/core/wandb_logger.py), [`monitor_drift.py`](https://github.com/carlosjimenez88M/mlops-hand-on-ML-and-pytorch/blob/22f75b5aa8745f2413b020ab8452cf6977b1623a/cap2-end_to_end/scripts/monitor_drift.py) y [su workflow](https://github.com/carlosjimenez88M/mlops-hand-on-ML-and-pytorch/blob/22f75b5aa8745f2413b020ab8452cf6977b1623a/.github/workflows/mlops-model-monitoring.yml), y [`model_loader.py`](https://github.com/carlosjimenez88M/mlops-hand-on-ML-and-pytorch/blob/22f75b5aa8745f2413b020ab8452cf6977b1623a/cap2-end_to_end/api/app/core/model_loader.py).

---

**[← Parte 3: el mismo precio con 880 habitaciones que con 80](/es/post/anatomia-pipeline-mlops-parte-3/)** | **[Parte 1: ganó gradient boosting y se registró un random forest](/es/post/anatomia-pipeline-mlops-parte-1/)**
