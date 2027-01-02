---
author: Carlos Daniel Jiménez
date: 2025-10-08
lastmod: 2027-01-01
title: "En MLflow, un juez que dice «sí» a todo también pone un 1,0"
description: "Una visión general anterior de MLflow para aplicaciones con LLMs: tracing, evaluación y versionado, con fragmentos cortos de código."
categories: ["LLMOps", "MLOps"]
tags: ["mlflow", "genai", "llms", "tracing", "evaluation"]
series:
  - mlops
  - genai
images: ["/img/social/mlflow-genai.png"]
socialImageAlt: "En MLflow, un juez que dice «sí» a todo también pone un 1,0"
readerGuide:
  summary: "Una visión general de octubre de 2025. Todavía sirve para saber qué son el tracing, un juez y un modelo versionado en MLflow antes de pasar a un ejemplo completo."
  scope: "Una visión general de octubre de 2025, con fragmentos cortos. El único resultado impreso es de MLflow 3.19.0, en diciembre de 2026, con un juez simulado. Aquí no se evalúa ninguna aplicación real."
---

> Para un ejemplo completo, con un prompt que se versiona, se evalúa y se publica, lee [Nota perfecta en MLflow, con una de tres respuestas equivocada](/es/post/2026-09-08-mlflow-prompt-engineering/).

Una evaluación en MLflow dio 1,0 en corrección y 1,0 en relevancia, la nota perfecta. El juez, el programa que califica las respuestas, era un simulador que dice «yes» a todo.

Chip Huyen plantea en **Designing Machine Learning Systems (2022)** que el modelo es solo una parte de un sistema, y que ese sistema tiene que seguir aprendiendo cuando ya está en producción. Con los modelos de lenguaje (LLMs) eso trae una pregunta: ¿cómo medimos ese aprendizaje? La perplejidad te dice qué tan bien predice texto un modelo, no si su respuesta le sirve a alguien. Y un 1,0 depende de quién lo haya puesto.

Un LLM también tiene que funcionar como parte de un sistema, y un sistema hay que poder depurarlo. Para eso sirve MLflow: registra lo que pasó en cada paso, evalúa las respuestas y guarda la versión que las produjo.

## Si una consulta dispara 15 operaciones, ¿cuál falló?

Una sola consulta puede pasar por el LLM, una búsqueda de documentos, un paso que ordena lo encontrado y otra vez el LLM, y disparar, por ejemplo, 15 operaciones distintas. Cuando la respuesta sale mal, el texto final no dice en cuál se torció. El **tracing** captura cada paso en una estructura jerárquica, y a una aplicación con LangChain se le agrega con una línea:

```python
import mlflow

mlflow.langchain.autolog()
```

Para tu propio código hay un decorador, `@mlflow.trace`:

```python
import mlflow

# For LangChain: one line (for LlamaIndex, mlflow.llama_index.autolog())
mlflow.langchain.autolog()

# For your custom code: a decorator
documents = ["MLflow records traces", "MLflow versions models"]

@mlflow.trace
def my_retrieval_function(query):
    # your logic here; this one just looks for the text
    return [doc for doc in documents if query.lower() in doc.lower()]
```

Ejecuta la aplicación y abre las trazas en la interfaz de MLflow. Ahí están los pasos en orden, con lo que recibió y devolvió cada uno y cuánto tardó. En las llamadas al LLM aparecen también los tokens, los trozos de texto por los que cobran los proveedores, y con ellos el costo. Los cuellos de botella son lo primero que conviene buscar. Si usas una librería sin soporte, tendrás que instrumentar esa parte a mano.

Yo lo dejaría siempre encendido. Agrega algo de carga, que aquí no medí, y el día que una respuesta salga mal podrás ver qué recibió el modelo.

Con mucho volumen en producción quizá tengas que guardar solo una muestra de las trazas, y entonces hay que cuidar a quién representa. Si un tipo de consulta aparece más en la muestra que en el tráfico, sus fallos van a pesar de más en la tasa general. La posestratificación corrige esa mezcla: calculas la tasa de fallos de cada grupo y la ponderas por la parte del tráfico real que le toca. Lo que falte dentro de un grupo no lo arregla. Si de un tipo de consulta solo guardaste los errores, su tasa va a seguir mal.

## Sin un único «valor correcto», juzga otro modelo

La pregunta «¿esta respuesta es útil?» no se contesta con accuracy. No hay un único valor correcto: la respuesta puede ser buena de más de una manera. MLflow usa LLMs como evaluadores, y hay cuatro formas de decirles qué mirar, de la más simple a la más compleja:

1. **Scorers predefinidos**, métricas estándar ya configuradas:

    ```python
    from mlflow.genai.scorers import Correctness, RelevanceToQuery
    ```

2. **Guidelines**, reglas en lenguaje natural:

    ```python
    from mlflow.genai.scorers import Guidelines

    no_prices = Guidelines(
        name="no_prices",
        guidelines="The response must be concise and not mention prices",
    )
    ```

3. **make_judge()**, tu propio evaluador a medida:

    ```python
    from mlflow.genai.judges import make_judge

    direct_answer = make_judge(
        name="direct_answer",
        instructions="Evaluate whether {{ outputs }} directly answers the question in {{ inputs }}.",
        feedback_value_type=bool,
    )
    ```

4. **Agent-as-a-Judge**, que puede mirar los pasos intermedios con `{{ trace }}`. Este pregunta si el agente usó la herramienta correcta:

    ```python
    right_tool = make_judge(
        name="right_tool",
        instructions="Read {{ trace }} and evaluate whether the agent used the correct tool.",
        feedback_value_type=bool,
    )
    ```

Las cuatro llaman a un LLM. Fuera de Databricks es un modelo de OpenAI, salvo que configures otro, y hace falta una `OPENAI_API_KEY`; con el argumento `model` eliges el proveedor.

## Un juez que dice «yes» a todo también da 1,0

Esta evaluación pasa un caso de prueba por los dos scorers predefinidos. Las claves de `inputs` tienen que coincidir con los argumentos de tu función:

```python
import mlflow
from mlflow.genai.scorers import Correctness, RelevanceToQuery

test_cases = [
    {
        "inputs": {"question": "What does MLflow tracing record?"},
        "expectations": {"expected_response": "Each step of a request, with its inputs and outputs."},
    }
]

def my_agent(question):
    # call your application here
    return "It records each step of a request, with its inputs and outputs."

result = mlflow.genai.evaluate(
    data=test_cases,
    predict_fn=my_agent,
    scorers=[RelevanceToQuery(), Correctness()],
)
print(result.metrics)
```

Con un juez real, cada scorer cuesta una llamada por caso. Para mostrar lo que imprime sin pagar por un modelo, el bloque se ejecutó sin cambios con MLflow 3.19.0 frente a un **juez simulado** que siempre responde «yes». Esta es la última línea de la salida:

```text
{'correctness/mean': np.float64(1.0), 'relevance_to_query/mean': np.float64(1.0)}
```

Cada valor es la fracción de casos que pasaron. Como el «yes» estaba programado, el 1,0 muestra el formato y no dice nada sobre la calidad de la respuesta.

Un juez de verdad también puede tener sesgos o equivocarse, y su error se imprime con el mismo aspecto. Para saber cuánto creerle hay que comparar sus veredictos con los de una persona, al menos sobre una muestra. MLflow permite adjuntar ese feedback humano a las trazas. De paso, esas trazas revisadas sirven para armar un dataset de evaluación con casos reales, los problemas que de verdad encuentran los usuarios.

Cada evaluación con un LLM consume tokens, y en un dataset grande eso se acumula.

## Un «modelo» ya no es un archivo

Es código, prompts, herramientas y configuración, y todo tiene que ir junto. Cuando el modelo es código Python que define un agente, serializar el objeto no funciona bien. MLflow versiona el código directamente, con lo que llama «Models from Code»:

```python
mlflow.langchain.log_model(
    lc_model="agent.py",  # Path to file
    name="agent",
)
```

Dentro de `agent.py`, una llamada a `mlflow.models.set_model(agent)` le indica qué objeto es el modelo. MLflow guarda el código fuente y anota las dependencias en `conda.yaml` y `requirements.txt`. Tus propios módulos auxiliares hay que agregarlos con `code_paths`. Lo que el agente usa de fuera, como un modelo alojado, no va en el paquete y puede haber cambiado cuando lo cargues.

A partir de ahí se puede automatizar. Con [los webhooks del model registry](https://mlflow.org/docs/latest/ml/webhooks/), asignarle el alias `production` a una versión puede disparar tu pipeline de deployment. Y de `MLproject`, que es un gestor de contratos, hablo en [Un artefacto es un contrato entre dos pasos](/es/post/artifacts-designs/).

## Un sistema que use todo el equipo

He visto equipos construir sus propias soluciones ad hoc para estos problemas. Suelen terminar con scripts de logging que nadie más entiende, una evaluación manual que no escala y un versionado que consiste en «copiar la carpeta con un timestamp». MLflow tampoco es perfecto, pero prefiero un sistema imperfecto que usen todos a diez perfectos que nadie comparta.

La nota perfecta de este post muestra lo que un sistema compartido no te da. MLflow imprimió el 1,0 del juez simulado igual que habría impreso el de uno real, y nada en esa línea dice quién calificaba. Las trazas enseñan qué recibió el modelo, y la versión guardada, qué código respondió. Si la respuesta le sirve a alguien es la pregunta del comienzo, y aquí sigue abierta: hubo un solo caso de prueba, el «yes» estaba escrito de antemano y ninguna aplicación real pasó por ahí. Por eso yo empezaría por el tracing, que es una línea, y dejaría los jueces a medida para cuando haya respuestas reales con las que compararlos.

## Recursos

- [Documentación de tracing](https://mlflow.org/docs/latest/genai/tracing/)
- [Guía de evaluación](https://mlflow.org/docs/latest/genai/eval-monitor/)
- [Ejemplos en GitHub](https://github.com/mlflow/mlflow/tree/master/examples)
