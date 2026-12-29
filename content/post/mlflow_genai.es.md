---
author: Carlos Daniel Jiménez
date: 2025-10-08
title: MLflow para sistemas de IA generativa
description: "Una visión general anterior de MLflow para aplicaciones con LLMs: tracing, evaluación y versionado, con fragmentos cortos de código."
categories: ["LLMOps", "MLOps"]
tags: ["mlflow", "genai", "llms", "tracing", "evaluation"]
series:
  - mlops
  - genai
---


> **Actualización de septiembre de 2026:** conservo este artículo como una visión general anterior de las ideas, con fragmentos cortos de código. Para un ejemplo completo y el ciclo de vida de los prompts, lee [MLflow para AI Engineering: los prompts son artefactos de release](/es/post/2026-09-08-mlflow-prompt-engineering/).

Empiezo este post recordando una idea del libro de Chip Huyen **Designing Machine Learning Systems (2022)**: el modelo es solo una parte de un sistema, y ese sistema tiene que seguir aprendiendo cuando ya está en producción. Hoy importa todavía más, cuando los LLMs y, en menor medida, los modelos de visión y lenguaje están ganando en el mundo de Data Science. Pero ¿cómo medimos ese aprendizaje? La perplejidad te dice qué tan bien predice texto un modelo, no si su respuesta es útil, así que volvamos a un punto clave: los LLMs deben funcionar como un sistema, por lo tanto el debugging es importante, y ahí entra la herramienta necesaria para todo Data Scientist, AI Engineer, ML Engineer y MLOps Engineer: MLflow.

## ¿Qué problemas puede resolver MLflow en la IA generativa?

Trabajar con GenAI es cualitativamente distinto del ML tradicional:

- **No puedes depurar con facilidad.** Una sola consulta puede disparar 15 operaciones distintas (LLM → recuperación → ranking → LLM otra vez). Cuando algo falla, ¿dónde fue?
- **Las métricas tradicionales no aplican.** No hay un único **«valor correcto»**; recuérdalo siempre. La respuesta puede ser buena de muchas maneras.
- **Un «modelo» ya no es un archivo.** Es código + prompts + herramientas + configuración. Todo debe moverse junto.

## Tres capacidades nuevas

### 1. Tracing: ver qué está pasando

La idea es simple: capturar cada paso de tu aplicación de GenAI como una estructura jerárquica.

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

Esto te da:

- Una vista de todos los pasos en orden
- La latencia de cada operación
- Los tokens consumidos (costos) → importante para controlar y evaluar cada ejecución a nivel de operación
- Las entradas y salidas en cada punto

**Cuándo usarlo:** siempre. El overhead es mínimo y la visibilidad es invaluable.

### 2. Evaluación sistemática con LLMs

No puedes usar accuracy para evaluar «¿esta respuesta es útil?». MLflow usa LLMs como evaluadores.

Hay cuatro enfoques, ordenados por complejidad:

1. **Scorers predefinidos** → Métricas estándar ya configuradas
    
    ```python
    from mlflow.genai.scorers import Correctness, RelevanceToQuery
    ```
    
2. **Guidelines** → Reglas en lenguaje natural
    
    ```python
    from mlflow.genai.scorers import Guidelines

    no_prices = Guidelines(
        name="no_prices",
        guidelines="The response must be concise and not mention prices",
    )
    ```
    
3. **make_judge()** → Tu propio evaluador a medida
    
    ```python
    from mlflow.genai.judges import make_judge

    direct_answer = make_judge(
        name="direct_answer",
        instructions="Evaluate whether {{ outputs }} directly answers the question in {{ inputs }}.",
        feedback_value_type=bool,
    )
    ```
    
4. **Agent-as-a-Judge** → Evalúa el proceso completo, no solo la salida. La variable `{{ trace }}` le da al juez la traza entera
    
    ```python
    right_tool = make_judge(
        name="right_tool",
        instructions="Read {{ trace }} and evaluate whether the agent used the correct tool.",
        feedback_value_type=bool,
    )
    ```

Los cuatro llaman a un LLM. Por defecto es un modelo de OpenAI, así que necesitan una `OPENAI_API_KEY`; el argumento `model` te permite elegir otro proveedor.

También puedes capturar feedback humano y adjuntarlo a las trazas. Esto sirve para:

- Validar tus evaluadores automáticos
- Construir datasets de evaluación a partir de casos reales
- Iterar sobre los problemas que de verdad encuentran los usuarios

### 3. Versionar aplicaciones completas

El problema: tu «modelo» ahora es código Python que define un agente. Serializar el objeto no funciona bien.

La solución: versionar el código directamente.

```python
mlflow.langchain.log_model(
    lc_model="agent.py",  # Path to file
    name="agent",
)
```

Dentro de `agent.py`, una llamada a `mlflow.models.set_model(agent)` le indica a MLflow qué objeto es el modelo.

MLflow empaqueta:

- El código fuente
- Las dependencias (conda.yaml, requirements.txt)
- Todo lo necesario para reproducir el comportamiento

Cuando cargas el modelo, obtienes exactamente lo que guardaste.

**Extra:** [los webhooks del model registry](https://mlflow.org/docs/latest/ml/webhooks/) para automatizar. Cuando le asignas el alias `production` a una versión, el webhook puede disparar automáticamente tu pipeline de deployment. Sobre MLproject, que es un gestor de contratos, lee [Artefactos y pipelines en MLOps con MLflow Projects](/es/post/artifacts-designs/).

## Cómo empezar

**Paso 1:** agrega tracing a tu aplicación actual

```python
import mlflow

mlflow.langchain.autolog()
```

**Paso 2:** ejecuta tu aplicación y mira las trazas en la interfaz de MLflow. Identifica los cuellos de botella.

**Paso 3:** configura una evaluación básica con scorers predefinidos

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

Con un juez real, esto necesita una `OPENAI_API_KEY` y cada scorer cuesta una llamada. Para mostrar lo que imprime sin pagar por un modelo, el bloque se ejecutó sin cambios con MLflow 3.19.0 frente a un **juez simulado** que siempre responde «yes». Esta es la última línea de la salida:

```text
{'correctness/mean': np.float64(1.0), 'relevance_to_query/mean': np.float64(1.0)}
```

Cada valor es la fracción de casos que pasaron. Aquí el 1,0 viene del «yes» programado, así que muestra el formato y no dice nada sobre la calidad de la respuesta.

Las claves de `inputs` tienen que coincidir con los argumentos de tu función.

**Paso 4:** cuando tengas un agente que funcione, versiónalo con «Models from Code»

**Paso 5:** itera. Agrega jueces a medida conforme entiendas qué métricas importan de verdad en tu caso de uso.

## Limitaciones y trade-offs

Algunas cosas que debes saber:

- **LLM-as-a-Judge no es perfecto.** Los evaluadores pueden tener sesgos o equivocarse. Valida siempre con feedback humano sobre una muestra.
- **El tracing agrega overhead.** Es pequeño, pero existe. En producción con mucho volumen, considera el muestreo y, sobre todo, los problemas de representación posestratificada.
- **Evaluar tiene un costo.** Cada evaluación con un LLM consume tokens. En datasets grandes, se acumula.
- **La integración no es magia.** Si usas librerías sin soporte, necesitas tracing manual.

## Por qué importa esto

He visto equipos construir sus propias soluciones ad hoc para estos problemas. Suelen terminar con:

- Scripts de logging a medida que nadie más entiende
- Evaluación manual que no escala
- Un versionado que consiste en «copiar la carpeta con un timestamp»

MLflow no es perfecto, pero ofrece primitivas sensatas para estos problemas comunes. Es mejor tener un sistema imperfecto que todos usan que diez sistemas perfectos que nadie comparte.

## Recursos

- [Documentación de tracing](https://mlflow.org/docs/latest/genai/tracing/)
- [Guía de evaluación](https://mlflow.org/docs/latest/genai/eval-monitor/)
- [Ejemplos en GitHub](https://github.com/mlflow/mlflow/tree/master/examples)
