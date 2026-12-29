---
author: Carlos Daniel Jiménez
date: 2025-10-08
title: MLflow for Generative AI Systems
description: "An earlier overview of MLflow for LLM applications: tracing, evaluation, and versioning, with short snippets."
categories: ["LLMOps", "MLOps"]
tags: ["mlflow", "genai", "llms", "tracing", "evaluation"]
series:
  - mlops
  - genai
---


> **September 2026 update:** This article is retained as an earlier overview of the ideas, with short snippets. For a complete example and the prompt lifecycle, read [MLflow for AI Engineering: Prompts Are Release Artifacts](/post/2026-09-08-mlflow-prompt-engineering/).

I'll start this post by recalling an idea from Chip Huyen's book **Designing Machine Learning Systems (2022)**: the model is only one part of a system, and that system has to keep learning once it is in production. It matters even more today, when LLMs and to a lesser extent vision language models are winning in the Data Science world. But how do we measure this learning? Perplexity tells you how well a model predicts text, not whether its answer is useful, so let's return to a key point: LLMs must work as a system, therefore debugging is important, and that's where the necessary tool for every Data Scientist, AI Engineer, ML Engineer, and MLOps Engineer comes in: MLflow.

## What problems can MLflow solve at the Generative AI level?

Working with GenAI is qualitatively different from traditional ML:

- **You can't debug easily.** A single query can trigger 15 different operations (LLM → retrieval → ranking → LLM again). When something fails, where?
- **Traditional metrics don't apply.** There's no single **"correct value"** — remember this always. The answer can be good in multiple ways.
- **A "model" is no longer a file.** It's code + prompts + tools + configuration. Everything must move together.

## Three new capabilities

### 1. Tracing: Seeing what's happening

The idea is simple: capture each step of your GenAI application as a hierarchical structure.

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

This gives you:

- A view of all steps in order
- Latency of each operation
- Tokens consumed (costs) → important for control and evaluation of each run at the operation level
- Inputs and outputs at each point

**When to use it:** Always. The overhead is minimal and the visibility is invaluable.

### 2. Systematic evaluation with LLMs

You can't use accuracy to evaluate "is this response useful?". MLflow uses LLMs as evaluators.

There are four approaches, ordered by complexity:

1. **Predefined scorers** → Standard metrics already configured
    
    ```python
    from mlflow.genai.scorers import Correctness, RelevanceToQuery
    ```
    
2. **Guidelines** → Rules in natural language
    
    ```python
    from mlflow.genai.scorers import Guidelines

    no_prices = Guidelines(
        name="no_prices",
        guidelines="The response must be concise and not mention prices",
    )
    ```
    
3. **make_judge()** → Your own custom evaluator
    
    ```python
    from mlflow.genai.judges import make_judge

    direct_answer = make_judge(
        name="direct_answer",
        instructions="Evaluate whether {{ outputs }} directly answers the question in {{ inputs }}.",
        feedback_value_type=bool,
    )
    ```
    
4. **Agent-as-a-Judge** → Evaluates the complete process, not just the output. The `{{ trace }}` variable gives the judge the whole trace
    
    ```python
    right_tool = make_judge(
        name="right_tool",
        instructions="Read {{ trace }} and evaluate whether the agent used the correct tool.",
        feedback_value_type=bool,
    )
    ```

All four call an LLM. By default it is an OpenAI model, so they need an `OPENAI_API_KEY`; the `model` argument lets you choose another provider.

You can also capture human feedback and attach it to traces. This is useful for:

- Validating your automated evaluators
- Building evaluation datasets from real cases
- Iterating on problems that users actually encounter

### 3. Versioning complete applications

The problem: your "model" is now Python code that defines an agent. Serializing the object doesn't work well.

The solution: version the code directly.

```python
mlflow.langchain.log_model(
    lc_model="agent.py",  # Path to file
    name="agent",
)
```

Inside `agent.py`, a call to `mlflow.models.set_model(agent)` tells MLflow which object is the model.

MLflow packages:

- The source code
- Dependencies (conda.yaml, requirements.txt)
- Everything needed to reproduce the behavior

When you load the model, you get exactly what you saved.

**Bonus:** [Model registry webhooks](https://mlflow.org/docs/latest/ml/webhooks/) for automation. When you assign the alias `production` to a version, the webhook can automatically trigger your deployment pipeline. For MLproject, which is a contract manager, see [Artifacts and Pipelines in MLOps with MLflow Projects](/post/artifacts-designs/).

## How to get started

**Step 1:** Add tracing to your existing application

```python
import mlflow

mlflow.langchain.autolog()
```

**Step 2:** Run your application and look at traces in the MLflow UI. Identify bottlenecks.

**Step 3:** Set up basic evaluation with predefined scorers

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

With a real judge, this needs an `OPENAI_API_KEY` and each scorer costs a call. To show what it prints without paying for a model, the block was run unchanged with MLflow 3.19.0 against a **simulated judge** that always answers "yes". This is the last line of the output:

```text
{'correctness/mean': np.float64(1.0), 'relevance_to_query/mean': np.float64(1.0)}
```

Each value is the fraction of cases that passed. Here the 1.0 comes from the scripted "yes", so it shows the format and says nothing about the quality of the answer.

The keys in `inputs` have to match the arguments of your function.

**Step 4:** When you have a working agent, version it with "Models from Code"

**Step 5:** Iterate. Add custom judges as you understand which metrics really matter for your use case.

## Limitations and trade-offs

Some things you should know:

- **LLM-as-a-Judge isn't perfect.** Evaluators can be biased or wrong. Always validate with human feedback on a sample.
- **Tracing adds overhead.** It's small, but it exists. For high-volume production, consider sampling and especially post-stratified representation issues.
- **Evaluation has a cost.** Each evaluation with an LLM consumes tokens. For large datasets, this adds up.
- **Integration isn't magic.** If you use unsupported libraries, you need manual tracing.

## Why this matters

I've seen teams build their own ad-hoc solutions for these problems. They usually end up with:

- Custom logging scripts that nobody else understands
- Manual evaluation that doesn't scale
- Versioning that consists of "copying the folder with a timestamp"

MLflow isn't perfect, but it provides sensible primitives for these common problems. It's better to have an imperfect system that everyone uses than ten perfect systems that nobody shares.

## Resources

- [Tracing documentation](https://mlflow.org/docs/latest/genai/tracing/)
- [Evaluation guide](https://mlflow.org/docs/latest/genai/eval-monitor/)
- [Examples on GitHub](https://github.com/mlflow/mlflow/tree/master/examples)

