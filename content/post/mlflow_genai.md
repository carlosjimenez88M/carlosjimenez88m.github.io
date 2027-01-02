---
author: Carlos Daniel Jiménez
date: 2025-10-08
lastmod: 2027-01-01
title: "In MLflow, a Judge That Says Yes to Everything Also Gives a 1.0"
description: "An earlier overview of MLflow for LLM applications: tracing, evaluation, and versioning, with short snippets."
categories: ["LLMOps", "MLOps"]
tags: ["mlflow", "genai", "llms", "tracing", "evaluation"]
series:
  - mlops
  - genai
images: ["/img/social/mlflow-genai.png"]
socialImageAlt: "In MLflow, a Judge That Says Yes to Everything Also Gives a 1.0"
readerGuide:
  summary: "An October 2025 overview. It's still useful for learning what tracing, a judge, and a versioned model are in MLflow before moving on to a complete example."
  scope: "An overview from October 2025 with short snippets. The one printed result comes from MLflow 3.19.0, in December 2026, with a simulated judge. There's no evaluation here of a real application."
---

> For a complete example, with a prompt that gets versioned, evaluated, and released, read [A Perfect Score in MLflow with One of Three Replies Wrong](/post/2026-09-08-mlflow-prompt-engineering/).

An evaluation in MLflow came back with 1.0 for correctness and 1.0 for relevance, a perfect grade. The judge, the program that grades the answers, was a simulator that says "yes" to everything.

In **Designing Machine Learning Systems (2022)**, Chip Huyen makes the point that the model is only one part of a system, and that the system has to keep learning once it's in production. With large language models (LLMs) that raises a question: how do we measure this learning? Perplexity tells you how well a model predicts text, not whether its answer is useful to anyone. And a 1.0 depends on who's handing it out.

An LLM has to work as part of a system too, and you have to be able to debug a system. That's what MLflow is for: it records what happened at each step, evaluates the answers, and keeps the version that produced them.

## If one query triggers 15 operations, which one failed?

A single query can go through the LLM, a document search, a step that ranks what was found, and the LLM again, and trigger 15 different operations, for example. When the answer comes out wrong, the final text doesn't say where it went off track. **Tracing** captures each step in a hierarchical structure, and adding it to a LangChain application takes one line:

```python
import mlflow

mlflow.langchain.autolog()
```

For your own code there's a decorator, `@mlflow.trace`:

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

Run the application and open the traces in the MLflow UI. You'll see the steps in order, what each one received and returned, and how long it took. The calls to the LLM also show their tokens, the pieces of text providers charge by, and with them the cost. Look for bottlenecks first. If you use a library that isn't supported, you'll have to instrument that part by hand.

I'd leave it on. It adds some overhead, which I haven't measured here, and the day an answer goes wrong you'll be able to see what the model was given.

With high volume in production you may have to keep only a sample of the traces, and then you have to watch who that sample represents. If one kind of query shows up more in the sample than in the traffic, its failures will weigh too much in the overall rate. Post-stratification corrects that mix: you work out the failure rate of each group and weight it by the group's share of the real traffic. It can't fix what's missing inside a group. If all you kept from one kind of query was its errors, that group's rate will still be wrong.

## With no single "correct value," another model does the judging

You can't answer "is this response useful?" with accuracy. There's no single correct value: an answer can be good in more than one way. MLflow uses LLMs as evaluators, and there are four ways to tell them what to look at, from simplest to most complex:

1. **Predefined scorers**, standard metrics already configured:

    ```python
    from mlflow.genai.scorers import Correctness, RelevanceToQuery
    ```

2. **Guidelines**, rules in natural language:

    ```python
    from mlflow.genai.scorers import Guidelines

    no_prices = Guidelines(
        name="no_prices",
        guidelines="The response must be concise and not mention prices",
    )
    ```

3. **make_judge()**, your own custom evaluator:

    ```python
    from mlflow.genai.judges import make_judge

    direct_answer = make_judge(
        name="direct_answer",
        instructions="Evaluate whether {{ outputs }} directly answers the question in {{ inputs }}.",
        feedback_value_type=bool,
    )
    ```

4. **Agent-as-a-Judge**, which can look at the intermediate steps through `{{ trace }}`. This one asks whether the agent used the correct tool:

    ```python
    right_tool = make_judge(
        name="right_tool",
        instructions="Read {{ trace }} and evaluate whether the agent used the correct tool.",
        feedback_value_type=bool,
    )
    ```

All four call an LLM. Outside Databricks it's an OpenAI model unless you configure another one, so they need an `OPENAI_API_KEY`; the `model` argument lets you choose the provider.

## A judge that says "yes" to everything also gives you 1.0

This evaluation runs one test case past the two predefined scorers. The keys in `inputs` have to match the arguments of your function:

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

With a real judge, each scorer costs one call per case. To show what it prints without paying for a model, the block was run unchanged with MLflow 3.19.0 against a **simulated judge** that always answers "yes." This is the last line of the output:

```text
{'correctness/mean': np.float64(1.0), 'relevance_to_query/mean': np.float64(1.0)}
```

Each value is the fraction of cases that passed. Since the "yes" was scripted, the 1.0 shows the format and says nothing about the quality of the answer.

A real judge can be biased or wrong too, and its mistakes print out looking just the same. To find out how far to trust it, compare its verdicts with a person's, at least on a sample. MLflow lets you attach that human feedback to the traces. Those reviewed traces are also good material for an evaluation dataset built from real cases, the problems users actually run into.

Every evaluation with an LLM uses tokens, and on a large dataset that adds up.

## A "model" is no longer a file

It's code, prompts, tools, and configuration, and everything has to move together. When the model is Python code that defines an agent, serializing the object doesn't work well. MLflow versions the code directly, under the name "Models from Code":

```python
mlflow.langchain.log_model(
    lc_model="agent.py",  # Path to file
    name="agent",
)
```

Inside `agent.py`, a call to `mlflow.models.set_model(agent)` says which object is the model. MLflow saves the source code and records the dependencies in `conda.yaml` and `requirements.txt`. Your own helper modules have to be added with `code_paths`. What the agent calls from outside, like a hosted model, isn't in the package and may have changed by the time you load it.

From there you can automate. With [model registry webhooks](https://mlflow.org/docs/latest/ml/webhooks/), assigning the alias `production` to a version can trigger your deployment pipeline. As for `MLproject`, which is a contract manager, I cover it in [An Artifact Is a Contract Between Two Steps](/post/artifacts-designs/).

## A system the whole team uses

I've seen teams build their own ad-hoc solutions for these problems. They usually end up with logging scripts that nobody else understands, manual evaluation that doesn't scale, and versioning that consists of "copying the folder with a timestamp." MLflow isn't perfect either, but I'd rather have one imperfect system that everyone uses than ten perfect ones that nobody shares.

The perfect score in this post shows what a shared system doesn't give you. MLflow printed the simulated judge's 1.0 the way it would have printed a real one's, and nothing on that line says who was grading. The traces show what the model was given, and the saved version shows which code answered. Whether the answer is of any use to someone is the question from the beginning, and here it's still open: there was a single test case, the "yes" was written beforehand, and no real application went through it. That's why I'd start with the tracing, which takes one line, and leave custom judges for when there are real answers to compare them with.

## Resources

- [Tracing documentation](https://mlflow.org/docs/latest/genai/tracing/)
- [Evaluation guide](https://mlflow.org/docs/latest/genai/eval-monitor/)
- [Examples on GitHub](https://github.com/mlflow/mlflow/tree/master/examples)
