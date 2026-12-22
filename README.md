# FitShot: Adaptive Demonstration Counts for Code Comment and Commit Message Generation

This repository contains the implementation and evaluation scripts for **FitShot**.

> **How many retrieved examples should a model see for each input?**

FitShot scores the input code and the beginning of a candidate answer under several demonstration counts. It selects a count without reading the reference answer. This release covers retrieval, prompt construction, scoring of cached token IDs, selection, and offline evaluation. The model serving and generation infrastructure is external.

## Directory Structure

```text
FitShot/
├── code/
│   ├── FitShot/
│   │   ├── stage1/
│   │   │   ├── __init__.py
│   │   │   ├── retrieval.py
│   │   │   └── prompts.py
│   │   ├── stage2/
│   │   │   ├── __init__.py
│   │   │   └── scoring.py
│   │   ├── __init__.py
│   │   └── __main__.py
│   └── evaluation/
│       └── evaluate.py
├── data/
│   └── demo.jsonl
├── tests/
│   └── test_fitshot.py
├── environment.yml
├── pyproject.toml
└── README.md
```

## Requirements

Run all commands from the repository root. The synthetic example runs on CPU with Python 3.10 or later.

```bash
conda env create -f environment.yml
conda activate fitshot
```

Alternatively, install into an existing virtual environment.

```bash
python -m pip install -e .
```

For optional model scoring, install PyTorch with `python -m pip install -e '.[scoring]'` and supply a compatible causal language model and fast tokenizer.

## Dataset

1. **JCSD** pairs Java methods with short comments. Use the method as `code` and the comment as `nl`.
2. **[CommitBench](https://huggingface.co/datasets/Maxscha/commitbench)** pairs Git diffs with commit messages. For the Java task, use the diff as `code` and the message as `nl`. Preserve diff whitespace.

Build the retrieval pool from the training split only. The repository includes two synthetic records in `data/demo.jsonl` so that you can try selection and evaluation without downloading either benchmark. Benchmark splits, model weights and predictions are excluded.

## Our Approach

### Stage 1. Retrieval and Prompt Construction

**Goal** — Build a series of prompts for the same query while keeping the order of examples fixed.

(1) Rank the training examples once with BM25. The retriever splits on whitespace and preserves case. It selects the top 80 entries before slicing the ranking, matching the experiment's tie handling. Use the same NumPy version and corpus order when comparing tied results.

(2) Take the first 1 through 5 examples. The following example constructs the five conversations for a Java method.

```python
from fitshot.stage1.retrieval import Retriever
from fitshot.stage1.prompts import messages, render

pool = [
    {"code": f"int {name}() {{ return {i}; }}", "nl": f"Return {i}."}
    for i, name in enumerate(["zero", "one", "two", "three", "four"])
]
query = "int five() { return 5; }"
ranked = Retriever(pool).retrieve(query)
chats = [messages("comment", query, ranked[:n]) for n in range(1, 6)]
```

For commit messages, use `"commit"` and a diff as the query. With your model's tokenizer, call `render(tokenizer, chat)` for each conversation. The rendered string ends with the opening `<Repair>` tag.

### Stage 2. Prefix Scoring and Demonstration Selection

**Goal** — Select the demonstration count with the lowest weighted mean loss.

(1) Use cached scores when available. To score existing output token IDs, call `fitshot.stage2.scoring.score(model, tokenizer, prompt, code, task, generated_ids)`. The model must be in evaluation mode on one device with a standard linear output head. Verify that the cached prompt, model revision and tokenization match. The scorer uses an FP32 output head and returns the query and answer positions it used.

(2) For each candidate, average the negative natural log probabilities over the query tokens and separately over the first eight valid answer tokens, or fewer for short answers. Exclude whitespace-only tokens and wrapper tags. The prefix loss measures only the opening of the answer.

```text
score(n) = 0.6 × code_nll(n) + 0.4 × prefix_nll(n)
```

(3) Prepare one JSON object per query. Provide a unique `id`, a shared `protocol` identifying the model revision and scoring backend, and aligned `code_nll` and `prefix_nll` arrays in ascending order from n = 1. Use `null` for missing losses. Keep incompatible scoring protocols in separate files.

```bash
python -m fitshot data/demo.jsonl
```

The example selects **2** demonstrations for sample a and **3** for sample b. Scores within 1e-12 of the minimum favor the smaller count. Candidates with missing losses are excluded. When no candidate has both losses, FitShot falls back to the lowest available code loss. A sample with no code losses raises an error.

## Evaluation

### Fixed Counts and Adaptive Selection

Add a `quality` array with a higher-is-better per-example metric for each candidate in the same order. For example, supply sentence-level BLEU scores computed from the completed answers. The evaluator reads these scores only after selection.

```bash
python code/evaluation/evaluate.py data/demo.jsonl
```

On the synthetic example, the best fixed count is 4 with a mean score of 25. FitShot scores 27.5. The oracle chooses the highest quality for each query and scores 30. These numbers illustrate the calculation and carry no benchmark claims.

### Implementation Checks

```bash
python -m unittest discover -s tests -v
```

The tests cover retrieval, both prompt formats, token masks, missing scores, ties and weighted selection. The causal alignment test runs when PyTorch is available.
