# FitShot: Input-Specific Demonstration Count Selection for Code-to-Text Generation

This repository provides the implementation and evaluation scripts for the following paper.

> **How Many Demonstrations Does Each Input Need in Code-to-Text Generation?**

We study how the number of in-context demonstrations affects comment generation and commit message generation across eight open-source LLMs. **FitShot** is a training-free approach that selects a demonstration count for each input using the language model’s own token probabilities.

## Directory Structure

```text
FitShot/
├── code/
│   ├── FitShot/
│   │   ├── __init__.py                  # Expose the FitShot selector
│   │   ├── __main__.py                  # Select counts from saved scores
│   │   ├── inference/
│   │   │   ├── continuation.py          # Resume decoding from the selected prefix
│   │   │   ├── generation.py            # Compare candidate prompts and select an output
│   │   │   ├── logprobs.py              # Record generated tokens and log probabilities
│   │   │   ├── model.py                 # Load models and tokenizers and score tokens
│   │   │   ├── offline.py               # Generate and rescore candidates for evaluation
│   │   │   ├── prefix_generation.py     # Decode and score short output prefixes
│   │   │   ├── protocol.py              # Choose the scoring procedure for each model
│   │   │   └── rope.py                  # Extend rotary position tables for long prompts
│   │   ├── preprocessing/
│   │   │   ├── __main__.py              # Build and verify dataset splits
│   │   │   ├── prepare_commitbench.py   # Prepare Java diffs and commit messages
│   │   │   └── prepare_jcsd.py          # Prepare Java methods and comments
│   │   ├── prompts/
│   │   │   ├── __init__.py              # Assemble examples and the target input
│   │   │   ├── comment.py               # Format comment generation prompts
│   │   │   └── commit.py                # Format commit message generation prompts
│   │   ├── retrieval/
│   │   │   ├── bm25.py                  # Rank demonstrations by BM25 similarity
│   │   │   └── cone.py                  # Rerank BM25 candidates by conditional entropy
│   │   ├── run_fitshot.py               # Run retrieval, scoring and generation
│   │   └── selection/
│   │       ├── code_nll.py              # Identify and score target input tokens
│   │       ├── fitshot.py               # Combine the two signals and select a count
│   │       └── prefix_nll.py            # Identify valid output prefix tokens
│   ├── baselines/
│   │   ├── adaptive_k.py                # Select a count from consecutive BM25 score gaps
│   │   ├── fixed_k.py                   # Find Best-Fixed by mean BLEU-4
│   │   ├── mbr.py                       # Rank outputs by agreement with other candidates
│   │   ├── oracle.py                    # Find each input’s best count using its reference
│   │   └── random_selection.py          # Sample a count for each input
│   └── evaluation/
│       ├── ablation/
│       │   └── components.py            # Evaluate each FitShot signal separately (§7.2)
│       ├── efficiency/
│       │   ├── benchmark.py             # Measure inference time and token counts (§7.4)
│       │   └── report.py                # Summarize overhead by method
│       ├── main_results/
│       │   ├── counts.py                # Measure score range and per-count coverage
│       │   └── evaluate.py              # Compare methods on the same inputs
│       ├── metrics/
│       │   ├── __init__.py              # Compute per-input evaluation scores
│       │   ├── bleu.py                  # Sentence-level BLEU-4
│       │   ├── cider.py                 # CIDEr
│       │   ├── exact_match.py           # Exact Match
│       │   └── meteor.py                # Compute METEOR with the Java scorer
│       └── sensitivity/
│           └── sweep.py                 # Vary fusion weight or prefix budget (§7.3)
├── configs/
│   ├── comment.yaml                     # Context and output limits for comments
│   ├── commit.yaml                      # Context and output limits for commit messages
│   ├── commit_*.txt                     # CommitBench split indices
│   ├── datasets.json                    # Identify dataset versions and checksums
│   ├── jcsd_*.lengths.gz                # JCSD split indices and token boundaries
│   └── models.yaml                      # Model identifiers and revisions
├── data/
│   ├── CommitBench/
│   │   └── README.md                    # Locate the CommitBench CSV files
│   └── JCSD/
│       └── README.md                    # Locate the JCSD source files
├── scripts/
│   ├── download_data.py                 # Download the selected dataset
│   ├── download_model.py                # Fetch a model listed in models.yaml
│   ├── run_baselines.sh                 # Benchmark FitShot and comparison methods
│   ├── run_comment.sh                   # Run comment generation
│   ├── run_commit.sh                    # Run commit message generation
│   ├── run_evaluation.sh                # Evaluate a scored split
│   ├── run_pipeline.sh                  # Run the shared pipeline for either task
│   ├── smoke_gpu.sh                     # Check the GPU pipeline on the test fixture
│   ├── tiny_fixture.py                  # Build a small model and inputs for testing
│   └── verify_outputs.py                # Check saved predictions and token probabilities
├── tests/
│   ├── test_analysis.py                 # Check coverage, ablation and sensitivity
│   ├── test_fitshot.py                  # Check retrieval, prompts and selection
│   └── test_pipeline.py                 # Check generation, continuation and evaluation
├── environment.yml                      # Conda environment
├── requirements.txt                     # Python dependencies
├── pyproject.toml                       # Package definition and command-line entry point
└── README.md                            # Repository guide
```

## Requirements

[environment.yml](environment.yml) sets up Python and Java. [requirements.txt](requirements.txt) lists the Python dependencies, including PyTorch, Transformers and vLLM. Generation requires a CUDA GPU with BF16 support.

Run the examples from the repository root. [models.yaml](configs/models.yaml) lists the eight models used in the paper. The examples use CodeLlama-7B. For gated models, accept the model terms and sign in to Hugging Face before downloading.

```bash
conda env create -f environment.yml
conda activate fitshot
python scripts/download_model.py CL-7B
MODEL=models/CodeLlama-7b-Instruct-hf
```

## Dataset

1. **Comment generation.** We use [JCSD](https://github.com/xing-hu/TL-CodeSum/tree/f2c176eb8f7ad7bfb1d7d47efac807f9d21c1085/data). Each input is a Java method and its reference is a natural-language comment. [prepare_jcsd.py](code/FitShot/preprocessing/prepare_jcsd.py) reconstructs the method–comment pairs.

2. **Commit message generation.** We use the Java subset of [CommitBench](https://huggingface.co/datasets/Maxscha/commitbench/tree/1500792cd6998308da046ba72b688156b2ffa471). [prepare_commitbench.py](code/FitShot/preprocessing/prepare_commitbench.py) pairs each code change with its commit message.

[download_data.py](scripts/download_data.py) fetches the source files. The preprocessing module builds the training, validation and test splits. Only training examples enter the demonstration pool.

```bash
python scripts/download_data.py comment
python -m fitshot.preprocessing comment data/JCSD outputs/data/comment
python scripts/download_data.py commit
python -m fitshot.preprocessing commit data/CommitBench outputs/data/commit
```

## Our Approach

### Stage 1. Candidate Prompt Construction

**Goal** — Compare different demonstration counts while keeping the retrieval order fixed.

(1) [bm25.py](code/FitShot/retrieval/bm25.py) ranks training examples by lexical similarity to the target method or diff.

(2) [comment.py](code/FitShot/prompts/comment.py) and [commit.py](code/FitShot/prompts/commit.py) format task-specific prompts with the first one to five demonstrations from the same ranking.

```bash
python -m fitshot.run_fitshot retrieve comment outputs/data/comment outputs/ranks.jsonl
```

### Stage 2. Dual-Signal Scoring

**Goal** — Estimate how well the model understands the input and how confidently it begins the description.

(1) **Input comprehension.** [code_nll.py](code/FitShot/selection/code_nll.py) identifies the target code tokens used to score each prompt.

(2) **Early output confidence.** [prefix_generation.py](code/FitShot/inference/prefix_generation.py) generates a short prefix. [prefix_nll.py](code/FitShot/selection/prefix_nll.py) identifies the valid tokens used for scoring.

### Stage 3. Count Selection and Generation

**Goal** — Select a count for the current input without using its reference description.

[fitshot.py](code/FitShot/selection/fitshot.py) combines the two scores and selects the count with the lowest combined score. [continuation.py](code/FitShot/inference/continuation.py) resumes generation from the selected prefix using its cached model state.

```bash
python -m fitshot.run_fitshot online comment outputs/data/comment outputs/online.jsonl \
  --model "$MODEL" --input outputs/ranks.jsonl
```

## Evaluation

For the empirical study, [run_comment.sh](scripts/run_comment.sh) and [run_commit.sh](scripts/run_commit.sh) generate complete outputs for all five counts. [run_evaluation.sh](scripts/run_evaluation.sh) compares methods on these same candidates. Use a fresh output directory for each run.

```bash
bash scripts/run_comment.sh "$MODEL" outputs/comment/CL-7B
bash scripts/run_commit.sh "$MODEL" outputs/commit/CL-7B
bash scripts/run_evaluation.sh outputs/comment/CL-7B/scored.jsonl
bash scripts/run_evaluation.sh outputs/commit/CL-7B/scored.jsonl
```

The evaluator reports Exact Match, sentence-level BLEU-4 and CIDEr by default. To include METEOR, pass `--meteor-jar /path/to/meteor-1.5.jar` with the [METEOR distribution](https://github.com/mjdenkowski/meteor) installed.

### For RQ1

**How do fixed demonstration counts affect generation quality?**

[fixed_k.py](code/baselines/fixed_k.py) identifies Best-Fixed by mean BLEU-4. [counts.py](code/evaluation/main_results/counts.py) measures the score range across the five counts.

### For RQ2

**How does the optimal demonstration count vary across inputs?**

[counts.py](code/evaluation/main_results/counts.py) measures how often each count is optimal, including ties. It also groups inputs by whether they need fewer or more demonstrations than Best-Fixed, allow either choice, or already achieve their best score at Best-Fixed.

### For RQ3

**What is the potential gain of input-specific count selection?**

[oracle.py](code/baselines/oracle.py) uses each reference to identify the count with the highest BLEU-4. [evaluate.py](code/evaluation/main_results/evaluate.py) compares Oracle and Best-Fixed on the same inputs.

### For RQ4

**How effective is FitShot in improving generation quality?**

The BM25 evaluation compares FitShot with Random, Best-Fixed, Adaptive-𝑘 and MBR. For the fifth baseline, [cone.py](code/FitShot/retrieval/cone.py) reranks the BM25 candidates. ConE uses the top five demonstrations. The same run also evaluates FitShot and Best-Fixed under the new ranking.

```bash
RANKING=cone bash scripts/run_comment.sh "$MODEL" outputs/cone/comment/CL-7B
bash scripts/run_evaluation.sh outputs/cone/comment/CL-7B/scored.jsonl
```

### Additional Analyses

- **Ablation.** [components.py](code/evaluation/ablation/components.py) evaluates input comprehension and early output confidence separately in the BM25 report.
- **Sensitivity.** Pass `--sensitivity` to the BM25 evaluation to run [sweep.py](code/evaluation/sensitivity/sweep.py), which varies the fusion weight or prefix budget one at a time.
- **Computational overhead.** [run_baselines.sh](scripts/run_baselines.sh) runs the timing comparison. [report.py](code/evaluation/efficiency/report.py) summarizes inference time, prefill tokens and decoded tokens per input.
