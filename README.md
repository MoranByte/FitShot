# FitShot

Code for *How Many Demonstrations Does Each Input Need in Code-to-Text Generation?*

We study how the number of in-context demonstrations affects comment generation and commit message generation across eight open-source LLMs. **FitShot** selects a demonstration count for each input without training or reference descriptions. It uses the model’s token probabilities to estimate input comprehension and early output confidence.

## Directory Structure

### FitShot

```text
code/FitShot/
├── __main__.py                 # Select a count from saved candidate scores
├── run_fitshot.py              # Run retrieval, generation, scoring or inference
├── preprocessing/
│   ├── __main__.py             # Build and verify dataset splits
│   ├── prepare_jcsd.py         # Prepare Java methods and comments
│   └── prepare_commitbench.py  # Prepare Java diffs and commit messages
├── retrieval/
│   ├── bm25.py                 # Rank demonstrations by BM25 similarity
│   └── cone.py                 # Rerank BM25 candidates by conditional entropy
├── prompts/
│   ├── __init__.py             # Assemble demonstrations and the target input
│   ├── comment.py              # Format comment generation prompts
│   └── commit.py               # Format commit message generation prompts
├── selection/
│   ├── code_nll.py             # Identify and score target input tokens
│   ├── prefix_nll.py           # Identify valid output prefix tokens
│   └── fitshot.py              # Combine the two signals and select a count
└── inference/
    ├── model.py                # Load models and tokenizers and score tokens
    ├── protocol.py             # Choose the scoring procedure for each model
    ├── generation.py           # Compare candidate prompts and select an output
    ├── prefix_generation.py    # Decode and score short output prefixes
    ├── continuation.py         # Resume decoding from the selected prefix
    ├── offline.py              # Generate and rescore candidates for evaluation
    ├── logprobs.py             # Record generated tokens and their probabilities
    └── rope.py                 # Extend rotary position tables for long prompts
```

### Empirical Study and Evaluation

```text
code/
├── baselines/
│   ├── random_selection.py     # Sample a count for each input
│   ├── fixed_k.py              # Find Best-Fixed by mean BLEU-4
│   ├── oracle.py               # Find each input’s best count using its reference
│   ├── adaptive_k.py           # Select a count from consecutive BM25 score gaps
│   └── mbr.py                  # Select the output with highest average BLEU-4 against peers
└── evaluation/
    ├── main_results/
    │   ├── counts.py           # Measure score range and optimal-count coverage (RQ1–2)
    │   └── evaluate.py         # Compare fixed counts, Oracle, FitShot and baselines (RQ1–4)
    ├── metrics/
    │   ├── __init__.py         # Compute per-input scores
    │   ├── exact_match.py      # Exact Match
    │   ├── bleu.py             # Sentence-level BLEU-4
    │   ├── meteor.py           # METEOR with the external METEOR 1.5 JAR
    │   └── cider.py            # CIDEr
    ├── ablation/
    │   └── components.py       # Evaluate each FitShot signal separately (§7.2)
    ├── sensitivity/
    │   └── sweep.py            # Vary fusion weight or prefix budget (§7.3)
    └── efficiency/
        ├── benchmark.py        # Measure inference time and token counts (§7.4)
        └── report.py           # Summarize overhead by method
```

ConE uses the five highest-ranked demonstrations from `retrieval/cone.py`. The ranking comparison in §7.1 evaluates FitShot and Best-Fixed under both BM25 and BM25 + ConE.

### Data, Configuration and Scripts

```text
FitShot/
├── configs/
│   ├── models.yaml             # Model identifiers and revisions
│   ├── comment.yaml            # Context and output limits for comments
│   ├── commit.yaml             # Context and output limits for commit messages
│   ├── datasets.json           # Dataset sources and checksums
│   ├── jcsd_*.lengths.gz       # JCSD split indices and token boundaries
│   └── commit_*.txt            # CommitBench row indices for each split
├── data/
│   ├── JCSD/README.md          # JCSD source files
│   └── CommitBench/README.md   # CommitBench source files
├── scripts/
│   ├── download_data.py        # Download the selected dataset
│   ├── download_model.py       # Download a model from models.yaml
│   ├── run_comment.sh          # Run comment generation
│   ├── run_commit.sh           # Run commit message generation
│   ├── run_pipeline.sh         # Run the shared BM25 or BM25 + ConE pipeline
│   ├── run_evaluation.sh       # Evaluate predictions and optional sensitivity settings
│   ├── run_baselines.sh        # Benchmark FitShot and comparison methods
│   ├── verify_outputs.py       # Check saved predictions and token probabilities
│   ├── tiny_fixture.py         # Build a small model and inputs for testing
│   └── smoke_gpu.sh            # Check the GPU pipeline on the test fixture
├── tests/
│   ├── test_fitshot.py         # Check retrieval, prompts and selection
│   ├── test_pipeline.py        # Check generation, continuation and evaluation
│   └── test_analysis.py        # Check coverage, ablation and sensitivity
├── environment.yml             # Conda environment
├── requirements.txt            # Python dependencies
└── pyproject.toml              # Package definition and command-line entry point
```
