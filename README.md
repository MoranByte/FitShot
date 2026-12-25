# FitShot: Adaptive Demonstration Counts for Code Comment and Commit Message Generation

This repository contains the implementation and evaluation scripts for **FitShot**.

> **How many retrieved examples should a code language model see for each input?**

FitShot compares prompts containing one to five examples. It scores the input code and the first eight valid answer tokens, then continues the most promising answer. The repository supports both offline comparisons across all five answers and single-request inference with KV cache reuse.

## Directory Structure

```text
FitShot/
├── code/
│   ├── FitShot/
│   │   ├── preprocessing/
│   │   │   ├── __main__.py
│   │   │   ├── prepare_jcsd.py
│   │   │   └── prepare_commitbench.py
│   │   ├── retrieval/
│   │   │   ├── bm25.py
│   │   │   └── cone.py
│   │   ├── prompts/
│   │   │   ├── comment.py
│   │   │   └── commit.py
│   │   ├── inference/
│   │   │   ├── model.py
│   │   │   ├── protocol.py
│   │   │   ├── offline.py
│   │   │   ├── generation.py
│   │   │   ├── prefix_generation.py
│   │   │   ├── continuation.py
│   │   │   ├── logprobs.py
│   │   │   └── rope.py
│   │   ├── selection/
│   │   │   ├── code_nll.py
│   │   │   ├── prefix_nll.py
│   │   │   └── fitshot.py
│   │   ├── stage1/
│   │   ├── stage2/
│   │   ├── __main__.py                  # Cached loss selection
│   │   └── run_fitshot.py
│   ├── baselines/
│   │   ├── random_selection.py
│   │   ├── fixed_k.py
│   │   ├── adaptive_k.py
│   │   ├── mbr.py
│   │   ├── full_output_nll.py
│   │   └── oracle.py
│   └── evaluation/
│       ├── metrics/
│       │   ├── exact_match.py
│       │   ├── bleu.py
│       │   ├── meteor.py
│       │   ├── rouge.py
│       │   ├── cider.py
│       │   └── bertscore.py
│       ├── main_results/evaluate.py
│       ├── ablation/
│       │   ├── components.py
│       │   └── bootstrap.py
│       ├── sensitivity/sweep.py
│       ├── efficiency/
│       │   ├── benchmark.py
│       │   └── report.py
│       └── evaluate.py                  # Synthetic example
├── configs/
│   ├── models.yaml
│   ├── comment.yaml
│   ├── commit.yaml
│   ├── datasets.json
│   ├── jcsd_*.lengths.gz
│   └── commit_*.txt
├── data/
│   ├── JCSD/
│   ├── CommitBench/
│   └── demo.jsonl
├── scripts/
│   ├── download_data.py
│   ├── download_model.py
│   ├── run_pipeline.sh
│   ├── run_comment.sh
│   ├── run_commit.sh
│   ├── run_baselines.sh
│   ├── run_evaluation.sh
│   ├── verify_outputs.py
│   ├── tiny_fixture.py
│   └── smoke_gpu.sh
├── tests/
│   ├── test_analysis.py
│   ├── test_fitshot.py
│   └── test_pipeline.py
├── environment.yml
├── requirements.txt
├── REPRODUCIBILITY.md
├── pyproject.toml
└── README.md
```

## Requirements

Run the commands below from the repository root. The experiment environment uses Linux, Python 3.10, PyTorch 2.4.0, Transformers 4.43.2 and vLLM 0.5.4. Full inference requires a CUDA GPU with BF16 support and space for the model, scoring head and KV cache. The original latency runs used an NVIDIA A800 80 GB GPU.

```bash
conda env create -f environment.yml
conda activate fitshot
python -m unittest discover -s tests -v
bash scripts/smoke_gpu.sh
```

For a CPU-only introduction, install the base package in a Python 3.10 or 3.11 environment. The first command after installation selects 2 and 3 examples. The second reports a synthetic mean quality of 27.5 for FitShot.

```bash
python -m pip install -e .
python -m fitshot data/demo.jsonl
python code/evaluation/evaluate.py data/demo.jsonl
```

## Dataset

1. **JCSD**. We use the Java methods and comments from [TL-CodeSum](https://github.com/xing-hu/TL-CodeSum/tree/f2c176eb8f7ad7bfb1d7d47efac807f9d21c1085/data). The split removes repeated training methods, training overlap in validation and test, and test overlap in validation. The compressed manifests record retained row indices, token lengths and quotation positions. They restore the historical subtoken boundaries from the upstream files.

2. **CommitBench Java**. We use the [official CSV splits](https://huggingface.co/datasets/Maxscha/commitbench/tree/1500792cd6998308da046ba72b688156b2ffa471). The row indices freeze the Java filtering, deduplication, review exclusions and original six-tokenizer length filter. The loader removes metadata lines from messages and preserves each diff. Rebuilding uses the recorded selections without rerunning manual review.

```bash
python scripts/download_data.py comment
python scripts/download_data.py commit
python -m fitshot.preprocessing comment data/JCSD outputs/data/comment
python -m fitshot.preprocessing commit data/CommitBench outputs/data/commit
```

The loader verifies the upstream files and the SHA-256 of ordered code/reference pairs against [datasets.json](configs/datasets.json). Only training rows enter the retrieval pool.

| Task | Train | Validation | Test |
| --- | ---: | ---: | ---: |
| Comment | 58,112 | 6,392 | 6,489 |
| Commit | 101,581 | 22,455 | 22,484 |

## Our Approach

### Stage 1. Retrieval and Prompt Construction

**Goal** — Keep demonstration order fixed while varying the count for the same query.

(1) Obtain a model from [models.yaml](configs/models.yaml). Accept any required upstream terms and authenticate with Hugging Face for gated models. Keep the specified directory name because the protocol uses it to select the model adapter. For custom model code, inspect the pinned source before passing `--trust-model-code`.

```bash
python scripts/download_model.py CL-7B
MODEL=models/CodeLlama-7b-Instruct-hf
```

(2) BM25 splits on whitespace, preserves case and repeated query terms, and selects the top 80 before slicing. The rank file stores the first 30 indices and first six scores. ConE optionally reranks the 30 examples by the summed query loss under each one-example prompt. Both tasks use a prefilled `<Repair>` tag.

```bash
python -m fitshot.run_fitshot retrieve comment outputs/data/comment outputs/ranks.jsonl
```

### Stage 2. Scoring, Selection and Continuation

**Goal** — Choose a demonstration count without reading a reference answer.

For each prompt, average negative natural log probabilities over the query tokens and separately over up to eight valid answer tokens. Skip wrapper tags, whitespace-only tokens and special tokens. Select the lowest score, favoring the smaller count within 1e-12.

```text
score(n) = 0.6 × code_nll(n) + 0.4 × prefix_nll(n)
```

When all prefixes are empty, use the lowest available code loss. Missing scores are represented by null values. An unscoreable query cannot silently contribute a zero loss.

(1) **Online FitShot** shares prefill computation across prompts. It keeps each partial answer's KV state and resumes the selected candidate. This command uses the ranks from Stage 1.

```bash
python -m fitshot.run_fitshot online comment outputs/data/comment outputs/online.jsonl \
  --model "$MODEL" --input outputs/ranks.jsonl
python scripts/verify_outputs.py outputs/online.jsonl
```

(2) **Offline comparison** generates all five candidates so every policy can be evaluated on a common answer pool. The scripts run retrieval, generation and scoring in separate processes. Use a fresh output directory for each run. For a short trial, append `--limit 10` and use a separate destination.

```bash
bash scripts/run_comment.sh "$MODEL" outputs/comment/CL-7B
bash scripts/run_commit.sh "$MODEL" outputs/commit/CL-7B
RANKING=cone bash scripts/run_comment.sh "$MODEL" outputs/cone/comment/CL-7B
RANKING=cone bash scripts/run_commit.sh "$MODEL" outputs/cone/commit/CL-7B
python scripts/verify_outputs.py outputs/comment/CL-7B/scored.jsonl
```

(3) **Scoring protocols** follow the model groups in [protocol.py](code/FitShot/inference/protocol.py). The original six BM25 comment models use a separate native HF prefix probe. Their commit runs use vLLM query and answer probabilities. DeepSeek-Coder 6.7B, StarCoder2, Yi-Coder and OpenCoder use native templates and vLLM prefix chunks. ConE and the online benchmark use an HF FP32 scoring head. Full-output NLL is scored separately over the entire valid answer body.

Each output records model and prompt identifiers, sampling settings, raw text, selected token IDs, natural-log probabilities, segment offsets and stop reasons. `generated.jsonl` retains vLLM probabilities. `scored.jsonl` keeps those values alongside the selection and full-body losses. To rerun only scoring, reuse the existing generation file with the same model, data and ranking protocol.

```bash
python -m fitshot.run_fitshot replay comment outputs/data/comment outputs/rescored.jsonl \
  --model "$MODEL" --input outputs/comment/CL-7B/generated.jsonl
```

## Evaluation

### Main Results and Baselines

Run the evaluator on the complete scored split. By default it computes Exact Match, sentence [B-Norm BLEU-4](https://zenodo.org/records/7578503), ROUGE-L and CIDEr. For six metrics, provide the [METEOR 1.5 distribution](https://github.com/mjdenkowski/meteor) with its adjacent `data/paraphrase-en.gz` and the pinned RoBERTa-large model. BERTScore uses layer 17, no IDF, and no baseline rescaling. CIDEr uses one reference corpus per task and its native scale. Other metrics are multiplied by 100.

```bash
python scripts/download_model.py bert
bash scripts/run_evaluation.sh outputs/comment/CL-7B/scored.jsonl \
  --meteor-jar /path/to/meteor-1.5/meteor-1.5.jar --roberta models/roberta-large \
  > outputs/comment/CL-7B/results.json
bash scripts/run_evaluation.sh outputs/commit/CL-7B/scored.jsonl
```

The report includes all fixed counts, seed-42 Random, MBR, Full-output NLL and FitShot. BM25 runs also report the zero-boundary and real-sixth-score variants of Adaptive-k. Best-Fixed uses test mean BLEU retrospectively. Oracle uses the best BLEU answer per query. Both are descriptive comparisons. All metrics for a method use the same chosen answers.

### Ablation and Sensitivity

The report includes the exact mean under uniform random selection (`random_expected`). The `full8_metrics` fields restrict comparisons to queries where all five selector prefixes contain eight valid tokens.

The default report compares FitShot with code only, prefix only, equal weights, z-score normalization and min-max normalization. It also varies the prefix length from 1 to 8 and the code weight from 0 to 1 in steps of 0.1.

Run the following analyses on a complete offline split. For older scored files without code identities or HF query losses, first run the replay command above on the saved generations.

```bash
bash scripts/run_evaluation.sh outputs/comment/CL-7B/scored.jsonl \
  --extended --bootstrap 60 --meteor-jar /path/to/meteor-1.5/meteor-1.5.jar \
  > outputs/comment/CL-7B/analysis.json
```

* **Extended sensitivity** uses HF FP32 losses for both code and answer tokens. The `hf_sensitivity` section compares FitShot and prefix-only selection at 1, 2, 4, 6, 8, 10, 12, 16, 24, 32 and all valid tokens. Shorter answers contribute all available body tokens. At eight tokens, it also varies the code weight from 0.1 to 0.9 for raw, z-score and min-max scoring. Different scoring backends can yield different choices at eight tokens.
* **Paired comparisons** report FitShot minus each ablation in metric points, with 95% percentile intervals for BLEU, ROUGE-L and optional METEOR. The bootstrap resamples groups of identical whitespace-normalized code with seed 20261024. Use `--bootstrap 60` for the six-model study (4,000 draws) or `--bootstrap 30` for the three-model study (100,000 draws). The Bonferroni correction covers five BLEU contrasts per model across both tasks. Each command evaluates one model and task.

### Inference Efficiency

Use an otherwise idle device. The benchmark samples 500 test queries with seed 42, uses 10 separate warmups, rotates method order, synchronizes CUDA around each request and checks continuation against uninterrupted decoding during warmup. The timed methods are Random, Adaptive-k, FitShot, MBR and ConE. Retrieval ranks are prepared before timing.

```bash
bash scripts/run_baselines.sh comment outputs/data/comment outputs/timing.jsonl \
  --input outputs/ranks.jsonl --model "$MODEL"
python -m fitshot.evaluation.efficiency.report outputs/timing.jsonl
```

### Reproduction Checks

See [Reproduction checks](REPRODUCIBILITY.md) for model coverage, comparisons with saved results and limits on numerical agreement.
