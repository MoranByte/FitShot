# Reproduction checks

## Scope of the experiments

| Experiment | Models | Tasks |
| --- | --- | --- |
| BM25 | All ten generator entries in models.yaml | Comment and Commit |
| ConE | BM25 group excluding Gemma-7B and OpenCoder-8B | Both |
| Single-query timing | CL-7B, CL-13B, DS-16B | Both |
| Six-model ablation | Original six BM25 models in [protocol.py](code/FitShot/inference/protocol.py) | Both |
| Three-model ablation | DS-6.7B, SC2-15B, Yi-9B | Both |

Use the same method and model for all rows of a scored file. Keep each model under its configured directory name. Use one complete task split for CIDEr. A partial run estimates the document frequencies from its own smaller reference corpus.

## Validation

| Check | Coverage | Result |
| --- | --- | --- |
| Reconstructed code and reference pairs | 217,513 rows across six splits | All six ordered SHA-256 hashes matched |
| BM25 top 30 | 57,820 test and validation queries | Identical indices and ordering |
| BM25 first six scores | 28,973 test queries | Exact matches |
| Rendered prompts | One example per model, task and count | 100 of 100 matched |
| Commit prompt token IDs | First 20 examples per original model and count | 600 of 600 sequences matched |
| FitShot selection and five component variants | 86,919 model-query pairs from three models | Identical choices given archived losses |
| Random and MBR selections | CL-7B, both test sets | Identical choices |
| BLEU, METEOR, ROUGE-L and CIDEr | CL-7B, one demonstration, both test sets | Maximum absolute error below 4e-15 before percentage scaling |
| BERTScore F1 | First eight CL-7B pairs per test set | Maximum absolute error below 3e-7 on the 0–1 scale |
| Extended sensitivity | CL-13B, Comment, 6,489 queries | Identical selections for all 49 settings given the same HF losses |
| Paired bootstrap | CL-7B, Comment, 6,426 code groups | All interval endpoints matched within 1e-12 using the original per-query scores |

The BERTScore comparison used CPU FP32 against archived GPU values. The original METEOR files had the following SHA-256 values.

```text
014a3627d277a6f4ba5b44a20733f8dff28bbb428204c36abfda56565658ba09  meteor-1.5.jar
c147ac7d2c91f2fbb3ad31e4b352235061eb83145e0434daf217ee9ca5975f48  data/paraphrase-en.gz
```

## Interpretation

* The six-model Comment bootstrap check uses the original BLEU scores. The evaluator computes B-Norm BLEU, so fresh intervals can differ even with identical selections.
* The checks cover saved inputs and selected outputs. The full ten-model experiment has not been regenerated. GPU kernels, batch sizes and prompt scoring can affect predictions and timing.
* For the original six BM25 Commit models, this implementation collects query probabilities during generation. The original study scored the prefix in a separate vLLM request.
