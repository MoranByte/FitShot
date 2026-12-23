# Reproduction record

The checks below compare this release with the experimental artifacts used during development. The source snapshots are pinned in [configs](configs/). The comparison files, model weights and benchmark texts are excluded from the repository.

## Scope of the experiments

| Experiment | Models | Tasks |
| --- | --- | --- |
| BM25 | All ten generator entries in models.yaml | Comment and Commit |
| ConE | BM25 group excluding Gemma-7B and OpenCoder-8B | Both |
| Single-query timing | CL-7B, CL-13B, DS-16B | Both |
| Component checks | DS-6.7B, SC2-15B, Yi-9B | Both |

Use the same method and model for all rows of a scored file. Keep each model under its configured directory name. Use one complete task split for CIDEr. A partial run estimates the document frequencies from its own smaller reference corpus.

## Comparison with archived artifacts

| Check | Coverage | Result |
| --- | --- | --- |
| Reconstructed code and reference pairs | 217,513 rows across six splits | All six ordered SHA-256 hashes matched |
| BM25 top 30 | 57,820 test and validation queries | Identical indices and ordering |
| BM25 first six scores | 28,973 test queries | Exact matches |
| Rendered prompts | One example per model, task and count | 100 of 100 matched |
| Commit prompt token IDs | First 20 examples per original model and count | 600 of 600 sequences matched |
| FitShot selection and five component variants | 86,919 model-query pairs from three models | Identical choices given archived losses |
| Random and MBR selections | CL-7B, both test sets | Identical choices |
| BLEU, METEOR, ROUGE-L and CIDEr | CL-7B, one demonstration, both test sets | Maximum absolute error below 4e-15 on the internal scales |
| BERTScore F1 | First eight CL-7B pairs per test set | Maximum absolute error below 3e-7 on the 0–1 scale |

The BERTScore comparison used CPU FP32 against archived GPU values. The original METEOR files had the following SHA-256 values.

```text
014a3627d277a6f4ba5b44a20733f8dff28bbb428204c36abfda56565658ba09  meteor-1.5.jar
c147ac7d2c91f2fbb3ad31e4b352235061eb83145e0434daf217ee9ca5975f48  data/paraphrase-en.gz
```

## Runtime checks

The packaged code was installed from an isolated source copy using existing Python dependencies. The 13 unit and integration tests passed. A tiny Llama model generated 15 candidates on vLLM 0.5.4, with all 240 generated token probabilities present. Replaying the same cache twice on CPU yielded identical scored files. A separate two-query run used the vLLM chunked prefix route and retained 160 token probabilities across ten candidates. These synthetic runs exercise the program and carry no model quality claims.

## Limits

* The benchmark prompts and scores were checked using existing local snapshots. Fresh downloads, gated repository permissions and every upstream model revision were not independently tested on a new machine.
* The original GPU jobs used multiple workers, different batch shapes and historical caches. The release uses single-device stages. It has not been validated by regenerating all model and task combinations.
* For BM25 Commit on the original six models, query probabilities are captured during generation in this release. The historical run forced the generated prefix through a separate vLLM scoring request. The new runs may differ numerically. For the additional four models, the release completes all five prefix trajectories for offline comparisons. Some historical candidates were generated in separate jobs.
* The comparison script calculates a new sensitivity grid for a complete input file. Its available combinations can exceed those in historical reports. Warmups and timed examples are kept separate. Host-specific job schedulers, GPU allocation, cooling controls and background workload management remain outside this release.
