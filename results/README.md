# Evaluation results (26 December 2026)

Actual Colab T4 QLoRA training completed: 96 training examples, 20 held-out examples, 3 epochs, 72 optimizer steps, training runtime 48.45 s, average training loss 0.2831. LoRA rank 16; 8,798,208 trainable parameters (1.75%). Original training cell outputs are preserved (code formatting and comments cleaned after execution) in `../notebooks/FineTuning_Unsloth_Executed.ipynb`. Raw cloud metrics and responses: `unsloth-training-report.json`.

## Held-out structured response evaluation (exact supplied contexts)

| Metric | Base | Fine-tuned |
| --- | ---: | ---: |
| Valid JSON | 4/20 | 20/20 |
| Exact expected source IDs | 0/20 | 17/20 |

## Local end-to-end RAG benchmark (CPU, same 12 questions)

| Metric | Base | Fine-tuned |
| --- | ---: | ---: |
| Expected file retrieved | 10/10 | 10/10 |
| Expected file cited | 2/10 | 10/10 |
| Off-topic refusal | 2/2 | 2/2 |

Raw base CSV: `evaluation-20261226-004924.csv`. Raw fine-tuned CSV: `evaluation-20261226-011458.csv`. Local regression-testing smoke test produced the correct definition with a citation to `03-testing-quality.pdf`, page 2. All 17 automated code tests passed.

## Manual spot review of the local fine-tuned answers

Based on the original notes: SDLC, low coupling, regression testing and merge conflict definitions are supported. The Waterfall/Agile, functional/non-functional requirements, monolith/microservices, unit/integration tests and delivery/deployment comparisons are incomplete because only one comparison side is addressed. The monolith wording is also imprecise. The Sprint Retrospective answer confuses it with Sprint Review and is incorrect. Both off-topic refusals are appropriate. Citation match is therefore **not** factual answer accuracy. Future training should improve comparison answers and distinguish closely related concepts. This small 0.5B model and small original dataset are intended for demonstration, not authoritative instruction.

The local inference model applies exported ordinary LoRA weights using PyTorch directly to the original full-precision Qwen weights in memory; the original cached model is untouched. The cloud evaluation used the quantized training base, so the two benchmarks should not be treated as identical experiments.
