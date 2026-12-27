# Mistral 7B: actual unseen-knowledge evaluation

Run: 27 December 2026, Google Colab Tesla T4. One epoch on 208 examples (160 external technical QA + 48 authored); 44 separate validation examples prepared, but validation loss was not measured. 52 steps; 41,943,040 of 7,283,675,136 parameters trainable (0.5758%); training runtime 254.8147 s; mean training loss 0.12475317874206947. Numbers from executed Colab output.

Ten CedarGate questions, two modes, identical frozen contexts, prompt and greedy settings. Repeated base answer was identical before and after fine-tuned warmup. This is not an evaluation of the original NVIDIA benchmark.

| Metric | Base + RAG | Fine-tuned + RAG |
|---|---:|---:|
| Fully correct (manual strict rubric) | 7 | 4 |
| Partial/incomplete | 3 | 4 |
| Incorrect or irrelevant | 0 | 2 |
| Fully correct after parsing | 7 | 4 |
| Strict JSON validity | 8 | 10 |
| Parser success | 9 | 10 |
| Expected page retrieved | 10 | 10 |
| Expected page cited | 9 | 10 |
| Only expected pages cited | 4 | 10 |
| Factual claims supported by retrieved context | 10 | 10 |
| Unsupported or contradicted factual claims | 0 | 0 |
| Mean warm GPU generation (seconds) | 2.182 | 2.377 |

Manual rubric: full requires all expected answer elements (including reasoning and action/effect); partial means central fact or relevant rule is correct but incomplete; incorrect means the answer does not address the question. Citation metrics test page selection, not factual correctness. Grounding measures claims, not usefulness: a supported but irrelevant reply is not correct. Invalid structured responses cannot receive displayed citation credit. Timing excludes retrieval, networking, and startup.

Fine-tuning improved strict JSON and source selection but produced fewer complete answers. It often repeated rules rather than applying them. Low training loss is not a generalization metric; small sample and absence of validation loss prevent conclusions about overfitting. No retraining or cherry-picking was performed.

See [raw actual results](mistral_unseen_raw.json), [per-response grading](mistral_comparison.csv) and [summary JSON](mistral_comparison_summary.json). Original Qwen results are unchanged. End-to-end Kaggle inference was subsequently verified with a live Base → Fine-tuned → Base check; see [live verification](mistral_live_verification.json). This smoke test is separate from the original ten-question benchmark.
