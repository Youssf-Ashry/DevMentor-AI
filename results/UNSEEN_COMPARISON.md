# Unseen RAG evaluation: CedarGate

## Design and scope

Original, fictional feature-flags/progressive-delivery reference: [05-feature-flags-cedargate.pdf](../data/pdfs/05-feature-flags-cedargate.pdf). The original four PDFs and both datasets were inspected; feature flag, feature toggle, progressive delivery, kill switch, canary, rollout gate and CedarGate-specific facts were absent. CedarGate, Lantern, Ember, Release Steward and Cedar Ledger are authored fictional case details, not external proprietary material. The fifth PDF was indexed only after training; no retraining or dataset changes. Five PDFs / 18 chunks, MiniLM 384-dimensional normalized vectors and FAISS IndexFlatIP.

Ten fixed questions (direct, conceptual, scenario and contextual reasoning); the exact questions, expected answers and evidence pages are in [unseen-questions.json](unseen-questions.json). Same Qwen2.5-0.5B-Instruct FP32 CPU model, tokenizer, system/user prompts, top-4 retrieval, minimum score 0.30, ordered numbered context, Pydantic parser, citation validation and greedy generation (max 192 new tokens). Retrieval was performed once per question then shared verbatim. Mode order alternated; both modes were warmed up using an original regression-testing question, and no warm-up was scored. A single base model remained in RAM; the adapter was disabled/enabled without weight mutation. Strict JSON means raw output accepted by json.loads; code-fenced JSON can still be accepted by the parser.

## Actual results (10 questions per mode)

| Metric | Base + RAG | Fine-tuned + RAG |
|---|---:|---:|
| Expected page retrieved | 10/10 | 10/10 |
| Strict raw JSON (no code fences) | 2/10 | 10/10 |
| Accepted Pydantic schema | 3/10 | 10/10 |
| Expected page cited in final output | 2/10 | 10/10 |
| All final citations point to expected page | 2/10 | 10/10 |
| Raw answer fully correct | 4/10 | 6/10 |
| Raw answer partially correct | 1/10 | 2/10 |
| Displayed answer fully correct | 1/10 | 6/10 |
| Displayed answer partially correct | 0/10 | 2/10 |
| Displayed refusal / validation rejection | 8/10 | 0/10 |
| Raw factual claims supported by context (even if irrelevant) | 6/10 | 10/10 |
| Raw answer contains an unsupported or contradicted claim | 4/10 | 0/10 |
| Displayed non-refusal with supported factual claims | 1/10 | 10/10 |
| Displayed answer contains unsupported or contradicted claim | 1/10 | 0/10 |
| Mean generation + parsing (seconds; warm model) | 8.08 | 6.60 |
| Median generation + parsing (seconds; warm model) | 7.97 | 6.41 |
| Mean warm retrieval + generation (seconds; Q2–Q10 only) | 8.28 | 6.68 |

First retrieval included encoder/index initialization (20.17 s); shared subsequent retrievals took approximately 0.01–0.02 s. The generation timings exclude model/adapter loading and shared retrieval. Timing is one run on this Windows CPU and depends on output length, hardware and background load; no speed claim beyond this run.

## Per-question review

Correct = answers the specific question (required scenario decision and applicable condition for reasoning questions; Q9 asks for the action). Partial = some requested content correct but missing or inappropriate explanation. Incorrect = wrong or irrelevant answer. Grounding checks whether substantive raw factual statements can be supported by supplied excerpts, not whether those facts answer the question. Hallucination counts a substantive unsupported or contradicted assertion (including wrong scenario decisions); irrelevant but true extracts are not hallucinations. Incorrect source ID syntax is separately recorded, not counted as a substantive factual hallucination. The final displayed grade is refused when the common validator rejects the output. Manual content review is not an independent blind human study.

| ID / type | Expected | Base raw content; final | Fine-tuned raw content; final |
|---|---|---|---|
| 1 / direct | 5 percent of eligible users. | **correct** — 5%; source ID malformed (filename). Final: refused. | **correct** — Correct initial 5%. Final: correct. |
| 2 / direct | Ember; it sends traffic to the Classic booking panel. | **partial** — Names Ember but omits Classic panel; malformed citations. Final: refused. | **correct** — Ember and Classic panel both correct. Final: correct. |
| 3 / direct | The Release Steward. | **correct** — Release Steward correct; fenced JSON parsed successfully. Final: correct. | **correct** — Release Steward correct. Final: correct. |
| 4 / conceptual | Code deployment from feature release. | **correct** — Correct separation; file name used instead of numeric ID. Final: refused. | **correct** — Correct separation of deployment and release. Final: correct. |
| 5 / conceptual | Removing old flags reduces maintenance complexity. | **incorrect** — Gives cleanup timing, not its purpose; empty source IDs. Final: refused. | **incorrect** — Gives unrelated but supported Cedar Ledger fact. Final: incorrect. |
| 6 / scenario | 25 percent, because both the time and error-rate conditions are satisfied. | **incorrect** — Invents 75%; the supported next stage is 25%. Final: incorrect. | **incorrect** — Quotes the 2% boundary instead of answering 25%. Final: incorrect. |
| 7 / scenario | Keep it at 5 percent; exactly 2 percent fails the strictly-below-2-percent gate. | **incorrect** — Says advance despite exactly 2% failing the gate. Final: refused. | **correct** — Correctly rejects advancement at exactly 2%. Final: correct. |
| 8 / reasoning | No. Keep it at 5 percent because the 20-minute minimum has not been reached. | **incorrect** — Advances despite the required 20 minutes. Final: refused. | **partial** — Correct no, but cites the wrong condition (2% boundary instead of duration). Final: partial. |
| 9 / scenario | Activate Ember immediately to disable Lantern and send traffic to the Classic booking panel. | **correct** — Correct action (activate Ember), malformed citations. Final: refused. | **correct** — Correct rule to activate Ember at 4% or higher. Final: correct. |
| 10 / reasoning | No. Wait until it has been stable for 14 days after full release. | **incorrect** — Says yes after 7 days, contradicting the 14-day rule. Final: refused. | **partial** — Correct no, but omits 14-day rule and adds unrelated facts. Final: partial. |

## Interpretation

The fine-tuned model is much more reliable at returning the requested structured format and valid numeric references. The base model sometimes knows the answer from context (e.g. Q1 and Q4) but returns malformed citations; the identical validator refuses those answers. Fine-tuned model answers Q5/Q6 with irrelevant extracts and gives incomplete or wrong reasoning in Q8/Q10. Thus perfect citation matching and JSON validity do not establish perfect answer correctness or context reasoning. The unseen case supplies meaningful evidence of transfer to a new document, but a single small case study cannot prove absence of overfitting. This comparison is separate from the original evaluation; earlier results remain unchanged and used different prompts/settings.

## Reproduction and evidence

- [Raw run](unseen-comparison-raw.json): actual raw outputs, parsed responses, selected context, retrieved passages/scores, cited sources and timing; all 10 context pairs verified identical.
- [Graded results CSV](unseen-comparison.csv): row-level manual grading and metrics.
- Regression warm-up / switch check: base → fine-tuned → base. The two base raw outputs are exactly identical, fine-tuned returns the supported regression definition with a citation.
- Re-run from project root after setup: `.venv\Scripts\python.exe -m backend.evaluate_unseen` (writes a new dated raw file when one exists). Grade new outputs independently; the recorded manual scores refer only to this run.
## Application verification

- 21 automated tests passed, including API per-request selection, frontend selector with both directions, invalid/missing-mode handling, existing tests and numerical LoRA equivalence with the legacy merge on a small linear layer.
- Actual `Start-DevMentor.bat` start: backend `/health` returned ready with adapter available and Streamlit HTTP 200. Both services were stopped after verification to allow clean normal startup.
- Live API: fine-tuned → base → fine-tuned using Q1; both fine-tuned responses returned 5 percent with page 1, base returned the expected validation refusal. Correct old regression-testing answer and off-topic refusal also verified. See [actual API responses](unseen-api-verification.json).
- SHA-256 before/after verified 14/14 preserved files (all seven adapter files, exported ZIP, both datasets, and historical evaluation report and data). See [integrity records](unseen-integrity.json). Git diff confirms original four PDFs, training scripts, notebooks and startup scripts were unchanged. No commit or push performed.
