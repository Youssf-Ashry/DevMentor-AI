# 🚀 Tips Hindawi Challenge (June–July) 2026

> DevMentor AI — educational submission for the [Tips Hindawi](https://www.tipshindawi.com/) Challenge.

## 👤 Participant

| Field | Value |
| --- | --- |
| Full Name | Youssef Ashry |
| Project Name | DevMentor AI |
| GitHub Username | Youssf-Ashry |
| Challenge Batch | June–July 2026 |
| Training Program | Large Language Models (LLMs) Program |
| Organization | [Edrak for Ai](https://edrak4ai.com/en) |

## 📖 Project Overview

DevMentor AI is a local software engineering personal tutor combining Retrieval-Augmented Generation (RAG), prompt chains, structured output parsing and an Unsloth QLoRA fine-tuning workflow. It searches a fixed collection of original educational PDF notes and generates explanations with source citations and page numbers. Fine-tuning teaches the answer format and evidence attribution; the RAG knowledge base supplies reference facts. The base model remains usable before training. It refuses when retrieval is insufficient or output citations are invalid. Citation validation is not a guarantee of factual accuracy.

## ✨ Features

- Question answering over five PDF learning documents, including a new fictional unseen case study.
- Semantic retrieval using normalized sentence embeddings and FAISS cosine similarity.
- Local instruction-tuned Hugging Face LLM; no paid API or API key needed.
- LangChain prompt chaining and structured Pydantic output parsing in fine-tuned mode.
- Unsloth 4-bit QLoRA training on a custom grounded Q&A dataset, with before/after validation and adapter export.
- Local standard LoRA adapter with automatic base/fine-tuned model selection; no new full model download is required.
- Source excerpts, page numbers and refusal handling.
- Streamlit interface and FastAPI backend.
- Offline core unit tests, mocked API tests and repeatable model evaluation.

## 🛠️ Technologies Used

| Layer | Technology |
| --- | --- |
| Document loading | pypdf |
| Text chunking | LangChain RecursiveCharacterTextSplitter |
| Embedding model | sentence-transformers/all-MiniLM-L6-v2 |
| Vector index | FAISS IndexFlatIP, normalized vectors |
| LLM | Qwen/Qwen2.5-0.5B-Instruct, Transformers, CPU PyTorch |
| Fine-tuning | Unsloth FastLanguageModel, 4-bit QLoRA, PEFT, TRL SFTTrainer (Colab T4) |
| Generation | LangChain PromptTemplate, RunnableLambda, PydanticOutputParser |
| Backend | Python 3.11, FastAPI, Pydantic, Uvicorn |
| Frontend | Streamlit |
| Evaluation | unittest, pytest, FastAPI TestClient |
| Notebook | Jupyter |

### Relationship to Edrak training

The approach follows `Lecture_3_RAG.ipynb` (PDF extraction, chunking, SentenceTransformer embeddings and raw FAISS retrieval), `update-rag.ipynb` (LangChain-based PDF RAG), `Update_Chaining.ipynb` (composing steps), `Update_OutputParser (1).ipynb` (parsing model outputs), and `FineTuning_NewKnowledge.ipynb` (Unsloth, 4-bit loading, LoRA, supervised fine-tuning, response-only training and adapter saving). `Quantization.ipynb` also motivated reduced-memory training. The pipeline is newly implemented for this project. This document describes the original offline Qwen version, which intentionally omits ngrok. The current main Mistral version uses an authenticated ngrok tunnel; see [cloud guide](../cloud/README.md).

### Architecture

```mermaid
flowchart TD
    A[Five PDF learning notes] --> B[Extract and split text]
    B --> C[SentenceTransformer embeddings]
    C --> D[(FAISS index + JSON metadata)]
    U[Streamlit chat] --> API[FastAPI POST /query]
    API --> Q[Embed question]
    Q --> D
    D --> R[Relevant passages + page metadata]
    R --> P[LangChain prompt]
    T[Grounded Q&A training dataset] --> FT[Unsloth QLoRA on T4]
    FT --> L[SFT LoRA adapter]
    L --> M[Local Qwen model + optional adapter]
    P --> M
    M --> V[Output parser and citation validation]
    V --> U
```

### Knowledge base

The original four PDFs in `data/pdfs/` are original learning notes, not copied textbooks or official standards. The editable text lives in `data/notes/`. Topics: development lifecycle, requirements and architecture, testing and quality, and version control and delivery. The fifth PDF, Feature Flags: CedarGate Case Study, was authored after training and is only in the RAG corpus. Run `python scripts/make_knowledge_pdfs.py` to regenerate them if needed, then rebuild the index. English questions are the supported scope of this initial model and corpus.

## ⚙️ Installation

### Windows (recommended)

Keep the project in `E:\tips hindawi`. Prerequisites: an existing `uv` command and internet access for the initial downloads (Python, packages, models). Use the provided scripts; no administrator access is required.

1. Run `Setup-DevMentor.bat` or open PowerShell here and execute `powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\Setup.ps1`.
2. Run `Start-DevMentor.bat` after setup succeeds.
3. Open `http://127.0.0.1:8501`. Backend API docs are at `http://127.0.0.1:8000/docs`.

If installation reaches the model download but the connection is interrupted, run `Resume-Model.bat` once internet access returns. It reuses the partial Hugging Face cache, skips dependency installation and reruns the tests after the model finishes.

The setup scripts redirect Python installations, virtual environment, package caches, Hugging Face model caches, temporary install files, Jupyter and user-level app/cache folders into this project on E:. They do not modify global Windows environment settings. The first download may take time and several GB of storage. The launch script uses cached Hugging Face files in offline mode. All runtime inference is local. The separate cloud training notebook contains only original software engineering learning notes and authored training examples.

### Fine-tuning with Unsloth (Colab T4)

1. Open [Google Colab](https://colab.research.google.com/) and upload `notebooks/FineTuning_Unsloth.ipynb` from this project. The dataset is bundled inside the notebook. Select **Runtime > Change runtime type > T4 GPU**, subject to availability, then **Runtime > Run all**. If Colab requests a runtime restart after package installation, restart and run the remaining cells.
2. The notebook trains LoRA rank 16 on the same Qwen2.5-0.5B-Instruct model using 4-bit loading and response-only SFT. It validates the held-out JSON format/source IDs before and after training and exports the actual results and adapter as `devmentor_lora.zip`.
3. Download the ZIP into `E:\tips hindawi` (choose this destination when the browser prompts). Run `Install-Adapter.bat`. It checks adapter compatibility, extracts the weights under `models/devmentor_lora` and runs local tests and an inference smoke test. The standard linear LoRA matrices are attached to the full-precision base model via switchable forward hooks using PyTorch and safetensors (no extra PEFT dependency or mutation of the cached base weights).
4. Run `Start-DevMentor.bat`; the sidebar shows `finetuned` if the adapter was installed. Use the two sidebar model choices to compare the unchanged base and existing fine-tuned adapter on the same prompt, retrieval and generation settings. The environment variable remains useful for the legacy CLI default.

The local Quadro M2000M has CUDA compute capability 5.0 and is below Unsloth's published minimum 7.0 for GPU training. Cloud training is therefore separated from local CPU inference. See [Unsloth requirements](https://unsloth.ai/docs/get-started/fine-tuning-for-beginners/unsloth-requirements). The Colab T4 training run completed successfully on 26 December 2026. Its actual validation report is in `results/unsloth-training-report.json`; the executed notebook with original cell outputs (code formatting and comments cleaned after execution) is in `notebooks/FineTuning_Unsloth_Executed.ipynb`. The full-precision local base differs from the 4-bit training base, so local inference is evaluated separately.

### Fine-tuning dataset

`training/train.jsonl` contains 96 examples and `training/validation.jsonl` contains 20. Each example has system/user/assistant messages with real PDF chunks, randomized source IDs, distractor passages, and the target `{topic, answer, source_ids}` JSON. In-domain source mappings were curated from the original 16 chunks. Two paraphrases of a concept stay within the same split; unrelated refusal examples are separate. Validation holds out concept groups, not the entire shared underlying corpus, and the original 12-question RAG benchmark is not used as exact training questions. The original datasets and standalone notebooks are frozen for the unseen-knowledge experiment. Do not regenerate them from the expanded knowledge base; doing so would contaminate that experiment.

### Useful commands after installation (PowerShell)

```powershell
. .\scripts\Environment.ps1
.\.venv\Scripts\python.exe -m backend.build_index
.\.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider
.\.venv\Scripts\python.exe -m backend.evaluate
```

Set `$env:DEVMENTOR_MODEL` before setup and startup to select a different compatible chat model. Default model is small and intended for CPU use. Model overrides need a fresh download. `DEVMENTOR_TOP_K` and `DEVMENTOR_MIN_SCORE` tune retrieval. `.env.example` documents these variables; set them explicitly in the shell (no automatic dotenv loading).

## 🚀 Usage

Start the service, open the chat, and ask an English question, for example:

- What is the difference between Agile and Waterfall?
- What is a functional requirement?
- How do unit and integration testing differ?
- What is a Git merge conflict?

Expand the cited source to see the exact retrieved passage. Each question is processed independently; chat history is a display convenience, not conversational memory. The first answer may take longer while models load.

### API

- `GET /health` reports service liveness, index status, configured default mode, and adapter availability. `POST /query` accepts `model_mode` (`base` or `finetuned`) per request.
- `POST /query` accepts `{"question":"What is regression testing?"}` and returns `topic`, `answer`, `sources` and `has_citations`. Each cited source includes its ID, filename, page, text and retrieval score. Fine-tuned mode parses the `topic`, `answer` and `source_ids` model JSON before resolving citations.

## 📸 Demo

The app and API are prepared; live demonstration screenshots should be captured after successful installation and model testing. No mock screenshot is presented as a live demo.

## 📈 Results

The initial real base-model evaluation (`results/evaluation-20261226-004924.csv`) retrieved the expected source for 10/10 in-domain questions, produced valid citations to the expected source for 2/10, and refused both off-topic questions (2/2). Several otherwise relevant generated answers omitted required citations. All 17 tests passed, including the standard LoRA merge test. This motivates fine-tuning specifically for structured, cited answers. The actual Colab held-out results on 20 examples: valid JSON improved from 4/20 to 20/20 and exact source IDs from 0/20 to 17/20. Training took 48.45 seconds for 3 epochs (72 steps) with mean training loss 0.2831. The actual local fine-tuned end-to-end evaluation (`results/evaluation-20261226-011458.csv`) retrieved the expected source for 10/10, cited the expected file for 10/10, and refused 2/2 off-topic questions. The original benchmark is historical; newer runs use the common structured prompt and expanded index, so they are not exact replications. Manual review found five incomplete comparison answers and one incorrect Scrum answer, so source match is not factual accuracy. See `results/README.md` for the review and limitations.

## 🔮 Future Improvements

- Evaluate and tune chunk size, retrieval threshold and model quality.
- Add Arabic software engineering questions using a multilingual embedding model.
- Add a larger or quantized model when hardware support permits.

## 📚 About the Challenge

This project was developed for the [Tips Hindawi](https://www.tipshindawi.com/) Challenge (June–July 2026), associated with the LLMs training program at [Edrak for Ai](https://edrak4ai.com/en).

## 📄 License

Shared for educational and portfolio purposes. Third-party dependencies and model weights retain their respective licenses.
