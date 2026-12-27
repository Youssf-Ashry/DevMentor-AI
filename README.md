# 🚀 [Tips Hindawi](https://www.tipshindawi.com/) Challenge (June–July) 2026

> 🏆 This repository is my official submission for the [ **Tips Hindawi** ](https://www.tipshindawi.com/) **Challenge (June–July) 2026**.

## 👤 Participant

| Field            | Value                                |
| ---------------- | ------------------------------------ |
| Full Name        | Youssef Ashry |
| Project Name     | DevMentor AI |
| GitHub Username  | Youssf-Ashry |
| Challenge Batch  | June–July 2026                       |
| Training Program | Large Language Models (LLMs) Program |
| Organization     | [**Edrak for Ai**](https://edrak4ai.com/en)                         |

---

# 📖 Project Overview

DevMentor AI is an AI-powered software engineering personal tutor combining **Mistral 7B Instruct v0.2**, **Unsloth QLoRA fine-tuning**, **Retrieval-Augmented Generation (RAG)**, LangChain chains and structured output parsing. It answers English questions using five original PDF learning notes with citations, page numbers and source excerpts. The main version uses a Kaggle GPU through an authenticated ngrok tunnel; the original offline Qwen version is preserved as a backup.

---

# ✨ Features

* Compare **Base Model + RAG** and **Fine-tuned Model + RAG** using the same Mistral checkpoint, prompt, retrieval and generation settings. The fine-tuned mode is the default.
* Retrieve PDF passages with MiniLM embeddings and FAISS; inspect cited pages and similarity scores.
* Validate structured answers and citation IDs, decline unsupported questions, and display invalid-output errors separately.
* Use an unseen fictional CedarGate case study to test generalization beyond training examples.
* Run the existing Streamlit interface on Windows while generation runs on a remote GPU. No paid LLM API or local Mistral weights are required; GPU and tunnel availability depend on provider limits.

---

# 🛠️ Technologies Used

* **Language:** Python 3.11
* **LLM:** `unsloth/mistral-7b-instruct-v0.2-bnb-4bit` (main); Qwen2.5-0.5B-Instruct (offline backup)
* **Fine-tuning:** Unsloth, 4-bit QLoRA, PEFT, TRL SFTTrainer, Google Colab T4
* **RAG:** pypdf, LangChain RecursiveCharacterTextSplitter, SentenceTransformers (`all-MiniLM-L6-v2`), FAISS IndexFlatIP
* **Chaining and output parsing:** LangChain PromptTemplate, RunnableLambda, PydanticOutputParser
* **Serving:** Kaggle GPU, FastAPI, Uvicorn, ngrok HTTPS bearer authentication
* **Frontend and testing:** Streamlit, pytest, FastAPI TestClient

---

# ⚙️ Installation

### First-time setup

1. Clone the repository onto your preferred drive (for example, E:) and make `uv` available on PATH.
2. On Windows, run `Setup-DevMentor.bat`. It installs dependencies, builds the FAISS index and caches the optional Qwen backup model on the project drive. Internet is needed for the initial setup.
3. Obtain the trained Mistral adapter separately (see the [cloud guide](cloud/README.md) and [adapter integrity record](cloud/results/mistral_adapter_integrity.json)). If an adapter is unavailable, run [Mistral_Train_and_Evaluate.ipynb](cloud/Mistral_Train_and_Evaluate.ipynb) on a Colab T4 GPU to create it. Existing trained weights do not require retraining.
4. Upload the adapter privately to Kaggle and attach it as an input to [Mistral_Serve.ipynb](cloud/Mistral_Serve.ipynb). Enable GPU and Internet.

### Start the main Mistral application

1. Run the setup, settings and model-loading cells in the serving notebook, then its serving cell. **Do not run the final stop cell** until finished.
2. Choose a private access key (20+ printable ASCII characters, no spaces) and enter your ngrok authtoken in the hidden prompts. Copy the HTTPS URL printed by the notebook. Never commit or share either secret.
3. Run `Start-DevMentor-Cloud.bat`; enter the HTTPS URL and the same private access key. Open [http://127.0.0.1:8502](http://127.0.0.1:8502).
4. Keep the GPU notebook and launcher running. When a GPU session expires, rerun the serving notebook (not the training notebook); if the existing service is still active, simply reuse its URL and access key.

### Offline backup

Run `Start-DevMentor.bat` and open [http://127.0.0.1:8501](http://127.0.0.1:8501). To enable the original Qwen fine-tuned mode, obtain `devmentor_lora.zip` separately and run `Install-Adapter.bat` once. See [original local project details](docs/PROJECT_DETAILS.md).

---

# 🚀 Usage

Select **Fine-tuned Model + RAG** or **Base Model + RAG** in the sidebar, ask an English software engineering question, and expand the source to see its evidence. Switch to the other mode and repeat the same question. Each message shows which model mode produced it. Questions are independent; chat history is not conversational memory.

**Pipeline:** PDF extraction → text chunks → normalized MiniLM embeddings → FAISS → top relevant chunks → shared prompt → Mistral on GPU (adapter enabled/disabled) → structured parser and citation validation → Streamlit.

**Training data:** 160 supported technical QA examples adapted from [NVIDIA TechQA-RAG-Eval](https://huggingface.co/datasets/nvidia/TechQA-RAG-Eval) (derived from IBM TechQA) and 48 original fictional examples; 44 separate validation examples were prepared. The source documents were split before selecting examples. Neither the original RAG PDFs nor CedarGate were used for Mistral fine-tuning. See [data provenance and limitations](cloud/README.md).

---

# 📸 Demo

* Ask `What is the difference between Agile and Waterfall?` to display the answer and open its source (`01-development-lifecycle.pdf`, page 1).
* Ask `What percentage of eligible users initially receive CedarGate's Lantern feature flag?` in both modes. Both returned **5 percent** with the correct page during live testing.
* Ask `If Lantern runs for 25 minutes with an error rate of exactly 2%, should CedarGate proceed to the next rollout stage? Explain why.` Expected: no, the error rate must be strictly below 2%; remain at 5%.
* Ask an unrelated question to demonstrate scope limits. Model outputs should be checked against the source, not assumed correct.

[Presentation guide (Egyptian Arabic)](docs/PRESENTATION_GUIDE.md) · [CedarGate reference](data/pdfs/05-feature-flags-cedargate.pdf) · [Live model-switch verification](cloud/results/mistral_live_verification.json)

---

# 📈 Results

### Mistral 7B (main version)

Actual Colab T4 training: 208 training examples, one epoch, 52 optimizer steps, 41,943,040 trainable parameters (0.5758%), 254.81 seconds, mean training loss **0.12475**. The 44 prepared validation examples were not used to calculate validation loss.

Ten unseen CedarGate questions were evaluated in both modes with identical frozen retrieved context, prompt and greedy generation settings.

| Metric | Base + RAG | Fine-tuned + RAG |
| --- | ---: | ---: |
| Fully correct answers (strict manual rubric) | 7/10 | 4/10 |
| Strict JSON validity | 8/10 | 10/10 |
| Expected page cited | 9/10 | 10/10 |
| Only expected pages cited | 4/10 | 10/10 |
| Factual claims supported by context | 10/10 | 10/10 |
| Unsupported or contradicted factual claims | 0/10 | 0/10 |
| Mean warm GPU generation time | 2.182 s | 2.377 s |

Fine-tuning improved formatting and citation precision, but reduced fully correct answers in this small benchmark. It does not establish that overfitting is absent. The timing excludes retrieval, networking and startup. The full report, raw outputs and manual rubric are in [cloud/results/MISTRAL_COMPARISON.md](cloud/results/MISTRAL_COMPARISON.md).

The Windows → ngrok → Kaggle GPU path was tested live with Base → Fine-tuned → Base; the three responses correctly cited CedarGate and returned 5 percent. The automated suite contains 24 tests.

### Historical Qwen results (offline backup)

The original Qwen dataset, weights, training outputs and results are preserved. See the [original evaluation](results/README.md) and [controlled unseen-Qwen comparison](results/UNSEEN_COMPARISON.md). These are separate experiments, not Mistral measurements.

---

# 🔮 Future Improvements

* Expand and diversify training examples that require reasoning and complete answers.
* Measure validation loss and evaluate a larger independent test set.
* Improve retrieval and factual-quality evaluation, and add Arabic support.

---

# 📚 About the Challenge

This project was developed as part of the [**Tips Hindawi**](https://www.tipshindawi.com/) Challenge (June-July) 2026, associated with the Large Language Models training program at [**Edrak for Ai**](https://edrak4ai.com/en).

---

# 📄 License

Shared for educational and portfolio purposes. The original learning notes are authored project material; third-party datasets, model weights and dependencies retain their own licenses.
