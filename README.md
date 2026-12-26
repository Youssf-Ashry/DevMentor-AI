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

DevMentor AI is an AI-powered personal tutor for software engineering. It combines **Retrieval-Augmented Generation (RAG)** with **Unsloth QLoRA fine-tuning**, prompt engineering, LangChain chaining, and structured output parsing to answer questions from four original PDF learning notes. It provides the topic, answer, cited source, page number, and supporting text, while refusing unsupported questions. The full application runs locally after training.

---

# ✨ Features

* Ask software engineering questions using a Streamlit chat interface.
* Retrieve relevant PDF passages with semantic embeddings and FAISS.
* Generate grounded, structured answers using a fine-tuned Qwen model.
* Show cited PDF files, page numbers, excerpts, and retrieval similarity.
* Validate response schemas and reject unsupported questions or invalid citations.
* Run locally on CPU after GPU training, without a paid LLM API.

---

# 🛠️ Technologies Used

* **Language:** Python 3.11
* **LLM:** Qwen2.5-0.5B-Instruct, Hugging Face Transformers, PyTorch
* **Fine-tuning:** Unsloth, 4-bit QLoRA, PEFT, TRL SFTTrainer, Google Colab T4
* **RAG:** pypdf, LangChain text splitters, SentenceTransformers (all-MiniLM-L6-v2), FAISS
* **Chaining and output parsing:** LangChain PromptTemplate, RunnableLambda, PydanticOutputParser
* **Backend:** FastAPI, Uvicorn, Pydantic
* **Frontend:** Streamlit
* **Testing:** pytest, FastAPI TestClient

---

# ⚙️ Installation

1. Clone or download the repository into a folder on your preferred drive. Install `uv` if not already available.
2. On Windows, run `Setup-DevMentor.bat` to install Python/dependencies, build the FAISS index, and download the base model. This requires internet access and stores project caches on the project drive.
3. For fine-tuned mode, open `notebooks/FineTuning_Unsloth.ipynb` in Colab, select a T4 GPU runtime, and run all cells. The original run and actual outputs are preserved in `notebooks/FineTuning_Unsloth_Executed.ipynb`. If you already have the exported adapter, skip retraining.
4. Place `devmentor_lora.zip` in the project root and run `Install-Adapter.bat` once to install and test it. The ZIP is an external training artifact, not committed to Git.
5. Run `Start-DevMentor.bat` and open [http://127.0.0.1:8501](http://127.0.0.1:8501). The API documentation is at [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs).

The app automatically uses the fine-tuned adapter when installed, otherwise it uses the base model. Local inference is offline. For more implementation details, see [Project details](docs/PROJECT_DETAILS.md).

---

# 🚀 Usage

* Start the application and confirm **Knowledge index ready** and **Model: finetuned** in the sidebar (if the adapter is installed).
* Ask an English software engineering question, for example: `What is the SDLC?`
* Open the source expander to inspect the cited PDF, page, and supporting text.
* Ask an unrelated question to test refusal and select **New conversation** to reset the chat display.

The current version uses a fixed collection of four original software engineering learning PDFs. Chat questions are handled independently; the displayed history is not conversational memory.

---

# 📸 Demo

**Live demo example (verified local fine-tuned output):**

- **Question:** What is the SDLC?
- **Topic:** Lifecycle
- **Answer:** The software development lifecycle (SDLC) is a way to organize work from identifying a problem to maintaining a deployed system. [1]
- **Source:** `01-development-lifecycle.pdf`, page 1.

Additional demo questions: `What is regression testing?` and `What is the capital of France?` (out-of-scope refusal).

The executed training demonstration is available in [FineTuning_Unsloth_Executed.ipynb](notebooks/FineTuning_Unsloth_Executed.ipynb).

---

# 📈 Results

The actual Colab T4 fine-tuning run used 96 training examples, 20 held-out examples, three epochs, and 72 optimizer steps. Training took 48.45 seconds with mean training loss 0.2831. Only 1.75% of the model parameters were trained using LoRA.

| Metric | Base | Fine-tuned |
| --- | ---: | ---: |
| Valid JSON (20 held-out examples) | 4/20 | 20/20 |
| Exact source IDs (20 held-out examples) | 0/20 | 17/20 |
| Expected PDF retrieved (10 local in-domain questions) | 10/10 | 10/10 |
| Expected PDF cited (10 local in-domain questions) | 2/10 | 10/10 |
| Off-topic refusals (2 local questions) | 2/2 | 2/2 |

All 17 automated code tests passed. Results are recorded in [results](results/README.md) with the actual training report and dated CSV evaluations. Citation matching and JSON validity are not factual accuracy; manual review found some incomplete comparison answers and an incorrect Scrum answer.

---

# 🔮 Future Improvements

* Expand and diversify the fine-tuning dataset, particularly comparative answers and related concepts.
* Improve factual-quality evaluation and retrieval settings.
* Add Arabic support and consider a larger model if hardware allows.

---

# 📚 About the Challenge

This project was developed as part of the [**Tips Hindawi**](https://www.tipshindawi.com/) **Challenge (June–July) 2026**.

[Tips Hindawi](https://www.tipshindawi.com/) is the internships department of [**Edrak for Ai**](https://edrak4ai.com/en), and the challenge encourages participants to build real-world projects, apply practical skills, and showcase their work through GitHub.

For more information about the challenge, training programs, and upcoming batches, visit the official [Tips Hindawi](https://www.tipshindawi.com/) website.

---

# 📄 License

This project is shared for educational and portfolio purposes.
