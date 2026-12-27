# DevMentor Cloud (main Mistral version)

The existing Qwen offline application, adapter, original datasets and results remain unchanged. The new version moves only the generative model to a GPU session; existing PDF retrieval, MiniLM, FAISS, validation and Streamlit stay on E:. No extra local packages or Mistral model downloads are needed. Both Mistral modes must use the same Mistral 7B Instruct v0.2 4-bit checkpoint and common prompt/decoder, with the adapter disabled or enabled per request.

## Data

[NVIDIA TechQA-RAG-Eval](https://huggingface.co/datasets/nvidia/TechQA-RAG-Eval), derived from [IBM TechQA](https://github.com/ibm/techqa), Apache-2.0 according to the dataset card. Although the publisher intended it for evaluation, here a bounded, explicitly adapted subset is used for training only; we make no claim of benchmarking on the original TechQA set. The notebook filters answerable rows to evidence that contains the target answer, extracts bounded reference windows, and splits by supporting source document before selecting a maximum of 160 train and 32 validation rows. An additional 48 training and 12 validation original fictional build-queue examples practice rule application and refusals. Data counts are only confirmed when the notebook runs. No existing RAG PDF is included as training data. CedarGate is an independent knowledge source, not a training file. Keep dataset-source attribution with any derived samples; do not publish large caches or unreviewed personal information.

## Train on Google Colab

1. Upload `Mistral_Train_and_Evaluate.ipynb` from this directory to Colab, select a free available T4 GPU runtime. Run the notebook cells. The model uses `unsloth/mistral-7b-instruct-v0.2-bnb-4bit`, the 4-bit variant of the course model; rank 16/alpha 16, response-only SFT, initial one epoch. The code stops if insufficient supported source records are found.
2. Save `mistral_devmentor_adapter.zip` to `E:\tips hindawi\cloud` when prompted. Do not overwrite the original Qwen adapter. Save `mistral_unseen_raw.json` into `cloud/results`. The raw evaluation measures strict JSON, parsed structure and generation time; manually review correctness and source attribution from the embedded retrieved contexts. The actual run artifacts are included below.
3. If cloud download prompts default to C:, explicitly select E:. The base weights, packages and external dataset stay on the cloud runtime.

## Actual training and evaluation

The 27 December 2026 Colab T4 run completed 52 steps on 208 examples. The [actual comparison report](results/MISTRAL_COMPARISON.md) shows 8/10 vs 10/10 strict JSON and 7/10 vs 4/10 fully correct responses, base vs fine-tuned. The 44 validation examples were prepared but not used to measure validation loss. GPU serving was verified through the Windows proxy and Kaggle/ngrok, including Base → Fine-tuned → Base switching. See [live verification](results/mistral_live_verification.json).

## Serve on Kaggle GPU (course's Ngrok approach)

Run `Mistral_Serve.ipynb` in a GPU notebook whose provider permits tunneling / web service operation, with internet enabled. Attach the adapter ZIP as a **private** input. Run setup/model cells, then the serving cell; do **not** execute the final stop cell until finished. Choose a strong private access key (20+ printable ASCII characters, no spaces) and enter an ngrok authtoken via hidden inputs; never put either secret in a notebook or repository. The FastAPI service requires bearer authentication on both endpoints. The free Colab tier is for notebook work, not bypassing the notebook UI with a web service; use a permitted Kaggle/runtime for the tunnel. GPU availability and sessions can expire.

On Windows run `Start-DevMentor-Cloud.bat`. Enter the HTTPS tunnel URL and same access key. Open `http://127.0.0.1:8502`. Base/Fine-tuned choices use the same cloud model; the local retrieval and parser remain identical. Each request sends the question and retrieved learning excerpts to the authorized cloud runtime; do not ask with confidential information. Shut down the notebook's service after the demonstration.

## Offline backup

Original `Start-DevMentor.bat` still launches the Qwen app on port 8501. Cloud uses 8502/8002 to avoid conflict. Existing evaluation results are historical Qwen results, not Mistral measurements. Never compare them as if the model had already been trained.

## GitHub

Commit code, notebooks (review outputs before pushing), the original authored PDFs, requirements, and verified reports. Do not commit the base model, adapter ZIP, cloud dataset/cache, URL secrets, or ngrok token. The adapter can be provided separately after validation, with license/attribution as appropriate. Keep the notebook credentials and live tunnel URL private; repository users configure their own runtime.
