from pathlib import Path
import os

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "pdfs"
INDEX_DIR = ROOT / "vector_db"
MODEL_NAME = os.getenv("DEVMENTOR_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")
ADAPTER_DIR = ROOT / "models" / "devmentor_lora"
MODEL_MODE = os.getenv("DEVMENTOR_MODEL_MODE", "auto").lower()
EMBEDDING_MODEL = os.getenv("DEVMENTOR_EMBEDDINGS", "sentence-transformers/all-MiniLM-L6-v2")
TOP_K = max(1, min(8, int(os.getenv("DEVMENTOR_TOP_K", "4"))))
MIN_SCORE = float(os.getenv("DEVMENTOR_MIN_SCORE", "0.30"))

def adapter_available():
    return (ADAPTER_DIR / "adapter_config.json").is_file() and (ADAPTER_DIR / "adapter_model.safetensors").is_file()


def configured_model_mode():
    if MODEL_MODE not in {"auto", "base", "finetuned"}:
        raise ValueError("DEVMENTOR_MODEL_MODE must be auto, base, or finetuned.")
    ready = adapter_available()
    if MODEL_MODE == "finetuned" and not ready:
        raise RuntimeError("Fine-tuned adapter is not installed. Run Install-Adapter.bat after training.")
    return "finetuned" if ready and MODEL_MODE != "base" else "base"

def configure_cache():
    for key, relative in {
        "HF_HOME": ".cache/huggingface",
        "HF_HUB_CACHE": ".cache/huggingface/hub",
        "HF_XET_CACHE": ".cache/huggingface/xet",
        "SENTENCE_TRANSFORMERS_HOME": ".cache/sentence-transformers",
        "TORCH_HOME": ".cache/torch",
        "XDG_CACHE_HOME": ".cache/xdg",
    }.items():
        os.environ.setdefault(key, str(ROOT / relative))
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
