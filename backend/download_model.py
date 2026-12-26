from .config import configure_cache, MODEL_NAME

if __name__ == "__main__":
    configure_cache()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    AutoTokenizer.from_pretrained(MODEL_NAME)
    AutoModelForCausalLM.from_pretrained(MODEL_NAME)
    print(f"Cached {MODEL_NAME} on the project drive.")
