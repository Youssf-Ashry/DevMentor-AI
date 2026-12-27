import logging
from typing import Literal
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from .config import MIN_SCORE, INDEX_DIR, configured_model_mode, adapter_available
from .core import answer_question
from .retrieval import Retriever
from .generation import Generator

logger = logging.getLogger(__name__)
app = FastAPI(title="DevMentor AI", version="1.0.0", description="Source-cited software engineering Q&A using local RAG.")
retriever, generator = Retriever(), Generator()

class QueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    model_mode: Literal['base', 'finetuned'] | None = None

class Source(BaseModel):
    id: int
    source: str
    page: int
    text: str
    score: float

class QueryResponse(BaseModel):
    answer: str
    sources: list[Source]
    has_citations: bool
    topic: str
    model_mode: str

@app.get("/health")
def health():
    try:
        mode = configured_model_mode()
    except RuntimeError:
        mode = "adapter missing"
    return {"status": "ok", "index_ready": (INDEX_DIR / "manifest.json").is_file(), "model_mode": mode, "adapter_available": adapter_available()}

@app.post("/query", response_model=QueryResponse)
def query(body: QueryRequest):
    try:
        mode = body.model_mode or configured_model_mode()
        if mode == 'finetuned' and not adapter_available():
            raise HTTPException(status_code=503, detail='Fine-tuned adapter is missing. Run Install-Adapter.bat.')
        generate = generator.answer if body.model_mode is None else lambda question, chunks: generator.answer(question, chunks, mode)
        result = answer_question(body.question, retriever.search, generate, MIN_SCORE)
        return {**result, 'model_mode': mode}
    except HTTPException:
        raise
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("RAG query failed")
        raise HTTPException(status_code=503, detail="RAG unavailable. Confirm setup completed and check the backend log.") from exc
