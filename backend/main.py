import logging
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from .config import MIN_SCORE, INDEX_DIR, configured_model_mode
from .core import answer_question
from .retrieval import Retriever
from .generation import Generator

logger = logging.getLogger(__name__)
app = FastAPI(title="DevMentor AI", version="1.0.0", description="Source-cited software engineering Q&A using local RAG.")
retriever, generator = Retriever(), Generator()

class QueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)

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

@app.get("/health")
def health():
    try:
        mode = configured_model_mode()
    except RuntimeError:
        mode = "adapter missing"
    return {"status": "ok", "index_ready": (INDEX_DIR / "manifest.json").is_file(), "model_mode": mode}

@app.post("/query", response_model=QueryResponse)
def query(body: QueryRequest):
    try:
        return answer_question(body.question, retriever.search, generator.answer, MIN_SCORE)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("RAG query failed")
        raise HTTPException(status_code=503, detail="RAG unavailable. Confirm setup completed and check the backend log.") from exc
