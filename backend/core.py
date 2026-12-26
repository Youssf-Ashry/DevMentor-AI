from dataclasses import dataclass, asdict
import re

REFUSAL = "I don't have enough information in my software engineering sources to answer that."

@dataclass(frozen=True)
class Chunk:
    text: str
    source: str
    page: int
    score: float = 0.0

    def json(self):
        return asdict(self)

def format_context(chunks):
    return "\n\n".join(f"[{i}] {c.source}, page {c.page}\n{c.text}" for i, c in enumerate(chunks, 1))

def select_relevant(chunks, threshold):
    return [c for c in chunks if c.score >= threshold]

def validate_answer(answer, chunks):
    answer = answer.strip()
    if not answer or "don't have enough information" in answer.lower() or "do not have enough information" in answer.lower():
        return REFUSAL, []
    ids = list(dict.fromkeys(int(n) for n in re.findall(r"\[(\d+)\]", answer)))
    if not ids or any(n < 1 or n > len(chunks) for n in ids):
        return REFUSAL, []
    return answer, [{"id": n, **chunks[n-1].json()} for n in ids]

def validate_structured_answer(payload, chunks):
    if not isinstance(payload, dict):
        return REFUSAL, [], "Out of scope"
    topic, answer, ids = payload.get("topic"), payload.get("answer"), payload.get("source_ids")
    if not isinstance(topic, str) or not topic.strip() or not isinstance(answer, str) or not answer.strip() or not isinstance(ids, list):
        return REFUSAL, [], "Out of scope"
    if any(type(n) is not int or n < 1 or n > len(chunks) for n in ids) or not ids or REFUSAL.lower() in answer.lower():
        return REFUSAL, [], "Out of scope"
    ids = list(dict.fromkeys(ids))
    clean = re.sub(r"\[\d+\]", "", answer).strip()
    if not clean:
        return REFUSAL, [], "Out of scope"
    return clean + " " + " ".join(f"[{n}]" for n in ids), [{"id": n, **chunks[n-1].json()} for n in ids], topic.strip()[:100]

def answer_question(question, retrieve, generate, threshold=0.30):
    question = question.strip()
    if not question or len(question) > 1000:
        raise ValueError("Question must contain 1–1000 characters.")
    chunks = select_relevant(retrieve(question), threshold)
    if not chunks:
        return {"answer": REFUSAL, "sources": [], "has_citations": False, "topic": "Out of scope"}
    response = generate(question, chunks)
    if isinstance(response, dict):
        answer, sources, topic = validate_structured_answer(response, chunks)
    else:
        answer, sources = validate_answer(response, chunks)
        topic = "Software engineering" if sources else "Out of scope"
    return {"answer": answer, "sources": sources, "has_citations": bool(sources), "topic": topic}
