import csv
from datetime import datetime, timezone
from .config import ROOT, MIN_SCORE, configured_model_mode
from .core import answer_question, REFUSAL
from .generation import Generator
from .retrieval import Retriever

QUESTIONS = [
    ("What is the SDLC?", "01-development-lifecycle.pdf"),
    ("How do Waterfall and Agile differ?", "01-development-lifecycle.pdf"),
    ("What is a Sprint Retrospective?", "01-development-lifecycle.pdf"),
    ("What is the difference between functional and non-functional requirements?", "02-requirements-architecture.pdf"),
    ("What is low coupling?", "02-requirements-architecture.pdf"),
    ("How do a monolith and microservices differ?", "02-requirements-architecture.pdf"),
    ("How do unit and integration tests differ?", "03-testing-quality.pdf"),
    ("What is regression testing?", "03-testing-quality.pdf"),
    ("What is a merge conflict?", "04-version-control-delivery.pdf"),
    ("How do continuous delivery and continuous deployment differ?", "04-version-control-delivery.pdf"),
    ("What is the capital of France?", ""),
    ("Who won the World Cup in 2018?", ""),
]

def evaluate():
    retrieval, generation = Retriever(), Generator()
    rows = []
    for question, expected in QUESTIONS:
        retrieved = retrieval.search(question)
        result = answer_question(question, lambda _: retrieved, generation.answer, MIN_SCORE)
        citation_files = {s['source'] for s in result['sources']}
        row = {
            "model_mode": configured_model_mode(),
            "question": question, "expected_source": expected,
            "retrieved_expected": (expected in [c.source for c in retrieved]) if expected else "n/a",
            "cited_expected": (expected in citation_files) if expected else "n/a",
            "refused": result['answer'] == REFUSAL,
            "answer": result['answer'], "cited_sources": ";".join(sorted(citation_files)),
            "human_faithfulness": "pending",
        }
        rows.append(row)
        print(question, "=>", row['answer'])
    results = ROOT / 'results'; results.mkdir(exist_ok=True)
    path = results / ('evaluation-' + datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S') + '.csv')
    with path.open('w', newline='', encoding='utf-8-sig') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    on_topic = [r for r in rows if r['expected_source']]
    off_topic = [r for r in rows if not r['expected_source']]
    print(f"Expected source retrieved: {sum(r['retrieved_expected'] is True for r in on_topic)}/{len(on_topic)}")
    print(f"Expected source cited: {sum(r['cited_expected'] is True for r in on_topic)}/{len(on_topic)}")
    print(f"Off-topic refusals: {sum(r['refused'] for r in off_topic)}/{len(off_topic)}")
    print(f"Results: {path}. Human faithfulness review still required.")
    return rows

if __name__ == '__main__': evaluate()
