from .config import configured_model_mode, MIN_SCORE
from .generation import Generator
from .retrieval import Retriever
from .core import answer_question

if __name__ == '__main__':
    assert configured_model_mode() == 'finetuned', 'Adapter missing.'
    retriever, generator = Retriever(), Generator()
    question = 'What is regression testing?'
    result = answer_question(question,retriever.search,generator.answer,MIN_SCORE)
    print(result)
    assert result['has_citations'], 'Model loaded, but failed to produce a valid cited answer. Check training quality.'
