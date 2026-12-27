import json
from datetime import datetime, timezone
from time import perf_counter
from .config import ROOT, MIN_SCORE
from .core import answer_question, select_relevant, format_context
from .generation import Generator, GENERATION_SETTINGS
from .retrieval import Retriever

PDF = '05-feature-flags-cedargate.pdf'


def evaluate():
    results = ROOT / 'results'
    questions = json.loads((results / 'unseen-questions.json').read_text(encoding='utf-8-sig'))
    retriever, generator = Retriever(), Generator()
    cases = []
    for case in questions:
        start = perf_counter()
        chunks = retriever.search(case['question'])
        duration = perf_counter() - start
        relevant = select_relevant(chunks, MIN_SCORE)
        cases.append((case, chunks, relevant, duration))
    old_question = 'What is regression testing?'
    old_chunks = select_relevant(retriever.search(old_question), MIN_SCORE)
    warmups = []
    for mode in ('base', 'finetuned', 'base'):
        response = generator.inspect_answer(old_question, old_chunks, mode)
        result = answer_question(old_question, lambda _: old_chunks, lambda *_: response['parsed'] or {}, MIN_SCORE)
        warmups.append({'mode': mode, 'raw': response['raw'], 'answer': result['answer'], 'sources': result['sources'], 'seconds': response['generation_seconds']})
        print('Switch check', mode, result['answer'], flush=True)
    output = {'source': PDF, 'generation_settings': GENERATION_SETTINGS, 'threshold': MIN_SCORE, 'switch_checks': warmups, 'rows': []}
    path = results / 'unseen-comparison-raw.json'
    if path.exists():
        path = results / ('unseen-comparison-' + datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S-%f') + '.json')
    for case, chunks, relevant, duration in cases:
        for mode in ('base', 'finetuned') if case['id'] % 2 else ('finetuned', 'base'):
            if relevant:
                inspected = generator.inspect_answer(case['question'], relevant, mode)
            else:
                inspected = {'raw': None, 'valid_json': False, 'parsed': None, 'generation_seconds': 0.0}
            result = answer_question(case['question'], lambda _: chunks, lambda *_: inspected['parsed'] or {}, MIN_SCORE)
            cited_pages = {s['page'] for s in result['sources'] if s['source'] == PDF}
            row = {**case, 'mode': mode, 'retrieval_seconds': duration, 'retrieved': [c.json() for c in chunks], 'context': format_context(relevant), **inspected, 'final': result, 'expected_page_retrieved': set(case['pages']).issubset({c.page for c in relevant if c.source == PDF}), 'expected_page_cited': set(case['pages']).issubset(cited_pages), 'all_citations_expected': bool(result['sources']) and all(s['source'] == PDF and s['page'] in case['pages'] for s in result['sources'])}
            output['rows'].append(row)
            path.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding='utf-8')
            print(case['id'], mode, round(inspected['generation_seconds'], 2), 'JSON', inspected['valid_json'], repr(inspected['raw']), 'FINAL', result['answer'], flush=True)
    return output


if __name__ == '__main__':
    evaluate()
