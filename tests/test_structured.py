from backend.core import Chunk, REFUSAL, validate_structured_answer, answer_question

def test_valid_structured_output_resolves_citations():
    chunks = [Chunk('Git records history.', 'git.pdf', 1, .8), Chunk('Unit tests isolate behavior.', 'tests.pdf', 2, .9)]
    result = answer_question('What are unit tests?', lambda _:chunks, lambda *_: {'topic':'Testing','answer':'They isolate behavior.','source_ids':[2]})
    assert result['topic'] == 'Testing'
    assert result['sources'][0]['source'] == 'tests.pdf'
    assert result['answer'].endswith('[2]')

def test_invalid_reference_is_not_repaired():
    result = validate_structured_answer({'topic':'Git','answer':'Made-up claim','source_ids':[2]}, [Chunk('Git history','git.pdf',1,.8)])
    assert result == (REFUSAL, [], 'Out of scope')

def test_reject_non_integer_reference():
    result = validate_structured_answer({'topic':'Git','answer':'Git history','source_ids':[True]}, [Chunk('Git history','git.pdf',1,.8)])
    assert result[0] == REFUSAL

def test_explicit_refusal_is_ok():
    result = validate_structured_answer({'topic':'Out of scope','answer':REFUSAL,'source_ids':[]}, [Chunk('Git','git.pdf',1,.8)])
    assert result[0] == REFUSAL and not result[1]
