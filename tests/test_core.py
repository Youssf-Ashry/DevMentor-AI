import unittest
from backend.core import Chunk, REFUSAL, answer_question, format_context, validate_answer

class CoreTests(unittest.TestCase):
    def setUp(self):
        self.chunks = [Chunk("Unit tests check an isolated unit.", "03-testing-quality.pdf", 1, 0.88), Chunk("Git records history.", "04-version-control-delivery.pdf", 1, 0.15)]

    def test_citation_maps_to_source_and_page(self):
        result = answer_question("What is a unit test?", lambda _: self.chunks, lambda *_: "It checks an isolated unit. [1]")
        self.assertTrue(result["has_citations"])
        self.assertEqual(result["sources"][0]["page"], 1)
        self.assertEqual(result["sources"][0]["source"], "03-testing-quality.pdf")

    def test_no_relevant_sources_does_not_call_model(self):
        def unexpected(*_): self.fail("Generator should not be called for empty context")
        result = answer_question("What is the capital of France?", lambda _: self.chunks[1:], unexpected)
        self.assertEqual(result["answer"], REFUSAL)
        self.assertFalse(result["sources"])

    def test_unknown_citation_is_rejected(self):
        result = answer_question("Unit test?", lambda _: self.chunks, lambda *_: "An isolated test [2]")
        self.assertEqual(result["answer"], REFUSAL)

    def test_missing_citation_is_rejected(self):
        self.assertEqual(validate_answer("Some claim", self.chunks), (REFUSAL, []))

    def test_duplicate_citations_are_deduplicated(self):
        _, sources = validate_answer("A [1]. B [1].", self.chunks)
        self.assertEqual(len(sources), 1)

    def test_empty_question_is_rejected(self):
        with self.assertRaises(ValueError): answer_question("   ", lambda _: [], lambda *_: "")

    def test_context_contains_metadata(self):
        self.assertIn("[1] 03-testing-quality.pdf, page 1", format_context(self.chunks))

if __name__ == "__main__": unittest.main()
