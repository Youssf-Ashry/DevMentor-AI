from pathlib import Path
from unittest.mock import Mock, patch

from streamlit.testing.v1 import AppTest


def test_chat_renders_answer_and_cited_source():
    health = Mock()
    health.json.return_value = {"index_ready": True}
    result = Mock()
    result.json.return_value = {
        "answer": "Regression testing checks for broken behavior. [1]",
        "sources": [
            {
                "id": 1,
                "source": "03-testing-quality.pdf",
                "page": 2,
                "text": "Regression testing checks that changes have not broken behavior.",
                "score": 0.8,
            }
        ],
    }
    with patch("requests.get", return_value=health), patch("requests.post", return_value=result):
        app = AppTest.from_file(Path(__file__).resolve().parents[1] / "frontend" / "app.py", default_timeout=30).run()
        assert not app.exception
        assert app.title[0].value == "DevMentor AI"
        app.chat_input[0].set_value("What is regression testing?").run()
        assert not app.exception
        assert len(app.chat_message) == 2
        assert "03-testing-quality.pdf" in app.expander[0].label


def test_model_selector_sends_per_request_mode():
    health = Mock()
    health.json.return_value = {'index_ready': True, 'adapter_available': True}
    result = Mock()
    result.json.return_value = {'answer':'Answer', 'sources':[]}
    with patch('requests.get', return_value=health), patch('requests.post', return_value=result) as post:
        app = AppTest.from_file(Path(__file__).resolve().parents[1] / 'frontend' / 'app.py', default_timeout=30).run()
        assert app.radio[0].options == ['Base Model + RAG', 'Fine-tuned Model + RAG']
        assert app.radio[0].value == 'Fine-tuned Model + RAG'
        for label, mode in [('Fine-tuned Model + RAG','finetuned'), ('Base Model + RAG','base'), ('Fine-tuned Model + RAG','finetuned')]:
            app.radio[0].set_value(label).run()
            app.chat_input[0].set_value('What is Git?').run()
            assert not app.exception
            assert post.call_args.kwargs['json']['model_mode'] == mode
