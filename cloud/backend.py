import logging
import requests
from typing import Literal
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from backend.config import MIN_SCORE, INDEX_DIR
from backend.core import answer_question
from backend.retrieval import Retriever
from .generator import CloudGenerator

logger = logging.getLogger(__name__)
app = FastAPI(title='DevMentor AI Cloud', version='2.0.0')
retriever = Retriever()
generator = None

class Query(BaseModel):
    question: str = Field(min_length=1,max_length=1000)
    model_mode: Literal['base','finetuned'] = 'finetuned'

def get_generator():
    global generator
    if generator is None:
        generator = CloudGenerator()
    return generator

@app.get('/health')
def health():
    try:
        get_generator().health()
        return {'status':'ok','index_ready':(INDEX_DIR/'manifest.json').is_file(),'model_mode':'finetuned','adapter_available':True}
    except requests.HTTPError as exc:
        status = exc.response.status_code if exc.response is not None else None
        reason = 'access_key_incorrect' if status in (401, 403) else f'upstream_http_{status}'
    except requests.Timeout:
        reason = 'connection_timeout'
    except requests.ConnectionError:
        reason = 'connection_failed'
    except UnicodeEncodeError:
        reason = 'access_key_must_be_ascii'
    except ValueError:
        reason = 'invalid_cloud_response'
    except RuntimeError:
        reason = 'model_or_settings_mismatch'
    except Exception:
        reason = 'unexpected_cloud_error'
    return {'status':'cloud_unavailable','reason':reason,'index_ready':False,'model_mode':'finetuned','adapter_available':False}

@app.post('/query')
def query(body: Query):
    try:
        generated = None
        def generate(question,chunks):
            nonlocal generated
            generated = get_generator().inspect_answer(question,chunks,body.model_mode)
            return generated['parsed'] or {}
        result=answer_question(body.question,retriever.search,generate,MIN_SCORE)
        if generated is not None and generated['parsed'] is None:
            result['topic']='Invalid model output'
            result['answer']='The model returned an invalid structured response. The retrieved evidence may still be relevant.'
        return {**result,'model_mode':body.model_mode}
    except ValueError as exc:
        raise HTTPException(422,detail=str(exc)) from exc
    except Exception:
        logger.error('Cloud query failed; check connectivity and runtime.')
        raise HTTPException(503,detail='Cloud model unavailable. Check the GPU session and credentials.')
