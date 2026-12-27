import os
from threading import Lock
from time import perf_counter
import requests
from langchain_core.runnables import RunnableLambda
from .protocol import SYSTEM, prompt, parse_response, BASE_MODEL, SETTINGS
from backend.core import format_context, REFUSAL

class CloudGenerator:
    def __init__(self, url=None, key=None, session=None):
        self.url = (url or os.getenv('DEVMENTOR_CLOUD_URL','')).rstrip('/')
        self.key = key or os.getenv('DEVMENTOR_CLOUD_KEY','')
        if not self.url.startswith('https://') or not self.key:
            raise RuntimeError('Set HTTPS cloud URL and access key first.')
        self.session = session or requests.Session()
        self.headers = {'Authorization': 'Bearer ' + self.key, 'ngrok-skip-browser-warning':'1'}
        self.lock = Lock()
        self.chain = prompt | RunnableLambda(self._remote) | RunnableLambda(parse_response)
        self.mode = 'finetuned'

    def health(self):
        r = self.session.get(self.url + '/health', headers=self.headers, timeout=15)
        r.raise_for_status()
        data = r.json()
        if data.get('base_model') != BASE_MODEL or data.get('settings') != SETTINGS or data.get('adapter_available') is not True:
            raise RuntimeError('Cloud server model, generation settings or adapter mismatch.')
        return data

    def _remote(self, prompt_value):
        r = self.session.post(self.url + '/generate', headers=self.headers, json={'prompt':SYSTEM+'\n\n'+prompt_value.to_string(), 'model_mode':self.mode}, timeout=240)
        r.raise_for_status()
        data = r.json()
        if data.get('model_mode') != self.mode or data.get('base_model') != BASE_MODEL:
            raise RuntimeError('Unexpected cloud model or mode.')
        return data['text']

    def inspect_answer(self, question, chunks, mode='finetuned'):
        if mode not in ('base','finetuned'):
            raise ValueError('Unknown model mode.')
        with self.lock:
            self.mode = mode
            t = perf_counter()
            result = self.chain.invoke({'question':question, 'context':format_context(chunks)})
            result['generation_seconds'] = perf_counter()-t
            return result

    def answer(self, question, chunks, mode='finetuned'):
        return self.inspect_answer(question,chunks,mode)['parsed'] or {'topic':'Out of scope','answer':REFUSAL,'source_ids':[]}
