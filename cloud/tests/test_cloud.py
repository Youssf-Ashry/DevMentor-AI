from unittest.mock import Mock
from fastapi.testclient import TestClient
from backend.core import Chunk
from cloud.generator import CloudGenerator
from cloud.protocol import BASE_MODEL, SETTINGS
from cloud import backend

def test_shared_prompt_and_mode_switch():
    session=Mock()
    session.get.return_value.json.return_value={'base_model':BASE_MODEL,'adapter_available':True,'settings':SETTINGS}
    g=CloudGenerator('https://example.invalid','test-key',session)
    g.health()
    chunks=[Chunk('A feature flag is a switch.', 'file.pdf',1,.9)]
    prompts=[]
    for mode in ('base','finetuned','base'):
        session.post.return_value.json.return_value={'base_model':BASE_MODEL,'model_mode':mode,'text':'{"topic":"Flags","answer":"A switch.","source_ids":[1]}'}
        result=g.inspect_answer('What is a flag?',chunks,mode)
        assert result['valid_json'] and result['parsed']['source_ids']==[1]
        data=session.post.call_args.kwargs['json']
        assert data['model_mode']==mode
        prompts.append(data['prompt'])
    assert prompts[0]==prompts[1]==prompts[2]

def test_cloud_api_and_invalid_output(monkeypatch):
    g=Mock()
    g.health.return_value={'status':'ok'}
    g.inspect_answer.return_value={'parsed':{'topic':'Flags','answer':'A switch.','source_ids':[1]}}
    monkeypatch.setattr(backend,'generator',g)
    monkeypatch.setattr(backend.retriever,'search',lambda _: [Chunk('A flag is a switch.','file.pdf',1,.9)])
    client=TestClient(backend.app)
    assert client.get('/health').json()['adapter_available']
    for mode in ('finetuned','base','finetuned'):
        response=client.post('/query',json={'question':'What is a flag?','model_mode':mode})
        assert response.status_code==200 and response.json()['model_mode']==mode and response.json()['has_citations']
        assert g.inspect_answer.call_args.args[-1]==mode
    g.inspect_answer.return_value={'parsed':None}
    assert client.post('/query',json={'question':'What is a flag?'}).json()['topic']=='Invalid model output'
    assert client.post('/query',json={'question':'What is a flag?','model_mode':'wrong'}).status_code==422

def test_cloud_health_reports_wrong_access_key(monkeypatch):
    import requests
    g = Mock()
    response = requests.Response()
    response.status_code = 401
    g.health.side_effect = requests.HTTPError(response=response)
    monkeypatch.setattr(backend, 'generator', g)
    result = TestClient(backend.app).get('/health').json()
    assert result['reason'] == 'access_key_incorrect'
    assert result['status'] == 'cloud_unavailable'
