import json, textwrap
from pathlib import Path
from cloud.protocol import BASE_MODEL, SYSTEM, USER, SETTINGS
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'cloud'

def md(s): return {'cell_type':'markdown','metadata':{},'source':textwrap.dedent(s).strip().splitlines(keepends=True)}
def code(s): return {'cell_type':'code','metadata':{},'execution_count':None,'outputs':[],'source':textwrap.dedent(s).strip().splitlines(keepends=True)}
def write(name,cells):
    nb={'cells':cells,'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python'},'accelerator':'GPU','colab':{'gpuType':'T4'}},'nbformat':4,'nbformat_minor':4}
    (OUT/name).write_text(json.dumps(nb,indent=1,ensure_ascii=False),encoding='utf-8')

constants=f'BASE_MODEL = {BASE_MODEL!r}\nSYSTEM = {SYSTEM!r}\nUSER = {USER!r}\nSETTINGS = {SETTINGS!r}\nSEED = 3407\nMAX_LENGTH = 2048\n'
raw=json.loads((ROOT/'results/unseen-comparison-raw.json').read_text(encoding='utf-8'))
cases=[]
for r in raw['rows']:
    if r['mode']=='base':
        cases.append({k:r[k] for k in ('id','type','question','expected','pages','context')})
eval_literal='CASES = '+repr(cases)
training=[md('''# DevMentor Cloud - Mistral QLoRA
Lecture-aligned Mistral 7B Instruct v0.2 (Unsloth 4-bit variant of the lecture checkpoint). Train in a GPU notebook, not on the Windows C: or E: drive. Select T4 GPU before running. Technical Q&A source: NVIDIA TechQA-RAG-Eval (Apache-2.0, derived from IBM TechQA); the source is used as training material, not as a published benchmark. A document-level holdout and an entirely separate original CedarGate knowledge PDF are used for evaluation. No DevMentor RAG PDF or original Qwen training file is used for training. The raw results are produced only by actual execution. No paid compute is required by the notebook, but availability is not guaranteed.'''),code('''import subprocess, sys
import torch
assert torch.cuda.is_available(), 'Select a GPU runtime before running.'
print(torch.cuda.get_device_name(0), torch.cuda.get_device_properties(0).total_memory / 2**30, 'GiB')
subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', 'unsloth', 'langchain-core'])'''),code(constants),md('''## Prepare public technical QA records
Keep only answerable examples whose answer is literally present in a reference excerpt (normalized whitespace). Hold out entire reference documents. Add small original fictional build-queue reasoning exercises, independent of the RAG knowledge base. The selection prints actual counts; no fabricated data counts. Cite NVIDIA/IBM in any redistributed derived dataset.'''),code('''import json, re, random, hashlib
from datasets import load_dataset, Dataset
from pathlib import Path
rng = random.Random(SEED)
SOURCE = 'nvidia/TechQA-RAG-Eval'
raw_ds = load_dataset(SOURCE, split='train')
def clean(v): return re.sub(r'\\s+', ' ', str(v or '')).strip()
entries=[]
for row in raw_ds:
    question, answer = clean(row['question']), clean(row['answer'])
    if row['is_impossible'] or not answer or not 30 <= len(question) <= 700 or not 12 <= len(answer) <= 700: continue
    for c in row['contexts']:
        passage=clean(c.get('text'))
        start=passage.lower().find(answer.lower())
        if start<0: continue
        left=max(0,start-300); right=min(len(passage),start+len(answer)+300)
        group=clean(c.get('filename')) or hashlib.sha256(passage.encode()).hexdigest()
        entries.append(dict(id=str(row['id']),group=group,question=question,answer=answer,evidence=passage[left:right]))
        break
assert len(entries)>=60, f'Only {len(entries)} extractively supported examples. Inspect dataset and selection; do not train on unsupported labels.'
groups=list(sorted({r['group'] for r in entries})); rng.shuffle(groups)
held=set(groups[:max(1,round(len(groups)*0.20))]); train_entries=[r for r in entries if r['group'] not in held]; val_entries=[r for r in entries if r['group'] in held]
rng.shuffle(train_entries);rng.shuffle(val_entries)
train_entries=train_entries[:160];val_entries=val_entries[:32]
assert len(train_entries)>=40 and len(val_entries)>=8
assert not ({r['group'] for r in train_entries}&{r['group'] for r in val_entries})
REFUSAL="I don't have enough information in my software engineering sources to answer that."
def example(question,context,answer,ids,topic,origin):
    return {'question':question,'context':context,'target':{'topic':topic,'answer':answer,'source_ids':ids},'origin':origin}
def technical(rows):
    samples=[]
    for i,row in enumerate(rows):
        other=next((r for r in rows[i+1:]+rows[:i] if r['group']!=row['group'] and row['answer'].lower() not in r['evidence'].lower()),None)
        refs=[row['evidence']]
        if other: refs.insert(rng.randrange(2),other['evidence'][:600])
        idx=refs.index(row['evidence'])+1
        context='\\n\\n'.join(f'[{j}] technical reference\\n{txt}' for j,txt in enumerate(refs,1))
        samples.append(example(row['question'],context,row['answer'],[idx],'Technical support',row['id']))
    return samples
train_rows=technical(train_entries); val_rows=technical(val_entries)
# Separate original build-queue examples train precise conditional reasoning; no CedarGate content.
def rules(groups, prefix):
    result=[]
    for i in groups:
        limit=12+i; min_tests=5+i%6; value=50+i
        name=f'{prefix} build queue {i}'
        context=f'[1] {name}: A queued build is promoted only when completed tests are at least {min_tests} and latency is strictly below {limit} milliseconds. A promoted build gets priority {value}. Otherwise it stays queued at priority 1.'
        for tests,latency,success in [(min_tests,limit-1,True),(min_tests,limit,False),(min_tests-1,limit-1,False)]:
            q=f'For {name}, {tests} tests finished and latency is {latency} ms. What priority should the build receive?'
            ans=f'Priority {value}.' if success else 'Priority 1; the build stays queued.'
            result.append(example(q,context,ans,[1],'Build queue',name))
        result.append(example(f'What is the database password for {name}?',context,REFUSAL,[],'Out of scope',name))
    return result
train_rows+=rules(range(12),'Orchid');val_rows+=rules(range(30,33),'Maple')
rng.shuffle(train_rows);rng.shuffle(val_rows)
print('Selected public technical train:',len(train_entries),'public holdout:',len(val_entries))
print('Combined train:',len(train_rows),'validation:',len(val_rows),'source rows:',len(raw_ds))
manifest={'source':SOURCE,'source_license':'Apache-2.0','seed':SEED,'technical_train':len(train_entries),'technical_validation':len(val_entries),'synthetic_train':48,'synthetic_validation':12,'train_groups':sorted({r['group'] for r in train_entries}),'validation_groups':sorted({r['group'] for r in val_entries}),'train_ids':[r['id'] for r in train_entries],'validation_ids':[r['id'] for r in val_entries]}
Path('dataset_manifest.json').write_text(json.dumps(manifest,indent=2))
'''),md('''## Load the lecture model and configure LoRA'''),code('''from unsloth import FastLanguageModel, is_bfloat16_supported
from trl import SFTTrainer, SFTConfig
import inspect
model,tokenizer=FastLanguageModel.from_pretrained(model_name=BASE_MODEL,max_seq_length=MAX_LENGTH,dtype=None,load_in_4bit=True)
model=FastLanguageModel.get_peft_model(model,r=16,target_modules=['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj'],lora_alpha=16,lora_dropout=0,bias='none',use_gradient_checkpointing='unsloth',random_state=SEED)
model.print_trainable_parameters()
def messages(row):
    return [{'role':'user','content':SYSTEM+'\\n\\n'+USER.format(context=row['context'],question=row['question'])}]
def as_dataset(rows):
    data=[]
    for r in rows:
        prompt=messages(r)
        completion=[{'role':'assistant','content':json.dumps(r['target'],ensure_ascii=False)}]
        tokens=tokenizer.apply_chat_template(prompt+completion,tokenize=True)
        if len(tokens)<=MAX_LENGTH: data.append({'prompt':prompt,'completion':completion})
    assert data,'All rows exceeded token budget.'
    return Dataset.from_list(data)
train_dataset=as_dataset(train_rows); validation_dataset=as_dataset(val_rows)
assert len(train_dataset)>=50 and len(validation_dataset)>=10
print('Actual token-filtered counts:',len(train_dataset),len(validation_dataset))
manifest.update(actual_train=len(train_dataset),actual_validation=len(validation_dataset));Path('dataset_manifest.json').write_text(json.dumps(manifest,indent=2))
'''),md('''## Train only the completion (assistant response)
A compact first run: one epoch, rank 16, alpha 16, batch 2 with accumulation 2, learning rate 2e-4. Reassess quality before further training. The official TRL prompt-completion dataset masks prompt tokens.'''),code('''params=inspect.signature(SFTConfig).parameters
length_key='max_length' if 'max_length' in params else 'max_seq_length'
assert 'completion_only_loss' in params,'Installed TRL lacks completion-only loss; update compatible Unsloth/TRL.'
args=SFTConfig(output_dir='mistral_training_runs', **{length_key:MAX_LENGTH},completion_only_loss=True,per_device_train_batch_size=2,gradient_accumulation_steps=2,num_train_epochs=1,learning_rate=2e-4,warmup_ratio=0.1,optim='adamw_8bit',weight_decay=0.01,lr_scheduler_type='linear',fp16=not is_bfloat16_supported(),bf16=is_bfloat16_supported(),seed=SEED,logging_steps=5,save_strategy='no',report_to='none',packing=False)
kwargs={'processing_class' if 'processing_class' in inspect.signature(SFTTrainer).parameters else 'tokenizer':tokenizer}
trainer=SFTTrainer(model=model,train_dataset=train_dataset,args=args,**kwargs)
metrics=trainer.train().metrics
print(metrics)
Path('mistral_training_metrics.json').write_text(json.dumps(metrics,indent=2,default=str))
'''),md('''## Export the trained adapter before evaluation
Download the ZIP to E:\\tips hindawi\\cloud (not the C drive). The base model is not exported. No credentials in this archive.'''),code('''import shutil
out=Path('mistral_devmentor_adapter');out.mkdir(exist_ok=True)
model.save_pretrained(str(out),safe_serialization=True);tokenizer.save_pretrained(str(out))
for name in ['dataset_manifest.json','mistral_training_metrics.json']: shutil.copy(name,out/name)
archive=shutil.make_archive('mistral_devmentor_adapter','zip',root_dir=out)
print('Adapter archive:',archive)
try:
    from google.colab import files
    files.download(archive)
except ImportError: pass
'''),md('''## Controlled unseen-CedarGate evaluation
The exact previously recorded RAG context for each question is embedded here for a fair comparison. It is used only after training. Both modes use the same quantized model, decoding settings and prompt. Base uses PEFT disable_adapter; fine-tuned uses the trained adapter. Raw responses, parse validity and timings are logged; factual correctness requires manual review. A repeated base answer verifies model switching.'''),code(eval_literal),code('''from contextlib import nullcontext
from time import perf_counter
from pydantic import BaseModel, ConfigDict, StrictInt
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.exceptions import OutputParserException
class TutorAnswer(BaseModel):
    model_config=ConfigDict(extra='forbid')
    topic:str
    answer:str
    source_ids:list[StrictInt]
parser=PydanticOutputParser(pydantic_object=TutorAnswer)
FastLanguageModel.for_inference(model)
model.eval()
def generate(question,context,mode):
    msg=[{'role':'user','content':SYSTEM+'\\n\\n'+USER.format(context=context,question=question)}]
    text=tokenizer.apply_chat_template(msg,tokenize=False,add_generation_prompt=True)
    inputs=tokenizer(text,return_tensors='pt',add_special_tokens=False).to('cuda')
    with (model.disable_adapter() if mode=='base' else nullcontext()):
        torch.cuda.synchronize(); t=perf_counter()
        with torch.inference_mode(): result=model.generate(**inputs,**SETTINGS,pad_token_id=tokenizer.eos_token_id)
        torch.cuda.synchronize(); elapsed=perf_counter()-t
    raw=tokenizer.decode(result[0,inputs['input_ids'].shape[1]:],skip_special_tokens=True)
    try: json.loads(raw); valid=True
    except ValueError: valid=False
    try: parsed=parser.invoke(raw).model_dump()
    except OutputParserException: parsed=None
    return dict(raw=raw,valid_json=valid,parsed=parsed,generation_seconds=elapsed)
# Independent warmup; excluded from reported cases.
warm={'question':'What does the diagnostic flag do?','context':'[1] The diagnostic flag records execution durations.'}
first=generate(**warm,mode='base');fine=generate(**warm,mode='finetuned');again=generate(**warm,mode='base')
print('Base repeat identical:',first['raw']==again['raw'])
results=[]
for c in CASES:
    for mode in (('base','finetuned') if c['id']%2 else ('finetuned','base')):
        row={**c,'mode':mode,**generate(c['question'],c['context'],mode)};results.append(row)
        print(c['id'],mode,row['raw'],round(row['generation_seconds'],2))
        Path('mistral_unseen_raw.json').write_text(json.dumps({'model':BASE_MODEL,'settings':SETTINGS,'switch_check':{'base_first':first,'finetuned':fine,'base_again':again},'rows':results},indent=2))
try:
    from google.colab import files
    files.download('mistral_unseen_raw.json')
except ImportError: pass
''')]
write('Mistral_Train_and_Evaluate.ipynb',training)
serve=[md('''# DevMentor Cloud - serve Mistral using GPU + FastAPI + ngrok
Use a Kaggle GPU notebook (as in the course), or another authorized GPU runtime that allows serving/tunneling. Do not use free Colab to bypass its notebook UI restrictions. Upload the trained Mistral adapter ZIP privately. No paid plans or public dataset uploads are required by this notebook. The ngrok URL is publicly routable but every endpoint requires a strong private bearer key. Do not share either token, put them in code, or commit them.'''),code('''import subprocess,sys,torch
assert torch.cuda.is_available(), 'Enable a GPU accelerator and internet access.'
print(torch.cuda.get_device_name(0))
subprocess.check_call([sys.executable,'-m','pip','install','-q','unsloth','fastapi','uvicorn','pyngrok'])'''),code(constants),code('''from pathlib import Path
import zipfile, os
# In Kaggle attach the ZIP as a private input; in other permitted runtimes place it in the working directory.
paths=list(Path('/kaggle/input').rglob('mistral_devmentor_adapter.zip')) if Path('/kaggle/input').exists() else []
if Path('mistral_devmentor_adapter.zip').exists(): paths.append(Path('mistral_devmentor_adapter.zip'))
assert len(paths)<=1,'Attach exactly one private adapter.'
if paths:
    folder=Path('mistral_devmentor_adapter').resolve();folder.mkdir(exist_ok=True)
    with zipfile.ZipFile(paths[0]) as z:
        for name in z.namelist():
            assert (folder/name).resolve().is_relative_to(folder),'Unsafe ZIP path.'
        z.extractall(folder)
else:
    candidates=[p.parent for p in Path('/kaggle/input').rglob('adapter_config.json') if (p.parent/'adapter_model.safetensors').is_file()]
    assert len(candidates)==1,'Attach exactly one private adapter ZIP or extracted directory.'
    folder=candidates[0]
assert (folder/'adapter_model.safetensors').is_file() and (folder/'adapter_config.json').is_file()
import json
cfg=json.loads((folder/'adapter_config.json').read_text())
assert 'mistral-7b-instruct-v0.2' in cfg['base_model_name_or_path'].lower(),'Wrong adapter model.'
from unsloth import FastLanguageModel
model,tokenizer=FastLanguageModel.from_pretrained(model_name=str(folder),max_seq_length=MAX_LENGTH,dtype=None,load_in_4bit=True)
FastLanguageModel.for_inference(model);model.eval()
'''),code('''from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, Field
from typing import Literal
from threading import Lock, Thread
from contextlib import nullcontext
from getpass import getpass
import hmac, uvicorn
from pyngrok import ngrok
key=getpass('Choose a private access key (at least 20 characters): ').strip()
assert len(key)>=20 and key.isascii() and key.isprintable() and not any(c.isspace() for c in key), 'Use 20+ printable ASCII characters without spaces.'
ngrok_token=getpass('ngrok authtoken from your account: ').strip()
if ngrok_token.startswith('ngrok config add-authtoken '):
    ngrok_token=ngrok_token.split()[-1]
assert ngrok_token,'ngrok token required.'
app=FastAPI(title='DevMentor Mistral',docs_url=None,redoc_url=None,openapi_url=None)
lock=Lock()
class Request(BaseModel):
    prompt:str=Field(min_length=1,max_length=18000)
    model_mode:Literal['base','finetuned']
def authenticate(authorization):
    if not authorization or not hmac.compare_digest(authorization,'Bearer '+key): raise HTTPException(401,'Unauthorized')
@app.get('/health')
def health(authorization:str|None=Header(default=None)):
    authenticate(authorization)
    return {'status':'ok','base_model':BASE_MODEL,'adapter_available':True,'settings':SETTINGS}
@app.post('/generate')
def generate(body:Request,authorization:str|None=Header(default=None)):
    authenticate(authorization)
    with lock:
        text=tokenizer.apply_chat_template([{'role':'user','content':body.prompt}],tokenize=False,add_generation_prompt=True)
        inputs=tokenizer(text,return_tensors='pt',add_special_tokens=False).to('cuda')
        if inputs['input_ids'].shape[1]+SETTINGS['max_new_tokens']>MAX_LENGTH: raise HTTPException(422,'Prompt exceeds context budget.')
        with (model.disable_adapter() if body.model_mode=='base' else nullcontext()):
            with torch.inference_mode(): tokens=model.generate(**inputs,**SETTINGS,pad_token_id=tokenizer.eos_token_id)
        return {'text':tokenizer.decode(tokens[0,inputs['input_ids'].shape[1]:],skip_special_tokens=True),'model_mode':body.model_mode,'base_model':BASE_MODEL}
ngrok.set_auth_token(ngrok_token); del ngrok_token
config=uvicorn.Config(app,host='127.0.0.1',port=8000,log_level='warning')
server=uvicorn.Server(config)
thread=Thread(target=server.run,daemon=True);thread.start()
import time,requests
for _ in range(30):
    try:
        resp=requests.get('http://127.0.0.1:8000/health',headers={'Authorization':'Bearer '+key},timeout=2);resp.raise_for_status();break
    except requests.RequestException: time.sleep(1)
else: raise RuntimeError('FastAPI failed to start')
tunnel=ngrok.connect(addr=8000,proto='http')
assert tunnel.public_url.startswith('https://'), 'Expected HTTPS endpoint.'
print('Cloud URL:',tunnel.public_url)
print('Run Start-DevMentor-Cloud.bat on Windows and enter this URL and your private access key.')
'''),md('''## Stop after the demonstration
Execute this cell manually only after finishing. Do not use Run All for serving.'''),code('''ngrok.disconnect(tunnel.public_url)
server.should_exit=True
thread.join(timeout=10)
print('Stopped.')''')]
write('Mistral_Serve.ipynb',serve)
print('Created both notebooks.')
