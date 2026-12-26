import base64
import hashlib
import json
import sys
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from training.build_dataset import build

def make():
    train,val,metadata = build()
    data = {'train':train,'validation':val,'metadata':metadata}
    encoded = base64.b64encode(zlib.compress(json.dumps(data,ensure_ascii=False).encode('utf-8'),9)).decode('ascii')
    cells=[]
    def md(text): cells.append({'cell_type':'markdown','metadata':{},'source':text.splitlines(keepends=True)})
    def code(text): cells.append({'cell_type':'code','metadata':{},'execution_count':None,'outputs':[],'source':text.strip().splitlines(keepends=True)})
    md('''# DevMentor AI – Unsloth QLoRA Fine-Tuning

Software Engineering Personal Tutor | Edrak LLMs / Tips Hindawi Challenge

This notebook adapts the training course's `FineTuning_NewKnowledge.ipynb` workflow: FastLanguageModel, 4-bit loading, LoRA, SFTTrainer, response-only training, inference and adapter export. Train the **same Qwen2.5-0.5B-Instruct** base already cached locally by DevMentor. Training teaches grounded JSON answers and citations; RAG supplies current reference facts.

**Colab:** Runtime → Change runtime type → T4 GPU. Then Runtime → Run all. Requires internet for model and packages. The authored dataset is embedded for convenience, so no secrets or external dataset upload are required. After training, download `devmentor_lora.zip` to `E:\\tips hindawi` and run `Install-Adapter.bat`.

This notebook has not been executed in the local Windows environment: its Quadro M2000M cannot run Unsloth's GPU training kernels. All metrics below are produced only by an actual run.''')
    code('''import subprocess, sys
import torch
if not torch.cuda.is_available():
    raise RuntimeError('Select a T4 GPU runtime first: Runtime > Change runtime type.')
print(torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))
if torch.cuda.get_device_capability(0)[0] < 7:
    raise RuntimeError('Unsloth requires NVIDIA CUDA compute capability 7.0 or newer.')
subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', 'unsloth'])''')
    md('## 1. Load and inspect the original training data\nEach concept group is exclusive to either train or validation. Context order and reference numbers are randomized. The validation questions are distinct; the source corpus is shared intentionally to test answer format and retrieval-grounded reasoning, not unseen domains.')
    code(f'''import base64, json, zlib, random
from datasets import Dataset
DATA_B64 = {encoded!r}
data = json.loads(zlib.decompress(base64.b64decode(DATA_B64)))
train_rows, val_rows = data['train'], data['validation']
print(data['metadata'])
assert not ({{r['group'] for r in train_rows}} & {{r['group'] for r in val_rows}})
print('Sample training question:', train_rows[0]['question'])
print('Expected JSON:', train_rows[0]['target'])''')
    md('## 2. Load the base model and initialize LoRA\nAs in the course: use 4-bit weights to lower GPU memory use, train low-rank adapter parameters, use gradient checkpointing. The original full-precision model stays unchanged on E.')
    code('''from unsloth import FastLanguageModel, is_bfloat16_supported
import torch
from pathlib import Path
BASE_MODEL = 'Qwen/Qwen2.5-0.5B-Instruct'
MAX_SEQ_LENGTH = 2048
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = BASE_MODEL,
    max_seq_length = MAX_SEQ_LENGTH,
    dtype = None,
    load_in_4bit = True,
)
model = FastLanguageModel.get_peft_model(
    model,
    r = 16,
    target_modules = ['q_proj', 'k_proj', 'v_proj', 'o_proj',
                      'gate_proj', 'up_proj', 'down_proj'],
    lora_alpha = 16,
    lora_dropout = 0,
    bias = 'none',
    use_gradient_checkpointing = 'unsloth',
    random_state = 3407,
)
model.print_trainable_parameters()''')
    md("## 3. Held-out structured-output evaluation (before training)\nThis is an offline-style format and citation test with the exact held-out contexts. It does not score factual accuracy automatically. Inspect raw responses for correctness and use the app's separate end-to-end RAG benchmark after installing the adapter.")
    code('''import re, time
def evaluate_format(rows):
    FastLanguageModel.for_inference(model)
    result = []
    for row in rows:
        prompt = tokenizer.apply_chat_template(row['messages'][:-1], tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(prompt, return_tensors='pt').to('cuda')
        with torch.inference_mode():
            tokens = model.generate(**inputs, do_sample=False, max_new_tokens=160, pad_token_id=tokenizer.eos_token_id)
        raw = tokenizer.decode(tokens[0, inputs['input_ids'].shape[1]:], skip_special_tokens=True).strip()
        valid = False
        citation_match = False
        try:
            obj = json.loads(raw)
            valid = (isinstance(obj,dict) and set(obj)=={'topic','answer','source_ids'} and isinstance(obj['topic'],str) and bool(obj['topic'].strip()) and isinstance(obj['answer'],str) and bool(obj['answer'].strip()) and isinstance(obj['source_ids'],list) and all(type(n) is int for n in obj['source_ids']))
            citation_match = valid and set(obj['source_ids']) == set(row['target']['source_ids'])
        except (ValueError, TypeError, KeyError):
            pass
        result.append({'question':row['question'],'expected':row['target'],'raw':raw,'valid_json':bool(valid),'source_ids_match':bool(citation_match)})
    n=len(result)
    return {'examples':n,'valid_json':sum(x['valid_json'] for x in result),'source_ids_match':sum(x['source_ids_match'] for x in result),'rows':result}
before = evaluate_format(val_rows)
print({k:v for k,v in before.items() if k!='rows'})''')
    md('## 4. Format conversations and train on assistant responses\nLoRA rank 16, 3 epochs, small batch size. This is supervised fine-tuning of the answer format. The corpus is small, so validation and overfitting checks matter.')
    code('''from trl import SFTTrainer, SFTConfig
from unsloth.chat_templates import train_on_responses_only
import inspect
FastLanguageModel.for_training(model)
def as_dataset(rows):
    texts = [tokenizer.apply_chat_template(row['messages'], tokenize=False, add_generation_prompt=False) for row in rows]
    lengths = [len(tokenizer(t, add_special_tokens=False)['input_ids']) for t in texts]
    assert max(lengths) <= MAX_SEQ_LENGTH, f'Training sequence too long: {max(lengths)}'
    return Dataset.from_dict({'text':texts})
train_dataset = as_dataset(train_rows)
sft_params = inspect.signature(SFTConfig).parameters
length_key = 'max_length' if 'max_length' in sft_params else 'max_seq_length'
args = SFTConfig(
    output_dir = 'training_runs',
    dataset_text_field = 'text',
    **{length_key: MAX_SEQ_LENGTH},
    per_device_train_batch_size = 2,
    gradient_accumulation_steps = 2,
    num_train_epochs = 3,
    learning_rate = 2e-4,
    warmup_ratio = 0.1,
    optim = 'adamw_8bit',
    weight_decay = 0.01,
    lr_scheduler_type = 'linear',
    fp16 = not is_bfloat16_supported(),
    bf16 = is_bfloat16_supported(),
    seed = 3407,
    logging_steps = 5,
    save_strategy = 'no',
    report_to = 'none',
    packing = False
)
trainer_params = inspect.signature(SFTTrainer).parameters
tokenizer_key = 'processing_class' if 'processing_class' in trainer_params else 'tokenizer'
trainer = SFTTrainer(
    model = model,
    train_dataset = train_dataset,
    args = args,
    **{tokenizer_key: tokenizer}
)
trainer = train_on_responses_only(trainer, instruction_part='<|im_start|>user\\n', response_part='<|im_start|>assistant\\n')
assert any(v != -100 for v in trainer.train_dataset[0]['labels']), 'Assistant labels were not found. Check chat template.'
train_result = trainer.train()
print(train_result.metrics)''')
    md('## 5. Evaluate the trained adapter and compare\nThese are real results from the held-out examples, not promised accuracy. If citation/format quality does not improve, retain the base model and tune the training data or settings.')
    code('''after = evaluate_format(val_rows)
for name, metrics in [('Base',before),('Fine-tuned',after)]:
    print(name, 'Valid JSON:', metrics['valid_json'], '/', metrics['examples'], '| Correct source IDs:', metrics['source_ids_match'], '/', metrics['examples'])
print('Sample answer:', after['rows'][0])''')
    md('## 6. Export trained LoRA weights, metadata and actual evaluation\nThe export contains adapter weights, not a full merged model. It can be applied to the local cached Qwen base model on CPU. No API token or Hugging Face publishing is required.')
    code('''import shutil, importlib.metadata
out = Path('devmentor_lora'); out.mkdir(exist_ok=True)
model.save_pretrained(str(out), safe_serialization=True)
tokenizer.save_pretrained(str(out))
assert (out/'adapter_model.safetensors').is_file() and (out/'adapter_config.json').is_file()
report = {'base_model':BASE_MODEL, 'dataset':data['metadata'], 'training_metrics':train_result.metrics, 'before':before, 'after':after, 'packages':{name:importlib.metadata.version(name) for name in ('unsloth','transformers','trl','peft','torch')}}
(out/'training_report.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
archive = shutil.make_archive('devmentor_lora','zip',root_dir=out)
print('Training export:', archive)
try:
    from google.colab import files
    files.download(archive)
except ImportError:
    print('Download the ZIP from the notebook output panel.')''')
    nb={'cells':cells,'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python'},'accelerator':'GPU','colab':{'provenance':[],'gpuType':'T4'}},'nbformat':4,'nbformat_minor':4}
    dest=ROOT/'notebooks'/'FineTuning_Unsloth.ipynb'; dest.write_text(json.dumps(nb,ensure_ascii=False,indent=1),encoding='utf-8')
    print(dest, 'SHA256',hashlib.sha256(dest.read_bytes()).hexdigest())

if __name__ == '__main__': make()
