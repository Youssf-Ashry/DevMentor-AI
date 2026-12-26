import json
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend.config import ADAPTER_DIR, MODEL_NAME

from backend.lora import normalize_base as normalize

def install(archive):
    if ADAPTER_DIR.exists():
        raise RuntimeError(f'Adapter already exists: {ADAPTER_DIR}. Preserve or rename it before installing a new run.')
    with zipfile.ZipFile(archive) as z:
        names = [info.filename for info in z.infolist() if not info.is_dir()]
        if any(Path(n).name != n or '/' in n or '\\' in n for n in names) or len(names) != len(set(names)):
            raise ValueError('ZIP must contain only the flat files exported by the training notebook.')
        necessary = {'adapter_config.json','adapter_model.safetensors','training_report.json'}
        if not necessary.issubset(names): raise ValueError('Missing adapter or training report files.')
        config = json.loads(z.read('adapter_config.json'))
        report = json.loads(z.read('training_report.json'))
        if normalize(config['base_model_name_or_path']) != normalize(MODEL_NAME) or normalize(report['base_model']) != normalize(MODEL_NAME):
            raise ValueError('Adapter base model differs from the locally cached Qwen model.')
        if sum(z.getinfo(n).file_size for n in names) > 600*1024**2:
            raise ValueError('Unexpectedly large adapter ZIP; expected an adapter, not a merged full model.')
        ADAPTER_DIR.parent.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=ROOT/'.tmp') as temp:
            staging = Path(temp) / 'adapter'
            staging.mkdir()
            for name in names:
                with z.open(name) as src, (staging / name).open('wb') as dst:
                    shutil.copyfileobj(src, dst)
            shutil.copytree(staging, ADAPTER_DIR, copy_function=shutil.copyfile)
    print('Installed trained LoRA adapter:',ADAPTER_DIR)
    print('Held-out validation metrics:',{name:{k:v for k,v in report[name].items() if k!='rows'} for name in ['before','after']})

if __name__ == '__main__': install(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'devmentor_lora.zip')
