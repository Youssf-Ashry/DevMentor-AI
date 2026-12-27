import json
import torch
from safetensors.torch import save_file
from backend.lora import merge_lora, normalize_base, SwitchableLoRA


def test_standard_lora_merge(tmp_path):
    model = torch.nn.Sequential(torch.nn.Linear(3, 2, bias=False))
    original = model[0].weight.detach().clone()
    a = torch.tensor([[1., 2., 3.]])
    b = torch.tensor([[4.], [5.]])
    config = {'base_model_name_or_path':'unsloth/Qwen2.5-0.5B-Instruct-unsloth-bnb-4bit', 'peft_type':'LORA', 'target_modules':['0'], 'r':1, 'lora_alpha':2}
    (tmp_path/'adapter_config.json').write_text(json.dumps(config))
    save_file({'base_model.model.0.lora_A.weight':a, 'base_model.model.0.lora_B.weight':b}, str(tmp_path/'adapter_model.safetensors'))
    merge_lora(model, tmp_path, 'Qwen/Qwen2.5-0.5B-Instruct')
    assert torch.allclose(model[0].weight, original + 2 * (b @ a))
    assert normalize_base(config['base_model_name_or_path']) == 'qwen/qwen2.5-0.5b-instruct'


def test_switchable_lora_preserves_base_and_matches_merge(tmp_path):
    model = torch.nn.Sequential(torch.nn.Linear(3, 2, bias=False)).eval()
    original = model[0].weight.detach().clone()
    a = torch.tensor([[1., 2., 3.]])
    b = torch.tensor([[4.], [5.]])
    config = {'base_model_name_or_path':'Qwen/Qwen2.5-0.5B-Instruct', 'peft_type':'LORA', 'target_modules':['0'], 'r':1, 'lora_alpha':2}
    (tmp_path/'adapter_config.json').write_text(json.dumps(config))
    save_file({'base_model.model.0.lora_A.weight':a, 'base_model.model.0.lora_B.weight':b}, str(tmp_path/'adapter_model.safetensors'))
    x = torch.tensor([[1., 2., 3.]])
    base = model(x).detach()
    adapter = SwitchableLoRA(model, tmp_path, config['base_model_name_or_path'])
    for enabled in (False, True, False, True):
        adapter.enabled = enabled
        expected = torch.nn.functional.linear(x, original + 2 * (b @ a)) if enabled else base
        assert torch.allclose(model(x), expected)
        assert torch.equal(model[0].weight, original)
