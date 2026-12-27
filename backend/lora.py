import json
from pathlib import Path


def normalize_base(name):
    return name.lower().replace('unsloth/', 'qwen/').removesuffix('-unsloth-bnb-4bit').removesuffix('-bnb-4bit')


def load_lora_pairs(model, directory, base_name):
    import torch
    from safetensors.torch import load_file
    directory = Path(directory)
    cfg = json.loads((directory / 'adapter_config.json').read_text(encoding='utf-8'))
    if normalize_base(cfg['base_model_name_or_path']) != normalize_base(base_name):
        raise ValueError('Adapter base model mismatch.')
    if cfg['peft_type'] != 'LORA' or cfg.get('bias', 'none') != 'none' or any(cfg.get(k) for k in (
        'use_dora', 'use_rslora', 'use_qalora', 'use_bdlora', 'lora_bias', 'fan_in_fan_out',
        'rank_pattern', 'alpha_pattern', 'modules_to_save', 'target_parameters', 'layer_replication',
        'alora_invocation_tokens', 'arrow_config', 'astra_config', 'monteclora_config', 'kasa_config', 'velora_config')):
        raise ValueError('Only plain linear LoRA adapters are supported.')
    r = int(cfg['r'])
    if r <= 0:
        raise ValueError('Invalid LoRA rank.')
    scale = float(cfg['lora_alpha']) / r
    weights = load_file(str(directory / 'adapter_model.safetensors'), device='cpu')
    expected = {f'base_model.model.{name}.lora_{side}.weight' for name, layer in model.named_modules()
                if isinstance(layer, torch.nn.Linear) and name.rsplit('.', 1)[-1] in cfg['target_modules'] for side in ('A', 'B')}
    if not expected or set(weights) != expected:
        raise ValueError('Adapter matrix names do not match the selected model exactly.')
    pairs = []
    for key in sorted(weights):
        if not key.endswith('.lora_A.weight'):
            continue
        name = key.removeprefix('base_model.model.').removesuffix('.lora_A.weight')
        a, b = weights[key], weights[key.replace('.lora_A.weight', '.lora_B.weight')]
        layer = model.get_submodule(name)
        if a.shape != (r, layer.in_features) or b.shape != (layer.out_features, r) or not torch.isfinite(a).all() or not torch.isfinite(b).all():
            raise ValueError(f'Invalid LoRA matrices for {name}')
        pairs.append((layer, a, b))
    return pairs, scale


def merge_lora(model, directory, base_name):
    import torch
    pairs, scale = load_lora_pairs(model, directory, base_name)
    with torch.no_grad():
        for layer, a, b in pairs:
            layer.weight.add_((b.float() @ a.float()).to(layer.weight.dtype), alpha=scale)
    return model.eval()


class SwitchableLoRA:
    def __init__(self, model, directory, base_name):
        import torch
        pairs, scale = load_lora_pairs(model, directory, base_name)
        self.enabled = False
        self.handles = []
        for layer, a, b in pairs:
            a = a.to(dtype=layer.weight.dtype, device=layer.weight.device)
            b = b.to(dtype=layer.weight.dtype, device=layer.weight.device)

            def apply_adapter(module, inputs, output, a=a, b=b):
                if not self.enabled:
                    return output
                return output + torch.nn.functional.linear(torch.nn.functional.linear(inputs[0], a), b) * scale

            self.handles.append(layer.register_forward_hook(apply_adapter))
