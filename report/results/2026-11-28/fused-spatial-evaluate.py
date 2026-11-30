import torch
from types import MethodType
from lerobot.scripts import lerobot_eval
from benchmark import make_forward, quantize_rows

original_policy = lerobot_eval.make_policy

@torch.no_grad()
def make_policy(*args, **kwargs):
    policy = original_policy(*args, **kwargs)
    language = policy.model.paligemma_with_expert.paligemma.model.language_model
    names = []
    for name, module in language.named_modules():
        if not isinstance(module, torch.nn.Linear) or not any(
            part in name.split(".") for part in ("self_attn", "mlp")
        ):
            continue
        if module.weight.dtype != torch.bfloat16 or any(size % 64 for size in module.weight.shape):
            raise ValueError(f"Unsupported projection {name}: {module.weight.shape} {module.weight.dtype}")
        weight, scale = quantize_rows(module.weight)
        module.forward = MethodType(make_forward(weight, scale), module)
        names.append(name)
    if not names:
        raise RuntimeError("No language projections found")
    print(f"Fused W8A8 projections ({len(names)}): {names}", flush=True)
    return policy

lerobot_eval.make_policy = make_policy
lerobot_eval.main()
