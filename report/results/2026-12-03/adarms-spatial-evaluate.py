import torch
from lerobot.scripts import lerobot_eval
from piquant.adarms import precompute_adarms

original_policy = lerobot_eval.make_policy

@torch.no_grad()
def make_policy(*args, **kwargs):
    policy = original_policy(*args, **kwargs)
    precompute_adarms(policy.model, policy.config.num_inference_steps)
    print(f"Precomputed adaRMS norms for {policy.config.num_inference_steps} steps", flush=True)
    return policy

lerobot_eval.make_policy = make_policy
lerobot_eval.main()
