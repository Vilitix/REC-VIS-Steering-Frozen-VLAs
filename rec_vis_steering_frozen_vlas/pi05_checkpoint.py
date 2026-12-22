"""Strict loading for the v044 PI05 checkpoint with the VLS LeRobot fork."""
from huggingface_hub import hf_hub_download
from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.pi05 import PI05Policy
from safetensors import safe_open


def load_pi05(model_id, device, *, compile_model=None):
    config = PreTrainedConfig.from_pretrained(model_id)
    config.device = str(device)
    if compile_model is not None:
        config.compile_model = compile_model

    # The fork's from_pretrained catches load errors and can return a randomly
    # initialized policy. Require every parameter, including shared embeddings.
    path = hf_hub_download(model_id, "model.safetensors")
    policy = PI05Policy(config)
    with safe_open(path, framework="pt", device="cpu") as checkpoint:
        state = {key: checkpoint.get_tensor(key) for key in checkpoint.keys()}
        for alias, original in (checkpoint.metadata() or {}).items():
            if original in state and alias not in state:
                state[alias] = state[original]
        policy.load_state_dict(state, strict=True)
    print(f"Loaded {model_id} with all {len(state)} state entries verified.", flush=True)
    return policy.eval()
