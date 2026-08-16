import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

DEFAULT_MODEL = "Qwen/Qwen3-0.6B"


def pick_device():
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load(model_name=DEFAULT_MODEL, device=None):
    """fp32 throughout — fp16 noise would confound small effects (plan §1)."""
    device = device or pick_device()
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name, dtype=torch.float32, attn_implementation="eager")
    model.to(device).eval()
    torch.set_grad_enabled(False)
    return model, tok
