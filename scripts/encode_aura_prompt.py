"""Re-create engines/aura/prompt.safetensors: AURA's text prompt through Wan's
umT5-XXL encoder, on the processor (a one-time job for developers: the 11 GB
encoder then never has to be downloaded or loaded by users).

    engines\\aura\\.venv\\Scripts\\python.exe scripts\\encode_aura_prompt.py ["prompt text"]

Both AURA models use the same encoder file (Wan2.1-T2V-1.3B and Wan2.2-TI2V-5B
ship an identical models_t5_umt5-xxl-enc-bf16.pth)."""
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "engines", "aura", "src"))

import torch  # noqa: E402
from huggingface_hub import snapshot_download  # noqa: E402
from safetensors.torch import save_file  # noqa: E402

from aura.pipeline import DEFAULT_PROMPT  # noqa: E402
from aura.wan.t5 import T5EncoderModel  # noqa: E402

prompt = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_PROMPT
d = snapshot_download("Wan-AI/Wan2.1-T2V-1.3B", allow_patterns=["models_t5_umt5-xxl-enc-bf16.pth", "google/*"])
t0 = time.time()
enc = T5EncoderModel(text_len=512, dtype=torch.bfloat16, device=torch.device("cpu"),
                     checkpoint_path=f"{d}/models_t5_umt5-xxl-enc-bf16.pth", tokenizer_path=f"{d}/google/umt5-xxl")
with torch.no_grad():
    ctx = enc([prompt], torch.device("cpu"))[0]
out = os.path.join(ROOT, "engines", "aura", "prompt.safetensors")
save_file({"default": ctx.contiguous()}, out, metadata={"prompt": prompt})
print(f"{out}: {tuple(ctx.shape)} in {time.time() - t0:.0f} s")
