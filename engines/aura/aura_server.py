"""Kyutai AURA talking-head server for vidcomp: the same HTTP interface as
flashhead_server.py, so the app can use either.

AURA turns one portrait and speech into video chunk by chunk (4-step causal
diffusion with a rolling KV cache). AURA-1.3B: 576 px squares (or 768x512),
16 frames/s, weights CC BY-NC 4.0. AURA-5B: up to 960 px squares (720p
class), 25 frames/s, Snap Inc. non-commercial weights. Non-commercial use only.

Like FlashHead, the model animates a box around the face (the face area the
user drew, or about three face widths), and the box is blended back into the
whole picture, so the avatar keeps its own size and aspect ratio.

The text prompt is fixed: its umT5-XXL encoding ships as prompt.safetensors,
so the 11 GB text encoder never loads."""
from __future__ import annotations

import argparse
import math
import os
import queue
import re
import subprocess
import sys
import tempfile
import threading
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "src")
CK = os.path.join(HERE, "checkpoints")
TAEHV_DIR = os.path.join(HERE, "taehv")     # TAEHV, the light video decoder (setup_tasks aura-taehv)
# TAEHV's input: "model" = the latents as AURA makes them (measured: 32 dB PSNR from the full decoder's
# frames); "vae" = rescaled as the full decoder takes them (17 dB: wrong)
TAE_SPACE = "model"
sys.path.insert(0, SRC)
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", os.path.join(HERE, "compile_cache"))
os.environ.setdefault("TRITON_CACHE_DIR", os.path.join(HERE, "compile_cache", "triton"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")          # everything is local after the install

import cv2  # noqa: E402
import imageio_ffmpeg  # noqa: E402
import librosa  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import uvicorn  # noqa: E402
from fastapi import FastAPI, HTTPException  # noqa: E402
from PIL import Image, ImageOps  # noqa: E402
from pydantic import BaseModel  # noqa: E402
from safetensors import safe_open  # noqa: E402
from safetensors.torch import load_file  # noqa: E402

FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
FEATURE_RATE = 25          # Hz, audio features before resampling to the video rate (aura/audio.py)
MODELS = {   # size -> (config name, checkpoint, VAE, audio encoder)
    "1.3b": ("aura-1.3b", "aura-1.3b.safetensors", "Wan2.1_VAE.pth", "mimi"),
    "5b": ("aura-5b", "aura-5b.safetensors", "Wan2.2_VAE.pth", "wav2vec2"),
}
MIMI_FILE = os.path.join(CK, "mimi", "tokenizer-e351c8d8-checkpoint125.safetensors")
W2V_DIR = os.path.join(CK, "wav2vec2-large-xlsr-53-english")
PROMPT = os.path.join(HERE, "prompt.safetensors")


def log(msg):
    print(time.strftime("%H:%M:%S"), "[aura]", msg, flush=True)


# ---------------------------------------------------------------------------
# The box to animate


def find_face(img: Image.Image):
    """(x, y, w, h) of the largest face, front or side view, or None."""
    w, h = img.size
    gray = cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2GRAY)
    size = (max(24, min(w, h) // 16),) * 2
    for name in ("haarcascade_frontalface_default.xml", "haarcascade_profileface.xml"):
        cascade = cv2.CascadeClassifier(os.path.join(cv2.data.haarcascades, name))
        found = [tuple(int(v) for v in f) for f in cascade.detectMultiScale(gray, 1.1, 5, minSize=size)]
        if "profile" in name:
            found += [(w - x - fw, y, fw, fh) for x, y, fw, fh in
                      (tuple(int(v) for v in f) for f in cascade.detectMultiScale(gray[:, ::-1].copy(), 1.1, 5, minSize=size))]
        if found:
            return max(found, key=lambda f: f[2] * f[3])
    return None


def _clip_area(img: Image.Image, area):
    """The face area the user drew (x, y, w, h), inside the picture, or None."""
    if not area:
        return None
    w, h = img.size
    x0, y0 = max(0, int(area[0])), max(0, int(area[1]))
    x1, y1 = min(w, int(area[0] + area[2])), min(h, int(area[1] + area[3]))
    return (x0, y0, x1 - x0, y1 - y0) if x1 - x0 >= 16 and y1 - y0 >= 16 else None


def pick_box(img: Image.Image, buckets: dict, face=None, area=None):
    """(left, top, width, height) of the box to animate, and the model size
    (gen_w, gen_h) it is generated at. The box has the shape of one of the
    model's training sizes: with a face area, the size closest to the area's
    shape, made just big enough to hold it; otherwise a square of about three
    face widths, the face a little above the middle. Kept inside the picture."""
    W, H = img.size
    area = _clip_area(img, area)
    if area:
        ax, ay, aw, ah = area
        ratio = min(buckets, key=lambda r: abs(math.log(r) - math.log(ah / aw)))
        gh, gw = buckets[ratio]
        r = gh / gw
        bw, bh = (aw, aw * r) if ah / aw < r else (ah / r, ah)
        cx, cy = ax + aw / 2, ay + ah / 2
        top_bias = 0.5
    else:
        gh, gw = buckets[min(buckets, key=lambda r: abs(r - 1.0))]
        short = min(W, H)
        if face:
            fx, fy, fw, fh = face
            side = min(short, max(fw * 3.0, short * 0.45))
            cx, cy = fx + fw / 2, fy + fh / 2
            top_bias = 0.45
        else:                     # no face found: centre, a little high for portraits
            side = short
            cx, cy = W / 2, side / 2 + (H - side) * 0.25
            top_bias = 0.5
        bw = bh = side
    s = min(1.0, W / bw, H / bh)  # shrink to fit, keeping the shape
    bw, bh = max(16, int(round(bw * s))), max(16, int(round(bh * s)))
    left = int(round(max(0, min(W - bw, cx - bw / 2))))
    top = int(round(max(0, min(H - bh, cy - bh * top_bias))))
    return (left, top, bw, bh), (gw, gh)


def _ramp(n: int, fade: int, start: bool, end: bool) -> torch.Tensor:
    """1-D blend weights: 1 inside, easing to 0 over `fade` pixels at an edge
    inside the picture (an edge on the picture's border stays 1)."""
    i = torch.arange(n, dtype=torch.float32)
    w = torch.ones(n)
    if start:
        w = torch.minimum(w, (i + 0.5) / fade)
    if end:
        w = torch.minimum(w, (n - i - 0.5) / fade)
    w = w.clamp(0, 1)
    return w * w * (3 - 2 * w)


class Placement:
    """Puts the generated box back into the avatar picture."""

    def __init__(self, img: Image.Image, box, full_frame: bool, show=None):
        self.left, self.top, self.bw, self.bh = box
        self.full = bool(full_frame)
        if self.full:
            self.w, self.h = img.size
            self.base = torch.from_numpy(np.asarray(img).copy()).cuda()           # H W 3 uint8
            sx, sy, sw, sh = show or box
            x0, y0 = max(sx, self.left) - self.left, max(sy, self.top) - self.top
            x1 = min(sx + sw, self.left + self.bw) - self.left
            y1 = min(sy + sh, self.top + self.bh) - self.top
            fade = max(6, round(min(x1 - x0, y1 - y0) * 0.07))
            ry, rx = torch.zeros(self.bh), torch.zeros(self.bw)
            ry[y0:y1] = _ramp(y1 - y0, fade, self.top + y0 > 0, self.top + y1 < self.h)
            rx[x0:x1] = _ramp(x1 - x0, fade, self.left + x0 > 0, self.left + x1 < self.w)
            self.alpha = (ry[:, None] * rx[None, :])[None, :, :, None].cuda().half()
        else:
            self.w, self.h = self.bw, self.bh

    @torch.no_grad()
    def compose(self, video: torch.Tensor) -> np.ndarray:
        """video: (3, n, gh, gw) in [-1, 1] on the GPU -> (n, h, w, 3) uint8 numpy."""
        x = ((video.float() + 1) * 127.5).permute(1, 0, 2, 3)                    # n 3 gh gw
        if (x.shape[-1], x.shape[-2]) != (self.bw, self.bh):
            x = F.interpolate(x, size=(self.bh, self.bw), mode="bicubic",
                              antialias=self.bw < x.shape[-1], align_corners=False)
        x = x.clamp(0, 255).permute(0, 2, 3, 1).half()                           # n bh bw 3
        if not self.full:
            return x.round().to(torch.uint8).cpu().numpy()
        out = self.base.unsqueeze(0).repeat(len(x), 1, 1, 1)
        t, l, bh, bw = self.top, self.left, self.bh, self.bw
        region = out[:, t:t + bh, l:l + bw].half()
        out[:, t:t + bh, l:l + bw] = (region + (x - region) * self.alpha).round().clamp(0, 255).to(torch.uint8)
        return out.cpu().numpy()


class Writer:
    """ffmpeg pipe: raw RGB frames in, H.264 mp4 (with the speech audio) out."""

    def __init__(self, out, w, h, fps, audio=None, crf=18):
        os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
        cmd = [FFMPEG, "-loglevel", "error", "-y",
               "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "-"]
        if audio:
            cmd += ["-i", audio, "-map", "0:v", "-map", "1:a", "-c:a", "aac", "-b:a", "128k"]
        cmd += ["-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
                "-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf),
                "-pix_fmt", "yuv420p", "-movflags", "+faststart", out]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE,
                                     creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        self.frames = 0
        # Frames go to ffmpeg from a thread, so the GPU goes on with the next chunk meanwhile
        # (writing takes about a tenth of the video's length: as much as a fast GPU's margin).
        self.q = queue.Queue(maxsize=8)
        self.error = None
        self.thread = threading.Thread(target=self._pump, daemon=True)
        self.thread.start()

    def _pump(self):
        while True:
            data = self.q.get()
            if data is None:
                return
            if self.error is None:
                try:
                    self.proc.stdin.write(data)
                except Exception as ex:      # keep draining the queue, so write() never blocks
                    self.error = ex

    def write(self, frames: np.ndarray):
        self.q.put(np.ascontiguousarray(frames).tobytes())
        self.frames += len(frames)

    def close(self):
        self.q.put(None)
        self.thread.join()
        try:
            self.proc.stdin.close()
        except Exception:
            pass
        if self.proc.wait() != 0 or self.error is not None:
            raise RuntimeError("ffmpeg failed to write the clip" + (f": {self.error}" if self.error else ""))


# ---------------------------------------------------------------------------
# Audio features


class MimiAudio:
    """AURA-1.3B: the dequantized first (semantic) level of Kyutai's Mimi codec, 512-d."""
    rate = 24000

    def __init__(self, device):
        from moshi.models import loaders
        self.device = device
        self.model = loaders.get_mimi(MIMI_FILE, device=device, num_codebooks=1).eval()

    @torch.no_grad()
    def __call__(self, wav: np.ndarray) -> torch.Tensor:
        """-> [1, T @ 25 Hz, 512]"""
        x = torch.as_tensor(wav, device=self.device)[None, None]
        feat = self.model.decode_latent(self.model.encode(x)).transpose(1, 2)
        n = max(2, int(feat.shape[1] / self.model.frame_rate * FEATURE_RATE))
        feat = F.interpolate(feat.transpose(1, 2), size=n, mode="linear", align_corners=True)
        return feat.transpose(1, 2).float()


class W2VAudio:
    """AURA-5B: all 25 hidden states of wav2vec2-large-xlsr-53-english, 50 Hz -> 25 Hz."""
    rate = 16000

    def __init__(self, device):
        from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor
        self.device = device
        self.processor = Wav2Vec2Processor.from_pretrained(W2V_DIR)
        self.model = Wav2Vec2ForCTC.from_pretrained(W2V_DIR).to(device).eval()

    @torch.no_grad()
    def __call__(self, wav: np.ndarray) -> torch.Tensor:
        """-> [25, T @ 25 Hz, 1024]"""
        inputs = self.processor(wav, sampling_rate=self.rate, return_tensors="pt").input_values
        hidden = self.model(inputs.to(self.device), output_hidden_states=True).hidden_states
        return torch.cat(hidden)[:, ::2].float()


# The model's big linear layers (attention, feed-forward, audio injector, text embedding): they only run
# under bfloat16 autocast, so they are stored as bfloat16 (setup_tasks) or, with --int8, as 8-bit integers.
QUANT_LAYERS = re.compile(r"^(blocks\.\d+\.(self_attn|cross_attn)\.[qkvo]|blocks\.\d+\.ffn\.[02]"
                          r"|audio_injector\.injector\.\d+\.[qkvo]|text_embedding\.[02])$")


class Int8Linear(torch.nn.Module):
    """A linear layer kept as 8-bit integers with one scale per output row: half the GPU memory of
    bfloat16. Each call expands the weight to bfloat16 for the matrix multiply (about 1% weight
    error, close to bfloat16's own rounding), so quality stays and only memory changes.

    With `math` (--int8-math), the multiply itself runs in 8 bits too: each input row is scaled to
    8-bit integers and multiplied on the GPU's int8 units (about 1.8x faster than bfloat16 per layer,
    the whole model 1.5x, measured on an RTX 3060 with torch.compile; without compiling, the extra
    steps make it slower). To keep that accurate, inputs and weights are first
    rotated by a regular Hadamard matrix in groups of 256 (as ConvRot does): the rotation spreads
    the few very large input values over their group, so 8 bits resolve the rest (about 1.2% error
    per layer instead of 5% without it). The rotation is orthogonal, so the result is unchanged."""

    def __init__(self, n_in: int, n_out: int, bias: bool = True, math: bool = False, rotate: bool = True):
        super().__init__()
        self.in_features, self.out_features = n_in, n_out
        # rotate=False (--no-rotate): skips the rotation, about 5% faster overall, about 2 dB further from
        # full precision on a whole clip (each layer's error 5-7% instead of 1.1-1.4%; RTX 3060)
        self.rotate = bool(rotate) and n_in % 256 == 0
        self.math = bool(math) and n_in % (256 if self.rotate else 8) == 0 and n_out % 8 == 0
        self.rotate = self.rotate and self.math
        self.register_buffer("qweight", torch.empty(n_out, n_in, dtype=torch.int8))
        self.register_buffer("scale", torch.empty(n_out, 1, dtype=torch.float32))
        self.bias = torch.nn.Parameter(torch.empty(n_out, dtype=torch.bfloat16)) if bias else None

    def quantize(self, w: torch.Tensor):
        w = w.float()
        if self.rotate:
            w = (w.view(w.shape[0], -1, 256) @ _hadamard(w.device, torch.float32)).view(w.shape)
        scale = w.abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / 127
        return (w / scale).round_().clamp_(-127, 127).to(torch.int8), scale

    def forward(self, x):
        if not self.math:
            w = (self.qweight * self.scale).to(torch.bfloat16)
            if not torch.is_autocast_enabled():
                x = x.to(w.dtype)
            return F.linear(x, w, self.bias)
        shape, n = x.shape, x.shape[-1]
        x = x.reshape(-1, n).to(torch.bfloat16)
        if self.rotate:
            x = (x.view(-1, n // 256, 256) @ _hadamard(x.device, torch.bfloat16)).view(-1, n)
        if x.shape[0] > 16:            # (the int8 multiply needs more than 16 rows)
            a = x.abs().amax(dim=-1, keepdim=True).float().clamp_min(1e-5) / 127
            xq = (x.float() / a).round_().clamp_(-127, 127).to(torch.int8)
            y = (torch._int_mm(xq, self.qweight.t()).float() * a * self.scale.view(1, -1)).to(torch.bfloat16)
        else:
            y = F.linear(x, (self.qweight * self.scale).to(torch.bfloat16))
        if self.bias is not None:
            y = y + self.bias.to(torch.bfloat16)
        return y.view(*shape[:-1], self.out_features)


_HADAMARD = {}


def _hadamard(device, dtype) -> torch.Tensor:
    """The 256 x 256 regular Hadamard matrix (Kronecker powers of a 4 x 4 one, scaled to be
    orthogonal; it is also symmetric, so it is its own inverse)."""
    key = (str(device), dtype)
    if key not in _HADAMARD:
        r4 = torch.tensor([[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]], dtype=torch.float64) / 2
        h = torch.ones(1, 1, dtype=torch.float64)
        while h.shape[0] < 256:
            h = torch.kron(h, r4)
        _HADAMARD[key] = h.to(device, dtype)
    return _HADAMARD[key]


def _sage_attention(q, k, v):
    """AURA's attention with SageAttention (int8 queries and keys, Triton kernels): [B, L, heads, d].
    Short contexts (the text, 17 tokens) keep PyTorch's attention."""
    from sageattention import sageattn
    if k.shape[1] < 256:
        return _SDPA_ATTENTION(q, k, v)
    q, k, v = (u.to(torch.bfloat16).contiguous() for u in (q, k, v))
    return sageattn(q, k.clone(), v, tensor_layout="NHD")     # (it subtracts the key mean in place)


_SDPA_ATTENTION = None


def use_sage_attention() -> bool:
    """Route AURA's attention through SageAttention, if it is installed."""
    global _SDPA_ATTENTION
    try:
        import sageattention  # noqa: F401
    except Exception as ex:
        log(f"SageAttention is not available ({ex}); using PyTorch's attention")
        return False
    import aura.model as M
    if _SDPA_ATTENTION is None:
        _SDPA_ATTENTION = M.attention
    M.attention = torch.compiler.disable(_sage_attention)
    return True


class Int8Slots:
    """One layer's cached keys or values as 8-bit integers, with a scale per token and head: half
    the memory of bfloat16. AURA's attention block writes a chunk's slot (cache[:, a:b] = k) and
    reads the cache back (cache[:, :b]); this stands in for the bfloat16 tensor in both."""

    def __init__(self, shape, device):
        self.q = torch.zeros(shape, dtype=torch.int8, device=device)
        self.s = torch.zeros((*shape[:-1], 1), dtype=torch.float16, device=device)

    def __setitem__(self, idx, val):
        v = val.float()
        scale = v.abs().amax(dim=-1, keepdim=True).clamp_min(1e-6) / 127
        self.q[idx] = (v / scale).round_().clamp_(-127, 127).to(torch.int8)
        self.s[idx] = scale.to(torch.float16)

    def __getitem__(self, idx):
        return (self.q[idx].float() * self.s[idx].float()).to(torch.bfloat16)


def int8_kv_cache(KVCache, num_layers, num_heads, head_dim, device, **kw):
    """AURA's rolling KV cache, with Int8Slots in place of its bfloat16 tensors."""

    class Int8KVCache(KVCache):
        @torch.no_grad()
        def advance(self):
            self.block_idx += 1
            if self.block_idx >= self.num_slots:          # evict the oldest block, as KVCache does
                b = self.block_tokens
                for slots in self.k + self.v:
                    for t in (slots.q, slots.s):
                        t[:, b:-b] = t[:, 2 * b:].clone()

    kv = Int8KVCache(num_layers=0, num_heads=num_heads, head_dim=head_dim, device=device, **kw)
    shape = (1, kv.num_slots * kv.block_tokens, num_heads, head_dim)
    kv.k = [Int8Slots(shape, device) for _ in range(num_layers)]
    kv.v = [Int8Slots(shape, device) for _ in range(num_layers)]
    return kv


def kv_tensors(kv) -> list:
    """The KV cache's GPU tensors (for its size, and to park it in system memory)."""
    return [t for x in kv.k + kv.v for t in ((x.q, x.s) if isinstance(x, Int8Slots) else (x,))]


def _host(t: torch.Tensor) -> torch.Tensor:
    """Pinned (page-locked) system memory copies faster to and from the GPU, but Windows may not
    grant much of it; ordinary memory works too, only slower."""
    try:
        return t.pin_memory()
    except RuntimeError:
        return t


def video_rate(feat: torch.Tensor, fps: int, n: int) -> torch.Tensor:
    """Sample the 25 Hz features at the video frame rate for n frames, zero past the end.
    feat: [layers, T, dim] -> [1, layers, dim, n] (as aura.audio.to_video_rate)."""
    layers, t, dim = feat.shape
    idx = np.round(np.arange(n) / fps * FEATURE_RATE).astype(int)
    out = feat.new_zeros(layers, dim, n)
    valid = idx < t
    out[:, :, valid] = feat[:, idx[valid]].transpose(1, 2)
    return out[None]


# ---------------------------------------------------------------------------


class Aura:
    def __init__(self, size="1.3b", compile_model=False, audio_cpu=False, full_frame=True, steps=4, int8=False,
                 kv8=False, light_decoder=False, sage=False, int8_math=False, min_steps=None, rotate=True):
        from aura.configs import CONFIGS
        from aura.model import AuraDiT
        from aura.pipeline import FlowSchedule
        from aura.wan.vae2_1 import Wan2_1_VAE
        from aura.wan.vae2_2 import Wan2_2_VAE

        t0 = time.time()
        # A hard memory budget: what is free now, less a margin. Past it, PyTorch frees its cached
        # blocks and retries, instead of growing into shared system memory, which Windows allows
        # silently and which makes every step many times slower.
        free, total = torch.cuda.mem_get_info()
        self.budget = max(2 * 2**30, free - int(0.6 * 2**30))
        torch.cuda.set_per_process_memory_fraction(min(1.0, self.budget / total))
        name, ckpt, vae_file, audio = MODELS[size]
        self.size_name = size
        self.cfg = cfg = CONFIGS[name]
        self.dev = torch.device("cuda")
        log(f"loading AURA-{size.upper()}")
        vae_cls = Wan2_1_VAE if vae_file == "Wan2.1_VAE.pth" else Wan2_2_VAE
        self.v22 = vae_cls is Wan2_2_VAE
        self.vae = vae_cls(vae_pth=os.path.join(CK, vae_file), dtype=cfg.vae_dtype, device=self.dev)
        with torch.device("meta"):
            self.model = AuraDiT(cfg)
            quant = set()
            if int8:
                for name, mod in list(self.model.named_modules()):
                    if isinstance(mod, torch.nn.Linear) and QUANT_LAYERS.match(name):
                        parent, attr = name.rsplit(".", 1)
                        setattr(self.model.get_submodule(parent), attr,
                                Int8Linear(mod.in_features, mod.out_features, mod.bias is not None, int8_math, rotate))
                        quant.add(name)
        state = {}
        with safe_open(os.path.join(CK, ckpt), "pt", device="cuda") as f:     # one tensor at a time
            for k in f.keys():
                if k.startswith("frame_packer."):
                    continue
                t = f.get_tensor(k)
                layer, kind = k.rsplit(".", 1)
                if kind == "weight" and layer in quant:
                    state[layer + ".qweight"], state[layer + ".scale"] = self.model.get_submodule(layer).quantize(t)
                    del t
                else:
                    state[k] = t
        state["trainable_cond_mask.weight"] = state["trainable_cond_mask.weight"][:2]
        self.model.load_state_dict(state, assign=True)
        del state
        self.model.eval().requires_grad_(False)
        self.compiled = bool(compile_model)
        if compile_model:
            # Only the transformer blocks. The video decoder stays as it is: its compiled form keeps
            # its frame cache inside the graph in float32, which needs memory most cards lack.
            for i, block in enumerate(self.model.blocks):
                self.model.blocks[i] = torch.compile(block, dynamic=True)
        self.audio_device = torch.device("cpu") if audio_cpu else self.dev
        self.audio = (MimiAudio if audio == "mimi" else W2VAudio)(self.audio_device)
        self.context = load_file(PROMPT)["default"].to(self.dev)
        self.schedule = FlowSchedule()
        # 4 denoising steps per chunk, as distilled (1000, 745, 498, 255). 3 keeps the first two and the
        # last, low-noise one that sharpens the details: nearly as crisp, a quarter less model time
        # (compared on the same seed; dropping 498 looks better than dropping 745). 2 (1000, 498)
        # halves it, visibly softer.
        ds = tuple(cfg.denoising_steps)
        self.schedules = {4: ds, 3: (ds[0], ds[1], ds[-1]), 2: ds[::2]}
        self.steps = self.schedules[min(4, max(2, steps))]
        # Adaptive steps: a clip with a deadline (when the clips before it finish playing) uses fewer
        # steps, down to min_steps, on the chunks that would otherwise make it late.
        self.min_steps = min(len(self.steps), max(2, min_steps or len(self.steps)))
        self.t_step = self.t_fixed = 0.0      # measured seconds per chunk: per denoising step, and the rest
        self.used = []                        # the steps each chunk of the last clip used
        self.full_frame = bool(full_frame)
        self.fps = float(cfg.fps)       # the playback rate
        self.speed = 0.0                # measured frames per second
        self.lock = threading.Lock()
        self.image_key = None
        self.kv = self.kv_host = self.model_host = None
        self.park_kv = self.park_model = False
        self.verbose = bool(os.environ.get("AURA_VERBOSE"))
        # Latent frames per VAE decoder call. AURA decodes 4 (5B: 2) at once, made for an 80 GB H100:
        # at 576 px that needs about 10 GB on top of the model. One at a time (as Wan itself decodes,
        # through the same causal cache) gives the same frames with a fraction of the memory.
        total = torch.cuda.get_device_properties(0).total_memory / 2**30
        self.decode_group = cfg.vae_decode_group if total >= 40 else 1
        self.int8 = bool(quant)
        self.kv8 = bool(kv8)
        self.sage = bool(sage) and use_sage_attention()
        # The light decoder: TAEHV, a small network trained to decode the same latents as the Wan VAE,
        # with about 0.7 GB of working memory instead of about 6 GB at 576 px, and about 20 times faster
        # (measured: 32 dB PSNR from the full decoder's frames, a little softer). The full VAE
        # then only encodes each avatar picture, so it waits in system memory.
        self.tae = self.tae_stream = None
        tae_file = os.path.join(TAEHV_DIR, "taew2_2.pth" if self.v22 else "taew2_1.pth")
        if light_decoder and os.path.isfile(tae_file):
            sys.path.insert(0, TAEHV_DIR)
            from taehv import TAEHV
            self.tae = TAEHV(tae_file).to(self.dev, torch.float16).eval().requires_grad_(False)
            self.vae.model.to("cpu")
            torch.cuda.empty_cache()
        elif light_decoder:
            log("the light video decoder is not installed (setup_tasks.py aura-taehv): using the full one")
        self.decoder = (f"AURA-{size.upper()}, {len(self.steps)} steps"
                        + (((", 8-bit math" + ("" if rotate else " (not rotated)")) if int8_math else ", 8-bit")
                           if quant else "")
                        + (", 8-bit KV cache" if kv8 else "") + (", light decoder" if self.tae is not None else "")
                        + (", SageAttention" if self.sage else "")
                        + (", compiled" if compile_model else "")
                        + (", audio on the processor" if audio_cpu else ""))
        log(f"model loaded in {time.time() - t0:.1f}s")

    # -- avatar image -------------------------------------------------------
    @torch.no_grad()
    def _use_image(self, image_path, face=None, area=None):
        """face: [x, y, w, h] from the app (it has a better detector, which
        also finds anime faces); without it, OpenCV looks for the face."""
        from aura.kv_cache import KVCache
        key = (os.path.abspath(image_path), os.path.getmtime(image_path), tuple(face or ()), tuple(area or ()))
        if key == self.image_key:
            return
        cfg = self.cfg
        img = ImageOps.exif_transpose(Image.open(image_path)).convert("RGB")
        box, (gw, gh) = pick_box(img, cfg.buckets, face or find_face(img), area)
        left, top, bw, bh = box
        crop = img.crop((left, top, left + bw, top + bh)).resize((gw, gh), Image.LANCZOS)
        ref = torch.from_numpy(np.asarray(crop).copy()).permute(2, 0, 1).float().div(127.5).sub(1)
        ref = ref[:, None].to(self.dev, cfg.vae_dtype)                                  # 3 1 H W
        if self.tae is not None:            # the full VAE waits in system memory between pictures
            self.vae.model.to(self.dev)
        self.ref_latent = torch.stack(self.vae.encode([ref]))
        if self.tae is not None:
            self.vae.model.to("cpu")
            torch.cuda.empty_cache()
        self.place = Placement(img, box, self.full_frame, _clip_area(img, area))
        lat_h, lat_w = gh // cfg.vae_stride[1], gw // cfg.vae_stride[2]
        self.lat = (lat_h, lat_w)
        if self.kv is None or self.kv_shape != (lat_h, lat_w):
            self.kv = self.kv_host = None
            torch.cuda.empty_cache()
            kw = dict(
                num_layers=cfg.num_layers, num_heads=cfg.num_heads, head_dim=cfg.dim // cfg.num_heads,
                tokens_per_frame=(lat_h // cfg.patch_size[1]) * (lat_w // cfg.patch_size[2]),
                frames_per_block=cfg.frames_per_block, window=cfg.kv_window,
                segment_frames=cfg.segment_frames, ref_rope_offset=cfg.ref_rope_offset,
                rope_max_block=cfg.segment_frames // cfg.frames_per_block - 1 if cfg.rope_reindex else None,
                device=self.dev)
            self.kv = int8_kv_cache(KVCache, **kw) if self.kv8 else KVCache(**kw)
            self.kv_shape = (lat_h, lat_w)
        self.gen_size = (gw, gh)
        # The video decoder needs about 6 GB at 576 px (scaled by the area; measured: Wan 2.1 at
        # 576 px, Wan 2.2 at 960 px, about 16 GB) for its frame cache and working memory. Without
        # that much free, the KV cache (3-4 GB), then the model too, wait in system memory while
        # each chunk decodes; the GPU would otherwise spill into shared memory and run many times
        # slower. The margin (2.5 GB) matters: with less, the allocator keeps freeing and re-making its
        # blocks near the budget, and decoding takes almost twice as long (measured on a 12 GB card).
        need = (6.0 if not self.v22 else 6.5) * 2**30 * (gw * gh) / (576 * 576) + 2.5 * 2**30
        if self.tae is not None:
            need = 1.0 * 2**30 * (gw * gh) / (576 * 576)
        free = self.budget - torch.cuda.memory_allocated()
        kv_bytes = sum(t.numel() * t.element_size() for t in kv_tensors(self.kv))
        self.park_kv = free < need
        self.park_model = free + kv_bytes < need
        if self.park_kv and self.kv_host is None:
            self.kv_host = [_host(torch.empty_like(t, device="cpu")) for t in kv_tensors(self.kv)]
        if self.park_model and self.model_host is None:
            self.model_host = [_host(p.data.to("cpu")) for p in self._weights()]
        self.image_key = key
        log(f"GPU memory: {free / 2**30:.1f} GB free of a {self.budget / 2**30:.1f} GB budget; the decoder needs about "
            f"{need / 2**30:.1f} GB" + ("; while each chunk decodes, the KV cache" + (" and the model wait" if self.park_model
                                       else " waits") + " in system memory" if self.park_kv else ""))
        log(f"avatar box {bw}x{bh} at ({left}, {top}), generated at {gw}x{gh}")

    # -- generation ---------------------------------------------------------
    def _park(self, out: bool):
        """Move the KV cache (and, when memory is short, the model's weights) to pinned system
        memory while a chunk decodes, or back to the GPU. The weights never change, so their
        system memory copy is made once and they are only dropped from the GPU."""
        kv, n = self.kv, len(self.kv.k)
        if out:
            for i, t in enumerate(kv_tensors(kv)):
                self.kv_host[i].copy_(t, non_blocking=True)
            torch.cuda.synchronize()
            if self.kv8:
                for x in kv.k + kv.v:
                    x.q = x.s = None
            else:
                kv.k = [None] * n
                kv.v = [None] * n
            if self.park_model:
                for p, h in zip(self._weights(), self.model_host):
                    p.data = h
        else:
            if self.park_model:
                for p, h in zip(self._weights(), self.model_host):
                    p.data = h.to(self.dev, non_blocking=True)
            gpu = [h.to(self.dev, non_blocking=True) for h in self.kv_host]
            if self.kv8:
                for x, q, sc in zip(kv.k + kv.v, gpu[0::2], gpu[1::2]):
                    x.q, x.s = q, sc
            else:
                kv.k, kv.v = gpu[:n], gpu[n:]
            torch.cuda.synchronize()

    def _decode_light(self, latents, first: bool) -> torch.Tensor:
        """The same with TAEHV, streamed: it keeps its own memory of the previous frames between
        chunks, as the full decoder keeps its causal cache."""
        from taehv import StreamingTAEHV
        if first or self.tae_stream is None:
            self.tae_stream = StreamingTAEHV(self.tae)
        z = latents
        if TAE_SPACE == "vae":
            mean, inv_std = self.vae.scale
            z = latents / inv_std.view(-1, 1, 1, 1).to(latents.dtype) + mean.view(-1, 1, 1, 1).to(latents.dtype)
        frames = []
        f = self.tae_stream.decode(z.permute(1, 0, 2, 3)[None].to(torch.float16))       # N T C H W
        while f is not None:
            frames.append(f)
            f = self.tae_stream.decode()
        return torch.cat(frames, 1)[0].permute(1, 0, 2, 3).float().mul_(2).sub_(1)      # 3 T H W in [-1, 1]

    def _weights(self):
        """Everything the model keeps on the GPU: parameters, and the 8-bit layers' buffers."""
        return [*self.model.parameters(), *self.model.buffers()]

    def _decode(self, latents, first: bool) -> torch.Tensor:
        """One chunk of latents [C, F, h, w] -> video [3, frames, H, W], continuing the causal VAE."""
        from aura.wan.vae2_2 import unpatchify
        if self.tae is not None:
            return self._decode_light(latents, first)
        vae = self.vae.model
        mean, inv_std = self.vae.scale
        with torch.autocast("cuda", dtype=self.cfg.vae_dtype):
            z = vae.conv2(latents[None] / inv_std.view(1, -1, 1, 1, 1) + mean.view(1, -1, 1, 1, 1))
            t, group = z.shape[2], self.decode_group
            edges = [0, *range(1, t, group), t] if first else [*range(0, t, group), t]
            out = []
            for start, end in zip(edges, edges[1:]):
                vae._conv_idx = [0]
                kw = {"first_chunk": True} if self.v22 and first and start == 0 else {}
                out.append(vae.decoder(z[:, :, start:end], feat_cache=vae._feat_map, feat_idx=vae._conv_idx, **kw))
                # The decoder caches the last frames at each causal convolution, partly in float32. They
                # only ever feed bfloat16 convolutions (autocast), so keeping them as bfloat16 is exact
                # and saves about 1.5 GB at 576 px.
                fm = vae._feat_map
                for k, c in enumerate(fm):
                    if torch.is_tensor(c) and c.dtype == torch.float32:
                        fm[k] = c.to(self.cfg.vae_dtype)
            video = torch.cat(out, dim=2).float().clamp_(-1, 1)
        return unpatchify(video, patch_size=2)[0] if self.v22 else video[0]

    @torch.no_grad()
    def _pick_steps(self, chunks_left: int, deadline) -> tuple:
        """The schedule for the next chunk: the most steps (up to the configured number) with which
        the chunks left are done by the deadline, at the measured speed; the fewest allowed if none."""
        if deadline is None or self.t_step <= 0 or self.min_steps >= len(self.steps):
            return self.steps
        left = deadline - time.time()
        for n in range(len(self.steps), self.min_steps, -1):
            if chunks_left * (n * self.t_step + self.t_fixed) <= left:
                return self.schedules[n]
        return self.schedules[self.min_steps]

    def _generate(self, wav: np.ndarray, n_frames: int, emit, seed=42, deadline=None) -> float:
        """Generate n_frames of video for the speech `wav` (at the audio
        encoder's rate), chunk by chunk from the avatar picture; each chunk's
        frames go to emit((n, h, w, 3) uint8). Returns the generation time.
        deadline (time.time()): see _pick_steps."""
        cfg = self.cfg
        fpc = cfg.vae_stride[0] * cfg.frames_per_block            # 16 frames per chunk (13 for the first)
        chunks = max(1, math.ceil((n_frames + 3) / fpc))         # n chunks make 16n - 3 frames
        feat = self.audio(wav.astype(np.float32)).to(self.dev)
        features = video_rate(feat, cfg.fps, chunks * fpc).to(torch.bfloat16)
        self.kv.block_idx = 0
        self.vae.model.clear_cache()
        lat_h, lat_w = self.lat
        left, t_gen = n_frames, 0.0
        # Attention is about two thirds of the model's time. PyTorch's Windows builds lack its
        # FlashAttention kernel and fall back to "memory-efficient" attention; cuDNN's is about 1.6x
        # faster at these sizes, with the same accuracy (measured). torch.compile bakes in the kernel
        # chosen while it compiles, so this applies to the compiled blocks too.
        from torch.nn.attention import SDPBackend, sdpa_kernel
        backends = [SDPBackend.CUDNN_ATTENTION, SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION,
                    SDPBackend.MATH]
        with torch.autocast("cuda", dtype=torch.bfloat16), sdpa_kernel(backends, set_priority=True):
            for r in range(chunks):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                g = torch.Generator(self.dev).manual_seed(seed + r)
                x = torch.randn((cfg.in_dim, cfg.frames_per_block, lat_h, lat_w), dtype=torch.bfloat16,
                                device=self.dev, generator=g)
                audio_tokens = self.model.encode_audio(features[..., r * fpc:(r + 1) * fpc])
                steps = self._pick_steps(chunks - r, deadline)
                self.used.append(len(steps))
                for i, t in enumerate(steps):
                    ts = torch.full((1,), t, dtype=torch.long, device=self.dev)
                    v = self.model(x, ts, self.context, self.ref_latent, audio_tokens, self.kv)
                    x0 = (x.double() - self.schedule.sigma(t) * v.double()).float()
                    if i + 1 < len(steps):
                        s = self.schedule.sigma(steps[i + 1])
                        x = (1 - s) * x0 + s * torch.randn(x0.shape, dtype=x0.dtype, device=self.dev, generator=g)
                self.kv.advance()
                del x, v, audio_tokens
                torch.cuda.synchronize()
                t1 = time.perf_counter()
                if self.park_kv:      # not enough GPU memory for the decoder next to the KV cache
                    self._park(True)
                try:
                    video = self._decode(x0, first=r == 0)
                except BaseException:
                    self.vae.model.clear_cache()     # make room to bring everything back
                    torch.cuda.empty_cache()
                    raise
                finally:
                    if self.park_kv:
                        self._park(False)
                torch.cuda.synchronize()
                t2 = time.perf_counter()
                video = video[:, :left]
                frames = self.place.compose(video)
                torch.cuda.synchronize()
                t3 = time.perf_counter()
                t_gen += t3 - t0
                if r > 0:       # (the first chunk is shorter, and may include compiling)
                    a = 0.5 if self.t_step else 1.0
                    self.t_step += a * ((t1 - t0) / len(steps) - self.t_step)
                    self.t_fixed += a * (t3 - t1 - self.t_fixed)
                if self.verbose:
                    log(f"chunk {r + 1}/{chunks}: {len(steps)} steps, model {t1 - t0:.2f}s, decoder {t2 - t1:.2f}s, "
                        f"placing {t3 - t2:.2f}s; GPU {torch.cuda.max_memory_allocated() / 2**30:.1f} GB peak, "
                        f"{torch.cuda.memory_reserved() / 2**30:.1f} GB reserved")
                left -= len(frames)
                emit(frames)
                if left <= 0:
                    break
        self.vae.model.clear_cache()
        return t_gen

    def _load_audio(self, path):
        wav, _ = librosa.load(path, sr=self.audio.rate)
        return wav.astype(np.float32)

    def render(self, audio_path, image_path, out_path, mux_audio=True, face=None, area=None, deadline_s=None):
        deadline = time.time() + deadline_s if deadline_s is not None else None
        wav = self._load_audio(audio_path)
        n = max(1, int(np.ceil(len(wav) / self.audio.rate * self.fps)))
        with self.lock:
            t0 = time.time()
            self._use_image(image_path, face, area)
            w = Writer(out_path, self.place.w, self.place.h, self.cfg.fps, audio_path if mux_audio else None)
            last = []

            def emit(frames):
                w.write(frames)
                last[:] = [frames[-1]]
            self.used = []
            try:
                t_gen = self._generate(wav, n, emit, deadline=deadline)
                while w.frames < n:          # (a safety net: the chunks cover the clip) hold the last frame
                    w.write(last[0][None])
            finally:
                w.close()
            dt = time.time() - t0
            fps = w.frames / t_gen if t_gen > 0 else 0.0
            if w.frames > 30:
                self.speed = fps if self.speed == 0 else 0.7 * self.speed + 0.3 * fps
            if deadline is not None and min(self.used, default=4) < len(self.steps):
                fewer = [u for u in self.used if u < len(self.steps)]
                log(f"a clip would have been late: {len(fewer)} of {len(self.used)} chunks made with fewer steps "
                    f"({', '.join(map(str, fewer))} instead of {len(self.steps)})")
            return {"ok": True, "frames": w.frames, "seconds": round(dt, 2), "fps": round(fps, 1),
                    "steps": round(sum(self.used) / max(1, len(self.used)), 2)}

    def idle(self, image_path, out_path, seconds=8.0, face=None, area=None):
        """A calm, closed-mouth loop: half the length is generated from
        silence, then played back reversed, so the loop has no seam."""
        half = max(8, int(seconds * self.fps / 2))
        with self.lock:
            t0 = time.time()
            self._use_image(image_path, face, area)
            keep = []
            silence = np.zeros(int((half / self.fps + 0.5) * self.audio.rate), dtype=np.float32)
            self._generate(silence, half, keep.append)
            fwd = np.concatenate(keep)[:half]
            loop = np.concatenate([fwd, fwd[-2:0:-1]])
            w = Writer(out_path, self.place.w, self.place.h, self.cfg.fps, None, crf=16)
            try:
                w.write(loop)
            finally:
                w.close()
            return {"ok": True, "frames": w.frames, "seconds": round(time.time() - t0, 2)}

    def prepare(self, image_path, face=None, area=None):
        """Load the avatar and run a short clip, so a first start compiles
        everything before the first real reply."""
        with self.lock:
            self._use_image(image_path, face, area)
            self._generate(np.zeros(self.audio.rate * 2, dtype=np.float32), int(2 * self.fps), lambda f: None)


# ---------------------------------------------------------------------------

app = FastAPI()
STATE = {"aura": None, "error": None, "loading": True, "full_frame": True, "buckets": None}


class RenderReq(BaseModel):
    audio_path: str
    image_path: str
    out_path: str
    mux_audio: bool = True
    continue_motion: bool = False     # accepted for FlashHead compatibility; every clip starts from the picture
    face: list[int] | None = None
    area: list[int] | None = None
    deadline_s: float | None = None   # seconds until the clips before this one finish playing


class IdleReq(BaseModel):
    image_path: str
    out_path: str
    seconds: float = 8.0
    face: list[int] | None = None
    area: list[int] | None = None


class PrepareReq(BaseModel):
    image_path: str
    face: list[int] | None = None
    area: list[int] | None = None


class PrefetchReq(BaseModel):
    audio_path: str


def _need() -> Aura:
    a = STATE["aura"]
    if a is None:
        raise HTTPException(503, STATE["error"] or "loading")
    return a


@app.get("/health")
def health():
    a = STATE["aura"]
    return {"ok": a is not None, "loading": STATE["loading"], "error": STATE["error"],
            "decoder": a.decoder if a else None, "fps": round(a.speed, 1) if a else 0.0,
            "realtime_fps": a.fps if a else None,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}


def _files(*paths):
    for p in paths:
        if not os.path.isfile(p):
            raise HTTPException(400, f"file not found: {p}")


@app.post("/render")
def render(req: RenderReq):
    a = _need()
    _files(req.audio_path, req.image_path)
    try:
        return a.render(req.audio_path, req.image_path, req.out_path, req.mux_audio, req.face, req.area,
                        req.deadline_s)
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(500, f"{type(e).__name__}: {e}")


@app.post("/prefetch")
def prefetch(req: PrefetchReq):
    return {"ok": False}


@app.post("/idle")
def idle(req: IdleReq):
    a = _need()
    _files(req.image_path)
    try:
        return a.idle(req.image_path, req.out_path, req.seconds, req.face, req.area)
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(500, f"{type(e).__name__}: {e}")


@app.post("/face")
def face(req: PrepareReq):
    """Where the face is, and the area of the picture the videos change
    (None when the videos are only the animated box)."""
    _files(req.image_path)
    img = ImageOps.exif_transpose(Image.open(req.image_path)).convert("RGB")
    f = req.face or find_face(img)
    (left, top, bw, bh), _ = pick_box(img, STATE["buckets"], f, req.area)
    full = STATE["full_frame"]
    return {"face": list(f) if f else None, "full_frame": full, "square": [left, top, bw, bh],
            "region": (list(_clip_area(img, req.area) or ()) or [left, top, bw, bh]) if full else None}


@app.post("/prepare")
def prepare(req: PrepareReq):
    a = _need()
    try:
        a.prepare(req.image_path, req.face, req.area)
        return {"ok": True}
    except Exception as e:
        raise HTTPException(500, f"{type(e).__name__}: {e}")


def _check_installed(size):
    _, ckpt, vae, audio = MODELS[size]
    need = [os.path.join(SRC, "aura", "model.py"), os.path.join(CK, ckpt), os.path.join(CK, vae), PROMPT,
            MIMI_FILE if audio == "mimi" else os.path.join(W2V_DIR, "model.safetensors")]
    for p in need:
        if not os.path.exists(p):
            raise RuntimeError(f"AURA-{size.upper()} is not fully installed ({os.path.relpath(p, HERE)} is missing). "
                               "Install it from Settings > Status.")


def _make(args) -> Aura:
    return Aura(args.model, not args.no_compile, args.audio_cpu, not args.crop_only, args.steps, args.int8, args.kv8,
                args.light_decoder, args.sage, args.int8_math, args.min_steps, not args.no_rotate)


def _load(args):
    STATE["full_frame"] = not args.crop_only
    try:
        _check_installed(args.model)
        if not torch.cuda.is_available():
            raise RuntimeError("No CUDA GPU visible to PyTorch. AURA needs an NVIDIA GPU and driver.")
        a = _make(args)
        if args.warmup and os.path.isfile(args.warmup):
            t0 = time.time()
            log("warming up" + (" (the first start compiles the model for your GPU: a few minutes)"
                                if a.compiled else ""))
            a.prepare(args.warmup)
            log(f"warm-up done in {time.time() - t0:.1f}s")
        STATE["aura"] = a
    except Exception as e:
        traceback.print_exc()
        STATE["error"] = f"{type(e).__name__}: {e}"
    finally:
        STATE["loading"] = False


def _selftest(args):
    if not torch.cuda.is_available():
        log("selftest FAILED: no CUDA GPU visible to PyTorch (NVIDIA driver missing or too old?)")
        sys.exit(2)
    _check_installed(args.model)
    a = _make(args)
    img = Image.new("RGB", (640, 800), (200, 190, 180))
    image = os.path.join(tempfile.gettempdir(), "vidcomp_aura_selftest.png")
    img.save(image)
    wav = os.path.join(tempfile.gettempdir(), "vidcomp_aura_selftest.wav")
    import soundfile as sf
    t = np.arange(16000 * 3) / 16000
    sf.write(wav, (0.1 * np.sin(2 * np.pi * 220 * t) * (np.sin(2 * np.pi * 3 * t) > 0)).astype(np.float32), 16000)
    out = os.path.join(tempfile.gettempdir(), "vidcomp_aura_selftest.mp4")
    log("rendering a test clip" + (" (the first time compiles the model for your GPU: a few minutes)"
                                   if a.compiled else ""))
    a.render(wav, image, out)
    r = a.render(wav, image, out)
    ok = os.path.isfile(out) and os.path.getsize(out) > 0
    log(f"SELFTEST {'OK' if ok else 'FAILED'}: speed={r['fps']} frames/s (real time is {a.fps:g}) "
        f"on {torch.cuda.get_device_name(0)}")
    sys.exit(0 if ok else 1)


def main():
    from aura.configs import CONFIGS
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8904)
    ap.add_argument("--model", default="1.3b", choices=list(MODELS))
    ap.add_argument("--warmup", default="", help="avatar image to warm up with")
    ap.add_argument("--no-compile", action="store_true", help="skip torch.compile: starts faster, runs slower")
    ap.add_argument("--steps", type=int, default=4, choices=[2, 3, 4], help="denoising steps per chunk (fewer = faster)")
    ap.add_argument("--audio-cpu", action="store_true", help="run the audio encoder on the CPU (GPU memory saver)")
    ap.add_argument("--int8", action="store_true",
                    help="keep the model's big layers as 8-bit integers: about half the model's GPU memory")
    ap.add_argument("--min-steps", type=int, default=None, choices=[2, 3, 4],
                    help="adaptive steps: the fewest steps a chunk may use when its clip would be late")
    ap.add_argument("--no-rotate", action="store_true",
                    help="with --int8-math: skip the rotation (about 5%% faster, a little less accurate)")
    ap.add_argument("--int8-math", action="store_true",
                    help="with --int8, multiply in 8 bits too (rotated inputs): faster on RTX 30/40 cards")
    ap.add_argument("--kv8", action="store_true", help="keep the KV cache as 8-bit integers: half its GPU memory")
    ap.add_argument("--sage", action="store_true", help="SageAttention: faster attention (int8 queries and keys)")
    ap.add_argument("--light-decoder", action="store_true",
                    help="decode the video with TAEHV: about 0.7 GB of working memory instead of about 6 GB")
    ap.add_argument("--crop-only", action="store_true",
                    help="output only the animated box instead of the whole picture")
    ap.add_argument("--selftest", action="store_true", help="load, render one clip, exit")
    args = ap.parse_args()
    STATE["buckets"] = CONFIGS[MODELS[args.model][0]].buckets
    if args.audio_cpu:
        log("GPU memory saver: audio analysis runs on the processor")
    if args.selftest:
        _selftest(args)
    threading.Thread(target=_load, args=(args,), daemon=True).start()
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
