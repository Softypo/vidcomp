"""Install-time tasks, run by install.ps1 with the app's Python.

    python scripts/setup_tasks.py ditto-src       download the DITTO source (pinned commit)
    python scripts/setup_tasks.py models          download DITTO, Whisper and Kokoro models
    python scripts/setup_tasks.py omnivoice-model download the OmniVoice model
    python scripts/setup_tasks.py flashhead-src   download the SoulX-FlashHead source (pinned commit)
    python scripts/setup_tasks.py flashhead-models download FlashHead Lite + wav2vec2 (about 8 GB)
    python scripts/setup_tasks.py aura-src        download the Kyutai AURA source (pinned commit)
    python scripts/setup_tasks.py aura-models [5b] download AURA-1.3B (about 7 GB), or AURA-5B (about 27 GB)
    python scripts/setup_tasks.py aura-taehv      download TAEHV, AURA's light video decoder (45 MB, MIT license)
    python scripts/setup_tasks.py motion-model    download LTX-Video 2B distilled for AI body movement (6 GB)
    python scripts/setup_tasks.py password        create the admin password if none is set
    python scripts/setup_tasks.py set KEY VALUE   set a config value, e.g. avatar.decoder pytorch
    python scripts/setup_tasks.py icon            build web/icon.ico for the shortcut
"""
from __future__ import annotations

import io
import os
import secrets
import shutil
import sys
import time
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import vidcomp  # noqa: E402,F401  (Windows certificate store for HTTPS)
from vidcomp import paths  # noqa: E402  (keeps model downloads inside the install folder)

DITTO_REPO = "antgroup/ditto-talkinghead"
DITTO_COMMIT = "c3e47eee2e626500017a0556b470d6d4182f85e8"
DITTO_DIR = os.path.join(ROOT, "engines", "ditto")
DITTO_HF = "digital-avatar/ditto-talkinghead"
DITTO_FILES = [
    "ditto_cfg/v0.4_hubert_cfg_pytorch.pkl",
    "ditto_pytorch/aux_models/2d106det.onnx",
    "ditto_pytorch/aux_models/det_10g.onnx",
    "ditto_pytorch/aux_models/face_landmarker.task",
    "ditto_pytorch/aux_models/hubert_streaming_fix_kv.onnx",
    "ditto_pytorch/aux_models/landmark203.onnx",
    "ditto_pytorch/models/appearance_extractor.pth",
    "ditto_pytorch/models/decoder.pth",
    "ditto_pytorch/models/lmdm_v0.4_hubert.pth",
    "ditto_pytorch/models/motion_extractor.pth",
    "ditto_pytorch/models/stitch_network.pth",
    "ditto_pytorch/models/warp_network.pth",
]

FLASH_REPO = "Soul-AILab/SoulX-FlashHead"
FLASH_COMMIT = "8ca0f753181ec972eb6eff8455638f0878a74317"
FLASH_DIR = os.path.join(ROOT, "engines", "flashhead")
FLASH_HF = "Soul-AILab/SoulX-FlashHead-1_3B"
WAV2VEC_HF = "facebook/wav2vec2-base-960h"
# optional AI upscaling of FlashHead's 512 px face (Real-ESRGAN compact model, BSD-3, 4.9 MB)
UPSCALER_URL = "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-x4v3.pth"
UPSCALER_SHA256 = "8dc7edb9ac80ccdc30c3a5dca6616509367f05fbc184ad95b731f05bece96292"


AURA_REPO = "kyutai-labs/aura"
AURA_COMMIT = "24a31707662ec24e10be6f4f60a8ef9250dc8eed"
AURA_DIR = os.path.join(ROOT, "engines", "aura")
# per model: (repo, checkpoint, Wan repo of its VAE, VAE file, audio encoder)
AURA_MODELS = {
    "1.3b": ("kyutai/AURA-1.3B", "stage2_dmd/step-6500_ema_merged.safetensors",
             "Wan-AI/Wan2.1-T2V-1.3B", "Wan2.1_VAE.pth", "mimi"),
    "5b": ("kyutai/AURA-5B", "stage2_dmd/step-5000_merged.safetensors",
           "Wan-AI/Wan2.2-TI2V-5B", "Wan2.2_VAE.pth", "wav2vec2"),
}


def say(msg):
    print(f"  {msg}", flush=True)


def retry(fn, what, attempts=4):
    for i in range(attempts):
        try:
            return fn()
        except KeyboardInterrupt:
            raise
        except Exception as e:
            if i == attempts - 1:
                raise RuntimeError(f"{what} failed: {e}") from e
            wait = 5 * (i + 1)
            say(f"{what}: {type(e).__name__}: {e}; retrying in {wait}s")
            time.sleep(wait)


# ---------------------------------------------------------------------------


def _github_src(repo, commit, dest, label, skip=()):
    """Download a GitHub repository at a pinned commit into dest (replacing it)."""
    marker = os.path.join(dest, ".commit")
    if os.path.isfile(marker) and open(marker).read().strip() == commit:
        say(f"{label} source already present")
        return
    import httpx
    url = f"https://codeload.github.com/{repo}/zip/{commit}"
    say(f"downloading {label} source ({commit[:8]})")

    def get():
        r = httpx.get(url, timeout=120, follow_redirects=True)
        r.raise_for_status()
        return r.content

    data = retry(get, f"{label} source download")
    tmp = dest + ".new"
    shutil.rmtree(tmp, ignore_errors=True)
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        top = z.namelist()[0].split("/")[0] + "/"
        for m in z.infolist():
            if m.is_dir() or not m.filename.startswith(top):
                continue
            rel = m.filename[len(top):]
            if rel.startswith(tuple(skip)):
                continue
            dst = os.path.join(tmp, *rel.split("/"))
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            with z.open(m) as fi, open(dst, "wb") as fo:
                shutil.copyfileobj(fi, fo)
    shutil.rmtree(dest, ignore_errors=True)
    os.replace(tmp, dest)
    with open(marker, "w") as f:
        f.write(commit)
    say(f"{label} source ready")


def ditto_src():
    _github_src(DITTO_REPO, DITTO_COMMIT, os.path.join(DITTO_DIR, "src"), "DITTO")


def flashhead_src():
    # assets/ holds the paper PDF and logos; examples/ is kept for the self-test
    _github_src(FLASH_REPO, FLASH_COMMIT, os.path.join(FLASH_DIR, "src"), "FlashHead", skip=("assets/",))


def aura_src():
    _github_src(AURA_REPO, AURA_COMMIT, os.path.join(AURA_DIR, "src"), "AURA")


# TAEHV (madebyollin/taehv, MIT): tiny decoders for the Wan 2.1 / 2.2 latents, pinned and checked
TAEHV_URL = "https://raw.githubusercontent.com/madebyollin/taehv/9055eee0391548d1787938d040a161cbe396bf98/"
TAEHV_FILES = {
    "taehv.py": "99545f093b36c16297ad182ce18a5dce2ebc98bb611f5e8dfa2dce431ba39ce2",
    "taew2_1.pth": "d26151e76cdc2c9424bef988de874b33d9a53f30ef3060cd556c429c469c797e",
    "taew2_2.pth": "d053e216ca50e2bb837bbcd79b85f0366bea00e5938025572382a773b74c559a",
    "LICENSE": "532f9e394518ffddecd294a517d5b41d79d3d3866c3fb95a6cb0e8bcc02370bf",
}


def aura_taehv():
    import hashlib
    import httpx
    dest = os.path.join(AURA_DIR, "taehv")
    os.makedirs(dest, exist_ok=True)
    for name, sha in TAEHV_FILES.items():
        path = os.path.join(dest, name)
        if os.path.isfile(path) and hashlib.sha256(open(path, "rb").read()).hexdigest() == sha:
            continue
        say(f"downloading TAEHV {name}")

        def get(name=name, sha=sha):
            r = httpx.get(TAEHV_URL + name, timeout=120, follow_redirects=True)
            r.raise_for_status()
            if hashlib.sha256(r.content).hexdigest() != sha:
                raise RuntimeError(f"the TAEHV download {name} is corrupted (checksum mismatch)")
            return r.content

        data = retry(get, f"TAEHV {name} download")
        with open(path + ".tmp", "wb") as f:
            f.write(data)
        os.replace(path + ".tmp", path)
    say("TAEHV ready")


def _aura_convert(src, dst):
    """The checkpoint ships as float32. The transformer's attention and feed-forward
    weights only ever run in bfloat16 (inside autocast), so they are stored as
    bfloat16: half the size and load time, the same output. The rest stays float32.
    Written as a stream, one tensor at a time, so it needs little memory (AURA-5B
    would otherwise hold 12 GB)."""
    import json
    import re
    import struct
    import torch
    from safetensors import safe_open
    big = re.compile(r"^(blocks\.\d+\.(self_attn|cross_attn)\.[qkvo]|blocks\.\d+\.ffn\.[02]"
                     r"|audio_injector\.injector\.\d+\.[qkvo]|text_embedding\.[02])\.(weight|bias)$")
    sizes = {"F64": 8, "F32": 4, "BF16": 2, "F16": 2, "I64": 8, "I32": 4, "I16": 2, "I8": 1, "U8": 1, "BOOL": 1}
    names = {torch.float32: "F32", torch.bfloat16: "BF16", torch.float16: "F16", torch.int64: "I64",
             torch.int32: "I32", torch.uint8: "U8", torch.bool: "BOOL"}
    with safe_open(src, "pt") as f:
        keys = [k for k in f.keys() if not k.startswith("frame_packer.")]   # unused when streaming
        plan, offset = [], 0
        for k in keys:
            sl = f.get_slice(k)
            dt = sl.get_dtype()
            out = torch.bfloat16 if big.match(k) and dt == "F32" else None
            shape = sl.get_shape()
            size = 2 if out is torch.bfloat16 else sizes[dt]
            for d in shape:
                size *= d
            plan.append((k, out, shape, offset, offset + size, sl.get_dtype()))
            offset += size
        header = {k: {"dtype": names[o] if o is not None else dt, "shape": list(sh), "data_offsets": [b0, b1]}
                  for k, o, sh, b0, b1, dt in plan}
        header["__metadata__"] = {"format": "pt"}
        hb = json.dumps(header, separators=(",", ":")).encode()
        hb += b" " * (-len(hb) % 8)
        with open(dst + ".tmp", "wb") as fo:
            fo.write(struct.pack("<Q", len(hb)))
            fo.write(hb)
            for k, o, _sh, b0, b1, _dt in plan:
                t = f.get_tensor(k)
                if o is not None:
                    t = t.to(o)
                data = t.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes() if t.numel() else b""
                assert len(data) == b1 - b0, k
                fo.write(data)
    os.replace(dst + ".tmp", dst)


def aura_models(size="1.3b"):
    """AURA's transformer (converted, see _aura_convert), the Wan VAE, and the
    audio encoder: Mimi for AURA-1.3B, wav2vec2 for AURA-5B."""
    from huggingface_hub import hf_hub_download, snapshot_download

    repo, ckpt, wan_repo, vae, audio = AURA_MODELS[size]
    ck = os.path.join(AURA_DIR, "checkpoints")
    os.makedirs(ck, exist_ok=True)
    dst = os.path.join(ck, f"aura-{size}.safetensors")
    if os.path.isfile(dst):
        say(f"AURA-{size.upper()} already present")
    else:
        dl = os.path.join(ck, "download")
        say(f"downloading AURA-{size.upper()} ({'about 23 GB' if size == '5b' else 'about 6.3 GB'})")
        src = retry(lambda: hf_hub_download(repo, ckpt, local_dir=dl), f"AURA-{size.upper()} download")
        say("converting the model (one-time)")
        _aura_convert(src, dst)
        shutil.rmtree(dl, ignore_errors=True)
    if os.path.isfile(os.path.join(ck, vae)):
        say("video VAE already present")
    else:
        say(f"downloading the video VAE ({'2.8 GB' if size == '5b' else '500 MB'})")
        retry(lambda: hf_hub_download(wan_repo, vae, local_dir=ck), "VAE download")
    if audio == "mimi":
        name = "tokenizer-e351c8d8-checkpoint125.safetensors"
        if os.path.isfile(os.path.join(ck, "mimi", name)):
            say("Mimi audio encoder already present")
        else:
            say("downloading the Mimi audio encoder (380 MB)")
            retry(lambda: hf_hub_download("kyutai/moshiko-pytorch-bf16", name, local_dir=os.path.join(ck, "mimi")),
                  "Mimi download")
    else:
        w2v = os.path.join(ck, "wav2vec2-large-xlsr-53-english")
        if os.path.isfile(os.path.join(w2v, "model.safetensors")):
            say("wav2vec2 already present")
        else:
            say("downloading wav2vec2 (1.3 GB)")
            retry(lambda: snapshot_download("jonatasgrosman/wav2vec2-large-xlsr-53-english", local_dir=w2v,
                                            allow_patterns=["config.json", "preprocessor_config.json", "vocab.json",
                                                            "special_tokens_map.json", "model.safetensors"]),
                  "wav2vec2 download")
    shutil.rmtree(os.path.join(ck, ".cache"), ignore_errors=True)   # download metadata
    shutil.rmtree(os.path.join(ck, "mimi", ".cache"), ignore_errors=True)
    shutil.rmtree(os.path.join(ck, "wav2vec2-large-xlsr-53-english", ".cache"), ignore_errors=True)
    say(f"AURA-{size.upper()} ready")


def models():
    from huggingface_hub import hf_hub_download, snapshot_download

    ck = os.path.join(DITTO_DIR, "checkpoints")
    missing = [f for f in DITTO_FILES if not os.path.isfile(os.path.join(ck, *f.split("/")))]
    if os.path.isfile(os.path.join(DITTO_DIR, "uninstalled.txt")):
        say("DITTO is uninstalled (Settings > Status): its models are skipped")
    elif missing:
        say(f"downloading the avatar models ({len(missing)} files, about 2.2 GB)")
        for f in missing:
            retry(lambda f=f: hf_hub_download(DITTO_HF, f, local_dir=ck), f"download {f}")
    else:
        say("avatar models already present")

    say("speech recognition model (Whisper large-v3-turbo, 1.6 GB; skipped if already downloaded)")
    from faster_whisper.utils import download_model
    retry(lambda: download_model("large-v3-turbo"), "Whisper download")

    say("face detection model (44 MB; skipped if already downloaded)")
    sys.path.insert(0, ROOT)
    from vidcomp import faces
    retry(faces.download, "face detection model download")

    say("Kokoro voice model (330 MB; skipped if already downloaded)")
    retry(lambda: snapshot_download("hexgrad/Kokoro-82M",
                                    allow_patterns=["config.json", "kokoro-v1_0.pth", "voices/a*.pt", "voices/b*.pt"]),
          "Kokoro download")
    say("models ready")


def omnivoice_model():
    from huggingface_hub import snapshot_download
    say("OmniVoice model (3 GB; skipped if already downloaded)")
    retry(lambda: snapshot_download("k2-fsa/OmniVoice"), "OmniVoice download")
    say("OmniVoice model ready")


MOTION_DIR = os.path.join(ROOT, "engines", "motion")
MOTION_HF = "Lightricks/LTX-Video"
MOTION_REV = "8984fa25007f376c1a299016d0957a37a2f797bb"
MOTION_FILE = "ltxv-2b-0.9.8-distilled.safetensors"
MOTION_SHA256 = "76aa8c4786af752fa6f951947129d5290c3c6c0b2fadcadea6b5e114ae2cad8f"


def motion_model():
    """LTX-Video 2B 0.9.8 distilled (6 GB) for AI body movement."""
    import hashlib
    from huggingface_hub import hf_hub_download
    ck = os.path.join(MOTION_DIR, "checkpoints")
    dst = os.path.join(ck, MOTION_FILE)
    if os.path.isfile(dst):
        say("AI movement model already present")
        return
    say("downloading the AI movement model (LTX-Video 2B distilled, about 6 GB)")
    dl = os.path.join(ck, "dl")
    p = retry(lambda: hf_hub_download(MOTION_HF, MOTION_FILE, revision=MOTION_REV, local_dir=dl), "AI movement model download")
    say("checking the download")
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    if h.hexdigest() != MOTION_SHA256:
        os.remove(p)
        raise RuntimeError("the AI movement model download is corrupted (checksum mismatch); try again")
    os.replace(p, dst)
    shutil.rmtree(dl, ignore_errors=True)
    say("AI movement model ready")


def flashhead_models():
    """FlashHead Lite (transformer + LTX video VAE) and the wav2vec2 audio encoder.
    The transformer ships as float32 (6.1 GB); it runs in bfloat16, so it is
    stored as bfloat16 (3 GB) to halve the load time at every start."""
    from huggingface_hub import snapshot_download

    ck = os.path.join(FLASH_DIR, "checkpoints")
    model_dir = os.path.join(ck, "SoulX-FlashHead-1_3B")
    done = os.path.join(model_dir, "Model_Lite", "bf16.ok")
    if os.path.isfile(done):
        say("FlashHead model already present")
    else:
        say("downloading FlashHead Lite (about 7.8 GB)")
        retry(lambda: snapshot_download(FLASH_HF, local_dir=model_dir,
                                        allow_patterns=["Model_Lite/*", "VAE_LTX/*", "README.md"]),
              "FlashHead download")
        say("converting the model to bfloat16 (one-time)")
        import torch
        from safetensors import safe_open
        from safetensors.torch import save_file
        f = os.path.join(model_dir, "Model_Lite", "diffusion_pytorch_model.safetensors")
        sd = {}
        with safe_open(f, "pt") as src:          # one tensor at a time: ~3 GB of memory, not 9
            for k in src.keys():
                v = src.get_tensor(k)
                sd[k] = v.to(torch.bfloat16) if v.is_floating_point() else v
        save_file(sd, f + ".tmp", metadata={"format": "pt"})
        del sd
        os.replace(f + ".tmp", f)
        shutil.rmtree(os.path.join(model_dir, ".cache"), ignore_errors=True)  # stale download metadata
        with open(done, "w") as fo:
            fo.write("bfloat16")
    w2v = os.path.join(ck, "wav2vec2-base-960h")
    if os.path.isfile(os.path.join(w2v, "model.safetensors")):
        say("wav2vec2 already present")
    else:
        say("downloading wav2vec2 (360 MB)")
        retry(lambda: snapshot_download(WAV2VEC_HF, local_dir=w2v,
                                        allow_patterns=["*.json", "*.txt", "model.safetensors"]),
              "wav2vec2 download")
        shutil.rmtree(os.path.join(w2v, ".cache"), ignore_errors=True)
    up = os.path.join(ck, "realesr-general-x4v3.pth")
    if os.path.isfile(up):
        say("upscaler already present")
    else:
        say("downloading the upscaler (5 MB)")
        import hashlib
        import httpx

        def get():
            r = httpx.get(UPSCALER_URL, timeout=120, follow_redirects=True)
            r.raise_for_status()
            if hashlib.sha256(r.content).hexdigest() != UPSCALER_SHA256:
                raise RuntimeError("the upscaler download is corrupted (checksum mismatch)")
            return r.content

        data = retry(get, "upscaler download")
        with open(up + ".tmp", "wb") as f:
            f.write(data)
        os.replace(up + ".tmp", up)
    say("FlashHead models ready")


def _alphabet_pw():
    abc = "abcdefghjkmnpqrstuvwxyz23456789"
    return "-".join("".join(secrets.choice(abc) for _ in range(4)) for _ in range(3))


def password():
    from vidcomp import config
    cfg = config.load()
    pw = (cfg.get("auth") or {}).get("password")
    if not pw:
        pw = _alphabet_pw()
        config.update(["auth", "password"], pw)
    print(f"PASSWORD={pw}")
    print(f"USERNAME={(cfg.get('auth') or {}).get('username', 'admin')}")
    print(f"PORT={(cfg.get('server') or {}).get('port', 8900)}")


def set_value(key, value):
    from vidcomp import config
    config.load()
    v = {"true": True, "false": False}.get(value.lower(), value)
    try:
        v = int(value)
    except ValueError:
        pass
    config.update(key.split("."), v)
    say(f"set {key} = {v}")


def icon():
    out = os.path.join(ROOT, "web", "icon.ico")
    if os.path.isfile(out):
        return
    from PIL import Image, ImageDraw
    n = 256
    img = Image.new("RGBA", (n, n), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle([0, 0, n - 1, n - 1], radius=56, fill=(91, 125, 255, 255))
    d.ellipse([84, 60, 172, 148], fill="white")
    d.chord([56, 156, 200, 312], 180, 360, fill="white")
    img.save(out, sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    try:
        if cmd == "ditto-src":
            ditto_src()
        elif cmd == "models":
            models()
        elif cmd == "omnivoice-model":
            omnivoice_model()
        elif cmd == "flashhead-src":
            flashhead_src()
        elif cmd == "flashhead-models":
            flashhead_models()
        elif cmd == "aura-src":
            aura_src()
        elif cmd == "aura-models":
            aura_models(sys.argv[2] if len(sys.argv) > 2 else "1.3b")
        elif cmd == "aura-taehv":
            aura_taehv()
        elif cmd == "motion-model":
            motion_model()
        elif cmd == "password":
            password()
        elif cmd == "set":
            set_value(sys.argv[2], sys.argv[3])
        elif cmd == "icon":
            icon()
        else:
            print(__doc__)
            sys.exit(2)
    except Exception as e:
        print(f"\nERROR: {e}", file=sys.stderr, flush=True)
        sys.exit(1)
