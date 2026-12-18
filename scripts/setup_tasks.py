"""Install-time tasks, run by install.ps1 with the app's Python.

    python scripts/setup_tasks.py ditto-src       download the DITTO source (pinned commit)
    python scripts/setup_tasks.py models          download DITTO, Whisper and Kokoro models
    python scripts/setup_tasks.py omnivoice-model download the OmniVoice model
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


def ditto_src():
    src = os.path.join(DITTO_DIR, "src")
    marker = os.path.join(src, ".commit")
    if os.path.isfile(marker) and open(marker).read().strip() == DITTO_COMMIT:
        say("DITTO source already present")
        return
    import httpx
    url = f"https://codeload.github.com/{DITTO_REPO}/zip/{DITTO_COMMIT}"
    say(f"downloading DITTO source ({DITTO_COMMIT[:8]})")

    def get():
        r = httpx.get(url, timeout=120, follow_redirects=True)
        r.raise_for_status()
        return r.content

    data = retry(get, "DITTO source download")
    tmp = src + ".new"
    shutil.rmtree(tmp, ignore_errors=True)
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        top = z.namelist()[0].split("/")[0] + "/"
        for m in z.infolist():
            if m.is_dir() or not m.filename.startswith(top):
                continue
            rel = m.filename[len(top):]
            dst = os.path.join(tmp, *rel.split("/"))
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            with z.open(m) as fi, open(dst, "wb") as fo:
                shutil.copyfileobj(fi, fo)
    shutil.rmtree(src, ignore_errors=True)
    os.replace(tmp, src)
    with open(marker, "w") as f:
        f.write(DITTO_COMMIT)
    say("DITTO source ready")


def models():
    from huggingface_hub import hf_hub_download, snapshot_download

    ck = os.path.join(DITTO_DIR, "checkpoints")
    missing = [f for f in DITTO_FILES if not os.path.isfile(os.path.join(ck, *f.split("/")))]
    if missing:
        say(f"downloading the avatar models ({len(missing)} files, about 2.2 GB)")
        for f in missing:
            retry(lambda f=f: hf_hub_download(DITTO_HF, f, local_dir=ck), f"download {f}")
    else:
        say("avatar models already present")

    say("speech recognition model (Whisper large-v3-turbo, 1.6 GB; skipped if already downloaded)")
    from faster_whisper.utils import download_model
    retry(lambda: download_model("large-v3-turbo"), "Whisper download")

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
