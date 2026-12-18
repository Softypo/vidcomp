"""OmniVoice TTS server (runs in engines/omnivoice/.venv, spawned on demand by
the main app). Loads the model once and serves speech over HTTP on 127.0.0.1.

  GET  /health     {"ok": true, "model": ...}
  POST /generate   JSON {text, ref_audio?, ref_text?, instruct?, num_step?,
                         guidance_scale?, speed?, seed?}  -> WAV (24 kHz)

Voice clone: pass ref_audio (path to a short WAV) and its transcript.
Voice design: pass instruct, comma separated attributes such as
"female, young adult, low pitch, british accent".
"""
import argparse
import io
import json
import os
import tempfile
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Lock

# transformers would otherwise fetch "hub kernels" that need Triton, which has
# no Windows build. The plain PyTorch layers are used instead.
os.environ.setdefault("USE_HUB_KERNELS", "NO")

import numpy as np
import soundfile as sf
import torch

ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int, default=8139)
ap.add_argument("--model", default=os.environ.get("OMNIVOICE_MODEL", "k2-fsa/OmniVoice"))
ap.add_argument("--dtype", default="float16", choices=["float16", "bfloat16", "float32"])
ap.add_argument("--num-step", type=int, default=32)
args = ap.parse_args()

from omnivoice import OmniVoice  # noqa: E402

SR = 24000
REF_TRIM_SEC = 10.0
DTYPES = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}

print(f"[omnivoice] loading {args.model} ({args.dtype})...", flush=True)
t0 = time.time()
model = OmniVoice.from_pretrained(args.model, device_map="cuda:0", dtype=DTYPES[args.dtype])
print(f"[omnivoice] model loaded in {time.time() - t0:.1f}s", flush=True)
LOCK = Lock()
_ref_cache = {}


def trimmed_ref(path):
    """Mono copy of the reference, trimmed to ~10 s (cached per file)."""
    key = (path, os.path.getmtime(path))
    if key not in _ref_cache:
        audio, sr = sf.read(path, dtype="float32", always_2d=True)
        audio = audio.mean(axis=1)[: int(REF_TRIM_SEC * sr)]
        fd, tmp = tempfile.mkstemp(suffix=".wav")
        os.close(fd)
        sf.write(tmp, audio, sr)
        _ref_cache[key] = tmp
    return _ref_cache[key]


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _json(self, obj, code=200):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            self._json({"ok": True, "model": args.model})
        else:
            self._json({"error": "not found"}, 404)

    def do_POST(self):
        if self.path != "/generate":
            return self._json({"error": "not found"}, 404)
        try:
            req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
        except Exception as e:
            return self._json({"error": f"bad request: {e}"}, 400)
        text = (req.get("text") or "").strip()
        if not text:
            return self._json({"error": "text required"}, 400)
        gen = {"text": text}
        ref_audio = req.get("ref_audio") or ""
        instruct = (req.get("instruct") or "").strip()
        if ref_audio:
            if not os.path.isfile(ref_audio):
                return self._json({"error": f"reference audio not found: {ref_audio}"}, 400)
            gen["ref_audio"] = trimmed_ref(ref_audio)
            if req.get("ref_text"):
                gen["ref_text"] = req["ref_text"]
        elif instruct:
            gen["instruct"] = instruct
        if req.get("speed"):
            gen["speed"] = float(req["speed"])
        kw = {"num_step": int(req.get("num_step") or args.num_step)}
        if req.get("guidance_scale") is not None:
            kw["guidance_scale"] = float(req["guidance_scale"])
        if req.get("seed") is not None:
            torch.manual_seed(int(req["seed"]))
            np.random.seed(int(req["seed"]))
        t = time.time()
        try:
            with LOCK:
                audio = model.generate(**gen, **kw)
        except Exception as e:
            msg = str(e)
            if "Unsupported instruct" in msg:
                msg = ("OmniVoice expects comma separated voice attributes, for example "
                       "'female, young adult, low pitch', not free text. " + msg)
            return self._json({"error": msg}, 400)
        buf = io.BytesIO()
        sf.write(buf, np.asarray(audio[0], dtype=np.float32), SR, format="WAV", subtype="PCM_16")
        body = buf.getvalue()
        self.send_response(200)
        self.send_header("Content-Type", "audio/wav")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Gen-Time", f"{time.time() - t:.2f}")
        self.end_headers()
        self.wfile.write(body)


if __name__ == "__main__":
    srv = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"[omnivoice] listening on 127.0.0.1:{args.port}", flush=True)
    srv.serve_forever()
