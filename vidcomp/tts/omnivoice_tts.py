"""OmniVoice: local GPU voice cloning and voice design. Runs as a separate
server in its own environment (engines/omnivoice), started on first use and
stopped again after a while without use to free GPU memory."""
from __future__ import annotations

import threading
import time

import httpx

from .. import audio, config, gpu, paths, voices
from ..procs import EngineProcess
from .base import Field, TTSEngine, TTSError


def _cfg():
    return config.section("tts", "engines", "omnivoice", default={}) or {}


PROC = EngineProcess(
    "omnivoice", "omnivoice_server.py",
    args_fn=lambda: ["--port", str(_cfg().get("port", 8139)), "--dtype", str(_cfg().get("dtype", "float16")),
                     "--num-step", str(_cfg().get("num_step", 32))],
    port_fn=lambda: int(_cfg().get("port", 8139)),
    start_timeout=1800,  # first start downloads the model
)


def _idle_reaper():
    while True:
        time.sleep(60)
        try:
            mins = float(_cfg().get("unload_after_minutes", 30) or 0)
            if gpu.saver():
                mins = min(mins, 2) if mins > 0 else 2   # leave GPU memory for the language model
            if mins > 0 and PROC.running() and time.time() - PROC.last_used > mins * 60:
                PROC.stop()
        except Exception:
            pass


threading.Thread(target=_idle_reaper, daemon=True).start()


class OmniVoiceTTS(TTSEngine):
    name = "omnivoice"
    label = "OmniVoice (local, cloning)"
    kind = "local"
    description = ("Local GPU voice cloning (from a 5-10 s recording) and voice design (from a description). "
                   "Create voices in the Voice lab. About 3 GB of GPU memory while loaded. "
                   "The model is licensed for non-commercial use only (CC BY-NC 4.0).")
    fields = [
        Field("voice", "Voice profile", "voice", "A clone or design from the Voices tab. Empty = random voice."),
        Field("num_step", "Quality steps", "int", "More steps = better quality, slower.", min=8, max=64, step=4),
        Field("unload_after_minutes", "Unload after idle (min)", "int", min=0, max=600, step=5),
    ]

    def available(self, cfg):
        if not paths.engine_installed("omnivoice"):
            return False, "Not installed. Install it from the Status tab (about 6 GB download)."
        return True, ""

    def synthesize(self, text, out_path, cfg, voice="", speed=1.0):
        ok, why = self.available(cfg)
        if not ok:
            raise TTSError(f"omnivoice: {why}")
        PROC.ensure(wait=True)
        body = {"text": text, "num_step": int(cfg.get("num_step") or 32)}
        if abs(float(speed) - 1.0) > 0.01:
            body["speed"] = float(speed)
        vid = voice or cfg.get("voice") or ""
        if vid:
            v = voices.get(vid)
            if v is None:
                raise TTSError(f"omnivoice: voice profile '{vid}' not found")
            if v["kind"] == "clone":
                body["ref_audio"] = voices.ref_path(v)
                body["ref_text"] = v.get("transcript", "")
            else:
                body["instruct"] = v.get("instruct", "")
        r = httpx.post(PROC.url + "/generate", json=body, timeout=600)
        PROC.last_used = time.time()
        if r.status_code != 200:
            try:
                detail = r.json().get("error", r.text)
            except Exception:
                detail = r.text
            raise TTSError(f"omnivoice: {detail}")
        return audio.decode_to_wav(r.content, out_path)

    def voices(self, cfg):
        return [{"id": "", "name": "(random voice)"}] + [
            {"id": v["id"], "name": f"{v['name']} ({v['kind']})"} for v in voices.all()]
