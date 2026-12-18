"""Kokoro-82M, a small local TTS model that runs in the app process (GPU if
available, otherwise CPU). English voices only, so no extra phonemizer
installs are needed."""
from __future__ import annotations

import re
import threading
import time

import numpy as np

from .. import audio, gpu
from ..log import log
from .base import Field, TTSEngine, TTSError

VOICES = [
    "af_heart", "af_alloy", "af_aoede", "af_bella", "af_jessica", "af_kore", "af_nicole", "af_nova",
    "af_river", "af_sarah", "af_sky", "am_adam", "am_echo", "am_eric", "am_fenrir", "am_liam",
    "am_michael", "am_onyx", "am_puck", "bf_alice", "bf_emma", "bf_isabella", "bf_lily",
    "bm_daniel", "bm_fable", "bm_george", "bm_lewis",
]


class KokoroTTS(TTSEngine):
    name = "kokoro"
    label = "Kokoro (local)"
    kind = "local"
    description = "Small, fast local voice model. Works offline; English voices (American and British)."
    fields = [
        Field("voice", "Voice", "voice"),
        Field("device", "Run on", "select", options=["cuda", "cpu"],
              help="The GPU memory saver (Status page) runs it on the CPU anyway."),
    ]

    REPO = "hexgrad/Kokoro-82M"

    def __init__(self):
        self._pipes = {}
        self._model = None
        self._model_device = None
        self._lock = threading.Lock()

    def available(self, cfg):
        try:
            import kokoro  # noqa: F401
            return True, ""
        except Exception as e:
            return False, f"kokoro not installed ({e})"

    def _file(self, name):
        """Path of a model file, from the local cache when possible (no network
        round-trip, works offline), downloading it otherwise."""
        from huggingface_hub import hf_hub_download
        try:
            return hf_hub_download(self.REPO, name, local_files_only=True)
        except Exception:
            return hf_hub_download(self.REPO, name)

    def _pipe(self, lang, device):
        key = (lang, device)
        if key not in self._pipes:
            import torch
            from kokoro import KModel, KPipeline
            if device == "cuda" and not torch.cuda.is_available():
                device = "cpu"
            if self._model is None or self._model_device != device:
                t0 = time.time()
                if self._model is not None:       # moving devices: free the old copy first
                    self._model = None
                    self._pipes.clear()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                self._model = KModel(repo_id=self.REPO, config=self._file("config.json"),
                                     model=self._file("kokoro-v1_0.pth")).to(device).eval()
                self._model_device = device
                self._pipes.clear()
                log.info(f"Kokoro loaded on {device} in {time.time() - t0:.1f}s")
            self._pipes[key] = KPipeline(lang_code=lang, repo_id=self.REPO, model=self._model)
        return self._pipes[key]

    def preload(self, cfg):
        with self._lock:
            pipe = self._pipe("a", gpu.kokoro_device(cfg))
            for _ in pipe("Hello.", voice=self._file("voices/af_heart.pt")):
                pass

    def synthesize(self, text, out_path, cfg, voice="", speed=1.0):
        voice = voice or cfg.get("voice") or "af_heart"
        if voice not in VOICES:
            raise TTSError(f"kokoro: unknown voice '{voice}'")
        lang = "b" if voice.startswith("b") else "a"
        text = re.sub(r"[*_#`~\[\]]", "", text)
        parts = []
        with self._lock:
            pipe = self._pipe(lang, gpu.kokoro_device(cfg))
            for _gs, _ps, a in pipe(text, voice=self._file(f"voices/{voice}.pt"), speed=float(speed)):
                if a is not None:
                    parts.append(a.detach().cpu().numpy() if hasattr(a, "detach") else np.asarray(a))
        if not parts:
            raise TTSError("kokoro: produced no audio")
        return audio.write_wav(out_path, np.concatenate(parts), 24000)

    def voices(self, cfg):
        def label(v):
            accent = "American" if v[0] == "a" else "British"
            gender = "female" if v[1] == "f" else "male"
            return f"{v.split('_', 1)[1].capitalize()} ({accent} {gender})"
        return [{"id": v, "name": label(v), "lang": "en-US" if v[0] == "a" else "en-GB"} for v in VOICES]
