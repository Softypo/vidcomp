"""TTS engine registry."""
from __future__ import annotations

import os
import time
import uuid

from .. import config, paths
from .base import TTSEngine, TTSError
from .kokoro_tts import KokoroTTS
from .omnivoice_tts import OmniVoiceTTS
from .remote import ENGINES as REMOTE

ENGINES: dict[str, TTSEngine] = {e.name: e for e in [KokoroTTS(), OmniVoiceTTS(), *REMOTE]}


def engine_cfg(name: str) -> dict:
    return dict(config.section("tts", "engines", name, default={}) or {})


def get(name: str) -> TTSEngine:
    if name not in ENGINES:
        raise TTSError(f"unknown TTS engine '{name}'")
    return ENGINES[name]


def synthesize(text: str, engine: str, voice: str = "", speed: float | None = None,
               out_path: str | None = None, overrides: dict | None = None) -> tuple[str, float]:
    """Render text to a WAV file. Returns (path, duration_seconds)."""
    eng = get(engine)
    cfg = engine_cfg(engine)
    if overrides:
        cfg.update({k: v for k, v in overrides.items() if v not in (None, "")})
    if speed is None:
        speed = float(config.section("tts", "speed", default=1.0) or 1.0)
    out_path = out_path or os.path.join(paths.TMP, f"tts_{int(time.time())}_{uuid.uuid4().hex[:6]}.wav")
    dur = eng.synthesize(text, out_path, cfg, voice=voice, speed=speed)
    return out_path, dur


__all__ = ["ENGINES", "TTSError", "engine_cfg", "get", "synthesize"]
