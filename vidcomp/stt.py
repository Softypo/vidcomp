"""Speech to text: local Whisper (faster-whisper) or any OpenAI-compatible
/audio/transcriptions endpoint (OpenAI, Groq, a local whisper server...)."""
from __future__ import annotations

import os
import threading

import httpx

from . import audio, config
from .log import log

_model = None
_model_key = None
_lock = threading.Lock()


def _add_cuda_dlls():
    """CTranslate2 needs cuBLAS + cuDNN DLLs. The CUDA build of torch in this
    environment ships them, so point the DLL search path there instead of
    asking the user to install CUDA/cuDNN."""
    try:
        import torch
        lib = os.path.join(os.path.dirname(torch.__file__), "lib")
        if os.path.isdir(lib):
            os.add_dll_directory(lib)
            os.environ["PATH"] = lib + os.pathsep + os.environ.get("PATH", "")
    except Exception:
        pass


def _whisper():
    global _model, _model_key
    cfg = config.section("stt", "whisper", default={}) or {}
    name = cfg.get("model") or "large-v3-turbo"
    device = cfg.get("device") or "cuda"
    compute = cfg.get("compute_type") or ("int8_float16" if device == "cuda" else "int8")
    key = (name, device, compute)
    if _model is not None and _model_key == key:
        return _model
    _add_cuda_dlls()
    from faster_whisper import WhisperModel
    log.info(f"loading Whisper {name} on {device} ({compute})")
    try:
        _model = WhisperModel(name, device=device, compute_type=compute)
    except Exception as e:
        if device != "cuda":
            raise
        log.warning(f"Whisper on GPU failed ({e}); falling back to CPU")
        _model = WhisperModel(name, device="cpu", compute_type="int8")
    _model_key = key
    return _model


def preload():
    if (config.section("stt", "engine", default="whisper") or "whisper") == "whisper":
        with _lock:
            _whisper()


def status() -> dict:
    return {"engine": config.section("stt", "engine", default="whisper"),
            "loaded": _model is not None, "model": _model_key[0] if _model_key else None}


def unload():
    global _model, _model_key
    with _lock:
        _model = None
        _model_key = None


def transcribe(path: str) -> str:
    engine = config.section("stt", "engine", default="whisper") or "whisper"
    lang = (config.section("stt", "language", default="") or "").strip() or None
    if engine == "openai":
        cfg = config.section("stt", "openai", default={}) or {}
        headers = {"Authorization": f"Bearer {cfg['api_key']}"} if cfg.get("api_key") else {}
        data = {"model": cfg.get("model") or "whisper-1"}
        if lang:
            data["language"] = lang
        with open(path, "rb") as f:
            r = httpx.post(cfg.get("base_url", "https://api.openai.com/v1").rstrip("/") + "/audio/transcriptions",
                           headers=headers, data=data, files={"file": (os.path.basename(path), f)}, timeout=120)
        if r.status_code != 200:
            raise RuntimeError(f"speech recognition failed: HTTP {r.status_code} {r.text[:200]}")
        return (r.json().get("text") or "").strip()
    samples = audio.load_mono(path, 16000)
    if samples.size < 16000 * 0.3:
        return ""
    with _lock:
        model = _whisper()
        segments, _info = model.transcribe(samples, language=lang, beam_size=5, vad_filter=True)
        return " ".join(s.text.strip() for s in segments).strip()
