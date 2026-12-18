"""Audio helpers. ffmpeg comes from the imageio-ffmpeg wheel, so nothing has
to be installed on the system."""
from __future__ import annotations

import io
import os
import subprocess

import numpy as np
import soundfile as sf

SR = 24000
_NOWIN = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def ffmpeg_exe() -> str:
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def decode_to_wav(data: bytes, out_path: str, sr: int = SR) -> float:
    """Decode any audio (mp3, ogg, wav, webm...) to mono 16-bit WAV. Returns duration."""
    r = subprocess.run(
        [ffmpeg_exe(), "-loglevel", "error", "-i", "pipe:0", "-ac", "1", "-ar", str(sr),
         "-f", "wav", "-acodec", "pcm_s16le", "pipe:1"],
        input=data, capture_output=True, creationflags=_NOWIN,
    )
    if r.returncode != 0 or len(r.stdout) < 100:
        raise RuntimeError(f"could not decode audio: {r.stderr.decode(errors='replace')[-300:]}")
    audio, rate = sf.read(io.BytesIO(r.stdout), dtype="float32")
    write_wav(out_path, audio, rate)
    return len(audio) / rate


def load_mono(path: str, sr: int = 16000) -> np.ndarray:
    """Any audio file -> mono float32 samples at sr (for speech recognition)."""
    r = subprocess.run(
        [ffmpeg_exe(), "-loglevel", "error", "-i", path, "-ac", "1", "-ar", str(sr), "-f", "f32le", "pipe:1"],
        capture_output=True, creationflags=_NOWIN,
    )
    if r.returncode != 0:
        raise RuntimeError(f"could not decode audio: {r.stderr.decode(errors='replace')[-300:]}")
    return np.frombuffer(r.stdout, dtype=np.float32).copy()


def write_wav(path: str, audio: np.ndarray, sr: int = SR) -> float:
    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    if sr != SR:
        audio = resample(audio, sr, SR)
        sr = SR
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if peak > 0.99:
        audio = audio * (0.99 / peak)
    # short fade in/out avoids clicks at clip boundaries
    n = min(len(audio) // 4, int(0.008 * sr))
    if n > 1:
        ramp = np.linspace(0, 1, n, dtype=np.float32)
        audio[:n] *= ramp
        audio[-n:] *= ramp[::-1]
    os.makedirs(os.path.dirname(path), exist_ok=True)
    sf.write(path, audio, sr, subtype="PCM_16")
    return len(audio) / sr


def pcm16_to_wav(pcm: bytes, sr: int, out_path: str) -> float:
    audio = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
    return write_wav(out_path, audio, sr)


def resample(audio: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    if sr_in == sr_out or audio.size == 0:
        return audio
    n = int(round(len(audio) * sr_out / sr_in))
    return np.interp(np.linspace(0, len(audio) - 1, n), np.arange(len(audio)), audio).astype(np.float32)


def duration(path: str) -> float:
    try:
        info = sf.info(path)
        return info.frames / info.samplerate
    except Exception:
        return 0.0
