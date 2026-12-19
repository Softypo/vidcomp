"""DITTO avatar server (runs in engines/ditto/.venv, spawned by the main app).

Loads the DITTO talking-head model once (PyTorch weights, no TensorRT SDK
needed) and renders lip-synced clips. Both processes run on the same machine,
so requests pass file paths instead of uploading media.

Endpoints
  GET  /health                 {ok, loaded, decoder, fps, error}
  POST /render   JSON          {audio_path, image_path, out_path, head_motion?,
                                sampling_timesteps?, half_rate?, mux_audio?}
                               -> {ok, frames, seconds, fps}
  POST /prefetch {audio_path}  -> analyse the audio now (CPU), for a /render soon
  POST /idle     JSON          {image_path, out_path, seconds?, head_motion?}
                               -> {ok, frames, seconds}
  POST /prepare  JSON          {image_path}  register the avatar ahead of time
  POST /face     JSON          {image_path}  -> {face, region: null, full_frame: true}
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
import threading
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)

import compat  # noqa: E402  (must come before any upstream import)
import accel  # noqa: E402

import imageio_ffmpeg  # noqa: E402
import librosa  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import uvicorn  # noqa: E402
from fastapi import FastAPI, HTTPException  # noqa: E402
from pydantic import BaseModel  # noqa: E402

import stream_pipeline_online as spo  # noqa: E402

FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
CFG_PKL = os.path.join(HERE, "checkpoints", "ditto_cfg", "v0.4_hubert_cfg_pytorch.pkl")
DATA_ROOT = os.path.join(HERE, "checkpoints", "ditto_pytorch")
FPS = 25
SR = 16000


def log(msg):
    print(time.strftime("%H:%M:%S"), "[ditto]", msg, flush=True)


# ---------------------------------------------------------------------------
# Frame sink: upstream's writer (imageio, video only) is swapped for an ffmpeg
# pipe that can mux the speech audio into the clip in the same pass.

_SINK = threading.local()


class FrameSink:
    def __init__(self, _unused_path, **_kw):
        cfg = getattr(_SINK, "cfg", None) or {}
        self.out = cfg.get("out")
        self.audio = cfg.get("audio")
        self.crf = int(cfg.get("crf", 20))
        self.proc = None
        self.frames = 0
        os.makedirs(os.path.dirname(self.out), exist_ok=True)

    def _start(self, w, h):
        cmd = [FFMPEG, "-loglevel", "error", "-y",
               "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(FPS), "-i", "-"]
        if self.audio:
            cmd += ["-i", self.audio, "-map", "0:v", "-map", "1:a", "-c:a", "aac", "-b:a", "128k"]
        cmd += ["-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
                "-c:v", "libx264", "-preset", "veryfast", "-crf", str(self.crf),
                "-pix_fmt", "yuv420p", "-movflags", "+faststart", self.out]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE,
                                     creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))

    def __call__(self, img, fmt="bgr"):
        frame = img[..., ::-1] if fmt == "bgr" else img
        if self.proc is None:
            h, w = frame.shape[:2]
            self._start(w, h)
        self.proc.stdin.write(np.ascontiguousarray(frame).tobytes())
        self.frames += 1

    def close(self):
        if self.proc is not None:
            try:
                self.proc.stdin.close()
            except Exception:
                pass
            self.proc.wait()


spo.VideoWriterByImageIO = FrameSink


class HalfRate:
    """Renders every other frame and repeats it: twice the throughput for
    GPUs that cannot render 25 fps, at the cost of choppier lips."""

    def __init__(self, stage):
        self.stage = stage
        self.enabled = False
        self.n = 0
        self.last = None

    def __call__(self, *a):
        if self.enabled and self.n % 2 == 1 and self.last is not None:
            self.n += 1
            return self.last
        self.n += 1
        self.last = self.stage(*a)
        return self.last


class Ditto:
    def __init__(self, decoder_backend="auto", trt_cache=None):
        t0 = time.time()
        log("loading the avatar models")
        self.sdk = spo.StreamSDK(CFG_PKL, DATA_ROOT)
        self.decoder = accel.install(self.sdk, decoder_backend, trt_cache, log=log)
        self.half = HalfRate(self.sdk.warp_f3d)
        self.sdk.warp_f3d = self.half
        self._reg_cache = {}
        orig_reg = self.sdk.avatar_registrar

        def cached_registrar(source_path, **kw):
            try:
                mtime = os.path.getmtime(source_path)
            except OSError:
                mtime = 0
            key = (os.path.abspath(source_path), mtime, kw.get("max_dim"), kw.get("crop_scale"),
                   kw.get("crop_vx_ratio"), kw.get("crop_vy_ratio"))
            hit = self._reg_cache.get(key)
            if hit is None:
                hit = orig_reg(source_path, **kw)
                if len(self._reg_cache) > 16:
                    self._reg_cache.clear()
                self._reg_cache[key] = hit
            return hit

        self.sdk.avatar_registrar = cached_registrar
        self.lock = threading.Lock()
        self.fps = 0.0
        log(f"model loaded in {time.time() - t0:.1f}s (decoder: {self.decoder})")

    def features(self, audio16k):
        """HuBERT audio features. Thread-safe; runs outside the render lock."""
        return self.sdk.wav2feat.wav2feat(audio16k)

    def _run(self, image_path, out_path, audio16k, mux_audio_path=None, head_motion=1.0,
             sampling_timesteps=50, half_rate=False, fade_in=3, fade_out=8, max_size=1024, feat=None):
        n_frames = int(np.ceil(len(audio16k) / SR * FPS))
        _SINK.cfg = {"out": out_path, "audio": mux_audio_path}
        t0 = time.time()
        self.half.enabled = bool(half_rate)
        self.half.n = 0
        self.half.last = None
        hm = float(head_motion)
        self.sdk.setup(
            image_path, out_path,
            max_size=max_size,
            sampling_timesteps=int(sampling_timesteps),
            overall_ctrl_info={"delta_pitch": 2, "alpha_pitch": hm, "alpha_yaw": hm, "alpha_roll": hm},
            fade_out_keys=("exp", "pitch", "yaw", "roll", "t"),
        )
        self.sdk.setup_Nd(N_d=n_frames, fade_in=fade_in, fade_out=fade_out, ctrl_info={})
        t_feat = time.time()
        if feat is None:
            feat = self.features(audio16k)
        t_feat = time.time() - t_feat
        self.sdk.audio2motion_queue.put(feat)
        self.sdk.close()
        dt = time.time() - t0
        frames = getattr(self.sdk.writer, "frames", n_frames)
        # speed of the GPU part: audio analysis can be prefetched on the CPU (see /prefetch)
        fps = frames / (dt - t_feat) if dt - t_feat > 0 else 0.0
        if frames > 50 and not half_rate:
            self.fps = fps if self.fps == 0 else 0.7 * self.fps + 0.3 * fps
        return {"ok": True, "frames": frames, "seconds": round(dt, 2), "fps": round(fps, 1)}

    def render(self, audio_path, image_path, out_path, mux_audio=True, **kw):
        pre = PREFETCH.take(audio_path)
        if pre is not None:
            audio, feat = pre.result()
        else:
            audio, feat = _load_audio(audio_path), None
        with self.lock:
            return self._run(image_path, out_path, audio, audio_path if mux_audio else None, feat=feat, **kw)

    def idle(self, image_path, out_path, seconds=8.0, head_motion=1.0):
        # A soft breathing murmur drives gentle, closed-mouth idle motion.
        t = np.arange(int(SR * seconds)) / SR
        breath = 0.5 + 0.35 * np.sin(2 * np.pi * 0.25 * t)
        freq = 150 + 15 * np.sin(2 * np.pi * 0.12 * t)
        phase = 2 * np.pi * np.cumsum(freq) / SR
        audio = (0.04 * breath * np.sin(phase)).astype(np.float32)
        with self.lock:
            return self._run(image_path, out_path, audio, None, head_motion=head_motion,
                             fade_in=12, fade_out=12)

    def prepare(self, image_path):
        with self.lock:
            return self._run(image_path, os.path.join(tempfile.gettempdir(), "vidcomp_ditto_prepare.mp4"),
                             np.zeros(SR // 2, dtype=np.float32), None)


def _load_audio(path):
    audio, _ = librosa.load(path, sr=SR)
    return audio.astype(np.float32)


class Prefetch:
    """With the audio analysis on the CPU (--audio-cpu), the next clip's audio
    is analysed while the current clip renders on the GPU, so the CPU work does
    not add to the render time. Keyed by the audio file path."""

    def __init__(self):
        from concurrent.futures import ThreadPoolExecutor
        self.pool = ThreadPoolExecutor(1, thread_name_prefix="prefetch")
        self.jobs = {}
        self.lock = threading.Lock()
        self.enabled = False

    def submit(self, ditto, path):
        if not self.enabled:
            return False
        with self.lock:
            if path in self.jobs:
                return True
            self.jobs[path] = self.pool.submit(lambda: (lambda a: (a, ditto.features(a)))(_load_audio(path)))
            while len(self.jobs) > 8:                       # forget jobs nobody rendered
                self.jobs.pop(next(iter(self.jobs)))
        return True

    def take(self, path):
        with self.lock:
            return self.jobs.pop(path, None)


PREFETCH = Prefetch()

# ---------------------------------------------------------------------------

app = FastAPI()
STATE = {"ditto": None, "error": None, "loading": True}


class RenderReq(BaseModel):
    audio_path: str
    image_path: str
    out_path: str
    head_motion: float = 1.0
    sampling_timesteps: int = 50
    half_rate: bool = False
    mux_audio: bool = True


class IdleReq(BaseModel):
    image_path: str
    out_path: str
    seconds: float = 8.0
    head_motion: float = 1.0


class PrepareReq(BaseModel):
    image_path: str


class PrefetchReq(BaseModel):
    audio_path: str


def _need():
    d = STATE["ditto"]
    if d is None:
        raise HTTPException(503, STATE["error"] or "loading")
    return d


@app.get("/health")
def health():
    d = STATE["ditto"]
    return {"ok": d is not None, "loading": STATE["loading"], "error": STATE["error"],
            "decoder": d.decoder if d else None, "fps": round(d.fps, 1) if d else 0.0,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}


@app.post("/render")
def render(req: RenderReq):
    d = _need()
    for p in (req.audio_path, req.image_path):
        if not os.path.isfile(p):
            raise HTTPException(400, f"file not found: {p}")
    try:
        return d.render(req.audio_path, req.image_path, req.out_path, mux_audio=req.mux_audio,
                        head_motion=req.head_motion, sampling_timesteps=req.sampling_timesteps,
                        half_rate=req.half_rate)
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(500, f"{type(e).__name__}: {e}")


@app.post("/prefetch")
def prefetch(req: PrefetchReq):
    d = STATE["ditto"]
    if d is None or not os.path.isfile(req.audio_path):
        return {"ok": False}
    return {"ok": PREFETCH.submit(d, req.audio_path)}


@app.post("/idle")
def idle(req: IdleReq):
    d = _need()
    if not os.path.isfile(req.image_path):
        raise HTTPException(400, f"file not found: {req.image_path}")
    try:
        return d.idle(req.image_path, req.out_path, req.seconds, req.head_motion)
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(500, f"{type(e).__name__}: {e}")


def find_face(image_path: str):
    """(x, y, w, h) of the largest face, front or side view, or None."""
    import cv2
    gray = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        return None
    h, w = gray.shape
    size = (max(24, min(w, h) // 16),) * 2
    for name in ("haarcascade_frontalface_default.xml", "haarcascade_profileface.xml"):
        cascade = cv2.CascadeClassifier(os.path.join(cv2.data.haarcascades, name))
        found = [tuple(int(v) for v in f) for f in cascade.detectMultiScale(gray, 1.1, 5, minSize=size)]
        if "profile" in name:     # this one only finds faces turned one way: look in the mirror too
            found += [(w - x - fw, y, fw, fh) for x, y, fw, fh in
                      (tuple(int(v) for v in f) for f in cascade.detectMultiScale(gray[:, ::-1].copy(), 1.1, 5, minSize=size))]
        if found:
            return max(found, key=lambda f: f[2] * f[3])
    return None


@app.post("/face")
def face(req: PrepareReq):
    """Where the face is. DITTO changes the head area only, found from its
    idle loop by the app, so no region here."""
    if not os.path.isfile(req.image_path):
        raise HTTPException(400, f"file not found: {req.image_path}")
    f = find_face(req.image_path)
    return {"face": list(f) if f else None, "region": None, "full_frame": True}


@app.post("/prepare")
def prepare(req: PrepareReq):
    d = _need()
    try:
        return d.prepare(req.image_path)
    except Exception as e:
        raise HTTPException(500, f"{type(e).__name__}: {e}")


def _load(args):
    try:
        if not torch.cuda.is_available():
            raise RuntimeError("No CUDA GPU visible to PyTorch. DITTO needs an NVIDIA GPU and driver.")
        d = Ditto(args.decoder, args.trt_cache)
        if args.warmup and os.path.isfile(args.warmup):
            t0 = time.time()
            d.prepare(args.warmup)
            log(f"warm-up done in {time.time() - t0:.1f}s")
        STATE["ditto"] = d
    except Exception as e:
        traceback.print_exc()
        STATE["error"] = f"{type(e).__name__}: {e}"
    finally:
        STATE["loading"] = False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8902)
    ap.add_argument("--decoder", default="auto", choices=["auto", "tensorrt", "pytorch"])
    ap.add_argument("--trt-cache", default=os.path.join(HERE, "trt_cache"))
    ap.add_argument("--warmup", default="", help="avatar image to warm up with")
    ap.add_argument("--selftest", action="store_true", help="load, render one clip, exit")
    ap.add_argument("--audio-cpu", action="store_true",
                    help="run the audio analysis (HuBERT) on the CPU: ~1.4 GB less GPU memory, a bit slower")
    args = ap.parse_args()
    if args.audio_cpu:
        compat._CPU_ONLY += ("hubert",)
        PREFETCH.enabled = True
        log("GPU memory saver: audio analysis runs on the processor")
    if args.selftest:
        if not torch.cuda.is_available():
            log("selftest FAILED: no CUDA GPU visible to PyTorch (NVIDIA driver missing or too old?)")
            sys.exit(2)
        d = Ditto(args.decoder, args.trt_cache)
        out = os.path.join(tempfile.gettempdir(), "vidcomp_ditto_selftest.mp4")
        audio = os.path.join(HERE, "src", "example", "audio.wav")
        image = os.path.join(HERE, "src", "example", "image.png")
        log("rendering a test clip")
        d.render(audio, image, out)          # first run includes one-off warm-up
        r = d.render(audio, image, out)
        ok = os.path.isfile(out) and os.path.getsize(out) > 0
        log(f"SELFTEST {'OK' if ok else 'FAILED'}: decoder={d.decoder} speed={r['fps']} frames/s "
            f"(real time is 25) on {torch.cuda.get_device_name(0)}")
        sys.exit(0 if ok else 1)
    threading.Thread(target=_load, args=(args,), daemon=True).start()
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
