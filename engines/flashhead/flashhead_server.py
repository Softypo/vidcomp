"""SoulX-FlashHead Lite avatar server (runs in engines/flashhead/.venv, spawned by
the main app). An optional alternative to DITTO with the same HTTP interface,
so the app can use either one.

FlashHead animates a square head-and-shoulders crop of the avatar (generated at
512, 768 or 1024 px) with a 1.3B video diffusion transformer, 24 frames at a
time, each chunk continuing from the last frames of the one before. The
animated square is blended back into the full picture (soft edges), so clips
keep the avatar's own size and aspect ratio, like DITTO's. Upstream code: engines/flashhead/src (pinned
commit, unmodified; the Linux-only parts are stubbed below).

Endpoints
  GET  /health                 {ok, loading, error, decoder, fps, gpu}
  POST /render   JSON          {audio_path, image_path, out_path, mux_audio?, continue_motion?}
                               -> {ok, frames, seconds, fps}
  POST /prefetch {audio_path}  -> {ok: false} (nothing to prefetch)
  POST /idle     JSON          {image_path, out_path, seconds?}  -> {ok, frames, seconds}
  POST /prepare  JSON          {image_path}  load an avatar ahead of time
  POST /face     JSON          {image_path}  -> {face, region, full_frame}: where the face
                               is, and the square of the picture the videos change
  Every request with image_path also takes face: [x, y, w, h], where the app
  found the face; without it the server looks with OpenCV.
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
import types

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "src")
CK = os.path.join(HERE, "checkpoints")
MODEL_DIR = os.path.join(CK, "SoulX-FlashHead-1_3B")
W2V_DIR = os.path.join(CK, "wav2vec2-base-960h")
UPSCALER = os.path.join(CK, "realesr-general-x4v3.pth")
os.chdir(HERE)
sys.path.insert(0, SRC)
# torch.compile's kernels are cached inside the install folder, so only the
# very first start pays for compiling them
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", os.path.join(HERE, "compile_cache", "inductor"))
os.environ.setdefault("TRITON_CACHE_DIR", os.path.join(HERE, "compile_cache", "triton"))
os.environ["FLASHHEAD_LOSSY_ACCEL"] = "0"   # FP8 path needs vLLM (Linux only)


def _stub(name, **attrs):
    m = types.ModuleType(name)
    m.__dict__.update(attrs)
    sys.modules[name] = m
    return m


def _multi_gpu_only(*_a, **_k):
    raise RuntimeError("multi-GPU (xfuser) is not available on Windows")


# xfuser is only used for multi-GPU sequence parallelism and does not import on
# Windows; mediapipe is only used by upstream's optional face crop (we crop with
# OpenCV instead). Stub both before upstream code imports them.
if "xfuser" not in sys.modules:
    _stub("xfuser")
    _stub("xfuser.core")
    _stub("xfuser.core.distributed", get_sequence_parallel_rank=_multi_gpu_only,
          get_sequence_parallel_world_size=_multi_gpu_only, get_sp_group=_multi_gpu_only)
    _stub("xfuser.core.long_ctx_attention", xFuserLongContextAttention=_multi_gpu_only)
try:
    import mediapipe  # noqa: F401
except ImportError:
    _stub("mediapipe")

import cv2  # noqa: E402
import imageio_ffmpeg  # noqa: E402
import librosa  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import uvicorn  # noqa: E402
import yaml  # noqa: E402
from fastapi import FastAPI, HTTPException  # noqa: E402
from PIL import Image, ImageOps  # noqa: E402
from pydantic import BaseModel  # noqa: E402

from flash_head.src.pipeline import flash_head_pipeline as fhp  # noqa: E402

fhp.print = lambda *a, **k: None   # upstream prints a line per denoising step

FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
FPS = 25
SR = 16000
SIZES = (512, 768, 1024)


def log(msg):
    print(time.strftime("%H:%M:%S"), "[flashhead]", msg, flush=True)


# ---------------------------------------------------------------------------
# Face crop: FlashHead works on a square head-and-shoulders picture.


def find_face(img: Image.Image):
    """(x, y, w, h) of the largest face, front or side view, or None."""
    w, h = img.size
    gray = cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2GRAY)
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


def _clip_area(img: Image.Image, area):
    """The avatar's face area (a rectangle the user drew: x, y, w, h), inside the picture, or None."""
    if not area:
        return None
    w, h = img.size
    x0, y0 = max(0, int(area[0])), max(0, int(area[1]))
    x1, y1 = min(w, int(area[0] + area[2])), min(h, int(area[1] + area[3]))
    return (x0, y0, x1 - x0, y1 - y0) if x1 - x0 >= 16 and y1 - y0 >= 16 else None


def face_box(img: Image.Image, face=None, area=None) -> tuple[int, int, int]:
    """(left, top, side) of the square to animate. With a face area (the
    rectangle the user drew): the smallest square around it. Otherwise about
    three face widths, the face a little above the middle. Kept inside the
    picture."""
    w, h = img.size
    short = min(w, h)
    area = _clip_area(img, area)
    if area:
        ax, ay, aw, ah = area
        side = min(short, max(aw, ah))
        left, top = ax + aw / 2 - side / 2, ay + ah / 2 - side / 2
    elif face:
        fx, fy, fw, fh = face
        side = int(min(short, max(fw * 3.0, short * 0.45)))
        cx, cy = fx + fw / 2, fy + fh / 2
        left, top = cx - side / 2, cy - side * 0.45
    else:                       # no face found: centre crop, a little high for portraits
        side = short
        left, top = (w - side) / 2, (h - side) * 0.25
    left = int(max(0, min(w - side, left)))
    top = int(max(0, min(h - side, top)))
    return left, top, side


def _ramp(n: int, fade: int, start: bool, end: bool) -> torch.Tensor:
    """1-D blend weights: 1 inside, easing to 0 over `fade` pixels at an edge
    that lies inside the picture (an edge on the picture's border stays 1)."""
    i = torch.arange(n, dtype=torch.float32)
    w = torch.ones(n)
    if start:
        w = torch.minimum(w, (i + 0.5) / fade)
    if end:
        w = torch.minimum(w, (n - i - 0.5) / fade)
    w = w.clamp(0, 1)
    return w * w * (3 - 2 * w)                                 # smoothstep


class Upscaler(torch.nn.Module):
    """Real-ESRGAN's compact general model (realesr-general-x4v3, SRVGGNetCompact,
    BSD-3): x4 super-resolution, used to sharpen the 512 px face to the
    picture's own resolution. About 60 ms per frame on an RTX 3060."""

    def __init__(self, path, feat=64, convs=32, scale=4):
        super().__init__()
        nn = torch.nn
        body = [nn.Conv2d(3, feat, 3, 1, 1), nn.PReLU(feat)]
        for _ in range(convs):
            body += [nn.Conv2d(feat, feat, 3, 1, 1), nn.PReLU(feat)]
        body += [nn.Conv2d(feat, 3 * scale * scale, 3, 1, 1)]
        self.body = nn.ModuleList(body)
        self.shuffle = nn.PixelShuffle(scale)
        self.scale = scale
        sd = torch.load(path, map_location="cpu", weights_only=True)
        self.load_state_dict(sd.get("params_ema") or sd.get("params") or sd)
        self.eval().requires_grad_(False).cuda().half().to(memory_format=torch.channels_last)

    @torch.no_grad()
    def forward(self, x):                      # (n, 3, h, w) half in [0, 1] -> (n, 3, 4h, 4w)
        out = x.contiguous(memory_format=torch.channels_last)
        for m in self.body:
            out = m(out)
        return self.shuffle(out) + F.interpolate(x, scale_factor=self.scale, mode="nearest")

    def to_size(self, x, side, batch=4):
        """x: (n, 3, h, w) half in [0, 1] -> (n, 3, side, side) half."""
        outs = []
        for i in range(0, len(x), batch):
            y = self(x[i:i + batch]).float()
            outs.append(F.interpolate(y, size=(side, side), mode="bicubic", antialias=True).clamp(0, 1).half())
        return torch.cat(outs)


class Placement:
    """Puts the generated square back into the avatar picture."""

    def __init__(self, img: Image.Image, box, size: int, full_frame: bool, upscaler: Upscaler | None = None,
                 show=None):
        """show: the part of the square to put back (the face area rectangle), default all of it."""
        self.left, self.top, self.side = box
        self.size = size
        self.full = bool(full_frame)
        # sharpen only when the face is shown larger than it was generated
        self.up = upscaler
        if self.full:
            self.w, self.h = img.size
            self.base = torch.from_numpy(np.asarray(img).copy()).cuda()          # H W 3 uint8
            sx, sy, sw, sh = show or (self.left, self.top, self.side, self.side)
            x0, y0 = max(sx, self.left) - self.left, max(sy, self.top) - self.top     # inside the square
            x1 = min(sx + sw, self.left + self.side) - self.left
            y1 = min(sy + sh, self.top + self.side) - self.top
            fade = max(6, round(min(x1 - x0, y1 - y0) * 0.07))
            ry, rx = torch.zeros(self.side), torch.zeros(self.side)
            ry[y0:y1] = _ramp(y1 - y0, fade, self.top + y0 > 0, self.top + y1 < self.h)
            rx[x0:x1] = _ramp(x1 - x0, fade, self.left + x0 > 0, self.left + x1 < self.w)
            self.alpha = (ry[:, None] * rx[None, :])[None, :, :, None].cuda().half()  # 1 S S 1
        else:
            self.side = self.w = self.h = size * 2 if upscaler else size
        if self.side <= size:
            self.up = None

    @torch.no_grad()
    def compose(self, frames: torch.Tensor) -> torch.Tensor:
        """frames: (n, size, size, 3) uint8 on the GPU -> (n, h, w, 3) uint8."""
        if not self.full and not self.up:
            return frames
        x = frames.permute(0, 3, 1, 2).half()
        if self.up is not None:
            x = self.up.to_size(x / 255, self.side) * 255
        elif self.side != self.size:
            x = F.interpolate(x.float(), size=(self.side, self.side), mode="bicubic",
                              antialias=self.side < self.size, align_corners=False).half()
        x = x.permute(0, 2, 3, 1)
        if not self.full:
            return x.round().clamp(0, 255).to(torch.uint8)
        out = self.base.unsqueeze(0).repeat(len(frames), 1, 1, 1)
        t, l, sd = self.top, self.left, self.side
        region = out[:, t:t + sd, l:l + sd].half()
        out[:, t:t + sd, l:l + sd] = (region + (x - region) * self.alpha).round().clamp(0, 255).to(torch.uint8)
        return out


# ---------------------------------------------------------------------------


class Writer:
    """ffmpeg pipe: raw RGB frames in, H.264 mp4 (with the speech audio) out."""

    def __init__(self, out, w, h, audio=None, crf=18):
        os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
        cmd = [FFMPEG, "-loglevel", "error", "-y",
               "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(FPS), "-i", "-"]
        if audio:
            cmd += ["-i", audio, "-map", "0:v", "-map", "1:a", "-c:a", "aac", "-b:a", "128k"]
        cmd += ["-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
                "-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf),
                "-pix_fmt", "yuv420p", "-movflags", "+faststart", out]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE,
                                     creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        self.frames = 0

    def write(self, frames: np.ndarray):
        self.proc.stdin.write(np.ascontiguousarray(frames).tobytes())
        self.frames += len(frames)

    def close(self):
        try:
            self.proc.stdin.close()
        except Exception:
            pass
        if self.proc.wait() != 0:
            raise RuntimeError("ffmpeg failed to write the clip")


class FlashHead:
    def __init__(self, compile_model=True, steps=4, audio_cpu=False, size=512, full_frame=True, upscale=False):
        t0 = time.time()
        log("loading the avatar model")
        fhp.COMPILE_MODEL = fhp.COMPILE_VAE = bool(compile_model)
        with open(os.path.join(SRC, "flash_head", "configs", "infer_params.yaml"), encoding="utf-8") as f:
            self.p = yaml.safe_load(f)
        self.pipe = fhp.FlashHeadPipeline(checkpoint_dir=MODEL_DIR, model_type="lite", wav2vec_dir=W2V_DIR,
                                          device="cuda")
        self.audio_device = "cpu" if audio_cpu else "cuda"
        if audio_cpu:
            self.pipe.audio_encoder.to("cpu")
        self.frame_num = int(self.p["frame_num"])                                # 33
        self.motion = (int(self.p["motion_frames_latent_num"]) - 1) * self.pipe.config.vae_stride[0] + 1  # 9
        self.step = self.frame_num - self.motion                                 # 24 new frames per chunk
        self.steps = int(steps)
        self.size = int(size)
        self.full_frame = bool(full_frame)
        self.place: Placement | None = None
        self.upscaler = None
        if upscale:
            if os.path.isfile(UPSCALER):
                self.upscaler = Upscaler(UPSCALER)
            else:
                log("upscaling is on, but the upscaler model is missing: install FlashHead again")
        self.compiled = bool(compile_model)
        self.image_key = None
        self.lock = threading.Lock()
        self.fps = 0.0
        self.decoder = (f"FlashHead Lite, {self.size} px" + (" + AI upscaling" if self.upscaler else "")
                        + (", compiled" if compile_model else ""))
        log(f"model loaded in {time.time() - t0:.1f}s")

    # -- avatar image -------------------------------------------------------
    def _use_image(self, image_path, face=None, area=None):
        """face: [x, y, w, h] from the app (it has a better detector, which
        also finds anime faces); without it, OpenCV looks for the face."""
        key = (os.path.abspath(image_path), os.path.getmtime(image_path), tuple(face or ()), tuple(area or ()))
        if key == self.image_key:
            return
        img = ImageOps.exif_transpose(Image.open(image_path)).convert("RGB")
        box = face_box(img, face or find_face(img), area)
        show = _clip_area(img, area)
        left, top, side = box
        crop = img.crop((left, top, left + side, top + side)).resize((self.size, self.size), Image.LANCZOS)
        fhp.get_cond_image_dict = lambda *_a, **_k: {"avatar": crop}
        self.place = Placement(img, box, self.size, self.full_frame, self.upscaler, show)
        self.pipe.prepare_params(
            cond_image_path_or_dir=image_path, target_size=(self.size, self.size), frame_num=self.frame_num,
            motion_frames_num=self.motion, sampling_steps=self.steps, seed=42,
            shift=self.p["sample_shift"], color_correction_strength=self.p["color_correction_strength"])
        self.image_key = key

    # -- audio --------------------------------------------------------------
    @torch.no_grad()
    def _embedding(self, audio16k: np.ndarray) -> torch.Tensor:
        """wav2vec2 features for every video frame, with the +-2 frame window
        the model expects: (1, frames, 5, layers, dim)."""
        pipe = self.pipe
        n = int(len(audio16k) * FPS / SR)
        x = np.squeeze(pipe.wav2vec_feature_extractor(audio16k, sampling_rate=SR).input_values)
        x = torch.from_numpy(x).float().to(self.audio_device).unsqueeze(0)
        hs = pipe.audio_encoder(x, seq_len=n, output_hidden_states=True).hidden_states
        emb = torch.stack(hs[1:], dim=1).squeeze(0)            # (layers, frames, dim)
        emb = emb.permute(1, 0, 2)                             # (frames, layers, dim)
        idx = torch.arange(n).unsqueeze(1) + (torch.arange(5) - 2).unsqueeze(0)
        idx = idx.clamp(0, n - 1)
        return emb[idx][None].to("cuda").contiguous()

    # -- generation ---------------------------------------------------------
    @torch.no_grad()
    def _generate(self, audio16k, writer: Writer, n_frames, continue_motion=False, keep=None):
        """Stream the clip through the model chunk by chunk. The first chunk
        starts from the avatar image (or, with continue_motion, from where the
        previous clip ended); each later chunk continues from the last frames
        of the one before. Frames go to writer, or are kept in `keep`."""
        spf = SR // FPS                                        # audio samples per video frame
        chunks = max(1, -(-n_frames // self.step))
        # chunk j covers frames [24j - 9, 24j + 24): pad 9 frames of silence in
        # front and enough at the end to fill the last chunk
        total = (self.motion + chunks * self.step) * spf
        audio = np.zeros(total, dtype=np.float32)
        audio[self.motion * spf:self.motion * spf + len(audio16k)] = audio16k[:total - self.motion * spf]
        emb = self._embedding(audio)
        if not continue_motion:
            self.pipe.reset_person_name()
        left = n_frames
        t_gen = 0.0
        for j in range(chunks):
            torch.cuda.synchronize()
            t0 = time.time()
            video = self.pipe.generate(emb[:, j * self.step:j * self.step + self.frame_num])
            frames = (((video + 1) / 2).permute(1, 2, 3, 0).clamp(0, 1) * 255).to(torch.uint8)
            frames = self.place.compose(frames[self.motion:self.motion + min(self.step, left)]).cpu().numpy()
            torch.cuda.synchronize()
            t_gen += time.time() - t0
            left -= len(frames)
            if keep is not None:
                keep.append(frames)
            else:
                writer.write(frames)
        return t_gen

    def render(self, audio_path, image_path, out_path, mux_audio=True, continue_motion=False, face=None, area=None):
        audio, _ = librosa.load(audio_path, sr=SR)
        audio = audio.astype(np.float32)
        n = max(1, int(np.ceil(len(audio) / SR * FPS)))
        with self.lock:
            t0 = time.time()
            same_avatar = self.image_key is not None and self.image_key[0] == os.path.abspath(image_path)
            self._use_image(image_path, face, area)
            w = Writer(out_path, self.place.w, self.place.h, audio_path if mux_audio else None)
            try:
                t_gen = self._generate(audio, w, n, continue_motion=continue_motion and same_avatar)
            finally:
                w.close()
            dt = time.time() - t0
            fps = w.frames / t_gen if t_gen > 0 else 0.0
            if w.frames > 50:
                self.fps = fps if self.fps == 0 else 0.7 * self.fps + 0.3 * fps
            return {"ok": True, "frames": w.frames, "seconds": round(dt, 2), "fps": round(fps, 1)}

    def idle(self, image_path, out_path, seconds=8.0, face=None, area=None):
        """A calm, closed-mouth loop: half the length is generated from
        silence, then played back reversed, so the loop has no seam."""
        half = max(1, int(seconds * FPS / 2))
        with self.lock:
            t0 = time.time()
            self._use_image(image_path, face, area)
            keep = []
            self._generate(np.zeros(half * SR // FPS, dtype=np.float32), None, half, keep=keep)
            fwd = np.concatenate(keep)[:half]
            loop = np.concatenate([fwd, fwd[-2:0:-1]])        # a b c d c b | a b c d ...
            w = Writer(out_path, self.place.w, self.place.h, None, crf=16)
            try:
                w.write(loop)
            finally:
                w.close()
            return {"ok": True, "frames": w.frames, "seconds": round(time.time() - t0, 2)}

    def prepare(self, image_path, face=None, area=None):
        """Load the avatar and run a short clip, so a first start compiles
        everything before the first real reply."""
        out = os.path.join(tempfile.gettempdir(), "vidcomp_flashhead_prepare.mp4")
        with self.lock:
            self._use_image(image_path, face, area)
            w = Writer(out, self.place.w, self.place.h)
            try:
                self._generate(np.zeros(SR * 2, dtype=np.float32), w, 2 * self.step)
            finally:
                w.close()


# ---------------------------------------------------------------------------

app = FastAPI()
STATE = {"fh": None, "error": None, "loading": True, "full_frame": True}


class RenderReq(BaseModel):
    audio_path: str
    image_path: str
    out_path: str
    mux_audio: bool = True
    continue_motion: bool = False
    face: list[int] | None = None
    area: list[int] | None = None     # the face area rectangle the user drew


class IdleReq(BaseModel):
    image_path: str
    out_path: str
    seconds: float = 8.0
    face: list[int] | None = None
    area: list[int] | None = None     # the face area rectangle the user drew


class PrepareReq(BaseModel):
    image_path: str
    face: list[int] | None = None
    area: list[int] | None = None     # the face area rectangle the user drew


class PrefetchReq(BaseModel):
    audio_path: str


def _need():
    fh = STATE["fh"]
    if fh is None:
        raise HTTPException(503, STATE["error"] or "loading")
    return fh


@app.get("/health")
def health():
    fh = STATE["fh"]
    return {"ok": fh is not None, "loading": STATE["loading"], "error": STATE["error"],
            "decoder": fh.decoder if fh else None, "fps": round(fh.fps, 1) if fh else 0.0,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}


@app.post("/render")
def render(req: RenderReq):
    fh = _need()
    for p in (req.audio_path, req.image_path):
        if not os.path.isfile(p):
            raise HTTPException(400, f"file not found: {p}")
    try:
        return fh.render(req.audio_path, req.image_path, req.out_path, req.mux_audio, req.continue_motion, req.face, req.area)
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(500, f"{type(e).__name__}: {e}")


@app.post("/prefetch")
def prefetch(req: PrefetchReq):
    return {"ok": False}


@app.post("/idle")
def idle(req: IdleReq):
    fh = _need()
    if not os.path.isfile(req.image_path):
        raise HTTPException(400, f"file not found: {req.image_path}")
    try:
        return fh.idle(req.image_path, req.out_path, req.seconds, req.face, req.area)
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(500, f"{type(e).__name__}: {e}")


@app.post("/face")
def face(req: PrepareReq):
    """Where the face is, and the area of the picture the videos change
    (None when the videos are only the animated square)."""
    if not os.path.isfile(req.image_path):
        raise HTTPException(400, f"file not found: {req.image_path}")
    img = ImageOps.exif_transpose(Image.open(req.image_path)).convert("RGB")
    f = req.face or find_face(img)
    left, top, side = face_box(img, f, req.area)
    full = STATE["full_frame"]
    return {"face": list(f) if f else None, "full_frame": full, "square": [left, top, side, side],
            "region": (list(_clip_area(img, req.area) or ()) or [left, top, side, side]) if full else None}


@app.post("/prepare")
def prepare(req: PrepareReq):
    fh = _need()
    try:
        fh.prepare(req.image_path, req.face, req.area)
        return {"ok": True}
    except Exception as e:
        raise HTTPException(500, f"{type(e).__name__}: {e}")


def _check_installed():
    for p in (os.path.join(SRC, "flash_head"), os.path.join(MODEL_DIR, "Model_Lite"),
              os.path.join(MODEL_DIR, "VAE_LTX"), os.path.join(W2V_DIR, "model.safetensors")):
        if not os.path.exists(p):
            raise RuntimeError(f"FlashHead is not fully installed ({os.path.relpath(p, HERE)} is missing). "
                               "Install it again from Settings > Status or with install.bat -FlashHead.")


def _load(args):
    STATE["full_frame"] = not args.crop_only
    try:
        _check_installed()
        if not torch.cuda.is_available():
            raise RuntimeError("No CUDA GPU visible to PyTorch. FlashHead needs an NVIDIA GPU and driver.")
        fh = FlashHead(not args.no_compile, args.steps, args.audio_cpu, args.size, not args.crop_only, args.upscale)
        if args.warmup and os.path.isfile(args.warmup):
            t0 = time.time()
            log("warming up" + (" (the first start compiles the model for your GPU: a few minutes)"
                                if fh.compiled else ""))
            fh.prepare(args.warmup)
            log(f"warm-up done in {time.time() - t0:.1f}s")
        STATE["fh"] = fh
    except Exception as e:
        traceback.print_exc()
        STATE["error"] = f"{type(e).__name__}: {e}"
    finally:
        STATE["loading"] = False


def _selftest(args):
    if not torch.cuda.is_available():
        log("selftest FAILED: no CUDA GPU visible to PyTorch (NVIDIA driver missing or too old?)")
        sys.exit(2)
    _check_installed()
    fh = FlashHead(not args.no_compile, args.steps, args.audio_cpu, args.size, not args.crop_only, args.upscale)
    image = os.path.join(SRC, "examples", "girl.png")
    audio_full, _ = librosa.load(os.path.join(SRC, "examples", "podcast_sichuan_16k.wav"), sr=SR)
    wav = os.path.join(tempfile.gettempdir(), "vidcomp_flashhead_selftest.wav")
    import soundfile as sf
    sf.write(wav, audio_full[:SR * 6], SR)
    out = os.path.join(tempfile.gettempdir(), "vidcomp_flashhead_selftest.mp4")
    log("rendering a test clip" + (" (the first time compiles the model for your GPU: a few minutes)"
                                   if fh.compiled else ""))
    fh.render(wav, image, out)            # first run includes the one-off compile
    r = fh.render(wav, image, out)
    ok = os.path.isfile(out) and os.path.getsize(out) > 0
    log(f"SELFTEST {'OK' if ok else 'FAILED'}: speed={r['fps']} frames/s (real time is 25) "
        f"on {torch.cuda.get_device_name(0)}")
    sys.exit(0 if ok else 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8903)
    ap.add_argument("--warmup", default="", help="avatar image to warm up with")
    ap.add_argument("--no-compile", action="store_true", help="skip torch.compile: starts in seconds, ~25%% slower")
    ap.add_argument("--steps", type=int, default=4, choices=[2, 4], help="denoising steps (2 = faster, rougher)")
    ap.add_argument("--audio-cpu", action="store_true", help="run wav2vec2 on the CPU (GPU memory saver)")
    ap.add_argument("--size", type=int, default=512, choices=SIZES, help="generation size of the animated square")
    ap.add_argument("--crop-only", action="store_true",
                    help="output only the animated square instead of the whole picture")
    ap.add_argument("--upscale", action="store_true",
                    help="sharpen the face with Real-ESRGAN to the picture's resolution (slower)")
    ap.add_argument("--selftest", action="store_true", help="load, render one clip, exit")
    args = ap.parse_args()
    if args.audio_cpu:
        log("GPU memory saver: audio analysis runs on the processor")
    if args.selftest:
        _selftest(args)
    threading.Thread(target=_load, args=(args,), daemon=True).start()
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
