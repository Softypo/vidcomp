"""AI body movement for a vidcomp avatar (runs in engines/motion/.venv, started
by the main app once per avatar, then exits so it holds no GPU memory).

LTX-Video 2B 0.9.8 distilled (Lightricks, LTXV Open Weights License) makes a
looping video of the picture; the head area is then pinned back to the
picture, because the talking-head renderer's videos play over it.

  python motion_engine.py JOB.json        run one job
  python motion_engine.py --selftest      check that everything loads

JOB.json:
  image     the avatar picture (PNG)
  changed   PNG map (white = the area the renderer changes, at low resolution)
  face      [x, y, w, h] or null
  style     ai_warp   the simple warp, redrawn by the AI (5 s)
            ai_calm   the AI breathing, first and last frame = the picture (5 s)
            ai_lively the same, 10 s: more movement
            (vidcomp shows these two as one style, "AI", with a Movement slider)
            own       a video made elsewhere (another AI video generator), given as
                      own_src: no model, so this style also runs in a renderer's
                      Python (anything with OpenCV, numpy and Pillow)
  strength  warp strength for ai_warp (1 = as the simple warp, x2 inside)
  seed      the random seed (another seed: another take)
  prompt    optional: another motion description from prompts.safetensors
            (for ai_calm / ai_lively; "gesture": a small hand gesture)
  cfg       prompt strength (classifier-free guidance), 1 to 3: above 1 the
            model follows the description more closely and is steered away
            from the "negative" one (camera moves, new objects, the head
            moves...); each step then runs the model twice
  out       the MP4 to write (24 fps, the picture's size)
  tight     true: changed is a face area the user drew; the body moves right
            outside it (an estimated area keeps a wider still band)
  raw       optional: an MKV that keeps the AI's own frames (lossless), before the head
            area is pinned (that last step depends on the renderer)
  reuse     true: take the frames from raw instead of making them again
            (switching renderers or moving the face area costs seconds)
  own_src   for own: the uploaded video (any format ffmpeg reads)
  speed     for own, optional: how fast it plays, 0.5 (half as fast, twice as long) to 2
  report    for own, optional: a JSON file to write how the video was fitted to the picture

The motion descriptions are encoded once with the model's T5 text encoder and
ship as prompts.safetensors, so the 19 GB encoder is never needed here.
"""
from __future__ import annotations

import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)                    # vidcomp.body: the warp and the masks
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

CKPT = os.path.join(HERE, "checkpoints", "ltxv-2b-0.9.8-distilled.safetensors")
PROMPTS = os.path.join(HERE, "prompts.safetensors")
# the distilled model's own schedule (from the checkpoint's metadata), x1000
TIMESTEPS = [1000, 993.7, 987.5, 981.2, 975, 909.4, 725, 421.9]
LONG_SIDE = 768
STYLES = {   # frames (24 fps, 8k+1), prompt
    "ai_warp": (121, "sway"),
    "ai_calm": (121, "breathe"),
    "ai_lively": (241, "breathe"),
}
OWN_LONG_SIDE = 1024     # an uploaded video is kept sharper than the model's 768
OWN_SECONDS = 12         # and at most this much of it is used (all its frames are held in memory;
                         # slowed down to 0.5x, the loop is twice as long)


def log(msg):
    print(f"[motion] {msg}", flush=True)


def load_pipe(need_gb: float):
    import torch
    from diffusers import (AutoencoderKLLTXVideo, FlowMatchEulerDiscreteScheduler, LTXConditionPipeline,
                           LTXVideoTransformer3DModel)
    if not os.path.isfile(CKPT):
        raise SystemExit("the AI movement model is not installed (Settings > Status, AI body movement)")
    if not torch.cuda.is_available():
        raise SystemExit("no CUDA GPU visible to PyTorch")
    t0 = time.time()
    tr = LTXVideoTransformer3DModel.from_single_file(CKPT, config=os.path.join(HERE, "config", "transformer"),
                                                     torch_dtype=torch.bfloat16)
    vae = AutoencoderKLLTXVideo.from_single_file(CKPT, config=os.path.join(HERE, "config", "vae"), torch_dtype=torch.bfloat16)
    sch = FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000, shift=1.0, use_dynamic_shifting=False)
    pipe = LTXConditionPipeline(scheduler=sch, vae=vae, text_encoder=None, tokenizer=None, transformer=tr)
    free = torch.cuda.mem_get_info()[0] / 2**30
    # other programs (the avatar renderer, a local language model) may hold GPU memory: fit around them
    if free >= need_gb:
        pipe.to("cuda")
        mode = "all on the GPU"
    elif free >= 6:
        pipe.enable_model_cpu_offload()
        mode = "model offload (slower)"
    else:
        pipe.enable_sequential_cpu_offload()
        mode = "sequential offload (much slower)"
    pipe.vae.enable_tiling()
    log(f"model loaded in {time.time() - t0:.0f} s; {free:.1f} GB GPU memory free: {mode}")
    return pipe


def generate(pipe, im, style, warp=None, seed=0, prompt=None, cfg=1.0):
    import numpy as np
    import torch
    from diffusers.pipelines.ltx.pipeline_ltx_condition import LTXVideoCondition
    from safetensors.torch import load_file
    frames, default = STYLES[style]
    prompt = prompt or default
    p = load_file(PROMPTS)
    if f"{prompt}.embeds" not in p:
        raise SystemExit(f"unknown motion description {prompt!r} (prompts.safetensors has {sorted(k[:-7] for k in p if k.endswith('.embeds'))})")
    guide = {}
    if cfg > 1:      # guidance: the description against the negative one
        guide = {"negative_prompt_embeds": p["negative.embeds"].to("cuda"),
                 "negative_prompt_attention_mask": p["negative.mask"].to("cuda")}
    if style == "ai_warp":
        conds = [LTXVideoCondition(video=warp, frame_index=0, strength=0.5)]
    else:
        conds = [LTXVideoCondition(image=im, frame_index=0)]
    conds.append(LTXVideoCondition(image=im, frame_index=frames - 1))      # ends on the picture: a seamless loop
    t0 = time.time()
    v = pipe(conditions=conds, prompt_embeds=p[f"{prompt}.embeds"].to("cuda"),
             prompt_attention_mask=p[f"{prompt}.mask"].to("cuda"),
             width=im.width, height=im.height, num_frames=frames, timesteps=TIMESTEPS, guidance_scale=float(cfg), **guide,
             decode_timestep=0.05, decode_noise_scale=0.025, image_cond_noise_scale=0.0,
             generator=torch.Generator("cuda").manual_seed(int(seed)), output_type="np").frames[0]
    log(f"generated {frames} frames at {im.width}x{im.height} ({prompt}, cfg {cfg:g}) in {time.time() - t0:.0f} s")
    return (np.clip(v, 0, 1) * 255).astype(np.uint8)[:-1]           # the last frame repeats the first


def _align(first, still):
    """The similarity transform (2x3) that puts a video frame onto the picture, from matching
    features; None if no trustworthy match (then the frame is used centred, as it is)."""
    import cv2
    import numpy as np
    g1, g2 = (cv2.cvtColor(x, cv2.COLOR_RGB2GRAY) for x in (first, still))
    orb = cv2.ORB_create(5000)
    k1, d1 = orb.detectAndCompute(g1, None)
    k2, d2 = orb.detectAndCompute(g2, None)
    if d1 is None or d2 is None or len(k1) < 20 or len(k2) < 20:
        return None, "too few details to line it up"
    pairs = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(d1, d2, k=2)
    good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < 0.75 * p[1].distance]
    if len(good) < 20:
        return None, f"only {len(good)} matching points"
    src = np.float32([k1[m.queryIdx].pt for m in good])
    dst = np.float32([k2[m.trainIdx].pt for m in good])
    M, inl = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=3.0)
    n = int(inl.sum()) if inl is not None else 0
    if M is None or n < 15:
        return None, f"only {n} points agree"
    scale = float(np.hypot(M[0, 0], M[1, 0]))
    angle = float(np.degrees(np.arctan2(M[1, 0], M[0, 0])))
    # the video must cover (nearly) all of the picture: map the picture's corners back into the video
    h, w = still.shape[:2]
    inv = cv2.invertAffineTransform(M)
    corners = np.float32([[0, 0], [w, 0], [0, h], [w, h]]) @ inv[:, :2].T + inv[:, 2]
    fh, fw = first.shape[:2]
    out = max(0.0, -corners[:, 0].min(), corners[:, 0].max() - fw, -corners[:, 1].min(), corners[:, 1].max() - fh) * scale
    if not (0.5 < scale < 2.0) or abs(angle) > 10 or out > 0.08 * max(w, h):
        return None, f"the match looks wrong (scale {scale:.2f}, {angle:.1f} degrees, {out:.0f} px short)"
    return M, f"lined up with the picture ({n} points, scale {scale:.3f}, shift {M[0, 2]:.0f},{M[1, 2]:.0f} px)"


def _src_fps(src):
    """The rate to decode a video at: its own frame rate (so no frame is dropped or repeated
    unevenly), halved, thirded... above 30 frames/s (an even pick, and fewer frames to hold)."""
    import math
    import re
    import subprocess
    from vidcomp import body
    r = subprocess.run([body._ffmpeg(), "-hide_banner", "-i", src], capture_output=True,
                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    err = r.stderr.decode(errors="replace")
    m = re.search(r"Video:.*?, ([\d.]+)(k?) fps", err) or re.search(r"Video:.*?, ([\d.]+)(k?) tbr", err)
    fps = float(m[1]) * (1000 if m[2] else 1) if m else 24.0
    if not 5 <= fps <= 240:
        return 24.0
    return fps / math.ceil(fps / 30) if fps > 30 else fps


def _retime(v, step):
    """Frames taken every `step` source frames (step 0.5: twice as many, a slower video; 2: every
    other one, a faster one). The frames in between are made by following the motion (optical
    flow), so a slowed-down video stays smooth instead of repeating or double-exposing frames."""
    import cv2
    import numpy as np
    n, h, w = v.shape[:3]
    count = int((n - 1) / step + 1e-6) + 1
    sw, sh = max(16, w // 2), max(16, h // 2)
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    gray = lambda f: cv2.cvtColor(cv2.resize(f, (sw, sh), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)
    gy, gx = np.mgrid[0:h, 0:w].astype(np.float32)
    out = np.empty((count, h, w, 3), np.uint8)
    have, fx, fy = -1, None, None
    for k in range(count):
        x = k * step
        i = min(int(x + 1e-6), n - 1)
        t = x - i
        if t < 0.02 or i >= n - 1:
            out[k] = v[i]
            continue
        if t > 0.98:
            out[k] = v[i + 1]
            continue
        if have != i:                                   # frame i -> i + 1: v[i](p) ~ v[i+1](p + flow(p))
            fl = cv2.GaussianBlur(dis.calc(gray(v[i]), gray(v[i + 1]), None), (0, 0), 1.5)
            fx, fy = cv2.resize(fl[..., 0], (w, h)) * (w / sw), cv2.resize(fl[..., 1], (w, h)) * (h / sh)
            have = i
        a = cv2.remap(v[i], gx - t * fx, gy - t * fy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        b = cv2.remap(v[i + 1], gx + (1 - t) * fx, gy + (1 - t) * fy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        out[k] = cv2.addWeighted(a, 1 - t, b, t, 0)
    return out


def load_own(src, im, max_seconds=OWN_SECONDS, speed=1.0):
    """A video made elsewhere as this avatar's AI frames: 24 frames/s, its first max_seconds, played
    at `speed` (0.5 = half as fast, so twice as long), placed on the picture (cropped to its shape,
    or lined up with it by matching features, so a generator that reframed or added borders still
    fits), its colours matched to the picture, and its ends crossfaded when it does not end where
    it starts, so it loops."""
    import subprocess
    import cv2
    import numpy as np
    from PIL import Image
    from vidcomp import body
    w, h = im.size
    still = np.asarray(im)
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    rate = _src_fps(src)
    # decoded large enough to cover the picture, keeping the video's own shape (ffmpeg applies its rotation)
    vf = f"fps={rate:.4f},scale={w}:{h}:force_original_aspect_ratio=increase:flags=lanczos,setsar=1"
    probe = os.path.join(os.path.dirname(os.path.abspath(src)), "own_first.png")
    r = subprocess.run([body._ffmpeg(), "-loglevel", "error", "-y", "-i", src, "-an", "-vf", vf, "-frames:v", "1", probe],
                       capture_output=True, creationflags=flags)
    if r.returncode != 0 or not os.path.isfile(probe):
        raise SystemExit(f"ffmpeg cannot read the video: {r.stderr.decode(errors='replace')[-300:]}")
    with Image.open(probe) as f0:
        fw, fh = f0.size
        first = np.asarray(f0.convert("RGB"))
    os.remove(probe)
    M, how = _align(first, still)
    info = {"aligned": M is not None, "fit": how}
    if M is None:     # centred, cropped to the picture's shape
        log(f"own video: placed centred ({how})")
        M = np.float32([[1, 0, -(fw - w) / 2], [0, 1, -(fh - h) / 2]])
    else:
        log(f"own video: {how}")
    # where the video does not reach (a generator that zoomed in a little): the picture, with a soft edge
    cov = cv2.warpAffine(np.ones((fh, fw), np.float32), M, (w, h), flags=cv2.INTER_LINEAR, borderValue=0)
    info["covered"] = round(float((cov > 0.5).mean()), 3)
    if info["covered"] < 0.995:     # (a sub-pixel fringe from scaling: the edge pixels repeat instead)
        cov = cv2.GaussianBlur(cv2.erode(cov, np.ones((9, 9), np.uint8)), (0, 0), 6)[..., None]
        log(f"own video: it covers {info['covered']:.0%} of the picture; the picture fills the rest")
    else:
        cov = None
    interp = cv2.INTER_AREA if M[0, 0] < 1 else cv2.INTER_CUBIC
    place = lambda f: cv2.warpAffine(f, M, (w, h), flags=interp, borderMode=cv2.BORDER_REPLICATE)
    # colours: the first frame's levels per channel onto the picture's (generators often shift them a
    # little), measured where the video shows
    sel = (cov[..., 0] > 0.99).reshape(-1) if cov is not None else slice(None)
    a, b = place(first).reshape(-1, 3)[sel].astype(np.float32), still.reshape(-1, 3)[sel].astype(np.float32)
    gain = np.clip(b.std(0) / np.maximum(a.std(0), 1e-3), 0.8, 1.25)
    off = b.mean(0) - a.mean(0) * gain
    lut = None
    if np.abs(gain - 1).max() > 0.02 or np.abs(off).max() > 2:
        lut = np.clip(np.arange(256, dtype=np.float32)[:, None] * gain + off, 0, 255).round().astype(np.uint8)
        log(f"own video: colours matched to the picture (gain {np.round(gain, 3).tolist()}, offset {np.round(off, 1).tolist()})")
    p = subprocess.Popen([body._ffmpeg(), "-loglevel", "error", "-i", src, "-t", str(max_seconds), "-an", "-vf", vf,
                          "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE, creationflags=flags)
    frames, size = [], fw * fh * 3
    while True:
        b = p.stdout.read(size)
        if len(b) < size:
            break
        f = place(np.frombuffer(b, np.uint8).reshape(fh, fw, 3))
        if lut is not None:
            f = np.stack([lut[f[..., c], c] for c in range(3)], -1)
        if cov is not None:
            f = (f * cov + still * (1 - cov)).round().astype(np.uint8)
        frames.append(f)
    p.wait()
    if len(frames) < max(3, rate / 2):
        raise SystemExit("the video is too short (it needs at least half a second)")
    v = np.stack(frames)
    del frames
    # to 24 frames/s at the speed asked for: a source frame every rate * speed / 24 frames
    speed = max(0.25, min(4.0, float(speed or 1.0)))
    step = rate * speed / 24
    if abs(step - 1) > 1e-3:
        log(f"own video: {len(v)} frames at {rate:g} frames/s, played at {speed:g}x: "
            f"{(len(v) - 1) / step / 24:.1f} s at 24 frames/s" + (", the frames in between follow the motion" if step < 1 else ""))
        v = _retime(v, step)
    elif speed != 1:
        log(f"own video: played at {speed:g}x")
    # the loop's seam: how far the last frame is from the first, against an ordinary step between frames
    small = v[:, ::8, ::8].astype(np.float32).mean(-1)
    step = float(np.median(np.abs(np.diff(small, axis=0)).mean((1, 2)))) + 0.05
    seam = float(np.abs(small[-1] - small[0]).mean())
    if seam < 0.5 * step:           # the generator ended on the first frame: it would show twice
        v = v[:-1]
        log("own video: it ends where it starts, a seamless loop")
    elif seam > 2 * step:
        n = max(2, min(12, len(v) // 4))      # up to half a second
        t = (np.arange(1, n + 1, dtype=np.float32) / (n + 1))[:, None, None, None]
        mix = (v[-n:].astype(np.float32) * (1 - t) + v[:n].astype(np.float32) * t).round().astype(np.uint8)
        v = np.concatenate([mix, v[n:-n]])     # the end now runs into the start
        log(f"own video: its end differs from its start ({seam:.1f} vs {step:.1f} per frame): crossfaded over {n} frames")
        info["crossfaded"] = True
    info["seconds"] = round(len(v) / 24, 1)
    log(f"own video: {len(v)} frames ({len(v) / 24:.1f} s) at {w}x{h}")
    return v, info


def head_lock(frames, still, lock):
    """Pull the AI frames back into line with the picture around the head
    (lock = 1 there, easing to 0 further out), so the talking head placed
    on top meets a neck, hair and shoulders where it expects them."""
    import cv2
    import numpy as np
    h, w = still.shape[:2]
    sw, sh = w // 2, h // 2
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    g0 = cv2.cvtColor(cv2.resize(still, (sw, sh), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)
    flows = []
    for f in frames:
        g = cv2.cvtColor(cv2.resize(f, (sw, sh), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)
        fl = dis.calc(g0, g, None)                       # picture(p) ~ frame(p + flow(p))
        flows.append(cv2.GaussianBlur(fl, (0, 0), 6))
    flows = np.stack(flows)
    # smooth over time too (no jitter), wrapping around: the loop is seamless
    flows = (np.roll(flows, 1, 0) + 2 * flows + np.roll(flows, -1, 0)) / 4
    gy, gx = np.mgrid[0:h, 0:w].astype(np.float32)
    out = []
    for f, fl in zip(frames, flows):
        fl = cv2.resize(fl, (w, h)) * 2 * lock[..., None]
        out.append(cv2.remap(f, gx + fl[..., 0], gy + fl[..., 1], cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE))
    return out


def _save_raw(path, v, w, h):
    """Keep the frames before the head is pinned (lossless), to redo only that step later."""
    from vidcomp import body
    enc = body.Encoder(path, w, h, fps=24, lossless=True)
    try:
        for f in v:
            enc.write(f)
        enc.close()
    except BaseException:
        enc.abort()
        raise


def run(job):
    import cv2
    import numpy as np
    from PIL import Image
    from vidcomp import body
    t0 = time.time()
    style = job["style"]
    own = style == "own"
    frames_n = 0 if own else STYLES[style][0]
    img = Image.open(job["image"]).convert("RGB")
    W, H = img.size
    changed = np.asarray(Image.open(job["changed"]).convert("L")) > 127
    tight = bool(job.get("tight"))
    if own:     # any size: no model to fit
        s = min(1.0, OWN_LONG_SIDE / max(W, H))
        w, h = max(32, round(W * s / 2) * 2), max(32, round(H * s / 2) * 2)
    else:
        s = LONG_SIDE / max(W, H)
        w, h = max(32, round(W * s / 32) * 32), max(32, round(H * s / 32) * 32)
    im = img.resize((w, h), Image.LANCZOS)
    face = job.get("face")
    face_g = [face[0] * w / W, face[1] * h / H, face[2] * w / W, face[3] * h / H] if face else None
    raw = job.get("raw")
    if job.get("reuse") and raw and os.path.isfile(raw):
        v = body._frames(raw, w, h, as_float=False)
        log(f"reusing the AI frames of {os.path.basename(raw)} ({len(v)} frames)")
    elif own:
        v, info = load_own(job["own_src"], im, speed=float(job.get("speed") or 1.0))
        if job.get("report"):        # how it was fitted, for the avatar's card
            with open(job["report"], "w", encoding="utf-8") as f:
                json.dump(info, f)
        if raw:
            _save_raw(raw, v, w, h)
    else:
        warp = None
        if style == "ai_warp":
            warp = [Image.fromarray(f) for f in body.warp_frames(im, changed, face_g,
                                                                  2.0 * float(job.get("strength", 1.0)),
                                                                  frames_n - 1, body.motion_one_breath, tight)] + [im]
        cfg = max(1.0, min(3.0, float(job.get("cfg") or 1.0)))
        pipe = load_pipe((13 if frames_n > 121 else 10) + (3 if cfg > 1 else 0))   # guidance: twice the batch
        v = generate(pipe, im, style, warp, job.get("seed", 0), job.get("prompt"), cfg)
        del pipe
        if raw:
            _save_raw(raw, v, w, h)
    _, weight_g = body._masks(changed, (w, h), tight)
    lock = np.sqrt(np.clip(1 - weight_g, 0, 1)).astype(np.float32)
    v = head_lock(list(v), np.asarray(im), lock)
    # full size: the picture where the renderer's videos show (and around them), the AI frames elsewhere
    _, weight = body._masks(changed, (W, H), tight)
    wt = weight[..., None]
    still = np.asarray(img, np.float32)
    enc = body.Encoder(job["out"], W, H, fps=24)
    try:
        for f in v:
            up = cv2.resize(f, (W, H), interpolation=cv2.INTER_CUBIC).astype(np.float32)
            enc.write((still * (1 - wt) + up * wt).round().clip(0, 255).astype(np.uint8))
        enc.close()
    except BaseException:
        enc.abort()
        raise
    log(f"done: {len(v)} frames ({len(v) / 24:.0f} s loop) in {time.time() - t0:.0f} s")


def selftest():
    import numpy as np
    from PIL import Image
    import tempfile
    tmp = tempfile.mkdtemp(prefix="vidcomp_motion_")
    img = Image.new("RGB", (320, 480), (180, 160, 150))
    img.save(os.path.join(tmp, "image.png"))
    ch = np.zeros((256, 171), np.uint8)
    ch[20:110, 50:120] = 255
    Image.fromarray(ch).save(os.path.join(tmp, "changed.png"))
    job = {"image": os.path.join(tmp, "image.png"), "changed": os.path.join(tmp, "changed.png"), "face": [110, 60, 100, 100],
           "style": "ai_calm", "seed": 0, "out": os.path.join(tmp, "out.mp4")}
    run(job)
    log(f"SELFTEST OK ({os.path.getsize(job['out'])} bytes)")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--selftest":
        selftest()
    elif len(sys.argv) > 1:
        with open(sys.argv[1], encoding="utf-8") as f:
            run(json.load(f))
    else:
        print(__doc__)
