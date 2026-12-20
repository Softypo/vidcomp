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
  strength  warp strength for ai_warp (1 = as the simple warp, x2 inside)
  seed      the random seed (another seed: another take)
  prompt    optional: another motion description from prompts.safetensors
            (for ai_calm / ai_lively; "cross_arms": the arms cross and uncross)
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


def run(job):
    import cv2
    import numpy as np
    from PIL import Image
    from vidcomp import body
    t0 = time.time()
    style = job["style"]
    frames_n, _ = STYLES[style]
    img = Image.open(job["image"]).convert("RGB")
    W, H = img.size
    changed = np.asarray(Image.open(job["changed"]).convert("L")) > 127
    tight = bool(job.get("tight"))
    s = LONG_SIDE / max(W, H)
    w, h = max(32, round(W * s / 32) * 32), max(32, round(H * s / 32) * 32)
    im = img.resize((w, h), Image.LANCZOS)
    face = job.get("face")
    face_g = [face[0] * w / W, face[1] * h / H, face[2] * w / W, face[3] * h / H] if face else None
    raw = job.get("raw")
    if job.get("reuse") and raw and os.path.isfile(raw):
        v = body._frames(raw, w, h, as_float=False)
        log(f"reusing the AI frames of {os.path.basename(raw)} ({len(v)} frames)")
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
            enc = body.Encoder(raw, w, h, fps=24, lossless=True)
            try:
                for f in v:
                    enc.write(f)
                enc.close()
            except BaseException:
                enc.abort()
                raise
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
