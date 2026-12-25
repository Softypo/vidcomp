"""Avatar images, their idle loops, and the avatar renderer process.

Two renderers share one HTTP interface (/health, /render, /idle, /prepare,
/prefetch), each in its own engine folder and venv:
  ditto      DITTO (always installed): sharp, keeps the original picture
  flashhead  SoulX-FlashHead Lite (optional install): livelier face, 512x512
  aura       Kyutai AURA (optional install): 576 px (AURA-1.3B) or 720p (AURA-5B)
FlashHead and AURA animate a box around the face and blend it back into the
picture ("boxed" renderers); DITTO animates the picture itself.
Settings > Avatars picks one (config avatar.engine). Idle loops are kept per
renderer, so switching back and forth does not re-render them.

Body movement (vidcomp/body.py): after an idle loop, a looping video of the
whole picture breathing is made for the same renderer, with a mask of the
area the renderer's videos change; the page plays the renderer's videos on
top, masked, so only the head comes from them.
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import threading
import time
import uuid

import httpx

from . import body, config, faces, gpu, paths
from .log import log
from .procs import EngineProcess

MAX_SIDE = 1024


def _cfg():
    return config.section("avatar", default={}) or {}


def _warmup_image():
    items = list_all()
    return image_path(items[0]["id"]) if items else ""


def _fh_cfg():
    return _cfg().get("flashhead") or {}


def _aura_cfg():
    return _cfg().get("aura") or {}


def aura_model() -> str:
    m = str(_aura_cfg().get("model", "1.3b")).lower()
    return m if m in ("1.3b", "5b") else "1.3b"


def aura_has(model: str) -> bool:
    """The AURA model's files are downloaded (the 5B one is a separate, optional download)."""
    ck = os.path.join(paths.ENGINES, "aura", "checkpoints")
    need = [f"aura-{model}.safetensors"] + (["Wan2.2_VAE.pth", os.path.join("wav2vec2-large-xlsr-53-english", "model.safetensors")]
                                           if model == "5b" else ["Wan2.1_VAE.pth"])
    return all(os.path.isfile(os.path.join(ck, f)) for f in need)


DITTO = EngineProcess(
    "ditto", "ditto_server.py",
    args_fn=lambda: ["--port", str(_cfg().get("port", 8902)), "--decoder", str(_cfg().get("decoder", "auto")),
                     "--warmup", _warmup_image()] + (["--audio-cpu"] if gpu.saver() else []),
    port_fn=lambda: int(_cfg().get("port", 8902)),
    start_timeout=1800,  # first start builds the TensorRT engine
)

FLASHHEAD = EngineProcess(
    "flashhead", "flashhead_server.py",
    args_fn=lambda: ["--port", str(_fh_cfg().get("port", 8903)), "--warmup", _warmup_image(),
                     "--steps", str(_fh_cfg().get("steps", 4))]
                    + ([] if _fh_cfg().get("compile", True) else ["--no-compile"])
                    + ([] if _fh_cfg().get("full_frame", True) else ["--crop-only"])
                    + (["--upscale"] if _fh_cfg().get("upscale", False) else [])
                    + (["--audio-cpu"] if gpu.saver() else []),
    port_fn=lambda: int(_fh_cfg().get("port", 8903)),
    start_timeout=1800,  # first start compiles the model for this GPU
)

AURA = EngineProcess(
    "aura", "aura_server.py",
    args_fn=lambda: ["--port", str(_aura_cfg().get("port", 8904)), "--warmup", _warmup_image(),
                     "--model", aura_model(), "--steps", str(_aura_cfg().get("steps", 4))]
                    + ([] if _aura_cfg().get("compile", True) else ["--no-compile"])
                    + (["--int8"] if _aura_cfg().get("int8", True) else [])
                    + (["--kv8"] if _aura_cfg().get("kv8", True) else [])
                    + (["--light-decoder"] if _aura_cfg().get("light_decoder", False) else [])
                    + (["--sage"] if _aura_cfg().get("sage", False) else [])
                    # (8-bit math only pays off compiled: torch.compile fuses its extra steps)
                    + (["--int8-math"] if _aura_cfg().get("int8", True) and _aura_cfg().get("compile", True)
                       and _aura_cfg().get("int8_math", True) else [])
                    + ([] if _aura_cfg().get("int8_rotate", True) else ["--no-rotate"])
                    + ["--min-steps", str(_aura_cfg().get("min_steps", 3))]
                    + ([] if _aura_cfg().get("full_frame", True) else ["--crop-only"])
                    + (["--audio-cpu"] if gpu.saver() else []),
    port_fn=lambda: int(_aura_cfg().get("port", 8904)),
    start_timeout=1800,  # first start compiles the model for this GPU
)

PROCS = {"ditto": DITTO, "flashhead": FLASHHEAD, "aura": AURA}
LABELS = {"ditto": "DITTO", "flashhead": "FlashHead Lite", "aura": "AURA"}
BOXED = ("flashhead", "aura")   # animate a box around the face, blended back into the picture


def label(eng: str) -> str:
    return f"AURA-{aura_model().upper()}" if eng == "aura" else LABELS[eng]


_UNLOADED = {"on": False}     # the user unloaded the renderer (Settings > Status); the next reply loads it


def unload():
    """Stop the avatar renderer to free its GPU memory, until the next reply (or load())."""
    _UNLOADED["on"] = True
    PROCS[engine()].stop()
    log.info(f"avatar renderer unloaded: {label(engine())}")


def load():
    _UNLOADED["on"] = False
    p = PROCS[engine()]
    threading.Thread(target=lambda: p.ensure(wait=False), daemon=True).start()


def wanted_engine() -> str:
    e = str(_cfg().get("engine", "ditto")).lower()
    return e if e in PROCS else "ditto"


def usable(e: str) -> bool:
    """Installed, with its models (for AURA: the chosen model's files)."""
    return PROCS[e].installed() and (e != "aura" or aura_has(aura_model()))


def engine() -> str:
    """The renderer in use: the chosen one, or (if that is not installed) DITTO, or another one that is."""
    e = wanted_engine()
    if usable(e):
        return e
    return next((n for n in PROCS if usable(n)), "ditto")


# What uninstalling removes: everything the installer downloaded or built, never the files that come
# with vidcomp (the engine's server script and package list), so the Status page can install it again.
_REMOVE = {
    "ditto": [".venv", "src", "checkpoints", "trt_cache", "tmp", "__pycache__"],
    "flashhead": [".venv", "src", "checkpoints", "compile_cache", "__pycache__"],
    "aura": [".venv", "src", "checkpoints", "taehv", "compile_cache", "__pycache__"],
    "aura5b": [os.path.join("checkpoints", "aura-5b.safetensors"), os.path.join("checkpoints", "Wan2.2_VAE.pth"),
               os.path.join("checkpoints", "wav2vec2-large-xlsr-53-english")],
}
# download records the model downloads leave in the shared model cache (a few KB)
_HF_STUBS = {"flashhead": ["models--Soul-AILab--SoulX-FlashHead-1_3B"],
             "aura": ["models--jonatasgrosman--wav2vec2-large-xlsr-53-english"],
             "aura5b": ["models--jonatasgrosman--wav2vec2-large-xlsr-53-english"]}
DITTO_REMOVED = os.path.join(paths.ENGINES, "ditto", "uninstalled.txt")   # install.bat then skips DITTO


def _rel(p: str) -> str:
    try:
        return os.path.relpath(p, paths.ROOT)
    except ValueError:      # another drive
        return p


def in_use_block(name: str) -> str:
    """Why `name` (ditto, flashhead, aura or aura5b) cannot be uninstalled now, or ""."""
    eng = engine()
    if name == "aura5b":
        return "AURA-5B is the renderer in use" if eng == "aura" and aura_model() == "5b" else ""
    if name == eng:
        return f"{LABELS[name]} is the renderer in use: choose another one in Settings > Avatars first"
    return ""


def uninstall(name: str, say=log.info) -> int:
    """Delete an avatar renderer's downloaded and built files (or AURA-5B's model). Returns the bytes freed."""
    import stat
    base = "aura" if name == "aura5b" else name
    if name != "aura5b":
        PROCS[base].stop()
    root = os.path.join(paths.ENGINES, base)
    targets = [os.path.join(root, t) for t in _REMOVE[name]]
    targets += [os.path.join(paths.HF_HOME, "hub", s) for s in _HF_STUBS.get(name, [])]

    def size(p):
        """(bytes deleting p releases, bytes of files also linked elsewhere: the package cache)"""
        own = shared = 0
        for d, _, files in [(os.path.dirname(p), None, [os.path.basename(p)])] if os.path.isfile(p) else os.walk(p):
            for f in files:
                try:
                    st = os.lstat(os.path.join(d, f))
                except OSError:
                    continue
                if st.st_nlink > 1:
                    shared += st.st_size
                else:
                    own += st.st_size
        return own, shared

    def unlock(fn, p, _exc):          # read-only files (git checkouts, some packages)
        try:
            os.chmod(p, stat.S_IWRITE)
            fn(p)
        except OSError:
            pass

    freed, cached, left = 0, 0, []
    for t in targets:               # the environment first: from then on the renderer counts as not installed
        if not os.path.exists(t):
            continue
        say(f"Removing {_rel(t)}")
        n, shared = size(t)
        cached += shared
        if os.path.isdir(t):
            shutil.rmtree(t, onexc=unlock) if sys.version_info >= (3, 12) else shutil.rmtree(t, onerror=unlock)
        else:
            try:
                os.remove(t)
            except OSError:
                pass
        if os.path.exists(t):
            left.append(_rel(t))
            n -= size(t)[0]
        freed += n
    if base == "ditto":
        with open(DITTO_REMOVED, "w", encoding="utf-8") as f:
            f.write("DITTO was uninstalled in Settings > Status; install.bat leaves it out until it is installed "
                    "again there, or with install.bat -Ditto.\n")
    log.info(f"{name} uninstalled ({freed / 2**30:.1f} GB freed)")
    if cached > 0.5 * 2**30:
        say(f"About {cached / 2**30:.1f} GB of its packages stay in vidcomp's package cache (.cache\\uv), shared "
            "with the app and its other parts; they make a later install quicker.")
    if left:
        raise RuntimeError("Some files are in use and were left: " + ", ".join(left)
                           + ". Close what uses them (or restart vidcomp) and uninstall again.")
    return freed


def proc() -> EngineProcess:
    return PROCS[engine()]

_lock = threading.Lock()
_idle_queue: list[tuple[str, bool]] = []     # (avatar id, render the idle loop again)
_idle_cv = threading.Condition()


def _dir(aid: str) -> str:
    safe = "".join(c for c in (aid or "") if c.isalnum() or c in "-_")
    if not safe:
        raise ValueError(f"invalid avatar id {aid!r}")
    return os.path.join(paths.AVATARS, safe)


def image_path(aid: str) -> str:
    return os.path.join(_dir(aid), "image.png")


# Each avatar has one idle loop and one body loop (made from it, with the mask of where the renderer's
# videos show), whichever renderer made them (meta "idle_engine"): switching the renderer keeps them,
# and Redo idle on the avatar's card makes them again with the renderer in use. (The `eng` arguments
# are kept for the callers; the files no longer depend on it.)
def idle_path(aid: str, eng: str | None = None) -> str:
    return os.path.join(_dir(aid), "idle.mp4")


def body_path(aid: str, eng: str | None = None) -> str:
    return os.path.join(_dir(aid), "body.mp4")


def mask_path(aid: str, eng: str | None = None) -> str:
    return os.path.join(_dir(aid), "mask.png")


def area_mask_path(aid: str) -> str:
    return os.path.join(_dir(aid), "mask_area.png")


_area_lock = threading.Lock()


def _area_mask(aid: str, m: dict) -> str | None:
    """The drawn face area as an overlay mask, for when there is no body loop (body movement off,
    or its loop not made yet): the renderer's videos then show only there, over the still picture,
    as they do over a body loop. None without a drawn area."""
    area = face_area(m)
    if not area:
        return None
    p = area_mask_path(aid)
    sig = f"v{body.VERSION}|{','.join(map(str, area))}|{int(os.path.getmtime(image_path(aid)))}"
    with _area_lock:
        if _meta(aid).get("area_mask_sig") != sig or not os.path.isfile(p):
            from PIL import Image
            img = Image.open(image_path(aid)).convert("RGB")
            body.save_mask(body.analyse(img, None, None, area, exact=True), img.size, p)
            mm = _meta(aid)
            mm["area_mask_sig"] = sig
            _save_meta(aid, mm)
    return p


def ai_raw_path(aid: str) -> str:
    """The AI's own frames, shared by the renderers (only the head pinning differs)."""
    return os.path.join(_dir(aid), "body_ai_raw.mkv")


def own_raw_path(aid: str) -> str:
    """An uploaded body video, converted (placed on the picture, 24 fps), before the head is pinned."""
    return os.path.join(_dir(aid), "body_own_raw.mkv")


def own_src_path(aid: str, m: dict | None = None) -> str | None:
    """The uploaded body video as it came, if there is one."""
    f = (m if m is not None else _meta(aid)).get("body_own", {}).get("file")
    p = os.path.join(_dir(aid), f) if f else None
    return p if p and os.path.isfile(p) else None


# body movement styles: simple = the warp (vidcomp/body.py); ai_* = engines/motion (LTX-Video);
# own = a video made elsewhere (another AI video generator), uploaded on the avatar's card
BODY_STYLES = ("off", "simple", "ai_warp", "ai", "own")
OWN_VIDEO_TYPES = (".mp4", ".mov", ".webm", ".mkv", ".avi", ".m4v", ".gif")
OWN_VIDEO_MAX_MB = 500
# the "ai" style's Movement slider: the motion engine's style for each step. The loop's length is
# what reliably changes how much the AI moves (other prompts and extra pinned frames did not:
# a take either barely moves or the AI invents an action), so there are two steps.
AI_LEVELS = {1: "ai_calm", 2: "ai_lively"}
_OLD_AI = {"ai_calm": 1, "ai_lively": 2}     # styles of their own before the slider
# the "ai" style's Motion: a description in engines/motion/prompts.safetensors
# (an avatar set to the earlier "cross_arms" falls back to breathing)
AI_PROMPTS = {"breathe": "Breathing", "gesture": "Hand gesture"}
AI_CFGS = (1, 2, 3)     # prompt strength (CFG) of both AI styles
MOTION_PY = paths.engine_python("motion")
MOTION_CKPT = os.path.join(paths.ENGINES, "motion", "checkpoints", "ltxv-2b-0.9.8-distilled.safetensors")


def motion_installed() -> bool:
    return os.path.isfile(MOTION_PY) and os.path.isfile(MOTION_CKPT)


def body_style(m: dict) -> str:
    """The chosen style (avatars from before the styles: by their strength)."""
    st = m.get("body_style")
    if st in _OLD_AI:
        return "ai"
    if st in BODY_STYLES:
        return st
    return "simple" if float(m.get("body_motion", 1.0)) > 0 else "off"


def ai_level(m: dict) -> int:
    """The "ai" style's movement: 1 calm (5 s), 2 lively (10 s)."""
    if m.get("body_style") in _OLD_AI:
        return _OLD_AI[m["body_style"]]
    try:
        return max(1, min(len(AI_LEVELS), int(m.get("body_level", 1))))
    except (TypeError, ValueError):
        return 1


def ai_prompt(m: dict) -> str:
    p = m.get("body_prompt")
    return p if p in AI_PROMPTS else "breathe"


def ai_cfg(m: dict) -> int:
    try:
        return int(m.get("body_cfg", 1)) if int(m.get("body_cfg", 1)) in AI_CFGS else 1
    except (TypeError, ValueError):
        return 1


def _ai_extra(m: dict, st: str) -> str:
    """The AI settings for a signature: nothing at the defaults, so loops made before them stay current."""
    s = f"|{ai_prompt(m)}" if st != "ai_warp" and ai_prompt(m) != "breathe" else ""
    return s + (f"|cfg{ai_cfg(m)}" if ai_cfg(m) != 1 else "")


def _set_ai(m: dict, prompt: str | None, cfg) -> bool:
    """Store the AI style's motion and prompt strength from the page; True if either changed."""
    before = (ai_prompt(m), ai_cfg(m))
    if prompt in AI_PROMPTS:
        m["body_prompt"] = prompt
    if cfg is not None and int(cfg) in AI_CFGS:
        m["body_cfg"] = int(cfg)
    return (ai_prompt(m), ai_cfg(m)) != before


OWN_SPEEDS = (0.5, 2.0)     # an uploaded video's playback speed: half as fast to twice as fast


def own_speed(m: dict) -> float:
    try:
        return round(max(OWN_SPEEDS[0], min(OWN_SPEEDS[1], float(m.get("body_speed", 1.0)))), 2)
    except (TypeError, ValueError):
        return 1.0


def _set_speed(m: dict, speed) -> bool:
    """Store an uploaded video's playback speed from the page; True if it changed."""
    if speed is None:
        return False
    before = own_speed(m)
    m["body_speed"] = float(speed)
    m["body_speed"] = own_speed(m)
    return own_speed(m) != before


def _style_used(m: dict) -> str:
    """The style actually made, as the motion engine names it: the AI styles need
    their install, else the simple warp."""
    st = body_style(m)
    if st.startswith("ai") and not motion_installed():
        return "simple"
    if st == "own" and not m.get("body_own"):
        return "simple"            # no video uploaded yet
    return AI_LEVELS[ai_level(m)] if st == "ai" else st


def _set_style(m: dict, style: str | None, level) -> bool:
    """Store a style and movement level from the page (old style names too); True if it changed."""
    if style in _OLD_AI:
        style, level = "ai", _OLD_AI[style]
    before = (body_style(m), ai_level(m))
    if style in BODY_STYLES:
        m["body_style"] = style
    elif m.get("body_style") in _OLD_AI:
        m["body_style"] = "ai"
    if level is not None or before[0] == "ai":
        m["body_level"] = max(1, min(len(AI_LEVELS), int(level if level is not None else before[1])))
    return (body_style(m), ai_level(m) if body_style(m) == "ai" else 0) != \
        (before[0], before[1] if before[0] == "ai" else 0)


def _body_wanted(eng: str, m: dict) -> bool:
    """Body movement needs the renderer's videos to be the whole picture."""
    return _style_used(m) != "off" and _full_frame(eng)


def _full_frame(eng: str) -> bool:
    """The renderer's videos are the whole picture (DITTO always; FlashHead and AURA by their setting)."""
    if eng == "flashhead":
        return bool(_fh_cfg().get("full_frame", True))
    if eng == "aura":
        return bool(_aura_cfg().get("full_frame", True))
    return True


def _body_sig(aid: str, eng: str, m: dict) -> str:
    """What a body loop depends on: its own settings and the idle loop it was made from."""
    try:
        t = int(os.path.getmtime(idle_path(aid, eng)))
    except OSError:
        t = 0
    st = _style_used(m)
    extra = f"|seed{int(m.get('body_seed', 1))}{_ai_extra(m, st)}" if st.startswith("ai_") else ""
    if st == "own":      # another upload or speed: another loop
        extra = f"|{m['body_own'].get('t', 0)}" + (f"|x{own_speed(m)}" if own_speed(m) != 1 else "")
    if face_area(m):    # "t": the body moves right outside a drawn area (it used to keep a wide still band)
        extra += "|areat" + ",".join(map(str, face_area(m)))
    return f"v{body.VERSION}|{st}{extra}|{float(m.get('body_motion', 1.0))}|{m.get('idle_sig', '')}|{t}"


def _body_fresh(aid: str, eng: str, m: dict) -> bool:
    return (os.path.isfile(body_path(aid, eng)) and os.path.isfile(mask_path(aid, eng))
            and m.get("body_sig") == _body_sig(aid, eng, m))


FACE_VERSION = 1    # bump to look for faces again after a detector change


def face_area(m: dict) -> list[int] | None:
    """The face area the user drew (x, y, w, h in picture pixels): what the
    renderer animates and shows; the body loop moves the rest. None = automatic."""
    a = m.get("face_area")
    return [int(v) for v in a] if isinstance(a, list) and len(a) == 4 else None


# AURA's training sizes, {height / width: (height, width)} (engines/aura/src/aura/configs.py)
AURA_BUCKETS = {
    "1.3b": {0.67: (512, 768), 1.00: (576, 576)},
    "5b": {0.22: (448, 2048), 0.29: (512, 1792), 0.36: (576, 1600), 0.45: (640, 1408), 0.55: (704, 1280),
           0.63: (768, 1216), 0.76: (832, 1088), 0.88: (896, 1024), 1.00: (960, 960), 1.14: (1024, 896),
           1.31: (1088, 832), 1.50: (1152, 768), 1.58: (1216, 768), 1.82: (1280, 704), 1.91: (1344, 704),
           2.20: (1408, 640), 2.30: (1472, 640), 2.67: (1536, 576), 2.89: (1664, 576), 3.62: (1856, 512),
           3.75: (1920, 512)},
}


def aura_box(W: int, H: int, face, area=None, model: str | None = None) -> list[int]:
    """AURA's box (mirrors pick_box in engines/aura/aura_server.py), and the size it is made at."""
    import math
    buckets = AURA_BUCKETS[model or aura_model()]
    if area:
        ax, ay, aw, ah = area
        ratio = min(buckets, key=lambda r: abs(math.log(r) - math.log(ah / aw)))
        gh, gw = buckets[ratio]
        r = gh / gw
        bw, bh = (aw, aw * r) if ah / aw < r else (ah / r, ah)
        cx, cy, bias = ax + aw / 2, ay + ah / 2, 0.5
    else:
        gh, gw = buckets[min(buckets, key=lambda r: abs(r - 1.0))]
        short = min(W, H)
        if face:
            fx, fy, fw, fh = face
            side = min(short, max(fw * 3.0, short * 0.45))
            cx, cy, bias = fx + fw / 2, fy + fh / 2, 0.45
        else:
            side = short
            cx, cy, bias = W / 2, side / 2 + (H - side) * 0.25, 0.5
        bw = bh = side
    s = min(1.0, W / bw, H / bh)
    bw, bh = max(16, int(round(bw * s))), max(16, int(round(bh * s)))
    left = int(round(max(0, min(W - bw, cx - bw / 2))))
    top = int(round(max(0, min(H - bh, cy - bh * bias))))
    return [left, top, bw, bh, gw, gh]


def engine_box(eng: str, W: int, H: int, face, area=None) -> list[int] | None:
    """The box a boxed renderer animates: [left, top, width, height, made at width, made at height]."""
    if eng == "aura":
        return aura_box(W, H, face, area)
    if eng == "flashhead":
        size = int(_fh_cfg().get("size", 512))
        return _fh_square(W, H, face, area) + [size, size]
    return None


def _fh_square(W: int, H: int, face, area=None) -> list[int]:
    """FlashHead's square (mirrors face_box in engines/flashhead/flashhead_server.py)."""
    short = min(W, H)
    if area:
        ax, ay, aw, ah = area
        side = min(short, max(aw, ah))
        left, top = ax + aw / 2 - side / 2, ay + ah / 2 - side / 2
    elif face:
        fx, fy, fw, fh = face
        side = int(min(short, max(fw * 3.0, short * 0.45)))
        left, top = fx + fw / 2 - side / 2, fy + fh / 2 - side * 0.45
    else:
        side = short
        left, top = (W - side) / 2, (H - side) * 0.25
    return [int(max(0, min(W - side, left))), int(max(0, min(H - side, top))), int(side), int(side)]


def area_info(aid: str) -> dict:
    """For the face area editor: the picture size, the face, the area in use
    (drawn or automatic) and what the current renderer does with it."""
    from PIL import Image
    m = _meta(aid)
    eng = engine()
    img = Image.open(image_path(aid)).convert("RGB")
    f = face(aid)
    auto = _auto_area(img, f, eng, idle_path(aid, eng) if os.path.isfile(idle_path(aid, eng)) else None)
    return {"size": list(img.size), "face": f, "area": face_area(m), "auto": auto, "engine": eng, **_box_info(eng),
            "image_url": f"/data/avatars/{aid}/image.png?v={int(os.path.getmtime(image_path(aid)))}"}


def preview_area(src_path: str) -> dict:
    """area_info for a picture not uploaded yet (to draw its face area first): the
    picture as it will be stored (as a data URL), its face and the automatic area."""
    import base64
    import io
    from PIL import Image
    tmp = os.path.join(paths.TMP, f"preview_{uuid.uuid4().hex[:8]}.png")
    try:
        _prepare_image(src_path, tmp)
        with _face_lock:
            f = faces.find(tmp)
        img = Image.open(tmp).convert("RGB")
        img.load()
    finally:
        try:
            os.remove(tmp)
        except OSError:
            pass
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=88)
    eng = engine()
    return {"size": list(img.size), "face": f, "area": None, "auto": _auto_area(img, f, eng), "engine": eng, **_box_info(eng),
            "image_url": "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()}


def _box_info(eng: str) -> dict:
    """For the face area editor: how the renderer makes its box (it draws the box live)."""
    if eng == "aura":
        return {"label": label(eng), "buckets": [[r, gh, gw] for r, (gh, gw) in AURA_BUCKETS[aura_model()].items()]}
    if eng == "flashhead":
        return {"label": label(eng), "made_at": int(_fh_cfg().get("size", 512))}
    return {"label": label(eng)}


def _auto_area(img, f, eng: str, idle: str | None = None) -> list[int] | None:
    """The area the renderer uses when none is drawn."""
    W, H = img.size
    auto = None
    if eng in BOXED:
        auto = engine_box(eng, W, H, f)[:4]
    else:   # DITTO: what its idle loop moves, plus the head around the face (as the body loop uses it)
        try:
            ch = body.analyse(img, idle, f)
            ys, xs = ch.nonzero()
            s = W / ch.shape[1]
            mg = max(2, round(0.03 * body.LOW))
            x0, y0 = max(0, (xs.min() - mg) * s), max(0, (ys.min() - mg) * s)
            x1, y1 = min(W, (xs.max() + 1 + mg) * s), min(H, (ys.max() + 1 + mg) * s)
            auto = [round(x0), round(y0), round(x1 - x0), round(y1 - y0)]
        except Exception:
            auto = None
        if auto is None and f:
            x, y, fw, fh = f
            auto = [round(x - 0.45 * fw), round(y - 0.55 * fh), round(1.9 * fw), round(1.85 * fh)]
    return auto


def check_area(aid: str, area) -> list[int] | None:
    """A drawn face area, validated: inside the picture, and around the face."""
    if area is None:
        return None
    from PIL import Image
    W, H = Image.open(image_path(aid)).size
    x, y, w, h = [float(v) for v in area]
    x0, y0, x1, y1 = max(0.0, x), max(0.0, y), min(float(W), x + w), min(float(H), y + h)
    if x1 - x0 < 32 or y1 - y0 < 32:
        raise ValueError("the face area is too small")
    f = face(aid)
    if f:
        fx, fy, fw, fh = f
        ix = max(0.0, min(x1, fx + fw) - max(x0, fx))
        iy = max(0.0, min(y1, fy + fh) - max(y0, fy))
        if ix * iy < 0.7 * fw * fh:
            raise ValueError("the face area must contain the face")
    return [round(x0), round(y0), round(x1 - x0), round(y1 - y0)]


_face_lock = threading.Lock()


def face(aid: str) -> list[int] | None:
    """Where the face is in the avatar's picture, found once and kept."""
    with _face_lock:
        return _face(aid)


def _face(aid: str) -> list[int] | None:
    m = _meta(aid)
    if m.get("face_v") != FACE_VERSION:
        f = faces.find(image_path(aid))
        m = _meta(aid)
        m["face"], m["face_v"] = f, FACE_VERSION
        _save_meta(aid, m)
        log.info(f"avatar {aid}: face at {f}" if f else f"avatar {aid}: no face found; the renderer will look itself")
    return m.get("face")


def _status_key(eng: str | None = None) -> str:
    return "idle_status"


def _idle_sig(eng: str) -> str:
    """The settings an idle loop depends on (besides the image): a loop made
    with other settings is rendered again."""
    if eng == "flashhead":
        f = _fh_cfg()
        return f"full={bool(f.get('full_frame', True))},up={bool(f.get('upscale', False))}"
    if eng == "aura":
        return f"full={bool(_aura_cfg().get('full_frame', True))},model={aura_model()}"
    return ""


def _loop_engine(aid: str, m: dict, eng: str | None = None) -> str | None:
    """The renderer that made the avatar's idle loop, if it has one that fits the renderer in use;
    None: it needs one. Switching the renderer, or its settings, keeps the loop: it renders again only
    from its card (Redo idle), when its picture or face area changes, or when it does not fit: a loop
    of the whole picture and one of only the animated box (FlashHead's and AURA's Picture setting)
    do not stand in for each other."""
    eng = eng or engine()
    if not os.path.isfile(idle_path(aid)):
        return None
    src = m.get("idle_engine") or "ditto"
    return src if _loop_full(m) == _full_frame(eng) else None


def _loop_full(m: dict) -> bool:
    """The avatar's idle loop is the whole picture (as recorded when it was made)."""
    return (m.get("idle_engine") or "ditto") == "ditto" or "full=False" not in m.get("idle_sig", "")


def _merge_loops(aid: str):
    """Avatars from before the loops were shared kept one idle and body loop per renderer
    (idle.mp4 for DITTO, idle_<renderer>.mp4, body_<renderer>.mp4, mask_<renderer>.png): keep the
    one shown now (the renderer in use's, else the newest that fits) and remove the others."""
    m = _meta(aid)
    if m.get("loops_v") == 1:
        return
    d, eng = _dir(aid), engine()
    old = {e: os.path.join(d, "idle.mp4" if e == "ditto" else f"idle_{e}.mp4") for e in PROCS}
    have = {e for e, p in old.items() if os.path.isfile(p)}
    full = lambda e: e == "ditto" or "full=False" not in m.get(f"idle_sig_{e}", "")
    fits = [e for e in have if full(e) == _full_frame(eng)]
    keep = eng if eng in fits else max(fits, key=lambda e: os.path.getmtime(old[e])) if fits \
        else max(have, key=lambda e: os.path.getmtime(old[e])) if have else None
    if keep:
        os.replace(old[keep], os.path.join(d, "idle.mp4"))      # (keeps its time: the body loop stays fresh)
        for src, dst in ((f"body_{keep}.mp4", "body.mp4"), (f"mask_{keep}.png", "mask.png")):
            if os.path.isfile(os.path.join(d, src)):
                os.replace(os.path.join(d, src), os.path.join(d, dst))
        status = m.get("idle_status" if keep == "ditto" else f"idle_status_{keep}", "ready")
        m.update(idle_engine=keep, idle_sig=m.get(f"idle_sig_{keep}", ""), idle_face=m.get(f"idle_face_{keep}"),
                 idle_area=m.get(f"idle_area_{keep}"), idle_status=status)
        for k in ("body_status", "body_sig"):
            if f"{k}_{keep}" in m:
                m[k] = m[f"{k}_{keep}"]
    for e in PROCS:
        for name in (f"idle_{e}.mp4", f"body_{e}.mp4", f"mask_{e}.png"):
            try:
                os.remove(os.path.join(d, name))
            except OSError:
                pass
        for k in (f"idle_status_{e}", f"idle_sig_{e}", f"idle_face_{e}", f"idle_area_{e}", f"body_status_{e}", f"body_sig_{e}"):
            m.pop(k, None)
    m["loops_v"] = 1
    _save_meta(aid, m)
    if keep:
        log.info(f"avatar {aid}: keeps the idle loop made by {LABELS[keep]} for every renderer")


_meta_lock = threading.Lock()   # the worker and web requests read and write meta.json at the same time


def _meta(aid: str) -> dict:
    p = os.path.join(_dir(aid), "meta.json")
    with _meta_lock:
        for i in range(40):
            try:
                with open(p, "r", encoding="utf-8") as f:
                    return json.load(f)
            except FileNotFoundError:
                return {}
            except PermissionError:
                if i == 39:
                    raise
                time.sleep(0.05)
    return {}


def _save_meta(aid: str, meta: dict):
    """Write the whole file, then swap it in (a crash never leaves half of it)."""
    p = os.path.join(_dir(aid), "meta.json")
    with _meta_lock:
        for i in range(40):   # a virus scanner may hold either file for a moment
            try:
                with open(p + ".tmp", "w", encoding="utf-8") as f:
                    json.dump(meta, f, indent=2)
                os.replace(p + ".tmp", p)
                return
            except PermissionError:
                if i == 39:
                    raise
                time.sleep(0.05)


def get(aid: str) -> dict | None:
    try:
        if not os.path.isfile(image_path(aid)):
            return None
    except ValueError:
        return None
    m = _meta(aid)
    eng = engine()
    v = int(os.path.getmtime(image_path(aid)))
    src = _loop_engine(aid, m, eng)
    idle_ok = src is not None
    src = src or eng
    ip = idle_path(aid, src)
    st = m.get(_status_key(eng), "pending")
    body_ok = idle_ok and _body_wanted(eng, m) and _body_fresh(aid, src, m)
    bt = int(os.path.getmtime(body_path(aid, src))) if body_ok else 0
    amask = ""
    if idle_ok and not body_ok and _full_frame(eng):
        try:
            p = _area_mask(aid, m)
            if p:
                amask = f"/data/avatars/{aid}/mask_area.png?v={int(os.path.getmtime(p))}"
        except Exception as e:
            log.warning(f"avatar {aid}: no face area mask ({e})")
    return {"id": aid, "name": m.get("name", aid), "head_motion": m.get("head_motion", 1.0),
            "body_motion": m.get("body_motion", 1.0), "body_style": body_style(m), "body_level": ai_level(m),
            "body_prompt": ai_prompt(m), "body_cfg": ai_cfg(m), "body_speed": own_speed(m),
            "body_style_used": _style_used(m),
            "body_own": ({k: m["body_own"].get(k) for k in ("name", "seconds", "fit")} if m.get("body_own") else None),
            "face_area": face_area(m),
            "created": m.get("created", 0),
            "order": m.get("order"),          # the place in the list (Settings > Avatars); None: after the others
            "image_url": f"/data/avatars/{aid}/image.png?v={v}",
            "idle_url": f"/data/avatars/{aid}/{os.path.basename(ip)}?v={int(os.path.getmtime(ip))}" if idle_ok else "",
            # a requested idle loop is "rendering" (or "error") while the kept one plays on
            "idle_status": st if st in ("rendering", "error") and (not idle_ok or m.get("idle_redo"))
                           else "ready" if idle_ok else "pending",
            "idle_engine": LABELS[src] if idle_ok and src != eng else "",   # a kept loop from another renderer
            "body_url": f"/data/avatars/{aid}/body.mp4?v={bt}" if body_ok else "",
            "mask_url": f"/data/avatars/{aid}/mask.png?v={bt}" if body_ok else "",
            "area_mask_url": amask,     # no body loop, but a drawn face area: the videos show only there
            "body_status": ("off" if not _body_wanted(eng, m) else "ready" if body_ok
                            else m.get("body_status", "pending"))}


def list_all() -> list[dict]:
    out = []
    for aid in sorted(os.listdir(paths.AVATARS)):
        a = get(aid)
        if a:
            out.append(a)
    # in the order set in Settings > Avatars; avatars without a place (new ones) after those, oldest first
    return sorted(out, key=lambda a: (a["order"] is None, a["order"] or 0, a["created"]))


def reorder(ids: list[str]):
    """Put the avatars in this order (the others keep theirs, after these)."""
    known = [a["id"] for a in list_all()]
    ids = [i for i in ids if i in known]
    rest = [i for i in known if i not in ids]
    for n, aid in enumerate(ids + rest):
        m = _meta(aid)
        if m.get("order") != n:
            m["order"] = n
            _save_meta(aid, m)


def _prepare_image(src: str, dst: str):
    """Fit the image within MAX_SIDE, apply phone-camera rotation, flatten
    transparency, and make both sides even (video codecs need it)."""
    from PIL import Image, ImageOps
    try:
        img = Image.open(src)
        img = ImageOps.exif_transpose(img)
    except Exception:
        raise ValueError("not a readable image (use PNG, JPG or WEBP)") from None
    if img.mode in ("RGBA", "LA", "P"):
        img = img.convert("RGBA")
        bg = Image.new("RGB", img.size, (255, 255, 255))
        bg.paste(img, mask=img.split()[-1])
        img = bg
    img = img.convert("RGB")
    w, h = img.size
    if min(w, h) < 256:
        raise ValueError("the image is too small; use at least 512x512 pixels")
    s = min(1.0, MAX_SIDE / max(w, h))
    nw, nh = int(w * s) // 2 * 2, int(h * s) // 2 * 2
    if (nw, nh) != (w, h):
        img = img.resize((nw, nh), Image.LANCZOS)
    img.save(dst, "PNG")


def add(src_path: str, name: str = "", head_motion: float = 1.0, aid: str | None = None,
        style: str = "simple", level: int | None = None, body_motion: float | None = None, area=None,
        prompt: str | None = None, cfg: int | None = None, speed: float | None = None) -> dict:
    """area: a face area drawn before uploading ([x, y, w, h] in the stored picture), or None."""
    aid = aid or ("a_" + uuid.uuid4().hex[:8])
    os.makedirs(_dir(aid), exist_ok=True)
    try:
        _prepare_image(src_path, image_path(aid))
        m = {"name": name or "Avatar", "head_motion": head_motion, "created": int(time.time()),
             "body_style": "simple", "body_seed": 1, "idle_status": "pending", "loops_v": 1}
        _set_style(m, style, level)
        _set_ai(m, prompt, cfg)
        _set_speed(m, speed)
        if body_motion is not None:
            m["body_motion"] = max(0.0, min(2.0, float(body_motion)))
        _save_meta(aid, m)
        if area is not None:
            area = check_area(aid, area)       # finds the face first
            m = _meta(aid)
            m["face_area"] = area
            _save_meta(aid, m)
    except Exception:
        shutil.rmtree(_dir(aid), ignore_errors=True)
        raise
    queue_idle(aid)
    return get(aid)


_UNSET = object()


def update(aid: str, name: str | None = None, head_motion: float | None = None,
           body_motion: float | None = None, style: str | None = None, new_take: bool = False,
           area=_UNSET, level: int | None = None, prompt: str | None = None, cfg: int | None = None,
           speed: float | None = None) -> dict | None:
    m = _meta(aid)
    regen = False
    rearea = False
    if area is not _UNSET:   # a drawn face area, or None for automatic
        area = check_area(aid, area)
        if area != face_area(m):
            if area:
                m["face_area"] = area
            else:
                m.pop("face_area", None)
            rearea = True
    if name is not None:
        m["name"] = name
    if head_motion is not None and float(head_motion) != float(m.get("head_motion", 1.0)):
        m["head_motion"] = float(head_motion)
        regen = True
    rebody = body_motion is not None and float(body_motion) != float(m.get("body_motion", 1.0))
    if rebody:
        m["body_motion"] = max(0.0, min(2.0, float(body_motion)))
    if _set_style(m, style, level):
        rebody = True
    if _set_ai(m, prompt, cfg) and body_style(m).startswith("ai"):
        rebody = True
    if _set_speed(m, speed) and body_style(m) == "own":
        rebody = True
    if new_take:   # the AI styles: another random seed, another take
        m["body_seed"] = int(m.get("body_seed", 1)) + 1
        rebody = True
    _save_meta(aid, m)
    if rearea:   # FlashHead and AURA animate a new box: a new idle loop (then the body loop); DITTO: the body loop
        if engine() in BOXED or (m.get("idle_engine") or "ditto") in BOXED:   # (the loop made for the old box)
            queue_idle(aid)
        else:
            rebody = True
    if rebody and not (regen and engine() == "ditto"):
        queue_body(aid)
    if regen and engine() == "ditto":   # head movement only affects DITTO's idle loop
        queue_idle(aid)                 # (with another renderer in use: Redo idle once DITTO is back)
    return get(aid)


def remove(aid: str):
    if get(aid) is not None:
        shutil.rmtree(_dir(aid), ignore_errors=True)


def ensure_default():
    """First run: create the default avatar from DITTO's example portrait."""
    if list_all():
        return
    src = os.path.join(paths.ENGINES, "ditto", "src", "example", "image.png")
    if os.path.isfile(src):
        add(src, "Ava", 1.0, aid="default")


# ---------------------------------------------------------------------------


def queue_idle(aid: str):
    """Render the avatar's idle loop (again), then its body loop."""
    m = _meta(aid)
    m[_status_key(engine())] = "pending"
    m["idle_redo"] = True       # (the card shows its progress while a kept loop plays on)
    _save_meta(aid, m)
    _enqueue(aid, True)


def queue_body(aid: str):
    """Make the avatar's body loop (again); the idle loop only if it is missing."""
    eng = engine()
    m = _meta(aid)
    src = _loop_engine(aid, m, eng) or eng
    if _body_wanted(eng, m) and not _body_fresh(aid, src, m):
        m["body_status"] = "pending"     # shows on the avatar card at once
        _save_meta(aid, m)
    _enqueue(aid, False)


def _enqueue(aid: str, idle: bool):
    with _idle_cv:
        for i, (a, was) in enumerate(_idle_queue):
            if a == aid:
                _idle_queue[i] = (a, was or idle)
                break
        else:
            _idle_queue.append((aid, idle))
        _idle_cv.notify()


def _idle_worker():
    while True:
        with _idle_cv:
            while not _idle_queue:
                _idle_cv.wait()
            aid, redo = _idle_queue.pop(0)
        if not os.path.isfile(image_path(aid)):
            continue
        eng = engine()
        # a new idle loop only when asked for (Redo idle, a new picture or face area) or when the
        # avatar has none that fits; switching the renderer keeps the loops it has (_loop_engine)
        if redo or _loop_engine(aid, _meta(aid), eng) is None:
            if not _make_idle(aid, eng):     # (a failed redo stays on the card: "idle failed")
                continue
            m = _meta(aid)
            if m.pop("idle_redo", None):
                _save_meta(aid, m)
        m = _meta(aid)
        src = _loop_engine(aid, m, eng)
        if src and _body_wanted(eng, m) and not _body_fresh(aid, src, m):
            _make_body(aid, src)


def _make_idle(aid: str, eng: str) -> bool:
    p = PROCS[eng]
    key = _status_key(eng)
    try:
        p.ensure(wait=True)
        m = _meta(aid)
        m[key] = "rendering"
        _save_meta(aid, m)
        tmp = idle_path(aid, eng) + ".tmp.mp4"
        r = httpx.post(p.url + "/idle", timeout=1800, json={
            "image_path": image_path(aid), "out_path": tmp,
            "seconds": float(_cfg().get("idle_seconds", 8)), "head_motion": float(m.get("head_motion", 1.0)),
            "face": face(aid), "area": face_area(m)})
        if r.status_code != 200:
            raise RuntimeError(r.text[:300])
        os.replace(tmp, idle_path(aid, eng))
        m = _meta(aid)
        m[key] = "ready"
        m["idle_engine"] = eng
        m["idle_sig"] = _idle_sig(eng)
        m["idle_face"] = m.get("face")
        m["idle_area"] = face_area(m)
        _save_meta(aid, m)
        log.info(f"idle loop ready for avatar {aid} ({LABELS[eng]})")
        return True
    except Exception as e:
        log.error(f"idle loop for {aid} ({LABELS[eng]}) failed: {e}")
        if os.path.isdir(_dir(aid)):
            m = _meta(aid)
            m[key] = "error"
            _save_meta(aid, m)
        return False


def _make_body(aid: str, eng: str):
    p = PROCS[eng]
    key = "body_status"
    try:
        m = _meta(aid)
        m[key] = "rendering"
        _save_meta(aid, m)
        mine = face(aid)
        info = {}
        try:   # the area the renderer changes (FlashHead's square), and its own face search if we found none
            if eng != engine():      # a kept loop of a renderer not running: only one runs at a time
                raise RuntimeError("not the renderer in use")
            p.ensure(wait=True)
            r = httpx.post(p.url + "/face", timeout=120, json={"image_path": image_path(aid), "face": mine,
                                                               "area": face_area(m)})
            if r.status_code == 200:
                info = r.json()
        except Exception as e:
            log.warning(f"body loop for {aid}: no face position from {LABELS[eng]} ({e}); estimating it")
        t0 = time.time()
        sig = _body_sig(aid, eng, m)
        st = _style_used(m)
        drawn = face_area(m)
        region = drawn or info.get("region")
        if st == "simple":
            body.build(image_path(aid), idle_path(aid, eng), body_path(aid, eng), mask_path(aid, eng),
                       float(m.get("body_motion", 1.0)), face=mine or info.get("face"), region=region,
                       exact=bool(drawn), log=lambda s: log.info(f"avatar {aid}: {s}"))
        elif st == "own":
            _make_own_body(aid, eng, m, mine or info.get("face"), region, bool(drawn))
        else:
            _make_ai_body(aid, eng, m, st, mine or info.get("face"), region, bool(drawn))
        m = _meta(aid)
        m[key] = "ready"
        m["body_sig"] = sig
        _save_meta(aid, m)
        log.info(f"body loop ready for avatar {aid} ({LABELS[eng]}, {time.time() - t0:.0f} s)")
    except Exception as e:
        log.error(f"body loop for {aid} ({LABELS[eng]}) failed: {e}")
        if os.path.isdir(_dir(aid)):
            m = _meta(aid)
            m[key] = "error"
            _save_meta(aid, m)


AI_RAW_VERSION = 1   # bump when the AI generation changes


def _ai_sig(aid: str, m: dict, style: str) -> str:
    """What the AI frames depend on: not the renderer. The calm and lively styles start from the picture
    alone; the warp style is also guided by the simple warp, so by its strength and the face area drawn."""
    sig = f"v{AI_RAW_VERSION}|{style}|seed{int(m.get('body_seed', 1))}|img{int(os.path.getmtime(image_path(aid)))}"
    if style == "ai_warp":     # the warp guiding it moves right outside a drawn area ("t")
        sig += f"|{float(m.get('body_motion', 1.0))}|area{'t' if face_area(m) else ''}{face_area(m)}"
    return sig + _ai_extra(m, style)


def _make_ai_body(aid: str, eng: str, m: dict, style: str, face_box, region, exact: bool = False):
    """Run the AI movement engine (a separate process, once; it frees its GPU memory when done).
    Its frames are kept, so another renderer or face area only redoes the head pinning (seconds)."""
    import subprocess
    from PIL import Image
    ai_sig = _ai_sig(aid, m, style)
    reuse = os.path.isfile(ai_raw_path(aid)) and _meta(aid).get("body_ai_sig") == ai_sig
    if not reuse:
        mm = _meta(aid)
        mm.pop("body_ai_sig", None)          # the old frames are being replaced
        _save_meta(aid, mm)
    img = Image.open(image_path(aid)).convert("RGB")
    changed = body.analyse(img, idle_path(aid, eng), face_box, region, exact)
    work = os.path.join(paths.TMP, f"motion_{aid}_{eng}")
    os.makedirs(work, exist_ok=True)
    Image.fromarray(changed.astype("uint8") * 255).save(os.path.join(work, "changed.png"))
    job = {"image": image_path(aid), "changed": os.path.join(work, "changed.png"), "face": face_box,
           "style": style, "strength": float(m.get("body_motion", 1.0)) or 1.0, "seed": int(m.get("body_seed", 1)),
           "out": body_path(aid, eng), "raw": ai_raw_path(aid), "reuse": reuse, "tight": bool(exact),
           "prompt": None if style == "ai_warp" else ai_prompt(m), "cfg": ai_cfg(m)}
    with open(os.path.join(work, "job.json"), "w", encoding="utf-8") as f:
        json.dump(job, f)
    log.info(f"avatar {aid}: AI body movement ({style}): " + ("reusing its AI frames for this renderer" if reuse
             else "started; this takes one to a few minutes"))
    with open(os.path.join(paths.LOGS, "motion.log"), "a", encoding="utf-8", errors="replace") as lf:
        r = subprocess.run([MOTION_PY, os.path.join(paths.ENGINES, "motion", "motion_engine.py"), os.path.join(work, "job.json")],
                           stdout=lf, stderr=subprocess.STDOUT, timeout=3600, cwd=os.path.join(paths.ENGINES, "motion"),
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if r.returncode != 0:
        raise RuntimeError(f"the AI movement engine failed (exit {r.returncode}); see data\\logs\\motion.log")
    if not reuse:
        mm = _meta(aid)
        mm["body_ai_sig"] = ai_sig
        _save_meta(aid, mm)
    body.save_mask(changed, img.size, mask_path(aid, eng))
    shutil.rmtree(work, ignore_errors=True)


OWN_VERSION = 2      # bump when the conversion of uploaded videos changes (2: decoded at its own frame rate)


def _helper_python() -> str:
    """A Python with OpenCV for the motion engine's steps that need no model (an uploaded video):
    the AI movement install's, else a renderer's (each has OpenCV, numpy and Pillow)."""
    for name in ("motion", engine(), "ditto", "flashhead", "aura"):
        if paths.engine_installed(name):
            return paths.engine_python(name)
    raise RuntimeError("no renderer installed to convert the video with")


def _make_own_body(aid: str, eng: str, m: dict, face_box, region, exact: bool = False):
    """An uploaded video as the body loop: converted once (placed on the picture, colours matched,
    looping), then the head area pinned for this renderer, as with the AI's frames."""
    import subprocess
    from PIL import Image
    src = own_src_path(aid, m)
    if not src:
        raise RuntimeError("the uploaded video is missing; upload it again")
    speed = own_speed(m)
    sig = (f"v{OWN_VERSION}|{m['body_own'].get('t', 0)}|img{int(os.path.getmtime(image_path(aid)))}"
           + (f"|x{speed}" if speed != 1 else ""))
    reuse = os.path.isfile(own_raw_path(aid)) and m.get("body_own_sig") == sig
    img = Image.open(image_path(aid)).convert("RGB")
    changed = body.analyse(img, idle_path(aid, eng), face_box, region, exact)
    work = os.path.join(paths.TMP, f"own_{aid}_{eng}")
    os.makedirs(work, exist_ok=True)
    Image.fromarray(changed.astype("uint8") * 255).save(os.path.join(work, "changed.png"))
    job = {"image": image_path(aid), "changed": os.path.join(work, "changed.png"), "face": face_box,
           "style": "own", "own_src": src, "out": body_path(aid, eng), "raw": own_raw_path(aid),
           "reuse": reuse, "tight": bool(exact), "report": os.path.join(work, "report.json"), "speed": speed}
    with open(os.path.join(work, "job.json"), "w", encoding="utf-8") as f:
        json.dump(job, f)
    log.info(f"avatar {aid}: own body video: " + ("reusing its converted frames" if reuse else "converting it")
             + (f" (speed {speed:g}x)" if speed != 1 else ""))
    with open(os.path.join(paths.LOGS, "motion.log"), "a", encoding="utf-8", errors="replace") as lf:
        r = subprocess.run([_helper_python(), os.path.join(paths.ENGINES, "motion", "motion_engine.py"),
                            os.path.join(work, "job.json")], stdout=lf, stderr=subprocess.STDOUT, timeout=1800,
                           cwd=os.path.join(paths.ENGINES, "motion"), creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if r.returncode != 0:
        raise RuntimeError(f"converting the uploaded video failed (exit {r.returncode}); see data\\logs\\motion.log")
    if not reuse:
        mm = _meta(aid)
        mm["body_own_sig"] = sig
        try:     # how it was fitted (lined up with the picture or not), for the card
            with open(job["report"], encoding="utf-8") as f:
                mm.setdefault("body_own", {})["fit"] = json.load(f)
        except (OSError, ValueError):
            pass
        _save_meta(aid, mm)
    body.save_mask(changed, img.size, mask_path(aid, eng))
    shutil.rmtree(work, ignore_errors=True)


def _probe_video(path: str) -> float:
    """The video's length in seconds (ffmpeg reads it); ValueError if it is not a video."""
    import re
    import subprocess
    r = subprocess.run([body._ffmpeg(), "-hide_banner", "-i", path], capture_output=True,
                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    err = r.stderr.decode(errors="replace")
    if not re.search(r"Stream #.*Video:", err):
        raise ValueError("not a video ffmpeg can read (use MP4, MOV, WEBM, MKV or GIF)")
    d = re.search(r"Duration: (\d+):(\d+):([\d.]+)", err)
    return int(d[1]) * 3600 + int(d[2]) * 60 + float(d[3]) if d else 0.0


def set_own_video(aid: str, src: str, filename: str) -> dict:
    """Store an uploaded body video and use it: body style "own" (the loop is made in the background)."""
    ext = os.path.splitext(filename or "")[1].lower()
    if ext not in OWN_VIDEO_TYPES:
        raise ValueError(f"use a video file ({', '.join(OWN_VIDEO_TYPES)})")
    secs = _probe_video(src)
    if secs and secs < 0.5:
        raise ValueError("the video is too short (it needs at least half a second)")
    m = _meta(aid)
    old = own_src_path(aid, m)
    dst = os.path.join(_dir(aid), "body_own" + ext)
    shutil.copyfile(src, dst + ".tmp")
    if old and old != dst:
        os.remove(old)
    os.replace(dst + ".tmp", dst)
    m["body_own"] = {"file": os.path.basename(dst), "name": os.path.basename(filename)[:120],
                     "seconds": round(secs, 1), "t": time.time_ns()}
    m.pop("body_own_sig", None)
    m["body_style"] = "own"
    _save_meta(aid, m)
    log.info(f"avatar {aid}: own body video uploaded ({m['body_own']['name']}, {secs:.1f} s)")
    queue_body(aid)
    return get(aid)


def _scan_faces():
    """Find the faces of avatars added before vidcomp looked for them itself
    (in the background: the first time also downloads the detector)."""
    todo = [a["id"] for a in list_all() if _meta(a["id"]).get("face_v") != FACE_VERSION]
    if not todo:
        return
    for aid in todo:
        try:
            face(aid)
        except Exception as e:
            log.warning(f"avatar {aid}: face search failed: {e}")
    _queue_stale()


def start_background():
    for aid in sorted(os.listdir(paths.AVATARS)):
        if os.path.isfile(image_path(aid)):
            try:
                _merge_loops(aid)
            except Exception as e:
                log.warning(f"avatar {aid}: could not merge its idle loops: {e}")
    _queue_stale()
    threading.Thread(target=_scan_faces, daemon=True).start()
    threading.Thread(target=_idle_worker, daemon=True).start()

    if wanted_engine() != engine():
        log.warning(f"{LABELS[wanted_engine()]} is chosen but not installed; using {LABELS[engine()]}")
    _boot()


def _boot():
    eng = engine()

    def run():
        try:
            PROCS[eng].ensure(wait=True)
            log.info(f"avatar renderer ready ({LABELS[eng]})")
        except Exception as e:
            log.error(f"avatar renderer ({LABELS[eng]}) failed to start: {e}")
    threading.Thread(target=run, daemon=True).start()


def restart():
    """Restart the renderer in use (after a settings change), and render the
    idle loops that the new settings made out of date."""
    p = proc()
    p.stop()
    p.ensure(wait=False)
    _queue_stale()


def _queue_stale():
    """Queue the avatars whose idle or body loop is missing or out of date."""
    for a in list_all():   # the worker checks what is out of date, so these never force a re-render
        if a["idle_status"] != "ready" or a["body_status"] not in ("ready", "off"):
            queue_body(a["id"])


def switch_engine():
    """Called after avatar.engine changed: stop the other renderer (frees its
    GPU memory), start the chosen one, and render the idle loops it lacks."""
    eng = engine()
    for name, p in PROCS.items():
        if name != eng:
            p.stop()
    log.info(f"avatar renderer: {LABELS[eng]}")
    _boot()
    _queue_stale()


def status() -> dict:
    eng = engine()
    p = PROCS[eng]
    h = p.health() if p.running() else None
    return {"engine": eng, "label": label(eng), "wanted": wanted_engine(),
            "realtime_fps": (h or {}).get("realtime_fps") or 25,
            "installed": p.installed(), "running": p.running(),
            "ready": bool(h and h.get("ok")), "loading": bool(h and h.get("loading")) or (p.running() and not h),
            "error": (h or {}).get("error") or p.error, "decoder": (h or {}).get("decoder"),
            "unloaded": _UNLOADED["on"] and not p.running(),
            "fps": (h or {}).get("fps", 0.0), "gpu": (h or {}).get("gpu"),
            "engines": {n: {"label": LABELS[n], "installed": q.installed() and (n != "aura" or aura_has("1.3b"))}
                        for n, q in PROCS.items()},
            "aura": {"model": aura_model(), "has_1.3b": aura_has("1.3b"), "has_5b": aura_has("5b")},
            "motion_installed": motion_installed()}


def _half_rate() -> bool:
    mode = str(_cfg().get("half_rate", "auto")).lower()
    if mode in ("on", "true", "1"):
        return True
    if mode in ("off", "false", "0"):
        return False
    h = DITTO.health() or {}
    fps = float(h.get("fps") or 0)
    return 0 < fps < 22


def prefetch(wav_path: str):
    """Let the renderer analyse a clip's audio ahead of its render (only does
    something when the audio analysis runs on the CPU)."""
    if engine() != "ditto" or not DITTO.running():
        return
    try:
        httpx.post(DITTO.url + "/prefetch", json={"audio_path": wav_path}, timeout=2)
    except Exception:
        pass


def render(wav_path: str, aid: str, out_path: str, follows: bool = False, deadline_s: float | None = None) -> dict:
    """Render one lip-synced clip (speech audio muxed in). Blocks until done.
    follows: the clip plays right after the previous one of the same reply
    (FlashHead then continues the motion from where that clip ended).
    deadline_s: seconds until the clips before it finish playing (AURA then uses
    fewer denoising steps where it would otherwise be late)."""
    eng = engine()
    p = PROCS[eng]
    _UNLOADED["on"] = False
    p.ensure(wait=True)
    a = get(aid) or (list_all() or [None])[0]
    if a is None:
        raise RuntimeError("no avatar image available")
    req = {"audio_path": wav_path, "image_path": image_path(a["id"]), "out_path": out_path, "mux_audio": True,
           "face": face(a["id"]), "area": face_area(_meta(a["id"]))}
    if eng == "ditto":
        req.update(head_motion=float(a.get("head_motion", 1.0)),
                   sampling_timesteps=int(_cfg().get("sampling_timesteps", 50)), half_rate=_half_rate())
    else:
        req.update(continue_motion=bool(follows))
    if eng == "aura" and deadline_s is not None:
        req["deadline_s"] = round(deadline_s, 2)
    r = httpx.post(p.url + "/render", timeout=1800, json=req)
    if r.status_code != 200:
        raise RuntimeError(f"avatar render failed: {r.text[:300]}")
    return r.json()
