"""Avatar images, their idle loops, and the avatar renderer process.

Two renderers share one HTTP interface (/health, /render, /idle, /prepare,
/prefetch), each in its own engine folder and venv:
  ditto      DITTO (always installed): sharp, keeps the original picture
  flashhead  SoulX-FlashHead Lite (optional install): livelier face, 512x512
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
import threading
import time
import uuid

import httpx

from . import body, config, gpu, paths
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

PROCS = {"ditto": DITTO, "flashhead": FLASHHEAD}
LABELS = {"ditto": "DITTO", "flashhead": "FlashHead Lite"}


def wanted_engine() -> str:
    e = str(_cfg().get("engine", "ditto")).lower()
    return e if e in PROCS else "ditto"


def engine() -> str:
    """The renderer in use: the chosen one, or DITTO if that is not installed."""
    e = wanted_engine()
    return e if PROCS[e].installed() else "ditto"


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


def idle_path(aid: str, eng: str | None = None) -> str:
    eng = eng or engine()
    return os.path.join(_dir(aid), "idle.mp4" if eng == "ditto" else f"idle_{eng}.mp4")


def body_path(aid: str, eng: str) -> str:
    return os.path.join(_dir(aid), f"body_{eng}.mp4")


def mask_path(aid: str, eng: str) -> str:
    return os.path.join(_dir(aid), f"mask_{eng}.png")


def _body_wanted(eng: str, m: dict) -> bool:
    """Body movement needs the renderer's videos to be the whole picture."""
    return float(m.get("body_motion", 1.0)) > 0 and (eng == "ditto" or bool(_fh_cfg().get("full_frame", True)))


def _body_sig(aid: str, eng: str, m: dict) -> str:
    """What a body loop depends on: its own settings and the idle loop it was made from."""
    try:
        t = int(os.path.getmtime(idle_path(aid, eng)))
    except OSError:
        t = 0
    return f"v{body.VERSION}|{float(m.get('body_motion', 1.0))}|{_idle_sig(eng)}|{t}"


def _body_fresh(aid: str, eng: str, m: dict) -> bool:
    return (os.path.isfile(body_path(aid, eng)) and os.path.isfile(mask_path(aid, eng))
            and m.get(f"body_sig_{eng}") == _body_sig(aid, eng, m))


def _status_key(eng: str) -> str:
    return "idle_status" if eng == "ditto" else f"idle_status_{eng}"


def _idle_sig(eng: str) -> str:
    """The settings an idle loop depends on (besides the image): a loop made
    with other settings is rendered again."""
    if eng == "flashhead":
        f = _fh_cfg()
        return f"full={bool(f.get('full_frame', True))},up={bool(f.get('upscale', False))}"
    return ""


def _idle_fresh(aid: str, eng: str, m: dict) -> bool:
    return os.path.isfile(idle_path(aid, eng)) and m.get(f"idle_sig_{eng}", "") == _idle_sig(eng)


def _meta(aid: str) -> dict:
    p = os.path.join(_dir(aid), "meta.json")
    if os.path.exists(p):
        with open(p, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def _save_meta(aid: str, meta: dict):
    with open(os.path.join(_dir(aid), "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)


def get(aid: str) -> dict | None:
    try:
        if not os.path.isfile(image_path(aid)):
            return None
    except ValueError:
        return None
    m = _meta(aid)
    eng = engine()
    v = int(os.path.getmtime(image_path(aid)))
    ip = idle_path(aid, eng)
    idle_ok = _idle_fresh(aid, eng, m)
    st = m.get(_status_key(eng), "pending")
    body_ok = idle_ok and _body_wanted(eng, m) and _body_fresh(aid, eng, m)
    bt = int(os.path.getmtime(body_path(aid, eng))) if body_ok else 0
    return {"id": aid, "name": m.get("name", aid), "head_motion": m.get("head_motion", 1.0),
            "body_motion": m.get("body_motion", 1.0), "created": m.get("created", 0),
            "image_url": f"/data/avatars/{aid}/image.png?v={v}",
            "idle_url": f"/data/avatars/{aid}/{os.path.basename(ip)}?v={int(os.path.getmtime(ip))}" if idle_ok else "",
            "idle_status": "ready" if idle_ok else st if st in ("rendering", "error") else "pending",
            "body_url": f"/data/avatars/{aid}/body_{eng}.mp4?v={bt}" if body_ok else "",
            "mask_url": f"/data/avatars/{aid}/mask_{eng}.png?v={bt}" if body_ok else "",
            "body_status": ("off" if not _body_wanted(eng, m) else "ready" if body_ok
                            else m.get(f"body_status_{eng}", "pending"))}


def list_all() -> list[dict]:
    out = []
    for aid in sorted(os.listdir(paths.AVATARS)):
        a = get(aid)
        if a:
            out.append(a)
    return sorted(out, key=lambda a: a["created"])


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


def add(src_path: str, name: str = "", head_motion: float = 1.0, aid: str | None = None) -> dict:
    aid = aid or ("a_" + uuid.uuid4().hex[:8])
    os.makedirs(_dir(aid), exist_ok=True)
    try:
        _prepare_image(src_path, image_path(aid))
    except Exception:
        shutil.rmtree(_dir(aid), ignore_errors=True)
        raise
    _save_meta(aid, {"name": name or "Avatar", "head_motion": head_motion, "created": int(time.time()),
                     _status_key(engine()): "pending"})
    queue_idle(aid)
    return get(aid)


def update(aid: str, name: str | None = None, head_motion: float | None = None,
           body_motion: float | None = None) -> dict | None:
    m = _meta(aid)
    regen = False
    if name is not None:
        m["name"] = name
    if head_motion is not None and float(head_motion) != float(m.get("head_motion", 1.0)):
        m["head_motion"] = float(head_motion)
        regen = True
    rebody = body_motion is not None and float(body_motion) != float(m.get("body_motion", 1.0))
    if rebody:
        m["body_motion"] = max(0.0, min(2.0, float(body_motion)))
    _save_meta(aid, m)
    if rebody and not (regen and engine() == "ditto"):
        queue_body(aid)
    if regen:   # head movement only affects DITTO's idle loop
        if engine() == "ditto":
            queue_idle(aid)
        else:
            try:
                os.remove(idle_path(aid, "ditto"))
            except OSError:
                pass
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
    _save_meta(aid, m)
    _enqueue(aid, True)


def queue_body(aid: str):
    """Make the avatar's body loop (again); the idle loop only if it is missing."""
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
        if redo or not _idle_fresh(aid, eng, _meta(aid)):
            if not _make_idle(aid, eng):
                continue
        m = _meta(aid)
        if _body_wanted(eng, m) and not _body_fresh(aid, eng, m):
            _make_body(aid, eng)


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
            "seconds": float(_cfg().get("idle_seconds", 8)), "head_motion": float(m.get("head_motion", 1.0))})
        if r.status_code != 200:
            raise RuntimeError(r.text[:300])
        os.replace(tmp, idle_path(aid, eng))
        m = _meta(aid)
        m[key] = "ready"
        m[f"idle_sig_{eng}"] = _idle_sig(eng)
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
    key = f"body_status_{eng}"
    try:
        m = _meta(aid)
        m[key] = "rendering"
        _save_meta(aid, m)
        face = {}
        try:   # where the face is, and the area the renderer changes (FlashHead's square)
            p.ensure(wait=True)
            r = httpx.post(p.url + "/face", timeout=120, json={"image_path": image_path(aid)})
            if r.status_code == 200:
                face = r.json()
        except Exception as e:
            log.warning(f"body loop for {aid}: no face position from {LABELS[eng]} ({e}); estimating it")
        t0 = time.time()
        sig = _body_sig(aid, eng, m)
        body.build(image_path(aid), idle_path(aid, eng), body_path(aid, eng), mask_path(aid, eng),
                   float(m.get("body_motion", 1.0)), face=face.get("face"), region=face.get("region"),
                   log=lambda s: log.info(f"avatar {aid}: {s}"))
        m = _meta(aid)
        m[key] = "ready"
        m[f"body_sig_{eng}"] = sig
        _save_meta(aid, m)
        log.info(f"body loop ready for avatar {aid} ({LABELS[eng]}, {time.time() - t0:.0f} s)")
    except Exception as e:
        log.error(f"body loop for {aid} ({LABELS[eng]}) failed: {e}")
        if os.path.isdir(_dir(aid)):
            m = _meta(aid)
            m[key] = "error"
            _save_meta(aid, m)


def start_background():
    _queue_stale()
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
    for a in list_all():
        if a["idle_status"] != "ready":
            queue_idle(a["id"])
        elif a["body_status"] not in ("ready", "off"):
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
    return {"engine": eng, "label": LABELS[eng], "wanted": wanted_engine(),
            "installed": p.installed(), "running": p.running(),
            "ready": bool(h and h.get("ok")), "loading": bool(h and h.get("loading")) or (p.running() and not h),
            "error": (h or {}).get("error") or p.error, "decoder": (h or {}).get("decoder"),
            "fps": (h or {}).get("fps", 0.0), "gpu": (h or {}).get("gpu"),
            "engines": {n: {"label": LABELS[n], "installed": q.installed()} for n, q in PROCS.items()}}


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


def render(wav_path: str, aid: str, out_path: str, follows: bool = False) -> dict:
    """Render one lip-synced clip (speech audio muxed in). Blocks until done.
    follows: the clip plays right after the previous one of the same reply
    (FlashHead then continues the motion from where that clip ended)."""
    eng = engine()
    p = PROCS[eng]
    p.ensure(wait=True)
    a = get(aid) or (list_all() or [None])[0]
    if a is None:
        raise RuntimeError("no avatar image available")
    req = {"audio_path": wav_path, "image_path": image_path(a["id"]), "out_path": out_path, "mux_audio": True}
    if eng == "ditto":
        req.update(head_motion=float(a.get("head_motion", 1.0)),
                   sampling_timesteps=int(_cfg().get("sampling_timesteps", 50)), half_rate=_half_rate())
    else:
        req.update(continue_motion=bool(follows))
    r = httpx.post(p.url + "/render", timeout=1800, json=req)
    if r.status_code != 200:
        raise RuntimeError(f"avatar render failed: {r.text[:300]}")
    return r.json()
