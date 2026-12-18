"""Avatar images, their idle loops, and the DITTO renderer process."""
from __future__ import annotations

import json
import os
import shutil
import threading
import time
import uuid

import httpx

from . import config, gpu, paths
from .log import log
from .procs import EngineProcess

MAX_SIDE = 1024


def _cfg():
    return config.section("avatar", default={}) or {}


def _warmup_image():
    items = list_all()
    return image_path(items[0]["id"]) if items else ""


PROC = EngineProcess(
    "ditto", "ditto_server.py",
    args_fn=lambda: ["--port", str(_cfg().get("port", 8902)), "--decoder", str(_cfg().get("decoder", "auto")),
                     "--warmup", _warmup_image()] + (["--audio-cpu"] if gpu.saver() else []),
    port_fn=lambda: int(_cfg().get("port", 8902)),
    start_timeout=1800,  # first start builds the TensorRT engine
)

_lock = threading.Lock()
_idle_queue: list[str] = []
_idle_cv = threading.Condition()


def _dir(aid: str) -> str:
    safe = "".join(c for c in (aid or "") if c.isalnum() or c in "-_")
    if not safe:
        raise ValueError(f"invalid avatar id {aid!r}")
    return os.path.join(paths.AVATARS, safe)


def image_path(aid: str) -> str:
    return os.path.join(_dir(aid), "image.png")


def idle_path(aid: str) -> str:
    return os.path.join(_dir(aid), "idle.mp4")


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
    v = int(os.path.getmtime(image_path(aid)))
    idle_ok = os.path.isfile(idle_path(aid))
    return {"id": aid, "name": m.get("name", aid), "head_motion": m.get("head_motion", 1.0),
            "created": m.get("created", 0),
            "image_url": f"/data/avatars/{aid}/image.png?v={v}",
            "idle_url": f"/data/avatars/{aid}/idle.mp4?v={int(os.path.getmtime(idle_path(aid)))}" if idle_ok else "",
            "idle_status": "ready" if idle_ok else m.get("idle_status", "pending")}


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
                     "idle_status": "pending"})
    queue_idle(aid)
    return get(aid)


def update(aid: str, name: str | None = None, head_motion: float | None = None) -> dict | None:
    m = _meta(aid)
    regen = False
    if name is not None:
        m["name"] = name
    if head_motion is not None and float(head_motion) != float(m.get("head_motion", 1.0)):
        m["head_motion"] = float(head_motion)
        regen = True
    _save_meta(aid, m)
    if regen:
        queue_idle(aid)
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
    m = _meta(aid)
    m["idle_status"] = "pending"
    _save_meta(aid, m)
    with _idle_cv:
        if aid not in _idle_queue:
            _idle_queue.append(aid)
        _idle_cv.notify()


def _idle_worker():
    while True:
        with _idle_cv:
            while not _idle_queue:
                _idle_cv.wait()
            aid = _idle_queue.pop(0)
        if not os.path.isfile(image_path(aid)):
            continue
        try:
            PROC.ensure(wait=True)
            m = _meta(aid)
            m["idle_status"] = "rendering"
            _save_meta(aid, m)
            tmp = idle_path(aid) + ".tmp.mp4"
            r = httpx.post(PROC.url + "/idle", timeout=1800, json={
                "image_path": image_path(aid), "out_path": tmp,
                "seconds": float(_cfg().get("idle_seconds", 8)), "head_motion": float(m.get("head_motion", 1.0))})
            if r.status_code != 200:
                raise RuntimeError(r.text[:300])
            os.replace(tmp, idle_path(aid))
            m["idle_status"] = "ready"
            _save_meta(aid, m)
            log.info(f"idle loop ready for avatar {aid}")
        except Exception as e:
            log.error(f"idle loop for {aid} failed: {e}")
            if os.path.isdir(_dir(aid)):
                m = _meta(aid)
                m["idle_status"] = "error"
                _save_meta(aid, m)


def start_background():
    for a in list_all():
        if a["idle_status"] != "ready":
            queue_idle(a["id"])   # no-op for ids already queued
    threading.Thread(target=_idle_worker, daemon=True).start()

    def boot():
        try:
            PROC.ensure(wait=True)
            log.info("avatar renderer ready")
        except Exception as e:
            log.error(f"avatar renderer failed to start: {e}")
    threading.Thread(target=boot, daemon=True).start()


def status() -> dict:
    h = PROC.health() if PROC.running() else None
    return {"installed": PROC.installed(), "running": PROC.running(),
            "ready": bool(h and h.get("ok")), "loading": bool(h and h.get("loading")) or (PROC.running() and not h),
            "error": (h or {}).get("error") or PROC.error, "decoder": (h or {}).get("decoder"),
            "fps": (h or {}).get("fps", 0.0), "gpu": (h or {}).get("gpu")}


def _half_rate() -> bool:
    mode = str(_cfg().get("half_rate", "auto")).lower()
    if mode in ("on", "true", "1"):
        return True
    if mode in ("off", "false", "0"):
        return False
    h = PROC.health() or {}
    fps = float(h.get("fps") or 0)
    return 0 < fps < 22


def prefetch(wav_path: str):
    """Let the renderer analyse a clip's audio ahead of its render (only does
    something when the audio analysis runs on the CPU)."""
    if not PROC.running():
        return
    try:
        httpx.post(PROC.url + "/prefetch", json={"audio_path": wav_path}, timeout=2)
    except Exception:
        pass


def render(wav_path: str, aid: str, out_path: str) -> dict:
    """Render one lip-synced clip (speech audio muxed in). Blocks until done."""
    PROC.ensure(wait=True)
    a = get(aid) or (list_all() or [None])[0]
    if a is None:
        raise RuntimeError("no avatar image available")
    r = httpx.post(PROC.url + "/render", timeout=1800, json={
        "audio_path": wav_path, "image_path": image_path(a["id"]), "out_path": out_path,
        "head_motion": float(a.get("head_motion", 1.0)),
        "sampling_timesteps": int(_cfg().get("sampling_timesteps", 50)),
        "half_rate": _half_rate(), "mux_audio": True})
    if r.status_code != 200:
        raise RuntimeError(f"avatar render failed: {r.text[:300]}")
    return r.json()
