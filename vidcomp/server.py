"""HTTP API + web UI."""
from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import os
import re
import secrets
import shutil
import subprocess
import sys
import threading
import time
import uuid

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from . import __version__, audio, avatars, characters, config, gpu, history, llm, memory, paths, pipeline, stt, vision, voices
from . import tts as tts_mod
from .log import RING, log
from .tts.omnivoice_tts import PROC as OMNI_PROC

app = FastAPI(title="vidcomp", version=__version__, docs_url=None, redoc_url=None)

# ---------------------------------------------------------------------------
# auth: a signed cookie; requests from this computer are trusted by default. Other devices
# may use the talk page without signing in (auth.guest_talk); settings need the sign-in

_SECRET_FILE = os.path.join(paths.DATA, "secret.key")
if not os.path.exists(_SECRET_FILE):
    with open(_SECRET_FILE, "w") as f:
        f.write(secrets.token_hex(32))
with open(_SECRET_FILE) as f:
    _SECRET = f.read().strip().encode()

PUBLIC = ("/login", "/static/", "/favicon.ico", "/ca.crt")
# what a guest (another device, not signed in) may use: the talk page and what it needs
_GUEST = re.compile(r"^(/|/data/(turns|avatars)/.*|/api/bootstrap|/api/turn|/api/turn/[\w-]+/(events|cancel)"
                    r"|/api/history|/api/history/clear)$")


def _token(user: str, pw: str) -> str:
    return hmac.new(_SECRET, f"{user}:{pw}".encode(), hashlib.sha256).hexdigest()


def _is_local(request: Request) -> bool:
    host = request.client.host if request.client else ""
    return host in ("127.0.0.1", "::1", "localhost")


def _access(request: Request) -> str:
    """local (this computer, trusted), user (signed in), guest or none."""
    a = config.section("auth", default={}) or {}
    if a.get("trust_localhost", True) and _is_local(request):
        return "local"
    want = _token(a.get("username", "admin"), a.get("password", ""))
    if a.get("password") and hmac.compare_digest(request.cookies.get("vc_session", ""), want):
        return "user"
    return "guest" if a.get("guest_talk", True) else "none"


@app.middleware("http")
async def auth_mw(request: Request, call_next):
    path = request.url.path
    if path.startswith(PUBLIC):
        return await call_next(request)
    access = _access(request)
    request.state.access = access
    if access in ("local", "user") or (access == "guest" and _GUEST.match(path)):
        return await call_next(request)
    if path.startswith("/api/") or path.startswith("/data/"):
        return JSONResponse({"error": "login required"}, status_code=401)
    return RedirectResponse(f"/login?next={path}")


@app.get("/login")
def login_page():
    return FileResponse(os.path.join(paths.WEB, "login.html"))


@app.post("/login")
async def login(request: Request, username: str = Form(""), password: str = Form(""), next: str = Form("/")):
    a = config.section("auth", default={}) or {}
    if not a.get("password"):
        return RedirectResponse("/login?error=nopassword", status_code=303)
    ok = hmac.compare_digest(username.strip().lower(), str(a.get("username", "admin")).lower()) and \
        hmac.compare_digest(password, str(a.get("password")))
    if not ok:
        await asyncio.sleep(1.0)
        return RedirectResponse("/login?error=1", status_code=303)
    dest = next if next.startswith("/") and not next.startswith("//") else "/"
    resp = RedirectResponse(dest, status_code=303)
    resp.set_cookie("vc_session", _token(a.get("username", "admin"), a["password"]),
                    max_age=60 * 60 * 24 * 90, httponly=True, samesite="lax", secure=request.url.scheme == "https")
    return resp


@app.get("/logout")
def logout():
    resp = RedirectResponse("/login")
    resp.delete_cookie("vc_session")
    return resp


# ---------------------------------------------------------------------------
# pages + static

app.mount("/static", StaticFiles(directory=paths.WEB), name="static")
app.mount("/data/turns", StaticFiles(directory=paths.TURNS), name="turns")
app.mount("/data/avatars", StaticFiles(directory=paths.AVATARS), name="avatars")


@app.get("/")
def index():
    return FileResponse(os.path.join(paths.WEB, "index.html"))


@app.get("/admin")
def admin():
    return FileResponse(os.path.join(paths.WEB, "admin.html"))


@app.get("/ca.crt")
def ca_certificate():
    """The certificate authority of vidcomp's https certificate: installing it on a
    device removes the browser's warning (public: a device needs it before signing in)."""
    from . import tls
    if not os.path.isfile(tls.CA_CRT):
        raise HTTPException(404, "vidcomp has not been started in https mode yet")
    return FileResponse(tls.CA_CRT, media_type="application/x-x509-ca-cert", filename="vidcomp-ca.crt")


@app.get("/favicon.ico")
def favicon():
    return FileResponse(os.path.join(paths.WEB, "favicon.svg"), media_type="image/svg+xml")


# ---------------------------------------------------------------------------
# talking


def _full(request: Request) -> bool:
    """This computer or signed in: private characters too."""
    return getattr(request.state, "access", "local") in ("local", "user")


def _character(request: Request, cid: str) -> dict:
    """The character to talk to; a guest only gets the ones not private."""
    c = characters.find(cid, _full(request))
    if c is None:
        raise HTTPException(404, "no such character")
    return c


@app.get("/api/bootstrap")
def bootstrap(request: Request):
    full = _full(request)
    chars = characters.visible(full)
    avs = avatars.list_all()
    if not full:      # a guest sees only the faces of the characters it can pick
        used = {c.get("avatar") for c in chars}
        avs = [a for a in avs if a["id"] in used]
    return {"version": __version__, "characters": chars, "avatars": avs,
            "avatar": avatars.status(), "ui": config.section("ui", default={}) or {},
            "access": getattr(request.state, "access", "local")}


def _upload_name(f: UploadFile) -> str:
    name = os.path.basename((f.filename or "").replace("\\", "/"))
    return "".join(c for c in name if c.isprintable())[:80]


@app.post("/api/turn")
async def turn(request: Request, character: str = Form(""), text: str = Form(""), video: str = Form("1"),
               audio_file: UploadFile | None = File(None),
               images: list[UploadFile] | None = File(None), image_kinds: list[str] | None = Form(None),
               files: list[UploadFile] | None = File(None),
               proactive: int = Form(0), proactive_count: int = Form(1)):
    """A message: typed text or a recording, plus pictures (screen, webcam,
    dropped images) and dropped text files. proactive > 0: no message; the user
    has been silent that many seconds and the character speaks up by itself."""
    character = _character(request, character)["id"]     # a guest: not a private one
    images, files, kinds = images or [], files or [], image_kinds or []
    shared_imgs, docs = [], []
    for f in files:                       # dropped files: pictures go with the pictures
        data = await f.read()
        name = _upload_name(f)
        if (f.content_type or "").startswith("image/") or os.path.splitext(name)[1].lower() in (
                ".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp"):
            images.append(f)
            kinds.append("file")
            await f.seek(0)
        elif vision.is_text_file(name) or (f.content_type or "").startswith("text/"):
            try:
                docs.append({"name": name or "file.txt", "text": vision.read_text(name, data)})
            except vision.ShareError as e:
                raise HTTPException(400, str(e))
        else:
            raise HTTPException(400, f"{name or 'That file'}: only pictures and text files can be shared.")
    if len(images) > vision.MAX_IMAGES:
        raise HTTPException(400, f"Share up to {vision.MAX_IMAGES} pictures per message.")
    if len(docs) > vision.MAX_DOCS:
        raise HTTPException(400, f"Share up to {vision.MAX_DOCS} text files per message.")
    for i, f in enumerate(images):
        try:
            jpeg = await run_in_threadpool(vision.normalize_image, await f.read())
        except vision.ShareError as e:
            raise HTTPException(400, str(e))
        kind = kinds[i] if i < len(kinds) and kinds[i] in ("screen", "camera", "file") else "file"
        shared_imgs.append({"data": jpeg, "kind": kind, "name": _upload_name(f) if kind == "file" else ""})

    path = ""
    if audio_file is not None:
        ext = os.path.splitext(audio_file.filename or "")[1] or ".webm"
        path = os.path.join(paths.TMP, f"rec_{uuid.uuid4().hex[:8]}{ext}")
        with open(path, "wb") as f:
            f.write(await audio_file.read())
    elif not text.strip() and not shared_imgs and not docs and proactive <= 0:
        raise HTTPException(400, "say or type something")
    t = pipeline.start(character, text=text, audio_path=path, video=video == "1", images=shared_imgs, docs=docs,
                       proactive=max(0, proactive), proactive_count=proactive_count, local=_is_local(request))
    return {"id": t.id}


@app.get("/api/turn/{tid}/events")
async def turn_events(tid: str, since: int = 0):
    t = pipeline.TURNS.get(tid)
    if t is None:
        raise HTTPException(404, "unknown turn")

    async def gen():
        i = since
        last = time.time()
        while True:
            evs = t.events[i:]
            for ev in evs:
                yield f"data: {json.dumps(ev)}\n\n"
                i += 1
                if ev["type"] == "done":
                    return
            if not evs:
                if time.time() - last > 15:
                    last = time.time()
                    yield ": keepalive\n\n"
                await asyncio.sleep(0.05)
            else:
                last = time.time()

    return StreamingResponse(gen(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})


@app.post("/api/turn/{tid}/cancel")
def turn_cancel(tid: str):
    t = pipeline.TURNS.get(tid)
    if t:
        t.cancelled = True
    return {"ok": True}


@app.get("/api/history")
def get_history(request: Request, character: str):
    return history.load(_character(request, character)["id"])[-50:]


@app.post("/api/history/clear")
def clear_history(request: Request, character: str = Form(...)):
    history.clear(_character(request, character)["id"])
    return {"ok": True}


# ---------------------------------------------------------------------------
# characters + avatars


@app.get("/api/characters")
def list_characters():
    return characters.all()


@app.post("/api/characters")
async def save_character(request: Request):
    return characters.save(await request.json())


@app.post("/api/characters/order")
async def order_characters(request: Request):
    ids = (await request.json()).get("ids") or []
    return characters.reorder([str(i) for i in ids])


@app.delete("/api/characters/{cid}")
def delete_character(cid: str):
    characters.remove(cid)
    return {"ok": True}


@app.get("/api/avatars")
def list_avatars():
    return avatars.list_all()


@app.post("/api/avatars")
async def add_avatar(image: UploadFile = File(...), name: str = Form(""), head_motion: float = Form(1.0),
                     body_style: str = Form("simple"), body_level: int | None = Form(None),
                     body_motion: float | None = Form(None), face_area: str = Form(""),
                     body_prompt: str | None = Form(None), body_cfg: int | None = Form(None),
                     body_speed: float | None = Form(None)):
    tmp = os.path.join(paths.TMP, f"up_{uuid.uuid4().hex[:8]}{os.path.splitext(image.filename or '')[1]}")
    with open(tmp, "wb") as f:
        f.write(await image.read())
    try:
        area = json.loads(face_area) if face_area.strip() else None
        if area is not None and (not isinstance(area, list) or len(area) != 4):
            raise ValueError("face_area must be [x, y, w, h]")
        return await run_in_threadpool(avatars.add, tmp, name or os.path.splitext(image.filename or "Avatar")[0],
                                       head_motion, None, body_style, body_level, body_motion, area,
                                       body_prompt, body_cfg, body_speed)
    except json.JSONDecodeError:
        raise HTTPException(400, "face_area must be [x, y, w, h]")
    except ValueError as e:
        raise HTTPException(400, str(e))
    finally:
        try:
            os.remove(tmp)
        except OSError:
            pass


@app.post("/api/avatars/order")
async def order_avatars(request: Request):
    avatars.reorder([str(i) for i in (await request.json()).get("ids") or []])
    return avatars.list_all()


@app.post("/api/avatars/preview-area")
async def preview_avatar_area(image: UploadFile = File(...)):
    """For drawing the face area of a picture before uploading it."""
    tmp = os.path.join(paths.TMP, f"up_{uuid.uuid4().hex[:8]}{os.path.splitext(image.filename or '')[1]}")
    with open(tmp, "wb") as f:
        f.write(await image.read())
    try:
        return await run_in_threadpool(avatars.preview_area, tmp)
    except ValueError as e:
        raise HTTPException(400, str(e))
    finally:
        try:
            os.remove(tmp)
        except OSError:
            pass


@app.put("/api/avatars/{aid}")
async def edit_avatar(aid: str, request: Request):
    if avatars.get(aid) is None:
        raise HTTPException(404, "unknown avatar")
    d = await request.json()
    try:
        return await run_in_threadpool(avatars.update, aid, d.get("name"), d.get("head_motion"), d.get("body_motion"),
                                       d.get("body_style"), bool(d.get("new_take")),
                                       d["face_area"] if "face_area" in d else avatars._UNSET, d.get("body_level"),
                                       d.get("body_prompt"), d.get("body_cfg"), d.get("body_speed"))
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.post("/api/avatars/{aid}/body-video")
async def upload_body_video(aid: str, video: UploadFile = File(...)):
    """A body movement video made elsewhere (another AI video generator); it becomes the body loop."""
    if avatars.get(aid) is None:
        raise HTTPException(404, "unknown avatar")
    tmp = os.path.join(paths.TMP, f"up_{uuid.uuid4().hex[:8]}{os.path.splitext(video.filename or '')[1]}")
    size, limit = 0, avatars.OWN_VIDEO_MAX_MB * 2**20
    try:
        with open(tmp, "wb") as f:
            while chunk := await video.read(2**20):
                size += len(chunk)
                if size > limit:
                    raise ValueError(f"the video is larger than {avatars.OWN_VIDEO_MAX_MB} MB")
                f.write(chunk)
        return await run_in_threadpool(avatars.set_own_video, aid, tmp, video.filename or "")
    except ValueError as e:
        raise HTTPException(400, str(e))
    finally:
        try:
            os.remove(tmp)
        except OSError:
            pass


@app.get("/api/avatars/{aid}/area")
def avatar_area(aid: str):
    if avatars.get(aid) is None:
        raise HTTPException(404, "unknown avatar")
    return avatars.area_info(aid)


@app.delete("/api/avatars/{aid}")
def delete_avatar(aid: str):
    avatars.remove(aid)
    return {"ok": True}


@app.post("/api/avatars/{aid}/idle")
def regen_idle(aid: str):
    if avatars.get(aid) is None:
        raise HTTPException(404, "unknown avatar")
    avatars.queue_idle(aid)
    return {"ok": True}


# ---------------------------------------------------------------------------
# voices / TTS


@app.get("/api/tts/engines")
def tts_engines():
    out = []
    for name, e in tts_mod.ENGINES.items():
        cfg = tts_mod.engine_cfg(name)
        info = e.info(cfg)
        info["config"] = config.masked(cfg)
        out.append(info)
    return out


_voice_cache: dict = {}


@app.get("/api/tts/voices")
async def tts_voices(engine: str, refresh: int = 0):
    e = tts_mod.get(engine)
    cfg = tts_mod.engine_cfg(engine)
    key = (engine, json.dumps(cfg, sort_keys=True))
    if not refresh and key in _voice_cache and time.time() - _voice_cache[key][0] < 3600:
        return _voice_cache[key][1]
    try:
        vs = await run_in_threadpool(e.voices, cfg)
    except Exception as ex:
        raise HTTPException(502, f"could not list voices: {ex}")
    _voice_cache[key] = (time.time(), vs)
    return vs


@app.post("/api/tts/test")
async def tts_test(request: Request):
    d = await request.json()
    engine = d.get("engine") or "edge_tts"
    text = (d.get("text") or "Hi! This is how I sound. Nice to meet you.").strip()[:500]
    out = os.path.join(paths.TURNS, "_tests", f"t_{uuid.uuid4().hex[:8]}.wav")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    try:
        _, dur = await run_in_threadpool(lambda: tts_mod.synthesize(
            text, engine, d.get("voice") or "", d.get("speed"), out, pitch=d.get("pitch")))
    except Exception as ex:
        raise HTTPException(400, str(ex))
    return {"url": "/data/turns/_tests/" + os.path.basename(out), "duration": round(dur, 2)}


@app.get("/api/voices")
def list_voices():
    return voices.all()


@app.post("/api/voices")
async def add_voice(name: str = Form(...), kind: str = Form("design"), instruct: str = Form(""),
                    transcript: str = Form(""), audio_file: UploadFile | None = File(None)):
    if kind == "design":
        if not instruct.strip():
            raise HTTPException(400, "describe the voice, e.g. 'female, young adult, low pitch, british accent'")
        return voices.add(name, "design", instruct=instruct)
    if audio_file is None:
        raise HTTPException(400, "upload or record a 5-15 second voice sample")
    raw = os.path.join(paths.TMP, f"ref_{uuid.uuid4().hex[:8]}")
    with open(raw, "wb") as f:
        f.write(await audio_file.read())
    wav = raw + ".wav"
    try:
        dur = await run_in_threadpool(audio.decode_to_wav, open(raw, "rb").read(), wav, 24000)
    except Exception as ex:
        raise HTTPException(400, str(ex))
    finally:
        os.remove(raw)
    if dur < 3:
        os.remove(wav)
        raise HTTPException(400, "the sample is too short; use 5-15 seconds of clear speech")
    if not transcript.strip():
        try:
            transcript = await run_in_threadpool(stt.transcribe, wav)
        except Exception as ex:
            log.warning(f"could not transcribe voice sample: {ex}")
    return voices.add(name, "clone", ref_wav_src=wav, transcript=transcript)


@app.put("/api/voices/{vid}")
async def edit_voice(vid: str, request: Request):
    d = await request.json()
    v = voices.update(vid, name=d.get("name"), instruct=d.get("instruct"), transcript=d.get("transcript"))
    if v is None:
        raise HTTPException(404, "not found")
    return v


@app.delete("/api/voices/{vid}")
def delete_voice(vid: str):
    voices.remove(vid)
    return {"ok": True}


@app.get("/api/voices/{vid}/sample")
def voice_sample(vid: str):
    v = voices.get(vid)
    if not v or not v.get("ref_file"):
        raise HTTPException(404, "no sample")
    return FileResponse(voices.ref_path(v), media_type="audio/wav")


# ---------------------------------------------------------------------------
# settings


@app.get("/api/settings")
def get_settings():
    return config.masked(config.get())


@app.post("/api/settings")
async def save_settings(request: Request):
    new = await request.json()
    old = config.get()
    merged = config.unmask(new, old)
    saver_before = gpu.saver()
    stt_changed = merged.get("stt") != old.get("stt")
    engine_before = avatars.engine()
    ma, oa = merged.get("avatar") or {}, old.get("avatar") or {}
    avatar_changed = any(ma.get(k) != oa.get(k) for k in ("port", "decoder", "flashhead", "aura"))
    config.save(merged)
    _voice_cache.clear()
    if stt_changed:
        stt.unload()
        threading.Thread(target=stt.preload, daemon=True).start()
    saver_changed = gpu.saver() != saver_before
    if saver_changed:
        log.info(f"GPU memory saver {'on' if gpu.saver() else 'off'}")
        threading.Thread(target=_reload_kokoro, daemon=True).start()
    if avatars.engine() != engine_before:
        threading.Thread(target=avatars.switch_engine, daemon=True).start()
    elif avatar_changed or saver_changed:
        threading.Thread(target=avatars.restart, daemon=True).start()
    return config.masked(config.get())


def _reload_kokoro():
    """Move Kokoro to the device the saver setting asks for, if it is in use."""
    if any(c.get("tts_engine") == "kokoro" for c in characters.all()):
        try:
            tts_mod.get("kokoro").preload(tts_mod.engine_cfg("kokoro"))
        except Exception as e:
            log.error(f"Kokoro failed to load: {e}")


@app.post("/api/llm/models")
async def llm_models(request: Request):
    p = await request.json()
    old = next((x for x in config.section("llm", "presets", default=[]) if x.get("name") == p.get("name")), {})
    p = config.unmask(p, old)
    try:
        return await run_in_threadpool(llm.list_models, p)
    except Exception as ex:
        raise HTTPException(502, f"could not reach {p.get('base_url')}: {ex}")


@app.post("/api/llm/reload")
async def llm_reload():
    """Unload and load the model again (Ollama), so it is placed on the GPU with
    everything vidcomp needs already loaded."""
    try:
        return await run_in_threadpool(llm.reload)
    except Exception as ex:
        raise HTTPException(502, str(ex))


@app.post("/api/llm/unload")
async def llm_unload():
    """Take the model off the GPU now (Ollama); it loads again on the next message."""
    try:
        return await run_in_threadpool(llm.unload)
    except Exception as ex:
        raise HTTPException(502, str(ex))


@app.post("/api/llm/test")
async def llm_test(request: Request):
    d = await request.json()
    out = []
    try:
        await run_in_threadpool(llm.chat, [{"role": "user", "content": "Say hello in one short sentence."}],
                                out.append, "_test", d.get("name") or "")
    except Exception as ex:
        raise HTTPException(502, str(ex))
    return {"reply": "".join(out)}


# ---------------------------------------------------------------------------
# memory


@app.get("/api/memory")
def get_memory(character: str):
    return memory.notes(character)


@app.post("/api/memory/{cid}")
async def add_memory(cid: str, request: Request):
    memory.add(cid, (await request.json()).get("text", ""))
    return memory.notes(cid)


@app.delete("/api/memory/{cid}/{idx}")
def delete_memory(cid: str, idx: int):
    memory.remove(cid, idx)
    return memory.notes(cid)


@app.put("/api/memory/{cid}/{idx}")
async def change_memory(cid: str, idx: int, request: Request):
    body = await request.json()
    if "text" in body:
        memory.set_text(cid, idx, str(body["text"]))
    if "on" in body:
        memory.set_on(cid, idx, bool(body["on"]))
    return memory.notes(cid)


@app.post("/api/memory/{cid}/clear")
def clear_memory(cid: str):
    memory.clear(cid)
    return {"ok": True}


# ---------------------------------------------------------------------------
# status + engines

_install_jobs: dict = {}


@app.get("/api/status")
def status():
    return {
        "version": __version__,
        "gpu": gpu.info(),
        "saver": {"on": gpu.saver(), "llm_local": gpu.llm_is_local()},
        "llm": llm.status(),
        "avatar": avatars.status(),
        "stt": stt.status(),
        "omnivoice": {"installed": OMNI_PROC.installed(), "running": OMNI_PROC.running(),
                      "ready": OMNI_PROC.running() and OMNI_PROC.ready(), "error": OMNI_PROC.error,
                      "install": _install_jobs.get("omnivoice")},
        "ditto": {"installed": avatars.DITTO.installed(), "in_use": avatars.engine() == "ditto",
                  "block": avatars.in_use_block("ditto"), "install": _install_jobs.get("ditto")},
        "flashhead": {"installed": avatars.FLASHHEAD.installed(), "in_use": avatars.engine() == "flashhead",
                      "block": avatars.in_use_block("flashhead"), "install": _install_jobs.get("flashhead")},
        "aura": {"installed": avatars.AURA.installed() and avatars.aura_has("1.3b"),
                 "has_5b": avatars.aura_has("5b"), "in_use": avatars.engine() == "aura",
                 "block": avatars.in_use_block("aura"), "block_5b": avatars.in_use_block("aura5b"),
                 "install": _install_jobs.get("aura"), "install_5b": _install_jobs.get("aura5b")},
        "motion": {"installed": avatars.motion_installed(), "install": _install_jobs.get("motion")},
        "logs": list(RING)[-80:],
    }


@app.post("/api/avatar/unload")
def avatar_unload():
    avatars.unload()
    return avatars.status()


@app.post("/api/avatar/load")
def avatar_load():
    avatars.load()
    return avatars.status()


@app.post("/api/engines/{name}/restart")
def engine_restart(name: str):
    proc = {**avatars.PROCS, "omnivoice": OMNI_PROC}.get(name)
    if not proc:
        raise HTTPException(404, "unknown engine")
    proc.stop()
    threading.Thread(target=lambda: proc.ensure(wait=False), daemon=True).start()
    return {"ok": True}


@app.post("/api/engines/{name}/stop")
def engine_stop(name: str):
    proc = {**avatars.PROCS, "omnivoice": OMNI_PROC}.get(name)
    if proc:
        proc.stop()
    return {"ok": True}


def _uv() -> str:
    local = os.path.join(paths.ROOT, ".tools", "uv", "uv.exe")
    return local if os.path.isfile(local) else (shutil.which("uv") or "uv")


def _install_steps(name: str) -> list[tuple[str, list[str]]]:
    setup = [sys.executable, os.path.join(paths.ROOT, "scripts", "setup_tasks.py")]
    sync = [_uv(), "sync", "--frozen", "--project", os.path.join(paths.ENGINES, name)]
    if name == "omnivoice":
        return [("Installing OmniVoice", sync)]
    if name == "ditto":
        return [("Downloading the DITTO source", setup + ["ditto-src"]),
                ("Installing the DITTO packages", sync),
                ("Downloading the DITTO models (about 2 GB)", setup + ["models"])]
    if name == "aura":
        return [("Downloading the AURA source", setup + ["aura-src"]),
                ("Installing the AURA packages", [_uv(), "sync", "--frozen", "--project", os.path.join(paths.ENGINES, "aura")]),
                ("Downloading AURA-1.3B (about 7 GB)", setup + ["aura-models", "1.3b"]),
                ("Downloading the light video decoder (45 MB)", setup + ["aura-taehv"])]
    if name == "aura5b":
        return [("Downloading AURA-5B (about 27 GB, kept as 16 GB)", setup + ["aura-models", "5b"])]
    if name == "motion":
        return [("Installing the AI movement packages", sync),
                ("Downloading the AI movement model (about 6 GB)", setup + ["motion-model"])]
    return [("Downloading the FlashHead source", setup + ["flashhead-src"]),
            ("Installing the FlashHead packages", sync),
            ("Downloading the FlashHead model (about 8 GB)", setup + ["flashhead-models"])]


_INSTALL_DONE = {
    "ditto": "Installed. Choose DITTO in Settings > Avatars; its first start builds an engine optimized for your GPU "
             "(a few minutes).",
    "omnivoice": "Installed. The model (about 3 GB) downloads on first use.",
    "flashhead": "Installed. Choose FlashHead in Settings > Avatars; its first start compiles it for your GPU "
                 "(a few minutes).",
    "motion": "Installed. Choose an AI body movement style for an avatar in Settings > Avatars.",
    "aura": "Installed. Choose AURA in Settings > Avatars; its first start compiles it for your GPU (a few minutes).",
    "aura5b": "AURA-5B is ready. Choose it in Settings > Avatars (Renderer: AURA, then Model: AURA-5B).",
}


@app.post("/api/engines/{name}/install")
def install_engine(name: str):
    if name not in _INSTALL_DONE:
        raise HTTPException(404, "unknown engine")
    job = _install_jobs.get(name)
    if job and job.get("state") == "running":
        return job
    job = {"state": "running", "log": [], "started": time.time()}
    _install_jobs[name] = job
    if name == "ditto" and os.path.isfile(avatars.DITTO_REMOVED):
        os.remove(avatars.DITTO_REMOVED)      # wanted again: install.bat keeps it from now on

    def run():
        env = dict(os.environ)
        env.setdefault("UV_CACHE_DIR", os.path.join(paths.ROOT, ".cache", "uv"))
        env.setdefault("UV_PYTHON_INSTALL_DIR", os.path.join(paths.ROOT, ".tools", "python"))
        env["UV_PYTHON_PREFERENCE"] = "only-managed"
        env.setdefault("UV_LINK_MODE", "hardlink")
        env["PYTHONIOENCODING"] = "utf-8"
        try:
            for what, cmd in _install_steps(name):
                job["log"] = (job["log"] + [f"== {what}"])[-40:]
                p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env,
                                     encoding="utf-8", errors="replace",
                                     creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                for line in p.stdout:
                    line = line.rstrip()
                    if line:
                        job["log"] = (job["log"] + [line[-300:]])[-40:]
                if p.wait() != 0:
                    job["state"] = "failed"
                    job["log"].append(f"{what} failed (exit code {p.returncode}).")
                    return
            job["state"] = "done"
            job["log"].append(_INSTALL_DONE[name])
            log.info(f"{name} installed")
            if name == "motion":   # avatars set to an AI style used the simple warp until now
                avatars._queue_stale()
        except Exception as ex:
            job["state"] = "failed"
            job["log"].append(str(ex))

    threading.Thread(target=run, daemon=True).start()
    return job


_UNINSTALLABLE = ("ditto", "flashhead", "aura", "aura5b")


@app.post("/api/engines/{name}/uninstall")
def uninstall_engine(name: str):
    """Delete an avatar renderer that is not in use (or AURA-5B's model), to free disk space."""
    if name not in _UNINSTALLABLE:
        raise HTTPException(404, "unknown engine")
    why = avatars.in_use_block(name)
    if why:
        raise HTTPException(409, why)
    related = [name] + (["aura5b"] if name == "aura" else ["aura"] if name == "aura5b" else [])
    for n in related:
        j = _install_jobs.get(n)
        if j and j.get("state") == "running":
            raise HTTPException(409, "wait until the " + ("removal" if j.get("kind") == "uninstall" else "install")
                                + " that is running finishes")
    job = {"state": "running", "kind": "uninstall", "log": [], "started": time.time()}
    _install_jobs[name] = job

    def run():
        say = lambda line: job.__setitem__("log", (job["log"] + [line])[-40:])
        try:
            freed = avatars.uninstall(name, say)
            job["state"] = "done"
            say(f"Uninstalled; {freed / 2**30:.1f} GB freed." + (" Install it again here at any time." if name != "aura5b" else ""))
        except Exception as ex:
            job["state"] = "failed"
            say(str(ex))

    threading.Thread(target=run, daemon=True).start()
    return job
