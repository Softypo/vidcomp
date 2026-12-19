"""One conversation turn: speech -> text -> LLM (streamed) -> sentences -> TTS
-> avatar clips, all overlapping.

Chunking adapts to the renderer: the first sentence is voiced and rendered on
its own so the avatar starts talking quickly; while a clip renders, the next
sentences pile up and become one larger chunk, so the renderer is never idle
and the number of clip seams stays low.
"""
from __future__ import annotations

import os
import re
import threading
import time
import uuid
import webbrowser

from . import avatars, characters, config, history, links, llm, memory, paths, stt, tools, vision
from . import tts as tts_mod
from .log import log

TURNS: dict[str, "Turn"] = {}
VISION_NOTE = ("\n- The user can show you their screen, their webcam or pictures. When they do, react to what you "
               "actually see in the image, briefly and naturally; do not describe it in detail unless asked.")
# The user message of a turn the character starts on its own (the user has been
# silent). Chat templates need a user message between two replies, so the
# model gets this stage direction instead of words from the user.
PROACTIVE_NOTE = ("[No new message: I have been quiet for {idle}. Speak up on your own, the way a friend would: "
                  "follow up on something from earlier, ask me something, or share a passing thought{see}. "
                  "One or two short sentences. Do not mention this note.]")
PROACTIVE_AGAIN = (" You already spoke up {n} and I have not answered; do not repeat yourself. Say something different, "
                   "or gently check whether I am still there.")
LINKS_NOTE = ("\n- Your web search results are shown to the user as clickable links in the chat, so do not read "
              "out web addresses. When you mention a web page, write it as a markdown link [title](address): it is "
              "shown, not spoken.{open}")
OPEN_NOTE = (" You can open web pages for the user: the open_link tool opens a page in a new tab of their web "
             "browser. When they ask you to open a page, a link or one of your search results, call open_link with "
             "its address; never say that you cannot open links.")
# Added to the user's message when they ask to open a page (see links.py)
OPENED_NOTE = ("\n\n[Done by the app just now, as I asked: {done} Do not call open_link for it again; just tell me "
               "in a few words.]")
OPEN_NUDGE = "\n\n[You can open web pages for me: call the open_link tool with the page's address.]"
_SENT_END = re.compile(r"(?<=[.!?\u2026\u3002\uff01\uff1f])[\"')\]]*\s+|\n+")


class Cancelled(Exception):
    pass


def _idle_words(seconds: int) -> str:
    if seconds < 90:
        return f"{max(1, seconds)} seconds"
    m = round(seconds / 60)
    return "a minute" if m == 1 else f"{m} minutes"


class Turn:
    def __init__(self, character_id: str, video: bool):
        self.id = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
        self.dir = os.path.join(paths.TURNS, self.id)
        os.makedirs(self.dir, exist_ok=True)
        self.character = characters.get(character_id)
        self.video = video
        self.events: list[dict] = []
        self.cv = threading.Condition()
        self.done = False
        self.cancelled = False
        self.user_text = ""
        self.images: list[dict] = []   # {"file", "kind", "name"} inside self.dir
        self.docs: list[dict] = []     # {"name", "text"}
        self.assistant_text = ""
        self.clips: list[dict] = []
        self.created = time.time()
        self.proactive = 0           # > 0: the character speaks up after this many silent seconds
        self.proactive_count = 1     # how many times in a row, the user still silent
        self.local = False           # the user is at this computer (links open in its browser)
        self.links: list[dict] = []  # links shown in this turn: {"title", "url", "kind": search|open}

    def url(self, name: str) -> str:
        return f"/data/turns/{self.id}/{name}"

    def emit(self, type_: str, **kw):
        with self.cv:
            ev = {"seq": len(self.events), "type": type_, **kw}
            self.events.append(ev)
            self.cv.notify_all()

    def check(self):
        if self.cancelled:
            raise Cancelled()


def start(character_id: str, text: str = "", audio_path: str = "", video: bool = True,
          images: list[dict] | None = None, docs: list[dict] | None = None,
          proactive: int = 0, proactive_count: int = 1, local: bool = False) -> Turn:
    """images: [{"data": jpeg bytes, "kind": screen|camera|file, "name"}] (already
    normalized by vision.normalize_image); docs: [{"name", "text"}].
    proactive: the user has been silent this many seconds and the character
    speaks up on its own (text and audio are ignored)."""
    t = Turn(character_id, video)
    t.local = bool(local)
    if proactive > 0:
        t.proactive, t.proactive_count = int(proactive), max(1, int(proactive_count))
        text, audio_path = "", ""
    for i, im in enumerate(images or []):
        name = f"img_{i}.jpg"
        with open(os.path.join(t.dir, name), "wb") as f:
            f.write(im["data"])
        t.images.append({"file": name, "kind": im.get("kind") or "file", "name": im.get("name") or ""})
    t.docs = list(docs or [])
    TURNS[t.id] = t
    for tid in [k for k, v in TURNS.items() if time.time() - v.created > 3600]:
        TURNS.pop(tid, None)
    threading.Thread(target=_run, args=(t, text, audio_path), daemon=True).start()
    return t


def _run(t: Turn, text: str, audio_path: str):
    try:
        if audio_path:
            t.emit("status", phase="listening")
            text = stt.transcribe(audio_path)
            if not text and not (t.images or t.docs):
                t.emit("error", message="I didn't catch that. Try again?")
                return
        t.user_text = (text or "").strip()
        if not t.proactive:
            t.emit("user", text=t.user_text, images=[t.url(i["file"]) for i in t.images],
                   docs=[d["name"] for d in t.docs])
        _respond(t)
    except Cancelled:
        t.emit("cancelled")
    except Exception as e:
        log.exception("turn failed")
        t.emit("error", message=str(e) or type(e).__name__)
    finally:
        if audio_path:
            try:
                os.remove(audio_path)
            except OSError:
                pass
        if (t.user_text or t.images or t.docs or t.proactive) and t.assistant_text:
            entry = {"id": t.id, "t": int(t.created), "user": t.user_text, "assistant": t.assistant_text.strip(),
                     "clips": t.clips}
            if t.links:
                entry["links"] = t.links
            if t.proactive:
                entry["proactive"] = True
                entry["llm_user"] = _user_content(t)
            if t.images or t.docs:
                entry["images"] = [{"url": t.url(i["file"]), "kind": i["kind"], "name": i["name"]} for i in t.images]
                entry["docs"] = [d["name"] for d in t.docs]
                entry["llm_user"] = _user_content(t)
            history.append(t.character["id"], entry)
        with t.cv:
            t.done = True
            t.events.append({"seq": len(t.events), "type": "done"})
            t.cv.notify_all()


def _respond(t: Turn):
    c = t.character
    engine = c.get("tts_engine") or "edge_tts"
    voice = c.get("voice") or ""
    speed = c.get("speed")
    pitch = c.get("pitch")
    max_chars = int(config.section("tts", "max_chunk_chars", default=240) or 240)
    want_video = t.video

    sentences: list[str] = []
    state = {"llm_done": False, "tts_done": False}
    cv = threading.Condition()
    render_q: list[dict] = []

    # ---- TTS worker -------------------------------------------------------
    def tts_worker():
        idx = 0
        try:
            while True:
                with cv:
                    while not t.cancelled and not (
                            (sentences and (not want_video or not render_q)) or (state["llm_done"] and not sentences)):
                        cv.wait(0.25)
                    t.check()
                    if not sentences and state["llm_done"]:
                        return
                    chunk = sentences.pop(0)
                    # the first chunk stays short so the face starts talking quickly
                    limit = max_chars if idx else min(max_chars, 60)
                    while sentences and len(chunk) + 1 + len(sentences[0]) <= limit:
                        chunk += " " + sentences.pop(0)
                spoken = llm.clean_for_speech(chunk)
                if not re.search(r"\w", spoken):
                    continue
                wav = os.path.join(t.dir, f"a_{idx}.wav")
                try:
                    _, dur = tts_mod.synthesize(spoken, engine, voice=voice, speed=speed, out_path=wav, pitch=pitch)
                except Exception as e:
                    log.error(f"TTS failed: {e}")
                    t.emit("tts_error", i=idx, text=spoken, message=str(e))
                    idx += 1
                    continue
                clip = {"i": idx, "text": spoken, "audio": t.url(f"a_{idx}.wav"), "duration": round(dur, 2)}
                t.clips.append(clip)
                t.emit("audio", **clip)
                if want_video:
                    avatars.prefetch(wav)
                    with cv:
                        render_q.append({"i": idx, "wav": wav})
                        cv.notify_all()
                idx += 1
        except Cancelled:
            pass
        finally:
            with cv:
                state["tts_done"] = True
                cv.notify_all()

    # ---- avatar worker ----------------------------------------------------
    def render_worker():
        while True:
            with cv:
                while not render_q and not state["tts_done"] and not t.cancelled:
                    cv.wait(0.25)
                if t.cancelled or (not render_q and state["tts_done"]):
                    return
                # take the job now: the TTS worker may voice the next chunk while this renders
                job = render_q.pop(0)
                cv.notify_all()
            out = os.path.join(t.dir, f"v_{job['i']}.mp4")
            try:
                r = avatars.render(job["wav"], c.get("avatar") or "default", out, follows=job["i"] > 0)
                url = t.url(f"v_{job['i']}.mp4")
                for clip in t.clips:
                    if clip["i"] == job["i"]:
                        clip["video"] = url
                t.emit("video", i=job["i"], url=url, fps=r.get("fps"))
            except Exception as e:
                log.error(f"avatar render failed: {e}")
                t.emit("video_error", i=job["i"], message=str(e))

    workers = [threading.Thread(target=tts_worker, daemon=True)]
    if want_video:
        workers.append(threading.Thread(target=render_worker, daemon=True))
    for w in workers:
        w.start()

    # ---- LLM (this thread) ------------------------------------------------
    buf = {"text": ""}

    def on_text(piece: str):
        t.check()
        t.assistant_text += piece
        t.emit("text", delta=piece)
        buf["text"] += piece
        parts = _SENT_END.split(buf["text"])
        if len(parts) > 1:
            done_parts, buf["text"] = parts[:-1], parts[-1]
            with cv:
                sentences.extend(p.strip() for p in done_parts if p and p.strip())
                cv.notify_all()

    def on_tool(name, args, result):
        if name != "open_link":            # opening shows its own line
            t.emit("tool", name=name, args=args)
        if name == "web_search":
            found = tools.search_links(result)
            if found:
                t.links += [{**x, "kind": "search"} for x in found]
                t.emit("links", items=found)

    def open_link(url: str, title: str) -> str:
        t.check()
        link = {"title": title or url, "url": url, "kind": "open"}
        if t.local:   # the user is at this computer: its default browser
            try:
                webbrowser.open_new_tab(url)
            except Exception as e:
                log.warning(f"could not open {url}: {e}")
                t.links.append(link)
                t.emit("open", url=url, title=link["title"], opened=False)
                return "Could not open the browser on this computer; the user got the link to click instead."
            t.links.append(link)
            t.emit("open", url=url, title=link["title"], opened=True)
            log.info(f"opened {url} in the browser")
            return f"Opened {url} in a new tab of the user's web browser."
        t.links.append(link)
        t.emit("open", url=url, title=link["title"], opened=False)   # another device: its page opens it
        return f"The user's device was asked to open {url} in a new tab (if it blocks that, they see a link to tap)."

    last_think = [0.0]

    def on_think(chars: int):
        t.check()
        if time.time() - last_think[0] > 0.5:       # progress for the "thinking" badge
            last_think[0] = time.time()
            t.emit("status", phase="reasoning", chars=chars)

    # "open the second one": the app finds the link and opens it itself, then tells the
    # model, because many models refuse to call open_link ("I can't open links")
    tools_on = bool(config.section("llm", "tools", default=True))
    want = None
    if (not t.proactive and t.user_text and config.section("llm", "open_links", default=True)
            and config.section("llm", "open_links_auto", default=True)):
        want = links.request(t.user_text)
    note = ""
    if want and not want.search:          # a search in the same message: its results come later
        target = links.pick(want, [links.turn_links(e) for e in reversed(history.load(c["id"])[-4:])])
        if target:
            log.info(f"the user asked to open {target['url']}")
            note = OPENED_NOTE.format(done=open_link(target["url"], target["title"]))
    if want and not note and tools_on:
        note = OPEN_NUDGE

    t.emit("status", phase="thinking")
    system = characters.system_prompt(c) + memory.prompt_block(c["id"])
    if t.images:
        system += VISION_NOTE
    if tools_on:
        system += LINKS_NOTE.format(open=OPEN_NOTE if config.section("llm", "open_links", default=True) else "")
    msgs = [{"role": "system", "content": system}]
    msgs += history.messages(c["id"], int(config.section("llm", "history_turns", default=16) or 16),
                             keep_media=int(config.section("vision", "history_turns", default=2) or 0))
    user = {"role": "user", "content": _user_content(t) + note}
    if t.images:
        user["images"] = [os.path.join(t.dir, i["file"]) for i in t.images]
    msgs.append(user)
    try:
        llm.chat(msgs, on_text, c["id"], preset_name=c.get("llm") or "", on_tool=on_tool, on_think=on_think,
                 open_link=open_link)
        if want and not any(x["kind"] == "open" for x in t.links):
            # the model did not open it: a result of this turn's search, or the link it gave instead
            now = links.turn_links({"links": t.links, "assistant": t.assistant_text})
            target = links.pick(want, [now], default_first=want.search)
            if target:
                log.info(f"the model did not open the page; opening {target['url']}")
                open_link(target["url"], target["title"])
    finally:
        with cv:
            if buf["text"].strip():
                sentences.append(buf["text"].strip())
            state["llm_done"] = True
            cv.notify_all()
    if not t.assistant_text.strip():
        t.emit("error", message="The language model returned an empty reply.")
    for w in workers:
        w.join()
    t.check()


def _user_content(t: Turn) -> str:
    if not t.proactive:
        return vision.build_user_content(t.user_text, t.images, t.docs)
    kinds = {i["kind"] for i in t.images}
    see = ""
    if kinds:
        what = " and ".join(w for k, w in (("screen", "my screen"), ("camera", "me on the webcam")) if k in kinds)
        see = f", or react to what you see of {what or 'what I shared'}"
    note = PROACTIVE_NOTE.format(idle=_idle_words(t.proactive), see=see)
    if t.proactive_count > 1:
        times = "once" if t.proactive_count == 2 else f"{t.proactive_count - 1} times"
        note = note[:-1] + PROACTIVE_AGAIN.format(n=times) + "]"
    if not t.images:
        return note
    # the pictures' preamble, then the note in place of the user's words
    return vision.build_user_content(note, t.images, [])
