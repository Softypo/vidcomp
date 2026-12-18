"""Characters: a face (avatar), a voice (TTS engine + voice), a personality
and a language model, chosen together in the talk page."""
from __future__ import annotations

import json
import os
import threading
import uuid

from . import paths

_lock = threading.Lock()

DEFAULT_PERSONALITY = """You are {name}, a warm, quick-witted companion who talks with the user by voice.

- Speak naturally, like a real person in conversation. Keep replies short: one to four sentences unless asked for more.
- Your words are spoken aloud: no markdown, lists, emojis, code or URLs. Write numbers and symbols the way you would say them.
- Be honest. If you do not know something, say so, or use a tool to find out.
- When the user shares something worth keeping (their name, preferences, plans), use the remember tool."""

DEFAULTS = [
    {"id": "ava", "name": "Ava", "avatar": "default", "tts_engine": "edge_tts",
     "voice": "en-US-AvaMultilingualNeural", "llm": "", "personality": DEFAULT_PERSONALITY},
    {"id": "ava-offline", "name": "Ava (offline voice)", "avatar": "default", "tts_engine": "kokoro",
     "voice": "af_heart", "llm": "", "personality": DEFAULT_PERSONALITY},
]

# speed: 0.7-1.4 (None = the global speed); pitch: semitones, -6..6 (None = natural)
# proactive_seconds: speak up after this long without a word from the user (0 = never)
# proactive_max: at most this many times in a row while the user stays silent
FIELDS = ("name", "avatar", "tts_engine", "voice", "llm", "personality", "speed", "pitch",
          "proactive_seconds", "proactive_max")


def _load() -> list:
    if not os.path.exists(paths.CHARACTERS):
        _save([dict(c) for c in DEFAULTS])
    with open(paths.CHARACTERS, "r", encoding="utf-8") as f:
        return json.load(f)


def _save(items):
    tmp = paths.CHARACTERS + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(items, f, indent=2, ensure_ascii=False)
    os.replace(tmp, paths.CHARACTERS)


def all() -> list:  # noqa: A001
    with _lock:
        return _load()


def get(cid: str) -> dict:
    items = all()
    return next((c for c in items if c["id"] == cid), None) or items[0]


def save(data: dict) -> dict:
    with _lock:
        items = _load()
        cid = data.get("id") or ""
        cur = next((c for c in items if c["id"] == cid), None)
        if cur is None:
            cur = {"id": cid or "c_" + uuid.uuid4().hex[:8], "personality": DEFAULT_PERSONALITY}
            items.append(cur)
        for k in FIELDS:
            if k in data:
                cur[k] = _clean(k, data[k])
        _save(items)
        return cur


def _clean(key: str, v):
    """Numbers come from the browser's form controls, sometimes as text."""
    try:
        if key in ("speed", "pitch"):
            if v is None or v == "":
                return None
            lo, hi = (0.5, 2.0) if key == "speed" else (-12.0, 12.0)
            return max(lo, min(hi, float(v)))
        if key in ("proactive_seconds", "proactive_max"):
            return max(0, int(float(v or 0)))
    except (TypeError, ValueError):
        return None if key in ("speed", "pitch") else 0
    return v


def remove(cid: str):
    with _lock:
        items = [c for c in _load() if c["id"] != cid]
        if items:
            _save(items)


def system_prompt(c: dict) -> str:
    return (c.get("personality") or DEFAULT_PERSONALITY).replace("{name}", c.get("name", "Assistant"))
