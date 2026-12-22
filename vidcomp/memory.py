"""Long-term memory: a small list of notes per character, written by the
assistant through the `remember` tool and shown to it in every system
prompt. Plain JSON, editable from the admin page. A note switched off there
({"off": true}) is kept but not shown to the character."""
from __future__ import annotations

import json
import os
import threading
import time

from . import config, paths

_lock = threading.Lock()


def _file(cid: str) -> str:
    safe = "".join(c for c in cid if c.isalnum() or c in "-_") or "default"
    return os.path.join(paths.MEMORY, safe + ".json")


def notes(cid: str) -> list:
    p = _file(cid)
    if not os.path.exists(p):
        return []
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def _save(cid: str, items: list):
    tmp = _file(cid) + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(items, f, indent=2, ensure_ascii=False)
    os.replace(tmp, _file(cid))


def add(cid: str, note: str):
    note = (note or "").strip()
    if not note:
        return
    with _lock:
        items = notes(cid)
        if any(n["text"].lower() == note.lower() for n in items):
            return       # (also when that note is switched off: the user turned it off on purpose)
        items.append({"text": note, "t": int(time.time())})
        limit = int(config.section("memory", "max_notes", default=60) or 60)
        _save(cid, items[-limit:])


def remove(cid: str, index: int):
    with _lock:
        items = notes(cid)
        if 0 <= index < len(items):
            items.pop(index)
            _save(cid, items)


def set_on(cid: str, index: int, on: bool):
    """Switch a note on or off (off: kept, but not in the system prompt)."""
    with _lock:
        items = notes(cid)
        if 0 <= index < len(items):
            if on:
                items[index].pop("off", None)
            else:
                items[index]["off"] = True
            _save(cid, items)


def set_text(cid: str, index: int, text: str):
    """Change a note's text (an empty text leaves it as it was)."""
    text = (text or "").strip()
    if not text:
        return
    with _lock:
        items = notes(cid)
        if 0 <= index < len(items):
            items[index]["text"] = text
            _save(cid, items)


def clear(cid: str):
    with _lock:
        _save(cid, [])


def prompt_block(cid: str) -> str:
    if not config.section("memory", "enabled", default=True):
        return ""
    items = [n for n in notes(cid) if not n.get("off")]
    if not items:
        return ""
    lines = "\n".join(f"- {n['text']}" for n in items)
    return f"\n\nThings you remember about the user and your shared history:\n{lines}"
