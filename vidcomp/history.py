"""Chat history per character (JSON)."""
from __future__ import annotations

import json
import os
import shutil
import threading

from . import paths

_lock = threading.Lock()


def _file(cid: str) -> str:
    safe = "".join(c for c in cid if c.isalnum() or c in "-_") or "default"
    return os.path.join(paths.HISTORY, safe + ".json")


def load(cid: str) -> list:
    p = _file(cid)
    if not os.path.exists(p):
        return []
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def append(cid: str, turn: dict, keep: int = 200):
    with _lock:
        items = load(cid)
        items.append(turn)
        drop, items = items[:-keep], items[-keep:]
        for t in drop:
            shutil.rmtree(os.path.join(paths.TURNS, t.get("id", "_none_")), ignore_errors=True)
        tmp = _file(cid) + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(items, f, indent=1, ensure_ascii=False)
        os.replace(tmp, _file(cid))


def clear(cid: str):
    with _lock:
        for t in load(cid):
            shutil.rmtree(os.path.join(paths.TURNS, t.get("id", "_none_")), ignore_errors=True)
        if os.path.exists(_file(cid)):
            os.remove(_file(cid))


def messages(cid: str, turns: int, keep_media: int = 2) -> list:
    """Earlier turns as chat messages. Pictures and file contents are sent again
    only for the last keep_media turns; older ones become a short note."""
    out = []
    items = load(cid)[-turns:] if turns > 0 else []
    for n, t in enumerate(items):
        recent = n >= len(items) - keep_media
        shared = t.get("images") or t.get("docs")
        if recent and t.get("llm_user"):
            m = {"role": "user", "content": t["llm_user"]}
            imgs = [_turn_file(u.get("url", "")) for u in t.get("images") or []]
            imgs = [p for p in imgs if p and os.path.isfile(p)]
            if imgs:
                m["images"] = imgs
            out.append(m)
        elif t.get("proactive"):        # the character spoke up on its own; keep user/assistant alternating
            out.append({"role": "user", "content": "[I was quiet for a while, so you spoke up on your own.]"})
        elif t.get("user") or shared:
            note = ""
            if shared:
                what = [f"{len(t.get('images') or [])} picture(s)"] if t.get("images") else []
                what += list(t.get("docs") or [])
                note = "[Earlier I shared " + ", ".join(what) + "; you can no longer see it.] "
            out.append({"role": "user", "content": note + (t.get("user") or "")})
        if t.get("assistant"):
            content = t["assistant"]
            found = [x for x in t.get("links") or [] if x.get("kind") == "search"][:8]
            if found and n >= len(items) - 4:   # so "open the second one" works in the next turns
                content += "\n\n[Search results I showed the user: " + "; ".join(
                    f"{i}. {x.get('title', '')} <{x.get('url', '')}>" for i, x in enumerate(found, 1)) + "]"
            opened = [x for x in t.get("links") or [] if x.get("kind") == "open"]
            if opened and n >= len(items) - 4:
                content += "\n\n[I opened in the user's browser: " + "; ".join(
                    f"{x.get('title', '')} <{x.get('url', '')}>" for x in opened) + "]"
            out.append({"role": "assistant", "content": content})
    return out


def _turn_file(url: str) -> str:
    """/data/turns/<id>/<file> -> its path, or '' if the url is not a turn file."""
    parts = url.split("/")
    if len(parts) != 5 or parts[:3] != ["", "data", "turns"]:
        return ""
    tid, name = parts[3], parts[4]
    if not all(c.isalnum() or c in "-_." for c in tid + name) or ".." in tid + name:
        return ""
    return os.path.join(paths.TURNS, tid, name)
