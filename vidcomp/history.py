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


def messages(cid: str, turns: int) -> list:
    out = []
    for t in load(cid)[-turns:]:
        if t.get("user"):
            out.append({"role": "user", "content": t["user"]})
        if t.get("assistant"):
            out.append({"role": "assistant", "content": t["assistant"]})
    return out
