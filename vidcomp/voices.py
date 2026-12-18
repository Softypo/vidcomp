"""Voice profiles for OmniVoice: clones (a reference recording + its
transcript) and designs (a short attribute description)."""
from __future__ import annotations

import json
import os
import re
import threading
import time
import uuid

from . import paths

_lock = threading.Lock()
_FILE = os.path.join(paths.VOICES, "profiles.json")


def _load() -> list:
    if not os.path.exists(_FILE):
        return []
    with open(_FILE, "r", encoding="utf-8") as f:
        return json.load(f)


def _save(items: list):
    tmp = _FILE + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(items, f, indent=2, ensure_ascii=False)
    os.replace(tmp, _FILE)


def all() -> list:  # noqa: A001
    with _lock:
        return _load()


def get(vid: str) -> dict | None:
    return next((v for v in all() if v["id"] == vid), None)


def ref_path(v: dict) -> str:
    return os.path.join(paths.VOICES, v["ref_file"]) if v.get("ref_file") else ""


def add(name: str, kind: str, instruct: str = "", ref_wav_src: str = "", transcript: str = "") -> dict:
    vid = "v_" + uuid.uuid4().hex[:10]
    item = {"id": vid, "name": name.strip() or vid, "kind": kind, "created": int(time.time())}
    if kind == "design":
        item["instruct"] = re.sub(r"\s+", " ", instruct).strip()
    else:
        fname = vid + ".wav"
        os.replace(ref_wav_src, os.path.join(paths.VOICES, fname))
        item["ref_file"] = fname
        item["transcript"] = transcript.strip()
    with _lock:
        items = _load()
        items.append(item)
        _save(items)
    return item


def update(vid: str, **changes) -> dict | None:
    with _lock:
        items = _load()
        for v in items:
            if v["id"] == vid:
                for k in ("name", "instruct", "transcript"):
                    if k in changes and changes[k] is not None:
                        v[k] = changes[k]
                _save(items)
                return v
    return None


def remove(vid: str) -> bool:
    with _lock:
        items = _load()
        keep = [v for v in items if v["id"] != vid]
        for v in items:
            if v["id"] == vid and v.get("ref_file"):
                try:
                    os.remove(os.path.join(paths.VOICES, v["ref_file"]))
                except OSError:
                    pass
        _save(keep)
        return len(keep) != len(items)
