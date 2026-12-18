"""Settings: config.default.yaml, overridden by data/config.yaml."""
from __future__ import annotations

import copy
import os
import threading

import yaml

from . import paths

_lock = threading.RLock()
_cfg: dict = {}


def _merge(base, over):
    if isinstance(base, dict) and isinstance(over, dict):
        out = dict(base)
        for k, v in over.items():
            out[k] = _merge(base.get(k), v) if k in base else copy.deepcopy(v)
        return out
    return copy.deepcopy(over)


def load() -> dict:
    global _cfg
    with _lock:
        with open(paths.CONFIG_DEFAULT, "r", encoding="utf-8") as f:
            base = yaml.safe_load(f) or {}
        user = {}
        if os.path.exists(paths.CONFIG):
            with open(paths.CONFIG, "r", encoding="utf-8") as f:
                user = yaml.safe_load(f) or {}
        _cfg = _merge(base, user)
        return _cfg


def get() -> dict:
    if not _cfg:
        load()
    return _cfg


def section(*keys, default=None):
    node = get()
    for k in keys:
        if not isinstance(node, dict) or k not in node:
            return default
        node = node[k]
    return node


def _defaults() -> dict:
    with open(paths.CONFIG_DEFAULT, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _diff(cfg, base):
    """The parts of cfg that differ from base (lists are compared whole)."""
    if isinstance(cfg, dict) and isinstance(base, dict):
        out = {}
        for k, v in cfg.items():
            if k not in base:
                out[k] = v
            else:
                d = _diff(v, base[k])
                if d is not _SAME:
                    out[k] = d
        return out if out else _SAME
    return _SAME if cfg == base else cfg


_SAME = object()


def save(cfg: dict | None = None):
    """Persist the settings. Only values that differ from config.default.yaml
    are written, so new defaults in later versions still take effect."""
    global _cfg
    with _lock:
        if cfg is not None:
            _cfg = _merge(_defaults(), cfg)
        d = _diff(_cfg, _defaults())
        tmp = paths.CONFIG + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            yaml.safe_dump({} if d is _SAME else d, f, sort_keys=False, allow_unicode=True)
        os.replace(tmp, paths.CONFIG)


def update(path: list, value):
    """Set a nested value and persist, e.g. update(["tts", "speed"], 1.1)."""
    with _lock:
        node = get()
        for k in path[:-1]:
            node = node.setdefault(k, {})
        node[path[-1]] = value
        save()


SECRET_KEYS = {"api_key", "password"}
MASK = "********"


def masked(obj):
    """Copy of the config with secrets replaced by a mask (for the browser)."""
    if isinstance(obj, dict):
        return {k: (MASK if k in SECRET_KEYS and v else masked(v)) for k, v in obj.items()}
    if isinstance(obj, list):
        return [masked(v) for v in obj]
    return obj


def unmask(new, old):
    """Merge a config edited in the browser, keeping secrets that came back masked."""
    if isinstance(new, dict):
        old = old if isinstance(old, dict) else {}
        out = {}
        for k, v in new.items():
            if k in SECRET_KEYS and v == MASK:
                out[k] = old.get(k, "")
            else:
                out[k] = unmask(v, old.get(k))
        return out
    if isinstance(new, list):
        old = old if isinstance(old, list) else []
        res = []
        for i, v in enumerate(new):
            match = None
            if isinstance(v, dict) and v.get("name") is not None:
                match = next((o for o in old if isinstance(o, dict) and o.get("name") == v.get("name")), None)
            if match is None and i < len(old):
                match = old[i]
            res.append(unmask(v, match))
        return res
    return new
