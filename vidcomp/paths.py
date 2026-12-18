"""Filesystem layout. Everything lives inside the install folder, so the
folder can be moved or deleted as a unit."""
from __future__ import annotations

import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WEB = os.path.join(ROOT, "web")
ENGINES = os.path.join(ROOT, "engines")
DATA = os.environ.get("VIDCOMP_DATA") or os.path.join(ROOT, "data")
MODELS = os.path.join(ROOT, "models")
HF_HOME = os.path.join(MODELS, "hf")

CONFIG_DEFAULT = os.path.join(ROOT, "config.default.yaml")
CONFIG = os.path.join(DATA, "config.yaml")
CHARACTERS = os.path.join(DATA, "characters.json")
AVATARS = os.path.join(DATA, "avatars")
VOICES = os.path.join(DATA, "voices")
HISTORY = os.path.join(DATA, "history")
MEMORY = os.path.join(DATA, "memory")
TURNS = os.path.join(DATA, "turns")
LOGS = os.path.join(DATA, "logs")
TMP = os.path.join(DATA, "tmp")

for _d in (DATA, AVATARS, VOICES, HISTORY, MEMORY, TURNS, LOGS, TMP, HF_HOME):
    os.makedirs(_d, exist_ok=True)

# Model downloads go into the install folder, not the user profile.
os.environ.setdefault("HF_HOME", HF_HOME)
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")


def engine_python(name: str) -> str:
    return os.path.join(ENGINES, name, ".venv", "Scripts", "python.exe")


def engine_installed(name: str) -> bool:
    return os.path.isfile(engine_python(name))
