"""TTS engine interface.

Every engine turns text into a mono 24 kHz WAV file (the format the avatar
renderer and the browser both take). Engines describe their settings with a
small schema the admin page renders as a form, so adding an engine needs no
UI work.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Field:
    key: str
    label: str
    type: str = "str"          # str | secret | float | int | select | voice | bool | text
    help: str = ""
    options: list = field(default_factory=list)
    min: float | None = None
    max: float | None = None
    step: float | None = None

    def to_dict(self):
        d = {"key": self.key, "label": self.label, "type": self.type, "help": self.help}
        if self.options:
            d["options"] = self.options
        for k in ("min", "max", "step"):
            v = getattr(self, k)
            if v is not None:
                d[k] = v
        return d


class TTSEngine:
    name = ""
    label = ""
    kind = "cloud"             # cloud | local
    description = ""
    signup_url = ""
    voice_key = "voice"        # which config key holds the voice
    supports_speed = True
    # True: synthesize() takes pitch= (semitones) and the service shifts it.
    # False: the registry shifts the finished audio instead.
    native_pitch = False
    fields: list[Field] = []

    def available(self, cfg: dict) -> tuple[bool, str]:
        """(usable, reason). Cloud engines usually just need a key."""
        return True, ""

    def synthesize(self, text: str, out_path: str, cfg: dict, voice: str = "", speed: float = 1.0) -> float:
        """Write a 24 kHz mono WAV to out_path, return its duration in seconds."""
        raise NotImplementedError

    def voices(self, cfg: dict) -> list[dict]:
        """[{id, name, lang?, gender?}] for the voice picker; may hit the network."""
        return []

    def info(self, cfg: dict) -> dict:
        ok, reason = self.available(cfg)
        return {
            "name": self.name, "label": self.label, "kind": self.kind,
            "description": self.description, "signup_url": self.signup_url,
            "voice_key": self.voice_key, "supports_speed": self.supports_speed,
            "fields": [f.to_dict() for f in self.fields], "available": ok, "reason": reason,
        }


class TTSError(RuntimeError):
    pass


def http_error(engine: str, r) -> TTSError:
    body = ""
    try:
        body = r.text[:300]
    except Exception:
        pass
    hint = ""
    if r.status_code in (401, 403):
        hint = " (check the API key)"
    elif r.status_code == 404:
        hint = " (check the voice / model / region)"
    elif r.status_code == 429:
        hint = " (rate limited or out of credits)"
    return TTSError(f"{engine}: HTTP {r.status_code}{hint}: {body}")
