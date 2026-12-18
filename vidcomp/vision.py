"""What the user shares with the model: pictures (screen captures, webcam
frames, dropped images) and dropped text files."""
from __future__ import annotations

import io
import os

from PIL import Image, ImageOps

from . import config

MAX_IMAGES = 6
MAX_DOCS = 4
MAX_UPLOAD = 25 * 1024 * 1024
TEXT_EXT = {
    ".txt", ".md", ".markdown", ".csv", ".tsv", ".json", ".jsonl", ".yaml", ".yml", ".toml", ".ini", ".cfg", ".log",
    ".xml", ".html", ".htm", ".css", ".js", ".mjs", ".ts", ".tsx", ".jsx", ".py", ".java", ".kt", ".c", ".h", ".cpp",
    ".hpp", ".cs", ".go", ".rs", ".rb", ".php", ".swift", ".sql", ".sh", ".bat", ".ps1", ".lua", ".r", ".m", ".tex",
    ".srt", ".vtt", ".rst",
}
KIND_LABEL = {
    "screen": "a capture of my screen",
    "camera": "a frame from my webcam",
    "file": "a picture",
}


class ShareError(ValueError):
    pass


def _cfg():
    return config.section("vision", default={}) or {}


def normalize_image(data: bytes) -> bytes:
    """Any picture -> an upright RGB JPEG no larger than vision.max_side."""
    if len(data) > MAX_UPLOAD:
        raise ShareError("That picture is too large (over 25 MB).")
    try:
        im = Image.open(io.BytesIO(data))
        im.load()
    except Exception:
        raise ShareError("That file is not a picture vidcomp can read (use JPEG, PNG, WebP, GIF or BMP).") from None
    im = ImageOps.exif_transpose(im)
    if im.mode in ("RGBA", "LA", "P"):
        im = im.convert("RGBA")
        bg = Image.new("RGB", im.size, (255, 255, 255))
        bg.paste(im, mask=im.split()[-1])
        im = bg
    elif im.mode != "RGB":
        im = im.convert("RGB")
    side = int(_cfg().get("max_side", 1280) or 1280)
    if max(im.size) > side:
        im.thumbnail((side, side), Image.LANCZOS)
    out = io.BytesIO()
    im.save(out, "JPEG", quality=85, optimize=True)
    return out.getvalue()


def is_text_file(name: str) -> bool:
    return os.path.splitext(name or "")[1].lower() in TEXT_EXT


def read_text(name: str, data: bytes) -> str:
    if len(data) > MAX_UPLOAD:
        raise ShareError(f"{name} is too large.")
    if data[:2] in (b"\xff\xfe", b"\xfe\xff"):          # UTF-16 (Windows Notepad "Unicode")
        return data.decode("utf-16", errors="replace")
    if b"\x00" in data[:4096]:
        raise ShareError(f"{name} does not look like a text file.")
    for enc in ("utf-8-sig", "cp1252"):
        try:
            return data.decode(enc)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace")


def build_user_content(text: str, images: list[dict], docs: list[dict]) -> str:
    """The user message the model sees: what was shared, then what was said."""
    text = (text or "").strip()
    if not images and not docs:
        return text
    limit = int(_cfg().get("max_text_chars", 8000) or 8000)
    shared = []
    for im in images:
        label = KIND_LABEL.get(im.get("kind"), "a picture")
        if im.get("kind") == "file" and im.get("name"):
            label += f" ({im['name']})"
        shared.append(label)
    shared += [f"the file {d['name']}" for d in docs]
    out = "[I'm sharing " + _join(shared) + " with you.]"
    budget = limit
    for d in docs:
        body = d["text"]
        if len(body) > budget:
            body = body[:max(0, budget)] + "\n[... the rest of the file was cut off ...]"
        budget -= len(body)
        out += f"\n\n--- {d['name']} ---\n{body}\n--- end of {d['name']} ---"
    out += "\n\n" + (text or "(I didn't say anything; react to what I'm sharing.)")
    return out


def _join(items: list[str]) -> str:
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + " and " + items[-1]
