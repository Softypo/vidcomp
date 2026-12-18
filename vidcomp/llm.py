"""OpenAI-compatible chat client with streaming and tool calls. Works with
LM Studio, Ollama, llama.cpp, vLLM, OpenAI, OpenRouter, Groq..."""
from __future__ import annotations

import json
import re
from typing import Callable

import httpx

from . import config, tools
from .log import log

_no_tools: set[str] = set()   # presets whose server rejected the tools field


def preset(name: str = "") -> dict:
    llm = config.section("llm", default={}) or {}
    presets = llm.get("presets") or []
    name = name or llm.get("active") or ""
    p = next((p for p in presets if p.get("name") == name), None) or (presets[0] if presets else None)
    if not p:
        raise RuntimeError("No language model configured. Add one in Admin > Language model.")
    return p


def _headers(p):
    h = {"Content-Type": "application/json"}
    if p.get("api_key"):
        h["Authorization"] = f"Bearer {p['api_key']}"
    return h


def list_models(p: dict) -> list[str]:
    r = httpx.get(p["base_url"].rstrip("/") + "/models", headers=_headers(p), timeout=10)
    r.raise_for_status()
    data = r.json()
    items = data.get("data", data) if isinstance(data, dict) else data
    return [m.get("id") if isinstance(m, dict) else str(m) for m in items]


def _model_name(p):
    if p.get("model"):
        return p["model"]
    models = list_models(p)
    if not models:
        raise RuntimeError(f"The server at {p['base_url']} lists no models. Load a model there first.")
    return models[0]


class ThinkFilter:
    """Drops <think>...</think> reasoning from streamed text."""

    def __init__(self):
        self.buf = ""
        self.inside = False

    def feed(self, s: str) -> str:
        self.buf += s
        out = ""
        while self.buf:
            if self.inside:
                i = self.buf.find("</think>")
                if i < 0:
                    self.buf = self.buf[-8:]
                    return out
                self.buf = self.buf[i + 8:]
                self.inside = False
            else:
                i = self.buf.find("<think>")
                if i < 0:
                    keep = 0
                    for k in range(1, 7):  # possible partial tag at the end
                        if self.buf.endswith("<think>"[:k]):
                            keep = k
                    out += self.buf[:len(self.buf) - keep]
                    self.buf = self.buf[len(self.buf) - keep:]
                    return out
                out += self.buf[:i]
                self.buf = self.buf[i + 7:]
                self.inside = True
        return out


def _stream(p, body, on_text):
    """One streamed completion. Returns (text, tool_calls)."""
    text = ""
    calls: dict[int, dict] = {}
    filt = ThinkFilter()
    url = p["base_url"].rstrip("/") + "/chat/completions"
    with httpx.stream("POST", url, json=body, headers=_headers(p), timeout=httpx.Timeout(300, connect=15)) as r:
        if r.status_code != 200:
            r.read()
            raise httpx.HTTPStatusError(f"HTTP {r.status_code}: {r.text[:300]}", request=r.request, response=r)
        for line in r.iter_lines():
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                ev = json.loads(data)
            except ValueError:
                continue
            for ch in ev.get("choices") or []:
                d = ch.get("delta") or {}
                if d.get("content"):
                    piece = filt.feed(d["content"])
                    if piece:
                        text += piece
                        on_text(piece)
                for tc in d.get("tool_calls") or []:
                    c = calls.setdefault(tc.get("index", 0), {"id": "", "name": "", "args": ""})
                    c["id"] = tc.get("id") or c["id"]
                    f = tc.get("function") or {}
                    c["name"] += f.get("name") or ""
                    c["args"] += f.get("arguments") or ""
    return text, [calls[i] for i in sorted(calls)]


def chat(messages: list, on_text: Callable[[str], None], character_id: str, preset_name: str = "",
         on_tool: Callable[[str, dict, str], None] | None = None, max_rounds: int = 6) -> str:
    """Run a chat turn, executing tool calls, streaming spoken text to on_text."""
    p = preset(preset_name)
    use_tools = bool(config.section("llm", "tools", default=True)) and p.get("name") not in _no_tools
    body = {"model": _model_name(p), "messages": list(messages), "stream": True,
            "temperature": float(p.get("temperature", 0.7)), "max_tokens": int(p.get("max_tokens", 1024))}
    full = ""
    for _round in range(max_rounds):
        if use_tools:
            body["tools"] = tools.TOOLS
        else:
            body.pop("tools", None)
        try:
            text, calls = _stream(p, body, on_text)
        except httpx.HTTPStatusError as e:
            if use_tools and e.response is not None and e.response.status_code in (400, 422, 500):
                log.warning(f"LLM rejected tools ({e}); retrying without tools")
                _no_tools.add(p.get("name"))
                use_tools = False
                continue
            raise RuntimeError(f"Language model error: {e}") from None
        except httpx.ConnectError:
            raise RuntimeError(f"Cannot reach the language model at {p['base_url']}. Is it running?") from None
        full += text
        if not calls:
            return full
        body["messages"].append({"role": "assistant", "content": text or None, "tool_calls": [
            {"id": c["id"] or f"call_{i}", "type": "function", "function": {"name": c["name"], "arguments": c["args"] or "{}"}}
            for i, c in enumerate(calls)]})
        for i, c in enumerate(calls):
            try:
                args = json.loads(c["args"] or "{}")
            except ValueError:
                args = {}
            result = tools.run(c["name"], args, character_id)
            if on_tool:
                on_tool(c["name"], args, result)
            body["messages"].append({"role": "tool", "tool_call_id": c["id"] or f"call_{i}", "content": result})
        if text and not text.endswith((" ", "\n")):
            on_text(" ")
            full += " "
    return full


def clean_for_speech(text: str) -> str:
    text = re.sub(r"```.*?```", " ", text, flags=re.S)
    text = re.sub(r"https?://\S+", "link", text)
    text = re.sub(r"[*_#`~>|]+", "", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"[\U0001F000-\U0001FAFF\u2600-\u27BF\uFE0F]", "", text)
    text = text.replace("\u2014", ", ").replace("\u2013", ", ")
    return re.sub(r"\s+", " ", text).strip()
