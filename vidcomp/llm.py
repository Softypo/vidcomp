"""Language model client: streaming chat with tool calls and images.

Two protocols:
  * Ollama's native API (/api/chat), used automatically for Ollama. It lets
    vidcomp turn thinking off, choose the context size (the biggest GPU-memory
    lever after the model itself), keep the model loaded between turns, and
    send images.
  * The OpenAI-compatible API, for LM Studio, llama.cpp, vLLM, OpenAI,
    OpenRouter, Groq...
"""
from __future__ import annotations

import base64
import json
import re
import time
from typing import Callable
from urllib.parse import urlparse

import httpx

from . import config, gpu, tools
from .log import log

# features a server/model rejected once; not sent again (keyed by url + model)
_no_tools: set = set()
_no_think: set = set()
_no_effort: set = set()
_thinks_anyway: set = set()   # models that think even when asked not to: they need a bigger budget
_kind_cache: dict = {}
_caps_cache: dict = {}


class LLMError(RuntimeError):
    pass


class _HTTPError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status
        self.message = message


def preset(name: str = "") -> dict:
    llm = config.section("llm", default={}) or {}
    presets = llm.get("presets") or []
    name = name or llm.get("active") or ""
    p = next((p for p in presets if p.get("name") == name), None) or (presets[0] if presets else None)
    if not p:
        raise LLMError("No language model configured. Add one in Settings > Language model.")
    return p


def _headers(p):
    h = {"Content-Type": "application/json"}
    if p.get("api_key"):
        h["Authorization"] = f"Bearer {p['api_key']}"
    return h


def _root(p) -> str:
    """Server root for Ollama's native API (base URL without /v1)."""
    return re.sub(r"/v1/?$", "", p["base_url"].rstrip("/"))


def api_kind(p: dict) -> str:
    """'ollama' or 'openai'. 'auto' asks the server whether it is Ollama."""
    k = (p.get("api") or "auto").lower()
    if k in ("ollama", "openai"):
        return k
    url = p.get("base_url", "")
    if url in _kind_cache:
        return _kind_cache[url]
    try:
        r = httpx.get(_root(p) + "/api/version", timeout=3)
        kind = "ollama" if r.status_code == 200 and "version" in r.json() else "openai"
        _kind_cache[url] = kind
        return kind
    except Exception:
        return "ollama" if ":11434" in url else "openai"   # server down: guess, don't cache


def list_models(p: dict) -> list[str]:
    if api_kind(p) == "ollama":
        r = httpx.get(_root(p) + "/api/tags", timeout=10)
        r.raise_for_status()
        return [m["name"] for m in r.json().get("models", [])]
    r = httpx.get(p["base_url"].rstrip("/") + "/models", headers=_headers(p), timeout=10)
    r.raise_for_status()
    data = r.json()
    items = data.get("data", data) if isinstance(data, dict) else data
    return [m.get("id") if isinstance(m, dict) else str(m) for m in items]


def _ollama_loaded(p) -> list[dict]:
    try:
        return httpx.get(_root(p) + "/api/ps", timeout=5).json().get("models", [])
    except Exception:
        return []


def model_name(p) -> str:
    if p.get("model"):
        return p["model"]
    if api_kind(p) == "ollama":
        loaded = _ollama_loaded(p)
        if loaded:
            return loaded[0]["name"]
    try:
        models = list_models(p)
    except httpx.ConnectError:
        raise LLMError(f"Cannot reach the language model at {p['base_url']}. Is it running?") from None
    if not models:
        raise LLMError(f"The server at {p['base_url']} has no models. Download or load one there first.")
    return models[0]


def _think_mode(p) -> str:
    """off | on | auto (the model's default). YAML may hand over booleans."""
    v = p.get("think", "off")
    if v is True:
        return "on"
    if v is False or v is None:
        return "off"
    v = str(v).strip().lower()
    return {"false": "off", "no": "off", "0": "off", "true": "on", "yes": "on", "1": "on"}.get(v, v)


def capabilities(p, model: str) -> set | None:
    """What an Ollama model can do: {'completion', 'vision', 'tools', 'thinking', ...}.
    None when unknown (other servers, or an older Ollama)."""
    key = (p.get("base_url"), model)
    if key in _caps_cache:
        return _caps_cache[key]
    caps = None
    try:
        r = httpx.post(_root(p) + "/api/show", json={"model": model}, timeout=10)
        if r.status_code == 200 and isinstance(r.json().get("capabilities"), list):
            caps = set(r.json()["capabilities"])
    except Exception:
        return None
    _caps_cache[key] = caps
    return caps


def _max_tokens(p) -> int:
    mt = int(p.get("max_tokens") or 1024)
    return max(mt, 4096) if _think_mode(p) == "on" else mt   # thinking needs room


# ---------------------------------------------------------------------------
# messages


def _b64(path: str) -> str:
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode()


def _to_openai(m: dict) -> dict:
    if not m.get("images"):
        return {k: v for k, v in m.items() if k != "images"}
    parts = [{"type": "text", "text": m.get("content") or ""}]
    for img in m["images"]:
        parts.append({"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + _b64(img)}})
    return {"role": m["role"], "content": parts}


def _to_ollama(m: dict) -> dict:
    out = {"role": m["role"], "content": m.get("content") or ""}
    if m.get("images"):
        out["images"] = [_b64(i) for i in m["images"]]
    return out


class ThinkFilter:
    """Drops reasoning that a model writes into its normal text, counting what
    it hides: <think>...</think> (Qwen, DeepSeek...) and Gemma 4's
    <|channel>thought ... <channel|>."""

    TAGS = (("<think>", "</think>"), ("<|channel>thought", "<channel|>"))
    _HOLD = max(len(o) for o, _ in TAGS) - 1

    def __init__(self):
        self.buf = ""
        self.close = None     # closing tag while inside a reasoning block
        self.hidden = 0

    def feed(self, s: str) -> str:
        self.buf += s
        out = ""
        while self.buf:
            if self.close:
                i = self.buf.find(self.close)
                if i < 0:
                    keep = len(self.close) - 1
                    self.hidden += max(0, len(self.buf) - keep)
                    self.buf = self.buf[-keep:] if len(self.buf) > keep else self.buf
                    return out
                self.hidden += i
                self.buf = self.buf[i + len(self.close):]
                self.close = None
                continue
            hits = [(self.buf.find(o), o, c) for o, c in self.TAGS if o in self.buf]
            if hits:
                i, o, c = min(hits)
                out += self.buf[:i]
                self.buf = self.buf[i + len(o):]
                self.close = c
                continue
            keep = 0                                  # a tag may be cut off at the end
            for o, _ in self.TAGS:
                for k in range(min(len(o) - 1, len(self.buf)), 0, -1):
                    if self.buf.endswith(o[:k]):
                        keep = max(keep, k)
                        break
            out += self.buf[:len(self.buf) - keep]
            self.buf = self.buf[len(self.buf) - keep:]
            return out
        return out

    def flush(self) -> str:
        """Text held back as a possible tag start, at the end of the stream."""
        out, self.buf = ("" if self.close else self.buf), ""
        return out


# ---------------------------------------------------------------------------
# errors


def _error_text(r) -> str:
    try:
        r.read()
        d = r.json()
        e = d.get("error", d)
        if isinstance(e, dict):
            e = e.get("message") or json.dumps(e)
        return str(e)
    except Exception:
        try:
            return r.text[:300]
        except Exception:
            return f"HTTP {r.status_code}"


def _friendly(msg: str, model: str) -> str:
    low = msg.lower()
    if any(k in low for k in ("out of memory", "cudamalloc", "requires more system memory", "unable to allocate",
                              "insufficient memory", "runner process has terminated", "unexpectedly stopped")):
        return ("The language model ran out of memory. In Settings > Language model, turn on 'Leave GPU memory "
                "for the language model' and lower the context size, or use a smaller model. "
                f"(Server said: {msg[:160]})")
    if "not found" in low and ("model" in low or "pull" in low):
        return (f"The model '{model}' is not available on the server. Download it (Ollama: ollama pull {model}) "
                "or pick another model in Settings > Language model.")
    if _is_image_error(low):
        return (f"The model '{model}' cannot see images. Pick a vision model (for example Gemma 3/4, Qwen-VL, "
                "LLaVA) in Settings > Language model, or send the message without the picture.")
    return f"Language model error: {msg[:300]}"


# ---------------------------------------------------------------------------
# streaming


def _stream_ollama(p, body, on_text, on_think):
    text, calls, done_reason = "", [], None
    filt = ThinkFilter()
    thinking = 0
    with httpx.stream("POST", _root(p) + "/api/chat", json=body, timeout=httpx.Timeout(900, connect=15)) as r:
        if r.status_code != 200:
            raise _HTTPError(r.status_code, _error_text(r))
        for line in r.iter_lines():
            if not line.strip():
                continue
            try:
                ev = json.loads(line)
            except ValueError:
                continue
            if ev.get("error"):
                raise _HTTPError(500, str(ev["error"]))
            m = ev.get("message") or {}
            if m.get("thinking"):
                thinking += len(m["thinking"])
                if on_think:
                    on_think(thinking)
            if m.get("content"):
                piece = filt.feed(m["content"])
                if filt.hidden and on_think:
                    on_think(thinking + filt.hidden)
                if piece:
                    text += piece
                    on_text(piece)
            for tc in m.get("tool_calls") or []:
                f = tc.get("function") or {}
                args = f.get("arguments") or {}
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except ValueError:
                        args = {}
                calls.append({"id": tc.get("id") or "", "name": f.get("name", ""), "args": args})
            if ev.get("done"):
                done_reason = ev.get("done_reason")
                break
    tail = filt.flush()
    if tail:
        text += tail
        on_text(tail)
    return text, calls, done_reason, thinking + filt.hidden


def _stream_openai(p, body, on_text, on_think):
    text, done_reason = "", None
    calls: dict[int, dict] = {}
    filt = ThinkFilter()
    thinking = 0
    url = p["base_url"].rstrip("/") + "/chat/completions"
    with httpx.stream("POST", url, json=body, headers=_headers(p), timeout=httpx.Timeout(900, connect=15)) as r:
        if r.status_code != 200:
            raise _HTTPError(r.status_code, _error_text(r))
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
            if ev.get("error"):
                e = ev["error"]
                raise _HTTPError(500, e.get("message", str(e)) if isinstance(e, dict) else str(e))
            for ch in ev.get("choices") or []:
                d = ch.get("delta") or {}
                reasoning = d.get("reasoning") or d.get("reasoning_content")
                if isinstance(reasoning, str) and reasoning:
                    thinking += len(reasoning)
                    if on_think:
                        on_think(thinking)
                if d.get("content"):
                    piece = filt.feed(d["content"])
                    if filt.hidden and on_think:
                        on_think(thinking + filt.hidden)
                    if piece:
                        text += piece
                        on_text(piece)
                for tc in d.get("tool_calls") or []:
                    c = calls.setdefault(tc.get("index", 0), {"id": "", "name": "", "args": ""})
                    c["id"] = tc.get("id") or c["id"]
                    f = tc.get("function") or {}
                    c["name"] += f.get("name") or ""
                    c["args"] += f.get("arguments") or ""
                if ch.get("finish_reason"):
                    done_reason = ch["finish_reason"]
    tail = filt.flush()
    if tail:
        text += tail
        on_text(tail)
    out = []
    for i in sorted(calls):
        c = calls[i]
        try:
            args = json.loads(c["args"] or "{}")
        except ValueError:
            args = {}
        out.append({"id": c["id"], "name": c["name"], "args": args})
    return text, out, done_reason, thinking + filt.hidden


# ---------------------------------------------------------------------------


def chat(messages: list, on_text: Callable[[str], None], character_id: str, preset_name: str = "",
         on_tool: Callable[[str, dict, str], None] | None = None,
         on_think: Callable[[int], None] | None = None, max_rounds: int = 6,
         open_link: Callable[[str, str], str] | None = None) -> str:
    """Run a chat turn, executing tool calls, streaming the answer to on_text.

    messages: [{role, content, images?: [jpeg paths]}]. Raises LLMError with a
    message meant for the user when something goes wrong or the reply is empty.
    """
    p = preset(preset_name)
    kind = api_kind(p)
    model = model_name(p)
    key = (p.get("base_url"), model)
    think = _think_mode(p)
    max_tokens = max(_max_tokens(p), 4096) if key in _thinks_anyway else _max_tokens(p)
    use_tools = bool(config.section("llm", "tools", default=True)) and key not in _no_tools
    conv = list(messages)
    caps = capabilities(p, model) if kind == "ollama" else None
    if caps is not None:
        if "tools" not in caps:
            use_tools = False
        if "thinking" not in caps:
            think = "auto"            # nothing to turn on or off
        if "vision" not in caps:
            conv = _without_images(conv, model)
    full, done_reason, thinking_total = "", None, 0

    rounds = 0
    while rounds < max_rounds:
        if kind == "ollama":
            body = {"model": model, "messages": [_to_ollama(m) if "tool_calls" not in m and m.get("role") != "tool"
                                                  else m for m in conv],
                    "stream": True, "keep_alive": _keep_alive(p),
                    "options": {"temperature": float(p.get("temperature", 0.7)), "num_predict": max_tokens}}
            if _num_ctx(p):
                body["options"]["num_ctx"] = _num_ctx(p)
            if think in ("off", "on") and key not in _no_think:
                body["think"] = think == "on"
        else:
            body = {"model": model, "messages": [_to_openai(m) for m in conv], "stream": True,
                    "temperature": float(p.get("temperature", 0.7)), "max_tokens": max_tokens}
            if think == "off" and key not in _no_effort:
                body["reasoning_effort"] = "none"
        if use_tools:
            body["tools"] = tools.tool_list()

        try:
            if kind == "ollama":
                text, calls, done_reason, thinking = _stream_ollama(p, body, on_text, on_think)
            else:
                text, calls, done_reason, thinking = _stream_openai(p, body, on_text, on_think)
        except _HTTPError as e:
            low = e.message.lower()
            if _is_image_error(low) and any(m.get("images") for m in conv[:-1]) and not conv[-1].get("images"):
                log.warning(f"{model} rejected pictures from earlier turns; sending the text only")
                conv = _without_images(conv, model)
                continue
            if use_tools and "tool" in low and e.status in (400, 422, 500):
                log.warning(f"{model} does not accept tools ({e.message[:120]}); continuing without")
                _no_tools.add(key)
                use_tools = False
                continue
            if kind == "ollama" and "think" in low and "think" in body:
                log.warning(f"{model} does not accept the think option ({e.message[:120]})")
                _no_think.add(key)
                continue
            if kind == "openai" and "reasoning" in low and "reasoning_effort" in body:
                log.warning(f"server rejected reasoning_effort ({e.message[:120]})")
                _no_effort.add(key)
                continue
            raise LLMError(_friendly(e.message, model)) from None
        except httpx.ConnectError:
            raise LLMError(f"Cannot reach the language model at {p['base_url']}. Is it running?") from None
        except httpx.ReadTimeout:
            raise LLMError("The language model stopped responding (timeout). It may be out of GPU memory: "
                           "see Settings > Status.") from None
        rounds += 1
        full += text
        thinking_total += thinking
        if not calls:
            break

        # run the tools, then ask again with their results
        if kind == "ollama":
            conv.append({"role": "assistant", "content": text,
                         "tool_calls": [{"function": {"name": c["name"], "arguments": c["args"]}} for c in calls]})
        else:
            conv.append({"role": "assistant", "content": text or None, "tool_calls": [
                {"id": c["id"] or f"call_{i}", "type": "function",
                 "function": {"name": c["name"], "arguments": json.dumps(c["args"])}} for i, c in enumerate(calls)]})
        for i, c in enumerate(calls):
            log.info(f"tool {c['name']} {json.dumps(c['args'], ensure_ascii=False)[:200]}")
            result = tools.run(c["name"], c["args"], character_id, open_link)
            if on_tool:
                on_tool(c["name"], c["args"], result)
            if kind == "ollama":
                conv.append({"role": "tool", "content": result, "tool_name": c["name"]})
            else:
                conv.append({"role": "tool", "tool_call_id": c["id"] or f"call_{i}", "content": result})
        if text and not text.endswith((" ", "\n")):
            on_text(" ")
            full += " "

    if not full.strip() and thinking_total and done_reason == "length" and rounds == 1 and key not in _thinks_anyway:
        # it thought until the budget ran out (some models cannot turn thinking off): once more, with room
        log.warning(f"{model} spent its reply budget thinking; retrying with 4096 tokens")
        _thinks_anyway.add(key)
        return chat(messages, on_text, character_id, preset_name, on_tool, on_think, max_rounds, open_link)
    if not full.strip():
        if thinking_total and done_reason == "length":
            raise LLMError("The model used its whole reply budget for thinking and never answered. Turn thinking "
                           "off, or raise 'Max reply length', in Settings > Language model.")
        if thinking_total:
            raise LLMError("The model only thought and gave no answer. Turn thinking off in Settings > "
                           "Language model.")
        if done_reason == "length":
            raise LLMError("The reply was cut off before any text. Raise 'Max reply length' in Settings > "
                           "Language model.")
        raise LLMError("The language model returned an empty reply.")
    return full


def _is_image_error(low: str) -> bool:
    return any(k in low for k in ("image input", "does not support image", "vision", "multimodal", "image_url",
                                  "images are not supported", "image is not supported", "no image support"))


def _without_images(conv: list, model: str) -> list:
    """Drop pictures for a model that cannot see. Only a picture in the current
    message is an error worth telling the user about."""
    if conv and conv[-1].get("images"):
        raise LLMError(f"The model '{model}' cannot see pictures. Choose a vision model (for example Gemma 3 or 4, "
                       "Qwen2.5-VL, LLaVA) in Settings > Language model, or send your message without the picture.")
    return [{k: v for k, v in m.items() if k != "images"} for m in conv]


def _num_ctx(p) -> int:
    try:
        return int(p.get("context", 8192) or 0)
    except (TypeError, ValueError):
        return 8192


def _keep_alive(p):
    v = str(p.get("keep_alive", "30m") or "30m")
    return int(v) if re.fullmatch(r"-?\d+", v) else v


# ---------------------------------------------------------------------------
# loading and status (Ollama)


def warmup(preset_name: str = "") -> dict | None:
    """Load the model now (Ollama) so the first reply is not slowed down by
    loading, and so Ollama sizes its GPU use with vidcomp already loaded."""
    p = preset(preset_name)
    if api_kind(p) != "ollama":
        return None
    model = model_name(p)
    body = {"model": model, "messages": [], "keep_alive": _keep_alive(p), "stream": False}
    if _num_ctx(p):
        body["options"] = {"num_ctx": _num_ctx(p)}
    r = httpx.post(_root(p) + "/api/chat", json=body, timeout=900)
    if r.status_code != 200:
        raise LLMError(_friendly(_error_text(r), model))
    return status(p)


def unload(preset_name: str = "") -> dict:
    """Take the model off the GPU now (Ollama). It loads again on the next message."""
    p = preset(preset_name)
    if api_kind(p) != "ollama":
        raise LLMError("Unloading is only available for Ollama.")
    model = model_name(p)
    if not model:
        return status(p)
    try:
        r = httpx.post(_root(p) + "/api/chat", json={"model": model, "messages": [], "keep_alive": 0}, timeout=60)
    except httpx.ConnectError:
        raise LLMError(f"Cannot reach Ollama at {_root(p)}. Is it running?") from None
    if r.status_code != 200:
        raise LLMError(_friendly(_error_text(r), model))
    for _ in range(60):
        if not any(m["name"] == model or m.get("model") == model for m in _ollama_loaded(p)):
            break
        time.sleep(0.5)
    log.info(f"unloaded the language model {model}")
    return status(p)


def reload(preset_name: str = "") -> dict | None:
    """Unload the model, then load it again (Ollama). Ollama decides how much of
    a model goes on the GPU when it loads it, from the memory free at that
    moment; a model loaded before vidcomp started can end up over-committing
    the card, which makes everything slow."""
    if api_kind(preset(preset_name)) != "ollama":
        raise LLMError("Reloading is only available for Ollama.")
    unload(preset_name)
    return warmup(preset_name)


def status(p: dict | None = None) -> dict:
    p = p or preset()
    out = {"preset": p.get("name"), "kind": None, "model": p.get("model") or "", "reachable": False}
    try:
        kind = api_kind(p)
        out["kind"] = kind
        if kind != "ollama":
            out["reachable"] = None       # not checked: avoids calling cloud services every few seconds
            return out
        r = httpx.get(_root(p) + "/api/ps", timeout=3)
        r.raise_for_status()
        loaded = r.json().get("models", [])
        out["reachable"] = True
        out["context_wanted"] = _num_ctx(p)
        want = p.get("model") or (loaded[0]["name"] if loaded else "")
        m = next((m for m in loaded if m["name"] == want or m["name"] == want + ":latest"
                  or m.get("model") == want), None)
        out["model"] = want
        if m:
            size, vram = int(m.get("size") or 0), int(m.get("size_vram") or 0)
            out.update(loaded=True, size_gb=round(size / 2**30, 1), vram_gb=round(vram / 2**30, 1),
                       gpu_pct=round(100 * vram / size) if size else 0, context=m.get("context_length"),
                       expires_at=m.get("expires_at"))
        else:
            out["loaded"] = False
    except Exception as e:
        out["error"] = str(e)[:200]
    return out


def prepare():
    """At start-up, once vidcomp's own models are on the GPU: load the language
    model (Ollama only), so the first reply is quick and Ollama places the model
    knowing how much GPU memory is really free."""
    if not config.section("llm", "preload", default=True):
        return
    try:
        p = preset()
        if api_kind(p) != "ollama":
            return
        st = status(p)
        if not st.get("reachable"):
            log.info(f"Ollama is not running at {_root(p)}; start it before talking")
            return
        if not p.get("model") and not st.get("loaded"):
            log.info("tip: choose the Ollama model in Settings > Language model, so vidcomp can load it at start")
            return
        g = gpu.info()
        tight = bool(g) and g["total_mb"] - g["used_mb"] < 256
        if st.get("loaded") and tight:
            log.info(f"GPU memory is full; reloading {st['model']} so Ollama places it next to vidcomp")
            st = reload()
        elif not st.get("loaded") or (st.get("context") and _num_ctx(p) and st["context"] != _num_ctx(p)):
            log.info(f"loading the language model {p.get('model') or st.get('model')}...")
            st = warmup()
        report(st)
    except Exception as e:
        log.warning(f"could not load the language model: {e}")


def report(st: dict | None):
    if not st or not st.get("loaded"):
        return
    msg = (f"language model {st['model']}: {st['size_gb']} GB, {st['gpu_pct']}% on the GPU, "
           f"context {st.get('context')} tokens")
    if st["gpu_pct"] < 100:
        log.warning(msg + ". Part of it runs on the processor, so replies are slower: see Settings > Status")
    else:
        log.info(msg)


def _say_site(m) -> str:
    try:
        host = urlparse(m.group(1)).hostname or ""
    except ValueError:
        host = ""
    return (host[4:] if host.startswith("www.") else host or "link") + m.group(2)


def clean_for_speech(text: str) -> str:
    text = re.sub(r"```.*?```", " ", text, flags=re.S)
    text = re.sub(r"\[([^\]]+)\]\(\s*<?https?://(?:[^()\s]|\([^()\s]*\))*>?\s*\)", r"\1", text)    # [title](address): the title
    text = re.sub(r"<?(https?://[^\s)>\]]+?)>?([.,;:!?]*)(?=\s|$|[)\]])", _say_site, text)     # a bare address: its site
    text = re.sub(r"[*_#`~>|]+", "", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"[\U0001F000-\U0001FAFF\u2600-\u27BF\uFE0F]", "", text)
    text = text.replace("\u2014", ", ").replace("\u2013", ", ")
    return re.sub(r"\s+", " ", text).strip()
