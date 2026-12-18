"""Remote (cloud) TTS engines. Plain HTTPS via httpx - no vendor SDKs, so
there are no native dependencies to install. The engine set mirrors
Open-LLM-VTuber's remote engines."""
from __future__ import annotations

import asyncio
import os
import re
from xml.sax.saxutils import escape

import httpx

from .. import audio
from .base import Field, TTSEngine, TTSError, http_error

TIMEOUT = httpx.Timeout(60.0, connect=15.0)


def _pct(speed: float) -> str:
    return f"{(float(speed) - 1.0) * 100:+.0f}%"


# Edge only takes pitch offsets in Hz, so semitones are converted around the
# typical speaking pitch of the voice's gender (close, not exact).
_EDGE_BASE_HZ = {"Female": 205.0, "Male": 115.0}
_edge_genders: dict = {}


# ---------------------------------------------------------------------------


class EdgeTTS(TTSEngine):
    name = "edge_tts"
    label = "Microsoft Edge (free)"
    description = "Free neural voices from Microsoft Edge's read-aloud service. No key, no GPU. Needs internet."
    native_pitch = True
    fields = [
        Field("voice", "Voice", "voice"),
        Field("pitch", "Pitch (Hz)", "int", "Raise or lower the voice, e.g. -20 to 20.", min=-50, max=50, step=1),
    ]

    def synthesize(self, text, out_path, cfg, voice="", speed=1.0, pitch=0.0):
        import edge_tts
        voice = voice or cfg.get("voice") or "en-US-AvaMultilingualNeural"
        hz = int(cfg.get("pitch") or 0)
        if abs(float(pitch)) >= 0.05:
            base = _EDGE_BASE_HZ.get(self._gender(voice), 160.0)
            hz += round(base * (2 ** (float(pitch) / 12) - 1))

        async def run():
            com = edge_tts.Communicate(text, voice, rate=_pct(speed), pitch=f"{hz:+d}Hz")
            buf = bytearray()
            async for chunk in com.stream():
                if chunk["type"] == "audio":
                    buf.extend(chunk["data"])
            return bytes(buf)

        data = asyncio.run(run())
        if not data:
            raise TTSError(f"edge_tts: no audio returned for voice '{voice}'")
        return audio.decode_to_wav(data, out_path)

    def _gender(self, voice):
        if not _edge_genders:
            try:
                import edge_tts
                _edge_genders.update({v["ShortName"]: v.get("Gender", "") for v in asyncio.run(edge_tts.list_voices())})
            except Exception:
                _edge_genders["_failed"] = ""     # do not ask again; use the middle pitch
        return _edge_genders.get(voice, "")

    def voices(self, cfg):
        import edge_tts
        vs = asyncio.run(edge_tts.list_voices())
        return sorted(({"id": v["ShortName"], "name": v["ShortName"], "lang": v.get("Locale", ""),
                        "gender": v.get("Gender", "")} for v in vs), key=lambda v: v["id"])


# ---------------------------------------------------------------------------


class AzureTTS(TTSEngine):
    name = "azure_tts"
    label = "Azure AI Speech"
    description = "Microsoft Azure neural voices (500+ voices, 140+ languages, speaking styles). Needs a Speech resource key."
    signup_url = "https://portal.azure.com/#create/Microsoft.CognitiveServicesSpeechServices"
    native_pitch = True
    fields = [
        Field("api_key", "Speech key", "secret", "Key 1 or Key 2 of your Speech resource."),
        Field("region", "Region", "str", "Region of the Speech resource, e.g. eastus, westeurope."),
        Field("endpoint", "Custom endpoint (optional)", "str",
              "Full synthesis URL if you use a custom domain; leave empty to use the region."),
        Field("voice", "Voice", "voice"),
        Field("style", "Speaking style (optional)", "str",
              "For voices that support it: cheerful, friendly, empathetic, whispering..."),
        Field("pitch", "Pitch (%)", "int", min=-50, max=50, step=1),
    ]

    def available(self, cfg):
        if not cfg.get("api_key"):
            return False, "Add your Azure Speech key"
        if not (cfg.get("region") or cfg.get("endpoint")):
            return False, "Set the region"
        return True, ""

    def _url(self, cfg):
        return (cfg.get("endpoint") or "").strip() or \
            f"https://{cfg.get('region', 'eastus').strip()}.tts.speech.microsoft.com/cognitiveservices/v1"

    def synthesize(self, text, out_path, cfg, voice="", speed=1.0, pitch=0.0):
        ok, why = self.available(cfg)
        if not ok:
            raise TTSError(f"azure_tts: {why}")
        voice = voice or cfg.get("voice") or "en-US-AvaMultilingualNeural"
        lang = "-".join(voice.split("-")[:2]) or "en-US"
        # the engine-wide pitch (%) combined with the character's (semitones)
        pct = max(-50, min(50, int(cfg.get("pitch") or 0)))
        pct = round(((1 + pct / 100) * 2 ** (float(pitch) / 12) - 1) * 100)
        inner = f'<prosody rate="{_pct(speed)}" pitch="{pct:+d}%">{escape(text)}</prosody>'
        style = (cfg.get("style") or "").strip()
        if style:
            inner = f'<mstts:express-as style="{escape(style)}">{inner}</mstts:express-as>'
        ssml = (f'<speak version="1.0" xmlns="http://www.w3.org/2001/10/synthesis" '
                f'xmlns:mstts="https://www.w3.org/2001/mstts" xml:lang="{lang}">'
                f'<voice name="{escape(voice)}">{inner}</voice></speak>')
        r = httpx.post(self._url(cfg), content=ssml.encode("utf-8"), timeout=TIMEOUT, headers={
            "Ocp-Apim-Subscription-Key": cfg["api_key"].strip(),
            "Content-Type": "application/ssml+xml",
            "X-Microsoft-OutputFormat": "riff-24khz-16bit-mono-pcm",
            "User-Agent": "vidcomp",
        })
        if r.status_code != 200:
            raise http_error("azure_tts", r)
        return audio.decode_to_wav(r.content, out_path)

    def voices(self, cfg):
        ok, why = self.available(cfg)
        if not ok or not cfg.get("region"):
            return []
        url = f"https://{cfg['region'].strip()}.tts.speech.microsoft.com/cognitiveservices/voices/list"
        r = httpx.get(url, headers={"Ocp-Apim-Subscription-Key": cfg["api_key"].strip()}, timeout=TIMEOUT)
        if r.status_code != 200:
            raise http_error("azure_tts", r)
        out = []
        for v in r.json():
            styles = v.get("StyleList") or []
            name = v["ShortName"] + (f"  [{', '.join(styles[:4])}{'...' if len(styles) > 4 else ''}]" if styles else "")
            out.append({"id": v["ShortName"], "name": name, "lang": v.get("Locale", ""), "gender": v.get("Gender", "")})
        return sorted(out, key=lambda v: v["id"])


# ---------------------------------------------------------------------------


class OpenAITTS(TTSEngine):
    name = "openai_tts"
    label = "OpenAI-compatible"
    description = ("OpenAI's speech API, or any server that speaks the same /audio/speech protocol "
                   "(SiliconFlow, Kokoro-FastAPI, AllTalk, LocalAI...). Point the base URL at it.")
    signup_url = "https://platform.openai.com/api-keys"
    STATIC = ["alloy", "ash", "ballad", "coral", "echo", "fable", "nova", "onyx", "sage", "shimmer", "verse"]
    fields = [
        Field("base_url", "Base URL", "str", "e.g. https://api.openai.com/v1 or http://localhost:8880/v1"),
        Field("api_key", "API key", "secret", "Leave empty for local servers that need none."),
        Field("model", "Model", "str", "gpt-4o-mini-tts, tts-1, tts-1-hd, kokoro..."),
        Field("voice", "Voice", "voice"),
        Field("instructions", "Voice instructions (optional)", "text",
              "gpt-4o-mini-tts only: describe tone and delivery, e.g. 'warm and calm'."),
    ]

    def available(self, cfg):
        url = cfg.get("base_url") or ""
        if "api.openai.com" in url and not cfg.get("api_key"):
            return False, "Add your OpenAI API key"
        return (True, "") if url else (False, "Set the base URL")

    def _headers(self, cfg):
        h = {"Content-Type": "application/json"}
        if cfg.get("api_key"):
            h["Authorization"] = f"Bearer {cfg['api_key'].strip()}"
        return h

    def synthesize(self, text, out_path, cfg, voice="", speed=1.0):
        body = {"model": cfg.get("model") or "tts-1", "voice": voice or cfg.get("voice") or "alloy",
                "input": text, "response_format": "wav"}
        if abs(float(speed) - 1.0) > 0.01:
            body["speed"] = float(speed)
        if (cfg.get("instructions") or "").strip():
            body["instructions"] = cfg["instructions"].strip()
        r = httpx.post(cfg["base_url"].rstrip("/") + "/audio/speech", json=body,
                       headers=self._headers(cfg), timeout=TIMEOUT)
        if r.status_code != 200:
            raise http_error("openai_tts", r)
        return audio.decode_to_wav(r.content, out_path)

    def voices(self, cfg):
        try:
            r = httpx.get(cfg["base_url"].rstrip("/") + "/audio/voices", headers=self._headers(cfg), timeout=10)
            if r.status_code == 200:
                data = r.json()
                vs = data.get("voices", data) if isinstance(data, dict) else data
                ids = [v if isinstance(v, str) else (v.get("id") or v.get("name")) for v in vs]
                if ids:
                    return [{"id": i, "name": i} for i in ids if i]
        except Exception:
            pass
        return [{"id": v, "name": v} for v in self.STATIC]


# ---------------------------------------------------------------------------


class ElevenLabsTTS(TTSEngine):
    name = "elevenlabs_tts"
    label = "ElevenLabs"
    description = "Very natural voices and instant voice cloning (clone in the ElevenLabs site, then pick it here)."
    signup_url = "https://elevenlabs.io/app/settings/api-keys"
    voice_key = "voice_id"
    fields = [
        Field("api_key", "API key", "secret"),
        Field("voice_id", "Voice", "voice"),
        Field("model_id", "Model", "select", options=[
            "eleven_multilingual_v2", "eleven_flash_v2_5", "eleven_turbo_v2_5", "eleven_v3"]),
        Field("stability", "Stability", "float", min=0, max=1, step=0.05),
        Field("similarity_boost", "Similarity", "float", min=0, max=1, step=0.05),
        Field("style", "Style exaggeration", "float", min=0, max=1, step=0.05),
    ]

    def available(self, cfg):
        if not cfg.get("api_key"):
            return False, "Add your ElevenLabs API key"
        return True, ""

    def synthesize(self, text, out_path, cfg, voice="", speed=1.0):
        voice = voice or cfg.get("voice_id")
        if not voice:
            raise TTSError("elevenlabs_tts: pick a voice")
        settings = {"stability": float(cfg.get("stability", 0.5)),
                    "similarity_boost": float(cfg.get("similarity_boost", 0.75)),
                    "style": float(cfg.get("style", 0.0)), "use_speaker_boost": True}
        if abs(float(speed) - 1.0) > 0.01:
            settings["speed"] = max(0.7, min(1.2, float(speed)))
        r = httpx.post(f"https://api.elevenlabs.io/v1/text-to-speech/{voice}",
                       params={"output_format": "mp3_44100_128"},
                       json={"text": text, "model_id": cfg.get("model_id") or "eleven_multilingual_v2",
                             "voice_settings": settings},
                       headers={"xi-api-key": cfg["api_key"].strip()}, timeout=TIMEOUT)
        if r.status_code != 200:
            raise http_error("elevenlabs_tts", r)
        return audio.decode_to_wav(r.content, out_path)

    def voices(self, cfg):
        if not cfg.get("api_key"):
            return []
        r = httpx.get("https://api.elevenlabs.io/v1/voices", headers={"xi-api-key": cfg["api_key"].strip()},
                      timeout=TIMEOUT)
        if r.status_code != 200:
            raise http_error("elevenlabs_tts", r)
        return [{"id": v["voice_id"], "name": f"{v.get('name', v['voice_id'])} ({v.get('category', '')})"}
                for v in r.json().get("voices", [])]


# ---------------------------------------------------------------------------


class FishAudioTTS(TTSEngine):
    name = "fish_api_tts"
    label = "Fish Audio"
    description = "Fish Audio cloud voices, including thousands of community voice models and your own clones."
    signup_url = "https://fish.audio/app/api-keys/"
    voice_key = "reference_id"
    fields = [
        Field("api_key", "API key", "secret"),
        Field("reference_id", "Voice model ID", "str", "The model ID from the voice's page on fish.audio."),
        Field("model", "Model", "select", options=["s1", "speech-1.6", "speech-1.5"]),
        Field("latency", "Latency", "select", options=["balanced", "normal"]),
        Field("base_url", "Base URL", "str"),
    ]

    def available(self, cfg):
        return (True, "") if cfg.get("api_key") else (False, "Add your Fish Audio API key")

    def synthesize(self, text, out_path, cfg, voice="", speed=1.0):
        body = {"text": text, "format": "mp3", "latency": cfg.get("latency") or "balanced", "normalize": True}
        ref = voice or cfg.get("reference_id")
        if ref:
            body["reference_id"] = ref
        if abs(float(speed) - 1.0) > 0.01:
            body["prosody"] = {"speed": float(speed)}
        r = httpx.post((cfg.get("base_url") or "https://api.fish.audio").rstrip("/") + "/v1/tts", json=body,
                       headers={"Authorization": f"Bearer {cfg['api_key'].strip()}",
                                "model": cfg.get("model") or "s1"}, timeout=TIMEOUT)
        if r.status_code != 200:
            raise http_error("fish_api_tts", r)
        return audio.decode_to_wav(r.content, out_path)


# ---------------------------------------------------------------------------


class CartesiaTTS(TTSEngine):
    name = "cartesia_tts"
    label = "Cartesia"
    description = "Cartesia Sonic: very low latency cloud voices."
    signup_url = "https://play.cartesia.ai/keys"
    voice_key = "voice_id"
    supports_speed = False
    fields = [
        Field("api_key", "API key", "secret"),
        Field("voice_id", "Voice", "voice"),
        Field("model_id", "Model", "select", options=["sonic-2", "sonic-3", "sonic-turbo"]),
        Field("language", "Language", "str", "en, es, fr, de, ja, zh..."),
    ]
    VERSION = "2025-04-16"

    def available(self, cfg):
        return (True, "") if cfg.get("api_key") else (False, "Add your Cartesia API key")

    def _h(self, cfg):
        return {"X-API-Key": cfg["api_key"].strip(), "Cartesia-Version": self.VERSION}

    def synthesize(self, text, out_path, cfg, voice="", speed=1.0):
        voice = voice or cfg.get("voice_id")
        if not voice:
            raise TTSError("cartesia_tts: pick a voice")
        body = {"model_id": cfg.get("model_id") or "sonic-2", "transcript": text,
                "voice": {"mode": "id", "id": voice}, "language": cfg.get("language") or "en",
                "output_format": {"container": "wav", "encoding": "pcm_s16le", "sample_rate": 24000}}
        r = httpx.post("https://api.cartesia.ai/tts/bytes", json=body, headers=self._h(cfg), timeout=TIMEOUT)
        if r.status_code != 200:
            raise http_error("cartesia_tts", r)
        return audio.decode_to_wav(r.content, out_path)

    def voices(self, cfg):
        if not cfg.get("api_key"):
            return []
        r = httpx.get("https://api.cartesia.ai/voices", params={"limit": 100}, headers=self._h(cfg), timeout=TIMEOUT)
        if r.status_code != 200:
            raise http_error("cartesia_tts", r)
        data = r.json()
        items = data.get("data", data) if isinstance(data, dict) else data
        return [{"id": v["id"], "name": v.get("name", v["id"]), "lang": v.get("language", "")} for v in items]


# ---------------------------------------------------------------------------


class MiniMaxTTS(TTSEngine):
    name = "minimax_tts"
    label = "MiniMax"
    description = "MiniMax speech models (strong in Chinese and English). Use api.minimaxi.chat for mainland China accounts."
    signup_url = "https://www.minimax.io/platform"
    voice_key = "voice_id"
    native_pitch = True
    fields = [
        Field("api_key", "API key", "secret"),
        Field("group_id", "Group ID", "str"),
        Field("base_url", "Base URL", "str"),
        Field("model", "Model", "select", options=["speech-02-turbo", "speech-02-hd", "speech-2.5-turbo-preview"]),
        Field("voice_id", "Voice ID", "str", "e.g. female-shaonv, male-qn-qingse, English_Graceful_Lady"),
    ]

    def available(self, cfg):
        return (True, "") if cfg.get("api_key") else (False, "Add your MiniMax API key")

    def synthesize(self, text, out_path, cfg, voice="", speed=1.0, pitch=0.0):
        url = (cfg.get("base_url") or "https://api.minimax.io").rstrip("/") + "/v1/t2a_v2"
        params = {"GroupId": cfg["group_id"]} if cfg.get("group_id") else None
        body = {"model": cfg.get("model") or "speech-02-turbo", "text": text, "stream": False,
                "voice_setting": {"voice_id": voice or cfg.get("voice_id") or "female-shaonv",
                                  "speed": float(speed), "vol": 1.0,
                                  "pitch": max(-12, min(12, round(float(pitch))))},
                "audio_setting": {"sample_rate": 32000, "bitrate": 128000, "format": "mp3", "channel": 1}}
        r = httpx.post(url, params=params, json=body, timeout=TIMEOUT,
                       headers={"Authorization": f"Bearer {cfg['api_key'].strip()}"})
        if r.status_code != 200:
            raise http_error("minimax_tts", r)
        data = r.json()
        base = data.get("base_resp") or {}
        if base.get("status_code", 0) != 0:
            raise TTSError(f"minimax_tts: {base.get('status_msg', 'error')}")
        hexdata = (data.get("data") or {}).get("audio")
        if not hexdata:
            raise TTSError("minimax_tts: no audio in response")
        return audio.decode_to_wav(bytes.fromhex(hexdata), out_path)


ENGINES = [EdgeTTS(), AzureTTS(), OpenAITTS(), ElevenLabsTTS(), FishAudioTTS(), CartesiaTTS(), MiniMaxTTS()]
