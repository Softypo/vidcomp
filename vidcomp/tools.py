"""Tools the assistant can call (OpenAI function-calling format)."""
from __future__ import annotations

import datetime
import json
import re
from typing import Callable
from urllib.parse import urlparse

import httpx

from . import config, memory

TOOLS = [
    {"type": "function", "function": {
        "name": "web_search", "description": "Search the web for current information.",
        "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}}},
    {"type": "function", "function": {
        "name": "fetch_url", "description": "Read the text of a web page.",
        "parameters": {"type": "object", "properties": {"url": {"type": "string"}}, "required": ["url"]}}},
    {"type": "function", "function": {
        "name": "get_weather", "description": "Current weather and 7-day forecast for a place.",
        "parameters": {"type": "object", "properties": {"location": {"type": "string"}}, "required": ["location"]}}},
    {"type": "function", "function": {
        "name": "remember",
        "description": "Save a lasting fact about the user or your shared history (preferences, names, plans) "
                       "so you can recall it in future conversations.",
        "parameters": {"type": "object", "properties": {"note": {"type": "string"}}, "required": ["note"]}}},
    {"type": "function", "function": {
        "name": "get_time", "description": "The current local date and time.",
        "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {
        "name": "open_link",
        "description": "Open a web page for the user in a new tab of their web browser. Use it only when the user "
                       "asks you to open or show them a page, for example one of your search results.",
        "parameters": {"type": "object", "properties": {
            "url": {"type": "string", "description": "the full http or https address"},
            "title": {"type": "string", "description": "a short name for the page"}}, "required": ["url"]}}},
]


def tool_list() -> list[dict]:
    """The tools offered to the model (opening links can be turned off in Settings)."""
    if config.section("llm", "open_links", default=True):
        return TOOLS
    return [t for t in TOOLS if t["function"]["name"] != "open_link"]


def web_url(url: str) -> str | None:
    """url if it is a plain http(s) web address, else None."""
    url = (url or "").strip()
    try:
        u = urlparse(url)
    except ValueError:
        return None
    return url if u.scheme in ("http", "https") and u.netloc and not any(c in url for c in " \n\r\t\"<>") else None


def search_links(result: str) -> list[dict]:
    """The [{title, url}] of a web_search result, for showing them to the user."""
    try:
        items = json.loads(result)
    except (ValueError, TypeError):
        return []
    out = []
    for r in items if isinstance(items, list) else []:
        if isinstance(r, dict) and web_url(r.get("url") or ""):
            out.append({"title": str(r.get("title") or r["url"])[:200], "url": r["url"]})
    return out

WMO = {0: "clear sky", 1: "mainly clear", 2: "partly cloudy", 3: "overcast", 45: "fog", 48: "rime fog",
       51: "light drizzle", 53: "drizzle", 55: "dense drizzle", 61: "light rain", 63: "rain", 65: "heavy rain",
       71: "light snow", 73: "snow", 75: "heavy snow", 77: "snow grains", 80: "light showers", 81: "showers",
       82: "violent showers", 85: "snow showers", 86: "heavy snow showers", 95: "thunderstorm",
       96: "thunderstorm with hail", 99: "thunderstorm with heavy hail"}


def web_search(query: str) -> str:
    from ddgs import DDGS
    with DDGS() as d:
        res = list(d.text(query, max_results=5))
    items = [{"title": r.get("title"), "url": r.get("href"), "snippet": r.get("body") or ""} for r in res]
    for cap in (600, 400, 250, 120, 0):   # stay under about 4000 characters, as valid JSON
        for it in items:
            it["snippet"] = it["snippet"][:cap]
        out = json.dumps(items, ensure_ascii=False)
        if len(out) <= 4000:
            break
    return out


def fetch_url(url: str) -> str:
    r = httpx.get(url, timeout=20, follow_redirects=True, headers={"User-Agent": "Mozilla/5.0"})
    html = re.sub(r"<(script|style|noscript)[^>]*>.*?</\1>", " ", r.text, flags=re.S | re.I)
    text = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", html)).strip()
    return text[:5000]


def get_weather(location: str) -> str:
    geo = httpx.get("https://geocoding-api.open-meteo.com/v1/search",
                    params={"name": location.split(",")[0].strip(), "count": 1}, timeout=20).json()
    if not geo.get("results"):
        return f"Location '{location}' not found."
    g = geo["results"][0]
    w = httpx.get("https://api.open-meteo.com/v1/forecast", timeout=20, params={
        "latitude": g["latitude"], "longitude": g["longitude"], "timezone": "auto",
        "current": "temperature_2m,weather_code,wind_speed_10m",
        "daily": "weather_code,temperature_2m_max,temperature_2m_min"}).json()
    cur, day = w.get("current", {}), w.get("daily", {})
    lines = [f"Weather for {g.get('name')}, {g.get('country', '')}: now {cur.get('temperature_2m')} degrees Celsius, "
             f"{WMO.get(cur.get('weather_code'), 'unknown')}, wind {cur.get('wind_speed_10m')} km/h."]
    for i, t in enumerate(day.get("time", [])[:7]):
        lines.append(f"{t}: {WMO.get(day['weather_code'][i], '?')}, "
                     f"{day['temperature_2m_min'][i]} to {day['temperature_2m_max'][i]} C")
    return "\n".join(lines)


def run(name: str, args: dict, character_id: str, open_link: Callable[[str, str], str] | None = None) -> str:
    """open_link(url, title): shows/opens a page for the user (set by the conversation turn)."""
    try:
        if name == "open_link":
            url = str(args.get("url") or args.get("link") or args.get("address") or args.get("href") or "").strip()
            if url and "://" not in url and re.fullmatch(r"[\w.-]+\.[a-zA-Z]{2,}(/\S*)?", url):
                url = "https://" + url            # "python.org"
            url = web_url(url)
            if not url:
                return "Not opened: only full http or https web addresses can be opened."
            if not open_link or not config.section("llm", "open_links", default=True):
                return "Opening links is turned off; give the user the address instead."
            return open_link(url, str(args.get("title") or "")[:200])
        if name == "web_search":
            return web_search(args.get("query", ""))
        if name == "fetch_url":
            return fetch_url(args.get("url", ""))
        if name == "get_weather":
            return get_weather(args.get("location", ""))
        if name == "remember":
            memory.add(character_id, args.get("note", ""))
            return "Saved."
        if name == "get_time":
            return datetime.datetime.now().strftime("%A %d %B %Y, %H:%M")
        return f"Unknown tool {name}"
    except Exception as e:
        return f"Tool error: {type(e).__name__}: {e}"
