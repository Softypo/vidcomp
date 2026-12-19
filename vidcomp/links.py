"""Which link the user means by "open the second one", "open it", "ábrelo" or "open python.org".

The app opens it itself, so this works even with models that will not call
open_link (many are trained to say they cannot open web pages).
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from urllib.parse import urlparse

from .tools import web_url

_VERB = re.compile(r"\b(?:re)?open\b|\bpull (?:it |that |this )?up\b|\bbring (?:it |that |this )?up\b"
                   r"|\babr(?:e|ir|as|a)(?:me|te)?(?:lo|la|los|las)?\b")
# "is it open source?", "I can't open it", "did you open it?": not a request to open something now
_NOT_NOW = re.compile(r"\bopen[- ](?:source|minded|ai|weights?|air|mind|world|ended|house|hours|now)\b"
                      r"|\b(?:did|didn ?t|have|has|had|haven ?t|was|were|wasn ?t|is|isn ?t|can ?t|cannot|couldn ?t"
                      r"|won ?t|no|not|never|ya|abriste|abrio)\b(?:\s+\w+){0,2}\s+(?:re)?(?:open|abr)\w*")
_SEARCH = re.compile(r"\b(?:search|look (?:up|for)|find|google|busca\w*|investiga\w*|encuentra\w*)\b")

_ORD = {
    1: "first|1st|top|primer|primero|primera", 2: "second|2nd|segundo|segunda", 3: "third|3rd|tercer|tercero|tercera",
    4: "fourth|4th|cuarto|cuarta", 5: "fifth|5th|quinto|quinta", 6: "sixth|6th|sexto|sexta",
    7: "seventh|7th|septimo|septima", 8: "eighth|8th|octavo|octava", 9: "ninth|9th|noveno|novena",
    10: "tenth|10th|decimo|decima", -1: "last|ultimo|ultima",
}
_ORD_RE = [(n, re.compile(rf"\b(?:{w})\b")) for n, w in _ORD.items()]
_NUM = re.compile(r"(?:#|\b(?:number|no\.?|result|link|option|item|numero|resultado|enlace|opcion)\s*)([1-9]|10)\b"
                  r"|\b(?:open|abre\w*)\s+([1-9]|10)\b")
_PRONOUN = re.compile(r"\b(?:it|that|this|them|the (?:link|page|site|website|web ?page|article|url)"
                      r"|eso|ese|esa|esto|este|esta|el (?:link|enlace|sitio|articulo)|la (?:pagina|web|liga))\b"
                      r"|\babr\w*(?:lo|la)\b")
_URL = re.compile(r"https?://[^\s<>\"')\]]+")
_DOMAIN = re.compile(r"(?i)\b((?:[a-z0-9](?:[a-z0-9-]*[a-z0-9])?\.)+([a-z]{2,24}))(/[^\s<>\"')\]]*)?")
_FILE_EXT = {"txt", "pdf", "py", "js", "jpg", "jpeg", "png", "gif", "exe", "doc", "docx", "md", "json", "mp4", "mp3",
             "zip", "csv", "xls", "xlsx", "ppt", "pptx", "html", "htm", "yaml", "yml", "wav", "bat", "ps1"}
_STOP = set("the a an and or of to in on for with from that this these those one ones page site website link links "
            "result results open please can could would you me my it its about some any first second third last "
            "el la los las un una de del en con por para que lo le me mi su abre abrir abrelo abrela pagina sitio "
            "web enlace resultado favor puedes podrias new tab tabs browser window now again here there just "
            "navegador pestana nueva nuevo ahora otra vez aqui".split())


@dataclass
class Request:
    clause: str          # what follows the verb, lower case, without accents
    raw: str             # the whole message as said (addresses keep their case)
    search: bool         # the same message also asks for a search, so the link comes from this turn


def _plain(text: str) -> str:
    text = unicodedata.normalize("NFKD", text or "")
    text = "".join(ch for ch in text if not unicodedata.combining(ch)).lower()
    return text.replace("\u2019", "'").replace("'", " ")


def request(text: str) -> Request | None:
    """A Request if the user's message asks to open a page, else None."""
    low = _plain(text)
    m = _VERB.search(low)
    if not m or _NOT_NOW.search(low):
        return None
    return Request(clause=low[m.start():], raw=text or "", search=bool(_SEARCH.search(low)))


def in_text(text: str) -> list[dict]:
    """The links written in a reply: markdown [title](url) and bare addresses, in order, once each."""
    out, seen = [], set()
    for m in re.finditer(r"\[([^\]]+)\]\(\s*<?(https?://[^\s)>]+)>?\s*\)|(https?://[^\s<>\"')\]]+)", text or ""):
        url = (m.group(2) or m.group(3) or "").rstrip(".,;:!?")
        if web_url(url) and url not in seen:
            seen.add(url)
            out.append({"title": (m.group(1) or "").strip() or _host(url), "url": url})
    return out


def _host(url: str) -> str:
    h = (urlparse(url).hostname or "").lower()
    return h[4:] if h.startswith("www.") else h


def turn_links(entry: dict) -> dict:
    """{search, reply, opened} link lists of a history entry (or of a turn in progress)."""
    ls = entry.get("links") or []
    return {"search": [x for x in ls if x.get("kind") == "search"],
            "reply": in_text(entry.get("assistant") or ""),
            "opened": [x for x in ls if x.get("kind") == "open"]}


def _ordinal(clause: str) -> int | None:
    m = _NUM.search(clause)
    if m:
        return int(next(g for g in m.groups() if g))
    hits = [(r.search(clause).start(), n) for n, r in _ORD_RE if r.search(clause)]
    return min(hits)[1] if hits else None


def _named(clause: str, cands: list[dict]) -> dict | None:
    """The one candidate whose site or title the user named ("the wikipedia one")."""
    words = {w for w in re.findall(r"[a-z0-9]{3,}", clause) if w not in _STOP}
    if not words:
        return None
    hits = []
    for c in cands:
        host = _host(c["url"])
        site = set(re.findall(r"[a-z0-9]{3,}", host.rsplit(".", 1)[0]))
        title = set(re.findall(r"[a-z0-9]{3,}", _plain(c.get("title", "") + " " + urlparse(c["url"]).path)))
        score = 2 * len(words & site) + len(words & title)
        if score:
            hits.append((score, c))
    if not hits:
        return None
    best = max(s for s, _ in hits)
    top = {c["url"]: c for s, c in hits if s == best}
    return next(iter(top.values())) if len(top) == 1 else None


def pick(req: Request, turns: list[dict], default_first: bool = False) -> dict | None:
    """The {title, url} the user means, or None if it is not clear.

    turns: turn_links() of the recent turns, newest first. default_first: when the
    user gave no position or name ("search for X and open it"), take the first result."""
    clause = req.clause
    m = _URL.search(req.raw)
    if m and m.group(0).lower() in clause and web_url(m.group(0).rstrip(".,;:!?")):
        url = m.group(0).rstrip(".,;:!?")
        return {"title": _host(url), "url": url}
    for d in _DOMAIN.finditer(req.raw):
        if d.group(1).lower() in clause and d.group(2).lower() not in _FILE_EXT and not re.fullmatch(r"[\d.]+", d.group(1)):
            url = "https://" + d.group(1).lower() + (d.group(3) or "").rstrip(".,;:!?")
            known = [c for t in turns for k in ("reply", "search", "opened") for c in t[k]
                     if _host(c["url"]) == _host(url) and (not d.group(3) or c["url"].rstrip("/") == url.rstrip("/"))]
            return known[0] if known else {"title": _host(url), "url": url}
    shown = [t for t in turns if t["search"] or t["reply"] or t["opened"]]
    if not shown:
        return None
    newest = shown[0]
    n = _ordinal(clause)
    if n is not None:
        for lst in (newest["reply"] if len(newest["reply"]) >= 2 else [], newest["search"], newest["reply"]):
            if lst and (n == -1 or n <= len(lst)):
                return lst[n - 1] if n > 0 else lst[-1]
        return None
    every = [c for t in shown for k in ("reply", "search", "opened") for c in t[k]]
    named = _named(clause, every)
    if named:
        return named
    if default_first and newest["search"]:
        return newest["search"][0]
    if _PRONOUN.search(clause) or re.search(r"\babr\w*(?:lo|la)\b", clause):
        for lst in (newest["reply"], newest["opened"], newest["search"]):
            if len(lst) == 1:
                return lst[0]
            if lst:
                return None
    return None
