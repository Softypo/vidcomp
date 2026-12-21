// vidcomp talk page
"use strict";

// the floating always-on-top window, while the avatar is popped out (see "pop out" below)
const pip = { win: null, markers: [] };
// elements may live in the floating window: look there too
const $ = (id) => document.getElementById(id) || pip.win?.document.getElementById(id);
const ICONS = {
  vol: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M11 5 6 9H2v6h4l5 4V5z"/><path d="M15.5 8.5a5 5 0 0 1 0 7M19 5a10 10 0 0 1 0 14"/></svg>',
  mute: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M11 5 6 9H2v6h4l5 4V5z"/><path d="m23 9-6 6M17 9l6 6"/></svg>',
  video: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="2" y="6" width="14" height="12" rx="2"/><path d="m22 8-6 4 6 4V8z"/></svg>',
  pip: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="2" y="4" width="20" height="16" rx="2"/><rect x="12" y="11" width="7" height="6" rx="1" fill="currentColor"/></svg>',
  novideo: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M16 16v1a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2V7a2 2 0 0 1 2-2h2m5 0h3a2 2 0 0 1 2 2v3.3l1 1L22 7v10M2 2l20 20"/></svg>',
};

const state = {
  characters: [], avatars: {}, character: null,
  muted: localStorage.getItem("vc_muted") === "1",
  video: localStorage.getItem("vc_video") !== "0",
  turn: null, avatarReady: false,
};

function toast(msg, bad) {
  const t = document.createElement("div");
  t.className = "toast" + (bad ? " bad" : "");
  t.textContent = msg;
  (pip.win?.document.body || document.body).appendChild(t);
  setTimeout(() => t.remove(), bad ? 6000 : 3000);
}

async function api(path, opts = {}) {
  const r = await fetch(path, opts);
  if (r.status === 401) { location.href = "/login?next=/"; throw new Error("login required"); }
  const ct = r.headers.get("content-type") || "";
  const data = ct.includes("json") ? await r.json() : await r.text();
  if (!r.ok) throw new Error((data && data.detail) || data.error || r.statusText);
  return data;
}

// ------------------------------------------------------------------ player
// Clips arrive as separate events (audio first, then the rendered video) and
// are played strictly in order. Two <video> elements alternate so the next
// clip is buffered while the current one plays.

const player = {
  items: new Map(), next: 0, playing: false, done: false, els: [$("talkA"), $("talkB")], audio: new Audio(),

  reset() {
    this.items.clear(); this.next = 0; this.playing = false; this.done = false;
    for (const el of this.els) { el.pause(); el.removeAttribute("src"); el.load(); el.classList.remove("on"); el.dataset.i = ""; }
    this.audio.pause(); this.audio.removeAttribute("src");
    $("caption").textContent = "";
  },
  item(i) { if (!this.items.has(i)) this.items.set(i, {}); return this.items.get(i); },
  update(i, patch) { Object.assign(this.item(i), patch); this.preload(); this.pump(); },
  finish() { this.done = true; this.pump(); },

  freeEl() { return this.els.find((e) => !e.dataset.i || Number(e.dataset.i) < this.next); },
  elFor(i) { return this.els.find((e) => e.dataset.i === String(i)); },

  preload() {
    if (!state.video) return;
    for (let i = this.next; i < this.next + 2; i++) {
      const it = this.items.get(i);
      if (!it || !it.video || this.elFor(i)) continue;
      const el = this.els.find((e) => !e.dataset.i || (Number(e.dataset.i) < this.next && !e.classList.contains("on")));
      if (!el) return;
      el.dataset.i = String(i); el.src = it.video; el.preload = "auto"; el.load();
    }
  },

  pump() {
    if (this.playing) return;
    const it = this.items.get(this.next);
    if (!it) {
      if (this.done) this.idle();
      return;
    }
    if (it.skip) { this.next++; return this.pump(); }
    if (state.video && it.video) return this.playVideo(this.next, it);
    if ((!state.video || it.videoFailed) && it.audio) return this.playAudio(this.next, it);
    if (state.video && !it.video && !it.videoFailed && this.done && !it.audio) { this.next++; return this.pump(); }
  },

  playVideo(i, it) {
    let el = this.elFor(i);
    if (!el) { el = this.freeEl() || this.els[0]; el.dataset.i = String(i); el.src = it.video; }
    this.playing = true;
    el.muted = state.muted; el.currentTime = 0;
    const other = this.els.find((e) => e !== el);
    const go = () => {
      // fade the new clip in on top of the previous clip's last frame
      el.style.zIndex = "2"; other.style.zIndex = "1";
      el.classList.add("on");
      setTimeout(() => { if (other.paused) other.classList.remove("on"); }, 160);
      $("caption").textContent = it.text || "";
    };
    el.onended = () => { this.playing = false; this.next++; this.preload(); this.pump(); };
    el.onerror = () => { this.playing = false; it.videoFailed = true; it.video = null; this.pump(); };
    el.play().then(go).catch((e) => {
      if (e.name === "NotAllowedError") { el.muted = true; el.play().then(go).catch(() => el.onended()); toast("Click anywhere to allow sound"); }
      else el.onended();
    });
    this.preload();
  },

  playAudio(i, it) {
    this.playing = true;
    for (const el of this.els) el.classList.remove("on");
    $("caption").textContent = it.text || "";
    this.audio.src = it.audio; this.audio.muted = state.muted;
    this.audio.onended = this.audio.onerror = () => { this.playing = false; this.next++; this.pump(); };
    this.audio.play().catch(() => this.audio.onended());
  },

  idle() {
    quiet.reset();      // the silence before the character speaks up starts when it stops talking
    for (const el of this.els) el.classList.remove("on");
    setTimeout(() => { if (!this.playing) $("caption").textContent = ""; }, 1500);
    setBadge("");
  },

  setMuted(m) { for (const el of this.els) el.muted = m; this.audio.muted = m; },
};

// --------------------------------------------------------------- avatar view

function currentAvatar() {
  // before a character is chosen (the picker is open): the face of the one used last time
  const c = state.character || state.characters?.find((x) => x.id === localStorage.getItem("vc_character"));
  return state.avatars[c?.avatar] || Object.values(state.avatars)[0];
}

function showAvatar() {
  const a = currentAvatar();
  const idle = $("idle"), still = $("still"), body = $("bodyLoop"), frame = $("frame");
  if (a?.body_url && a.mask_url) {
    // body movement: the breathing loop underneath, the renderer's videos masked to the head area
    if (!body.src.endsWith(a.body_url)) { body.src = a.body_url; body.play().catch(() => {}); }
    body.classList.remove("hidden");
    frame.style.setProperty("--mask", `url("${a.mask_url}")`);
    frame.classList.add("masked");
  } else if (a?.area_mask_url) {
    // no body loop (body movement off, or its loop not made yet), but a face area was drawn:
    // the renderer's videos show only inside it, over the still picture
    body.classList.add("hidden"); body.removeAttribute("src");
    frame.style.setProperty("--mask", `url("${a.area_mask_url}")`);
    frame.classList.add("masked");
  } else {
    body.classList.add("hidden"); body.removeAttribute("src");
    frame.classList.remove("masked");
  }
  if (!a) { still.removeAttribute("src"); idle.removeAttribute("src"); return; }
  still.src = a.image_url;
  if (a.idle_url) {
    if (!idle.src.endsWith(a.idle_url)) { idle.src = a.idle_url; idle.play().catch(() => {}); }
    idle.classList.remove("hidden");
  } else {
    idle.classList.add("hidden"); idle.removeAttribute("src");
  }
}

function applyUi(ui) {
  // only when it changed: a settings change in another tab reaches this page on the next poll
  const cur = window.vcTheme.current;
  if (ui && (ui.theme !== cur.theme || (ui.accent || "") !== (cur.accent || ""))) window.vcTheme.apply(ui, true);
}

function setBadge(html) {
  const b = $("badge");
  b.innerHTML = html;
  b.classList.toggle("hidden", !html);
}

async function pollStatus() {
  try {
    const d = await api("/api/bootstrap");
    state.avatars = Object.fromEntries(d.avatars.map((a) => [a.id, a]));
    applyUi(d.ui);
    refreshCharacters(d.characters);
    const s = d.avatar;
    state.avatarReady = s.ready;
    const boot = $("boot");
    if (s.ready || s.unloaded || !state.video) {   // unloaded on purpose: the idle loop keeps playing
      boot.classList.add("hidden");
    } else {
      boot.classList.remove("hidden");
      boot.innerHTML = s.error
        ? `<strong>The avatar renderer failed to start</strong><span class="muted small">${escapeHtml(s.error)}</span><a href="/admin#status">Open status</a>`
        : `<div class="dots"><span></span><span></span><span></span></div><strong>Loading the avatar renderer</strong>` +
          `<span class="muted small">The very first start optimizes it for your GPU, which takes a few minutes.<br>You can type already; replies play once it is ready.</span>`;
    }
    showAvatar();
    const pending = Object.values(state.avatars).some((a) => a.idle_status !== "ready");
    setTimeout(pollStatus, s.ready && !pending ? 15000 : 2000);
  } catch (e) {
    setTimeout(pollStatus, 4000);
  }
}

// ------------------------------------------------------------------ turns

function escapeHtml(s) {
  return String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

// links: [title](https://...) and bare https://... addresses become clickable (new tab)
const LINK_RE = /\[([^\]\n]{1,300})\]\(\s*<?(https?:\/\/(?:[^()\s<>]|\([^()\s]*\))+)>?\s*\)|(https?:\/\/[^\s<>()\]]+(?:\([^\s()]*\)[^\s<>()\]]*)*)/g;

function linkEl(url, label) {
  const a = document.createElement("a");
  a.href = url; a.target = "_blank"; a.rel = "noopener noreferrer";
  a.textContent = label || (url.length > 70 ? url.slice(0, 67) + "\u2026" : url);
  a.title = url;
  return a;
}

function linkify(el, text) {
  el.replaceChildren();
  let last = 0;
  for (const m of text.matchAll(LINK_RE)) {
    let url = m[2] || m[3], end = m.index + m[0].length;
    if (!m[1]) {   // a bare address: leave sentence punctuation outside the link
      const trail = url.match(/[.,;:!?'"]+$/);
      if (trail) { url = url.slice(0, -trail[0].length); end -= trail[0].length; }
    }
    el.append(text.slice(last, m.index), linkEl(url, m[1]));
    last = end;
  }
  el.append(text.slice(last));
}

function hostOf(url) {
  try { return new URL(url).hostname.replace(/^www\./, ""); } catch (e) { return url; }
}

function markUnread() {
  if (!$("drawer").classList.contains("open")) $("chatBtn").classList.add("unread");
}

// a list of links (search results, or a page that was opened) in the conversation
function addLinks(items, label) {
  const d = document.createElement("div");
  d.className = "msg links";
  if (label) { const l = document.createElement("div"); l.className = "label"; l.textContent = label; d.append(l); }
  for (const it of items) {
    const a = linkEl(it.url, "");
    a.replaceChildren();
    const t = document.createElement("span"); t.className = "t"; t.textContent = it.title || it.url;
    const u = document.createElement("span"); u.className = "u"; u.textContent = hostOf(it.url);
    a.append(t, u);
    d.append(a);
  }
  $("msgs").appendChild(d);
  $("msgs").scrollTop = $("msgs").scrollHeight;
  markUnread();
  return d;
}

function addMsg(role, text, images = [], docs = []) {
  const d = document.createElement("div");
  d.className = "msg " + role;
  if (images?.length || docs?.length) {
    const shots = document.createElement("div");
    shots.className = "shots";
    for (const u of images || []) {
      const im = document.createElement("img");
      im.src = u; im.alt = "shared picture"; im.onclick = () => window.open(u, "_blank");
      shots.append(im);
    }
    for (const n of docs || []) {
      const s = document.createElement("span");
      s.className = "doc"; s.textContent = "\u{1F4C4} " + n;
      shots.append(s);
    }
    d.append(shots);
  }
  if (text) {
    if (role === "assistant") { const s = document.createElement("span"); linkify(s, text); d.append(s); }
    else d.append(document.createTextNode(text));
  }
  $("msgs").appendChild(d);
  $("msgs").scrollTop = $("msgs").scrollHeight;
  return d;
}

function interrupt() {
  if (state.turn) {
    fetch(`/api/turn/${state.turn.id}/cancel`, { method: "POST" }).catch(() => {});
    state.turn.es?.close();
    state.turn = null;
  }
  player.reset();
}

async function sendTurn({ text = "", blob = null, proactive = 0 }) {
  if (!state.character) { openPicker(); return; }
  interrupt();
  if (proactive) quiet.streak++;
  else quiet.streak = 0;
  quiet.reset();
  const fd = new FormData();
  fd.append("character", state.character.id);
  fd.append("video", state.video ? "1" : "0");
  if (proactive) { fd.append("proactive", String(proactive)); fd.append("proactive_count", String(quiet.streak)); }
  else if (blob) fd.append("audio_file", blob, "speech.webm");
  else fd.append("text", text);
  // speaking up on its own, the character sees the live screen/webcam only;
  // attached files wait for the user's next message
  const shared = await addShared(fd, !!proactive);
  setBadge(blob ? 'Listening <span class="dots"><span></span><span></span><span></span></span>' : 'Thinking <span class="dots"><span></span><span></span><span></span></span>');
  let id;
  try {
    id = (await api("/api/turn", { method: "POST", body: fd })).id;
  } catch (e) { setBadge(""); if (!proactive) toast(e.message, true); return; }   // attachments stay, to retry
  if (!proactive) { share.files = []; renderTray(); }

  const turn = { id, last: -1, bubble: null, proactive };
  state.turn = turn;
  if (proactive) { addMsg("tool", `${state.character.name} spoke up`); turn.userShown = true; }
  else if (!blob) { addMsg("user", text, shared.images, shared.docs); turn.userShown = true; }
  const es = new EventSource(`/api/turn/${id}/events`);
  turn.es = es;
  es.onmessage = (m) => {
    if (state.turn !== turn) return es.close();
    const ev = JSON.parse(m.data);
    if (ev.seq <= turn.last) return;
    turn.last = ev.seq;
    handle(turn, ev);
    if (ev.type === "done") es.close();
  };
  es.onerror = () => { if (state.turn !== turn) es.close(); };
}

function handle(turn, ev) {
  switch (ev.type) {
    case "user":
      if (!turn.userShown) { turn.userShown = true; addMsg("user", ev.text, ev.images, ev.docs); }
      setBadge('Thinking <span class="dots"><span></span><span></span><span></span></span>');
      break;
    case "status":
      if (ev.phase === "reasoning" && !turn.bubble)
        setBadge(`Thinking \u00b7 ${ev.chars >= 1000 ? (ev.chars / 1000).toFixed(1) + "k" : ev.chars} characters <span class="dots"><span></span><span></span><span></span></span>`);
      break;
    case "text":
      if (!turn.bubble) { turn.bubble = addMsg("assistant", ""); turn.raw = ""; }
      turn.raw += ev.delta;
      linkify(turn.bubble, turn.raw);
      $("msgs").scrollTop = $("msgs").scrollHeight;
      if (LINK_RE.test(ev.delta) || /\]\(/.test(turn.raw)) markUnread();
      LINK_RE.lastIndex = 0;
      break;
    case "links":
      addLinks(ev.items, "Search results");
      break;
    case "open":
      if (ev.opened) addLinks([{ title: ev.title, url: ev.url }], "Opened in your browser");
      else {
        // this page is on another device: open it here (a blocked pop-up still leaves the link to tap)
        addLinks([{ title: ev.title, url: ev.url }], "Opening (tap if it did not open)");
        window.open(ev.url, "_blank", "noopener,noreferrer");
      }
      break;
    case "tool":
      addMsg("tool", `${ev.name.replace("_", " ")}${ev.args?.query ? ": " + ev.args.query : ev.args?.location ? ": " + ev.args.location : ""}`);
      setBadge(`Using ${escapeHtml(ev.name.replace("_", " "))} <span class="dots"><span></span><span></span><span></span></span>`);
      break;
    case "audio":
      if (state.video) setBadge('Rendering <span class="dots"><span></span><span></span><span></span></span>');
      player.update(ev.i, { audio: ev.audio, text: ev.text });
      if (!state.video) setBadge("");
      break;
    case "video":
      setBadge("");
      player.update(ev.i, { video: ev.url });
      break;
    case "video_error":
      toast("Avatar render failed; playing the voice only. " + ev.message, true);
      player.update(ev.i, { videoFailed: true });
      break;
    case "tts_error":
      toast("Voice failed: " + ev.message, true);
      player.update(ev.i, { skip: true });
      break;
    case "error":
      addMsg("error", ev.message);
      toast(ev.message, true);
      setBadge("");
      break;
    case "done":
      player.finish();
      if (state.turn === turn) state.turn = null;
      break;
  }
}

// -------------------------------------------------------------- microphone

const mic = { rec: null, stream: null, chunks: [], start: 0, toggle: false };

async function micStart() {
  if (mic.rec) return;
  if (!navigator.mediaDevices?.getUserMedia) {
    toast("The microphone only works on https or on this computer (localhost). Type instead.", true);
    return;
  }
  interrupt();
  quiet.reset();
  try {
    mic.stream = mic.stream || await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: true, noiseSuppression: true } });
  } catch (e) { toast("Microphone blocked: " + e.message, true); return; }
  mic.chunks = [];
  mic.rec = new MediaRecorder(mic.stream);
  mic.rec.ondataavailable = (e) => e.data.size && mic.chunks.push(e.data);
  mic.rec.onstop = () => {
    const dur = Date.now() - mic.start;
    const blob = new Blob(mic.chunks, { type: mic.rec?.mimeType || "audio/webm" });
    mic.rec = null;
    $("mic").classList.remove("rec");
    if (dur < 400 || blob.size < 2000) { setBadge(""); return; }
    sendTurn({ blob });
  };
  mic.start = Date.now();
  mic.rec.start();
  $("mic").classList.add("rec");
  setBadge("Recording... release to send");
}

function micStop() {
  if (mic.rec && mic.rec.state === "recording") mic.rec.stop();
  mic.toggle = false;
}

function setupMic() {
  const b = $("mic");
  if (!navigator.mediaDevices?.getUserMedia) {
    b.classList.add("unavailable");
    $("hint").textContent = "Microphone needs https or localhost. Open vidcomp on this computer to talk, or type here.";
  } else {
    $("hint").textContent = "Hold the mic button or Space to talk. Click once to record hands-free, click again to send.";
  }
  b.addEventListener("pointerdown", (e) => {
    e.preventDefault();
    if (mic.toggle) return micStop();
    micStart();
  });
  b.addEventListener("pointerup", () => {
    if (!mic.rec) return;
    if (Date.now() - mic.start < 350) { mic.toggle = true; setBadge("Recording... click the mic to send"); }
    else micStop();
  });
  b.addEventListener("pointerleave", () => { if (mic.rec && !mic.toggle && Date.now() - mic.start >= 350) micStop(); });
  bindKeys(document);
}

// Space (hold to talk) and Esc (interrupt), in the page or the floating window
function bindKeys(doc) {
  const typing = () => ["INPUT", "TEXTAREA", "SELECT"].includes(doc.activeElement?.tagName);
  const picking = () => !$("picker").classList.contains("hidden");
  doc.addEventListener("keydown", (e) => {
    if (e.key === "Escape") return picking() ? closePicker() : interrupt();
    if (e.code !== "Space" || e.repeat || typing() || picking() || !state.character) return;
    e.preventDefault(); micStart();
  });
  doc.addEventListener("keyup", (e) => {
    if (e.code !== "Space" || typing() || picking()) return;
    e.preventDefault(); micStop();
  });
}

// ----------------------------------------------------------------- sharing
// Pictures and text files for the character to see. The screen and the webcam
// are live: while on, a fresh frame goes with every message. Picked, dropped
// and pasted files go with the next message only.

const share = { files: [], live: { screen: null, camera: null } };
const MAX_IMAGES = 6;
const TEXT_RE = /\.(txt|md|markdown|csv|tsv|json|jsonl|ya?ml|toml|ini|cfg|log|xml|html?|css|m?js|tsx?|jsx|py|java|kt|c|h|cpp|hpp|cs|go|rs|rb|php|swift|sql|sh|bat|ps1|lua|r|tex|srt|vtt|rst)$/i;
const IMG_RE = /\.(jpe?g|png|webp|gif|bmp|heic|heif|avif)$/i;

function imageCount() {
  return share.files.filter((f) => f.kind === "image").length + (share.live.screen ? 1 : 0) + (share.live.camera ? 1 : 0);
}

function trayItem(cls, label, onRemove, ...media) {
  const item = document.createElement("div");
  item.className = "item " + cls;
  item.append(...media);
  if (label) { const l = document.createElement("div"); l.className = "label"; l.textContent = label; item.append(l); }
  const x = document.createElement("button");
  x.className = "x"; x.title = "Remove"; x.textContent = "\u00d7"; x.onclick = onRemove;
  item.append(x);
  return item;
}

function renderTray() {
  const tray = $("tray");
  tray.replaceChildren();
  for (const k of ["screen", "camera"]) {
    const src = share.live[k];
    if (!src) continue;
    tray.append(trayItem("live", k === "screen" ? "Screen \u00b7 live" : "Webcam \u00b7 live",
      () => stopLive(k), src.video));
    src.video.play().catch(() => {});
  }
  share.files.forEach((f, i) => {
    const remove = () => { share.files.splice(i, 1); renderTray(); };
    if (f.kind === "image") {
      const im = document.createElement("img"); im.src = f.url; im.alt = f.name;
      tray.append(trayItem("", f.name, remove, im));
    } else {
      const s = document.createElement("span"); s.textContent = "\u{1F4C4} " + f.name;
      tray.append(trayItem("doc", "", remove, s));
    }
  });
  const any = tray.children.length > 0;
  tray.classList.toggle("hidden", !any);
  document.body.classList.toggle("has-tray", any);
  pip.win?.document.body.classList.toggle("has-tray", any);
  $("screenBtn").classList.toggle("on", !!share.live.screen);
  $("cameraBtn").classList.toggle("on", !!share.live.camera);
}

async function toggleLive(kind) {
  if (share.live[kind]) return stopLive(kind);
  if (imageCount() >= MAX_IMAGES) return toast(`Up to ${MAX_IMAGES} pictures per message`, true);
  const md = navigator.mediaDevices;
  let stream;
  try {
    stream = kind === "screen"
      ? await md.getDisplayMedia({ video: { frameRate: 5 }, audio: false })
      : await md.getUserMedia({ video: { width: { ideal: 1280 }, height: { ideal: 720 } }, audio: false });
  } catch (e) {
    if (kind === "camera") toast("Webcam blocked or not found: " + e.message, true);
    else if (e.name !== "NotAllowedError") toast("Screen sharing failed: " + e.message, true);
    return;   // closing the screen picker is not an error
  }
  const video = document.createElement("video");
  video.muted = true; video.playsInline = true; video.autoplay = true; video.srcObject = stream;
  if (kind === "camera") video.style.transform = "scaleX(-1)";   // mirror the preview only
  stream.getVideoTracks()[0].addEventListener("ended", () => stopLive(kind));
  share.live[kind] = { stream, video };
  renderTray();
  toast(kind === "screen" ? "Sharing your screen: each message includes a picture of it" : "Webcam on: each message includes a picture from it");
}

function stopLive(kind) {
  const src = share.live[kind];
  if (!src) return;
  src.stream.getTracks().forEach((t) => t.stop());
  share.live[kind] = null;
  renderTray();
}

function canvasJpeg(source, w, h, maxSide, quality = 0.85) {
  const s = Math.min(1, maxSide / Math.max(w, h));
  const c = document.createElement("canvas");
  c.width = Math.max(1, Math.round(w * s)); c.height = Math.max(1, Math.round(h * s));
  c.getContext("2d").drawImage(source, 0, 0, c.width, c.height);
  return new Promise((res) => c.toBlob(res, "image/jpeg", quality));
}

async function toJpeg(file) {
  // scales big photos down before upload and turns HEIC (iPhone) into JPEG where the browser can read it
  const bmp = await createImageBitmap(file);
  try { return await canvasJpeg(bmp, bmp.width, bmp.height, 2048, 0.9); } finally { bmp.close?.(); }
}

async function addFiles(list) {
  for (const f of list) {
    if (f.type.startsWith("image/") || IMG_RE.test(f.name || "")) {
      if (imageCount() >= MAX_IMAGES) { toast(`Up to ${MAX_IMAGES} pictures per message`, true); break; }
      let blob = f;
      try { blob = (await toJpeg(f)) || f; } catch (e) { /* the server will try */ }
      share.files.push({ kind: "image", blob, name: f.name || "pasted picture", url: URL.createObjectURL(blob) });
    } else if (TEXT_RE.test(f.name || "") || f.type.startsWith("text/")) {
      if (f.size > 2000000) { toast(`${f.name} is too large to share (2 MB at most)`, true); continue; }
      share.files.push({ kind: "doc", blob: f, name: f.name });
    } else {
      toast(`${f.name}: only pictures and text files can be shared`, true);
    }
  }
  renderTray();
}

async function addShared(fd, liveOnly = false) {
  // a fresh frame from each live source, plus the attached files
  const images = [], docs = [];
  for (const k of ["screen", "camera"]) {
    const src = share.live[k];
    const v = src?.video;
    if (!v || !v.videoWidth) continue;
    const b = await canvasJpeg(v, v.videoWidth, v.videoHeight, k === "screen" ? 1920 : 1280);
    if (b) { fd.append("images", b, k + ".jpg"); fd.append("image_kinds", k); images.push(URL.createObjectURL(b)); }
  }
  for (const f of liveOnly ? [] : share.files) {
    if (f.kind === "image") { fd.append("images", f.blob, f.name); fd.append("image_kinds", "file"); images.push(f.url); }
    else { fd.append("files", f.blob, f.name); docs.push(f.name); }
  }
  return { images, docs };
}

function setupShare() {
  const md = navigator.mediaDevices;
  $("screenBtn").classList.toggle("hidden", !md?.getDisplayMedia);
  $("cameraBtn").classList.toggle("hidden", !md?.getUserMedia);
  $("attachBtn").onclick = () => $("fileInput").click();
  $("fileInput").onchange = (e) => { addFiles([...e.target.files]); e.target.value = ""; };
  $("screenBtn").onclick = () => toggleLive("screen");
  $("cameraBtn").onclick = () => toggleLive("camera");

  const hasFiles = (e) => [...(e.dataTransfer?.types || [])].includes("Files");
  let depth = 0;
  window.addEventListener("dragenter", (e) => { if (!hasFiles(e)) return; e.preventDefault(); depth++; $("dropzone").classList.remove("hidden"); });
  window.addEventListener("dragleave", (e) => { if (!hasFiles(e)) return; if (--depth <= 0) { depth = 0; $("dropzone").classList.add("hidden"); } });
  window.addEventListener("dragover", (e) => { if (hasFiles(e)) e.preventDefault(); });
  window.addEventListener("drop", (e) => {
    if (!hasFiles(e)) return;
    e.preventDefault(); depth = 0; $("dropzone").classList.add("hidden");
    addFiles([...e.dataTransfer.files]);
  });
  bindPaste(document);
}

function bindPaste(doc) {
  doc.addEventListener("paste", (e) => {
    const files = [...(e.clipboardData?.items || [])].filter((i) => i.kind === "file").map((i) => i.getAsFile()).filter(Boolean);
    if (files.length) { e.preventDefault(); addFiles(files); }
  });
}

// ------------------------------------------------------------ speaking up
// A character with "speak up when you are quiet" set starts talking by itself
// after that many seconds without a word, a key press or a click from the
// user, at most proactive_max times in a row. It waits while the page is
// hidden, while the user types, records or listens, and until the user has
// clicked the page once (browsers block sound before that).

const quiet = {
  last: Date.now(), streak: 0,
  reset() { this.last = Date.now(); },
};

function quietDue() {
  const c = state.character;
  const secs = Number(c?.proactive_seconds) || 0;
  if (secs <= 0) return 0;
  const max = Math.max(1, Number(c.proactive_max) || 2);
  if (quiet.streak >= max) return 0;
  if (state.turn || player.playing || mic.rec) return 0;
  if (document.visibilityState !== "visible" && !pip.win) return 0;   // the floating window counts as visible
  if (navigator.userActivation && !navigator.userActivation.hasBeenActive) return 0;
  if ($("text").value.trim()) return 0;
  if (state.video && !state.avatarReady) return 0;
  const idle = Math.round((Date.now() - quiet.last) / 1000);
  return idle >= secs ? idle : 0;
}

function bindQuiet(doc) {
  for (const ev of ["keydown", "pointerdown", "input"]) doc.addEventListener(ev, () => quiet.reset(), true);
}

function setupQuiet() {
  bindQuiet(document);
  document.addEventListener("visibilitychange", () => { if (document.visibilityState === "visible") quiet.reset(); });
  setInterval(() => {
    const idle = quietDue();
    if (idle) sendTurn({ proactive: idle });
  }, 1000);
}

// ----------------------------------------------------------------- pop out
// Edge and Chrome can open a small window that stays on top of other apps
// (Document Picture-in-Picture). The avatar, the captions and the mic/text box
// move into it, and back into the page when it closes. Only on this computer
// (localhost) or https; elsewhere the button is hidden.

const PIP_MOVE = ["stage", "tray", "dock"];

function setupPip() {
  const b = $("pipBtn");
  b.innerHTML = ICONS.pip;
  if (!("documentPictureInPicture" in window)) { b.classList.add("hidden"); return; }
  b.onclick = () => (pip.win ? pip.win.close() : popOut());
  $("popBack").onclick = () => pip.win?.close();
}

function playingVideos(root) {
  return [...root.querySelectorAll("video")].filter((v) => !v.paused);
}

function moveAll(nodes, dest, before = null) {
  // moving a playing <video> to another document can pause it: resume those
  const playing = nodes.flatMap(playingVideos);
  for (const n of nodes) dest.insertBefore(n, before);
  for (const v of playing) v.play().catch(() => {});
  $("idle").play().catch(() => {});
  if ($("bodyLoop").src) $("bodyLoop").play().catch(() => {});
}

async function popOut() {
  let size = {};
  try { size = JSON.parse(localStorage.getItem("vc_pip") || "{}"); } catch (e) { /* ignore */ }
  let win;
  try {
    win = await documentPictureInPicture.requestWindow({ width: size.w || 380, height: size.h || 470 });
  } catch (e) { toast("Could not open the floating window: " + e.message, true); return; }
  const doc = win.document;
  doc.title = `vidcomp \u00b7 ${state.character?.name || ""}`;
  const css = doc.createElement("link");
  css.rel = "stylesheet"; css.href = new URL("/static/style.css", location.href).href;
  await new Promise((res) => { css.onload = css.onerror = res; doc.head.append(css); });
  doc.body.className = "talk pip" + (document.body.classList.contains("has-tray") ? " has-tray" : "");

  // same theme as the page, now and whenever it changes
  const syncTheme = () => {
    for (const a of ["data-theme", "style"]) {
      const v = document.documentElement.getAttribute(a);
      if (v == null) doc.documentElement.removeAttribute(a); else doc.documentElement.setAttribute(a, v);
    }
  };
  syncTheme();
  const themeObs = new MutationObserver(syncTheme);
  themeObs.observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme", "style"] });

  // leave a marker where each part was, and move the parts
  const nodes = PIP_MOVE.map((id) => $(id));
  pip.markers = nodes.map((n) => { const m = document.createComment("pip:" + n.id); n.before(m); return m; });
  pip.win = win;
  moveAll(nodes, doc.body);
  bindKeys(doc); bindQuiet(doc); bindPaste(doc);
  document.body.classList.add("popped");
  $("pipBtn").classList.add("on");
  $("pipBtn").title = "Bring the avatar back into this page";

  win.addEventListener("pagehide", () => {
    try { localStorage.setItem("vc_pip", JSON.stringify({ w: win.innerWidth, h: win.innerHeight })); } catch (e) { /* ignore */ }
    themeObs.disconnect();
    nodes.forEach((n, i) => { moveAll([n], pip.markers[i].parentNode, pip.markers[i]); pip.markers[i].remove(); });
    pip.win = null; pip.markers = [];
    document.body.classList.remove("popped");
    $("pipBtn").classList.remove("on");
    $("pipBtn").title = "Pop out: keep the avatar on top of other windows";
  }, { once: true });
}

// ------------------------------------------------------------------ setup

async function loadHistory() {
  $("msgs").innerHTML = "";
  try {
    for (const t of await api(`/api/history?character=${encodeURIComponent(state.character.id)}`)) {
      if (t.proactive) addMsg("tool", `${state.character.name} spoke up`);
      else addMsg("user", t.user, (t.images || []).map((i) => i.url), t.docs || []);
      const found = (t.links || []).filter((l) => l.kind === "search"), opened = (t.links || []).filter((l) => l.kind === "open");
      if (found.length) addLinks(found, "Search results");
      addMsg("assistant", t.assistant);
      if (opened.length) addLinks(opened, "Opened");
    }
  } catch (e) { /* first run */ }
}

// ------------------------------------------------------------ characters
// The page opens with a picker of the characters this device may use (the
// server leaves out private ones for other devices that have not signed in),
// in the order set in Settings > Characters. The button in the top bar opens it again.

function charImage(c) {
  return (state.avatars[c.avatar] || Object.values(state.avatars)[0])?.image_url || "";
}

function fillCharacterList() {
  const b = $("characterBtn"), c = state.character;
  b.querySelector("span").textContent = c ? c.name : "Choose a character";
  const img = b.querySelector("img"), src = c ? charImage(c) : "";
  if (src) { if (img.getAttribute("src") !== src) img.src = src; } else img.removeAttribute("src");
  if (!$("picker").classList.contains("hidden")) renderPicker();
}

function renderPicker() {
  const grid = $("pickerGrid");
  const last = state.character?.id || localStorage.getItem("vc_character");
  $("pickerClose").classList.toggle("hidden", !state.character);
  if (!state.characters.length) {
    grid.innerHTML = '<div class="picker-empty">No characters are available on this device. ' +
      '<a href="/login?next=/">Sign in</a> to see all of them.</div>';
    return;
  }
  grid.replaceChildren(...state.characters.map((c) => {
    const card = document.createElement("button");
    card.className = "picker-card" + (c.id === last ? " current" : "");
    card.dataset.id = c.id;
    const img = document.createElement("img");
    img.alt = ""; img.loading = "lazy";
    const src = charImage(c);
    if (src) img.src = src;
    const name = document.createElement("div");
    name.className = "name"; name.textContent = c.name;
    card.append(img, name);
    const tags = [c.id === state.character?.id ? "talking now" : c.id === last ? "last time" : "", c.private ? "private" : ""].filter(Boolean);
    if (tags.length) {
      const tag = document.createElement("div");
      tag.className = "tag"; tag.textContent = tags.join(" \u00b7 ");
      card.append(tag);
    }
    card.onclick = () => {
      if (c.id !== state.character?.id) selectCharacter(c.id);
      $("picker").classList.add("hidden");
    };
    return card;
  }));
}

function openPicker() {
  $("picker").classList.remove("hidden");
  renderPicker();
  ($("pickerGrid").querySelector(".current") || $("pickerGrid").querySelector(".picker-card"))?.focus();
}

function closePicker() {
  if (state.character) $("picker").classList.add("hidden");     // there is nothing to go back to before the first pick
}

function refreshCharacters(list) {
  // settings edited on the admin page (names, order, private...) apply without a reload
  if (!list) return;
  const sig = (l) => l.map((c) => [c.id, c.name, c.avatar, c.private ? 1 : 0].join("\u0000")).join("\u0001");
  const changed = sig(list) !== sig(state.characters);
  state.characters = list;
  const cur = state.character && list.find((c) => c.id === state.character.id);
  if (cur || !state.character) {
    if (cur) state.character = cur;
    if (changed) fillCharacterList();
    return;
  }
  // the current one is gone (deleted, or made private and this device may not use it): choose again
  interrupt();
  state.character = null;
  $("msgs").innerHTML = "";
  fillCharacterList();
  showAvatar();
  openPicker();
}

function selectCharacter(id) {
  state.character = state.characters.find((c) => c.id === id) || state.characters[0];
  localStorage.setItem("vc_character", state.character.id);
  fillCharacterList();
  interrupt();
  quiet.streak = 0; quiet.reset();
  showAvatar();
  loadHistory();
}

function renderButtons() {
  $("muteBtn").innerHTML = state.muted ? ICONS.mute : ICONS.vol;
  $("videoBtn").innerHTML = state.video ? ICONS.video : ICONS.novideo;
  $("videoBtn").title = state.video ? "Video on (click for voice only: faster)" : "Voice only (click to turn the video back on)";
}

function showAccess(access) {
  // a guest (another device, not signed in) can talk; the settings ask for the sign-in
  const link = $("settingsLink");
  const guest = access === "guest";
  link.classList.toggle("locked", guest);
  link.querySelector("button").title = guest ? "Settings (sign-in required)" : "Settings";
}

async function init() {
  const d = await api("/api/bootstrap");
  showAccess(d.access);
  applyUi(d.ui);
  state.characters = d.characters;
  state.avatars = Object.fromEntries(d.avatars.map((a) => [a.id, a]));
  $("characterBtn").onclick = openPicker;
  $("pickerClose").onclick = closePicker;
  $("picker").onclick = (e) => { if (e.target === $("picker")) closePicker(); };
  // with a single character there is nothing to choose
  if (d.characters.length === 1) selectCharacter(d.characters[0].id);
  else { fillCharacterList(); showAvatar(); openPicker(); }
  renderButtons();

  $("muteBtn").onclick = () => { state.muted = !state.muted; localStorage.setItem("vc_muted", state.muted ? "1" : "0"); player.setMuted(state.muted); renderButtons(); };
  $("videoBtn").onclick = () => { state.video = !state.video; localStorage.setItem("vc_video", state.video ? "1" : "0"); renderButtons(); pollStatusOnce(); };
  $("chatBtn").onclick = () => { $("drawer").classList.toggle("open"); $("chatBtn").classList.remove("unread"); };
  $("closeDrawer").onclick = () => $("drawer").classList.remove("open");
  $("clearBtn").onclick = async () => {
    if (!confirm(`Clear the conversation with ${state.character.name}? (Memories are kept.)`)) return;
    const fd = new FormData(); fd.append("character", state.character.id);
    await api("/api/history/clear", { method: "POST", body: fd });
    $("msgs").innerHTML = "";
  };
  const send = () => {
    const t = $("text").value.trim();
    if (!t && !share.files.length && !share.live.screen && !share.live.camera) return;
    $("text").value = "";
    sendTurn({ text: t });
  };
  $("send").onclick = send;
  $("text").addEventListener("keydown", (e) => { if (e.key === "Enter") send(); });
  setupMic();
  setupShare();
  setupQuiet();
  setupPip();
  pollStatus();
}

function pollStatusOnce() {
  api("/api/bootstrap").then((d) => {
    const boot = $("boot");
    if (d.avatar.ready || !state.video) boot.classList.add("hidden");
  }).catch(() => {});
}

init().catch((e) => toast(e.message, true));
