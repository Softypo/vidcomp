// vidcomp settings page
"use strict";

const main = document.getElementById("main");
// a page's contents: nulls and falses (an optional part left out) are skipped, as h() does for its children
const setMain = (...kids) => main.replaceChildren(...kids.flat(Infinity).filter((c) => c != null && c !== false));
let S = null;              // settings (secrets masked)
let ENGINES = [];          // TTS engine descriptors
let timer = null;

// ----------------------------------------------------------------- helpers

function h(tag, attrs = {}, ...kids) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v == null || v === false) continue;
    if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else if (k === "class") el.className = v;
    else if (k === "html") el.innerHTML = v;
    else if (k === "value") el.value = v;
    else if (k === "checked") el.checked = !!v;
    else if (k === "muted") { el.muted = true; el.setAttribute("muted", ""); }
    else el.setAttribute(k, v === true ? "" : v);
  }
  for (const c of kids.flat(Infinity)) if (c != null && c !== false) el.append(c instanceof Node ? c : document.createTextNode(String(c)));
  return el;
}

// The face area editor: a box on the picture, moved and resized with the mouse (or a finger).
// Inside it the face renderer's video plays; the body loop moves the rest.
async function editFaceArea(a, onSaved) {
  const info = await api(`/api/avatars/${a.id}/area`);
  areaEditor(info, a.name, async (area) => {
    await api(`/api/avatars/${a.id}`, { method: "PUT", json: { face_area: area } });
    toast(info.engine !== "ditto" ? "Saved. The idle loop and body loop render again." : "Saved. The body loop renders again.");
    onSaved && onSaved();
  });
}

// info: {size, face, area, auto, engine, image_url}; onSave(area or null for automatic)
function areaEditor(info, name, onSave) {
  const [W, H] = info.size;
  const fh = info.engine === "flashhead" || info.engine === "aura";   // these animate a box around the area
  const who = info.label || "FlashHead";
  let r = (info.area || info.auto || [W * 0.25, 0, W * 0.5, H * 0.5]).map(Number);
  let custom = !!info.area;
  const pct = (v, of) => (100 * v / of) + "%";
  const place = (el, [x, y, w, hh]) => Object.assign(el.style, { left: pct(x, W), top: pct(y, H), width: pct(w, W), height: pct(hh, H) });
  const square = ([x, y, w, hh]) => {   // the renderer's box around the area (as the server makes it), and the size it is made at
    if (info.buckets) {   // AURA: the training size closest to the area's shape, just big enough to hold it
      const [, gh, gw] = info.buckets.reduce((b, k) => Math.abs(Math.log(k[0] / (hh / w))) < Math.abs(Math.log(b[0] / (hh / w))) ? k : b);
      const ratio = gh / gw;
      let [bw, bh] = hh / w < ratio ? [w, w * ratio] : [hh / ratio, hh];
      const s = Math.min(1, W / bw, H / bh);
      bw = Math.round(bw * s); bh = Math.round(bh * s);
      return [Math.max(0, Math.min(W - bw, x + w / 2 - bw / 2)), Math.max(0, Math.min(H - bh, y + hh / 2 - bh / 2)), bw, bh, gw, gh];
    }
    const side = Math.min(W, H, Math.max(w, hh)), at = info.made_at || 512;
    return [Math.max(0, Math.min(W - side, x + w / 2 - side / 2)), Math.max(0, Math.min(H - side, y + hh / 2 - side / 2)), side, side, at, at];
  };
  const faceOk = () => {
    if (!info.face) return true;
    const [fx, fy, fw, fhh] = info.face, [x, y, w, hh] = r;
    const ix = Math.max(0, Math.min(x + w, fx + fw) - Math.max(x, fx)), iy = Math.max(0, Math.min(y + hh, fy + fhh) - Math.max(y, fy));
    return ix * iy >= 0.7 * fw * fhh;
  };
  const handles = ["nw", "n", "ne", "e", "se", "s", "sw", "w"].map((k) => h("span", { class: "area-h " + k, "data-h": k }));
  const box = h("div", { class: "area-box" }, ...handles);
  const sq = h("div", { class: "area-square" });
  const fc = h("div", { class: "area-face" });
  const img = h("img", { src: info.image_url, draggable: "false", alt: "" });
  const stage = h("div", { class: "area-stage" }, img, fc, sq, box);
  const note = h("p", { class: "small", style: "min-height:1.4em;margin:8px 0 0" });
  const save = h("button", { class: "primary" }, "Save");
  const close = () => { back.remove(); document.removeEventListener("keydown", onKey); };
  const onKey = (e) => { if (e.key === "Escape") close(); };
  const draw = () => {
    place(box, r);
    if (info.face) place(fc, info.face); else fc.style.display = "none";
    if (fh) place(sq, square(r)); else sq.style.display = "none";
    const ok = faceOk();
    save.disabled = !ok;
    const [, , w, hh] = r;
    note.replaceChildren(ok
      ? h("span", { class: "muted" }, (custom ? "Your area" : "Automatic area") + `: ${Math.round(w)} x ${Math.round(hh)} px` +
          (fh ? (([, , bw, bh, gw, gh]) => `; ${who} animates the dashed ${Math.round(bw)} x ${Math.round(bh)} px box (made at ${gw} x ${gh})`)(square(r)) : ""))
      : h("span", { style: "color:var(--bad)" }, "The box must contain the face (dotted)."));
  };
  // dragging: a handle resizes, the box moves, anywhere else draws a new box
  let drag = null;
  const at = (e) => { const b = stage.getBoundingClientRect(); return [(e.clientX - b.left) / b.width * W, (e.clientY - b.top) / b.height * H]; };
  stage.addEventListener("pointerdown", (e) => {
    e.preventDefault();
    const [px, py] = at(e);
    const k = e.target.dataset && e.target.dataset.h;
    drag = { k: k || (e.target === box ? "move" : "new"), px, py, r0: r.slice() };
    if (drag.k === "new") drag = { k: "se", px, py, r0: [px, py, 0, 0] };
    stage.setPointerCapture(e.pointerId);
  });
  stage.addEventListener("pointermove", (e) => {
    if (!drag) return;
    const [px, py] = at(e), dx = px - drag.px, dy = py - drag.py;
    let [x0, y0, w, hh] = drag.r0, x1 = x0 + w, y1 = y0 + hh;
    if (drag.k === "move") {
      const nx = Math.max(0, Math.min(W - w, x0 + dx)), ny = Math.max(0, Math.min(H - hh, y0 + dy));
      r = [nx, ny, w, hh];
    } else {
      if (drag.k.includes("w")) x0 += dx;
      if (drag.k.includes("e")) x1 += dx;
      if (drag.k.includes("n")) y0 += dy;
      if (drag.k.includes("s")) y1 += dy;
      x0 = Math.max(0, Math.min(x0, W)); x1 = Math.max(0, Math.min(x1, W)); y0 = Math.max(0, Math.min(y0, H)); y1 = Math.max(0, Math.min(y1, H));
      r = [Math.min(x0, x1), Math.min(y0, y1), Math.max(32, Math.abs(x1 - x0)), Math.max(32, Math.abs(y1 - y0))];
      r[0] = Math.min(r[0], W - r[2]); r[1] = Math.min(r[1], H - r[3]);
    }
    custom = true;
    draw();
  });
  const end = () => { drag = null; };
  stage.addEventListener("pointerup", end);
  stage.addEventListener("pointercancel", end);
  save.addEventListener("click", () => busy(save, async () => {
    await onSave(custom ? r.map(Math.round) : null);
    close();
  }));
  const back = h("div", { class: "modal-back", onclick: (e) => { if (e.target === back) close(); } },
    h("div", { class: "card modal" },
      h("h3", {}, `Face area: ${name}`),
      h("p", { class: "muted small" }, fh
        ? `Inside the box: ${who}'s talking face. Outside: the body loop. ${who} animates the dashed box around it at a fixed size ` +
          "and shows only your box; a smaller box gives a larger, sharper face, and the head moves a little more."
        : "Inside the box: DITTO's talking face. Outside: the body loop. Keep the head inside with a little room for its movement; " +
          "the smaller the box, the more of the picture the body loop moves."),
      h("p", { class: "muted small" }, "Drag the box to move it, its handles to resize it, or draw a new one anywhere on the picture."),
      stage, note,
      h("div", { class: "actions" }, save,
        h("button", { onclick: () => { r = (info.auto || r).map(Number); custom = false; draw(); } }, "Automatic"),
        h("button", { onclick: close }, "Cancel"))));
  document.body.appendChild(back);
  document.addEventListener("keydown", onKey);
  draw();
}

function toast(msg, bad) {
  const t = h("div", { class: "toast" + (bad ? " bad" : "") }, msg);
  document.body.appendChild(t);
  setTimeout(() => t.remove(), bad ? 7000 : 2500);
}

async function api(path, opts = {}) {
  if (opts.json !== undefined) {
    opts.body = JSON.stringify(opts.json);
    opts.headers = { "Content-Type": "application/json" };
    opts.method = opts.method || "POST";
    delete opts.json;
  }
  const r = await fetch(path, opts);
  if (r.status === 401) { location.href = "/login?next=/admin"; throw new Error("login required"); }
  const ct = r.headers.get("content-type") || "";
  const data = ct.includes("json") ? await r.json() : await r.text();
  if (!r.ok) throw new Error((data && data.detail) || (data && data.error) || r.statusText);
  return data;
}

async function busy(btn, fn) {
  const label = btn.textContent;
  btn.disabled = true; btn.textContent = label + "...";
  try { return await fn(); }
  catch (e) { toast(e.message, true); }
  finally { btn.disabled = false; btn.textContent = label; }
}

async function saveSettings(msg = "Saved") {
  S = await api("/api/settings", { json: S });
  toast(msg);
}

function field(label, input, help) {
  return h("div", { class: "field" }, h("label", {}, label), input, help ? h("div", { class: "help" }, help) : null);
}

function text(obj, key, attrs = {}) {
  return h("input", { type: attrs.type || "text", value: obj[key] ?? "", placeholder: attrs.placeholder,
    oninput: (e) => { obj[key] = attrs.type === "number" ? Number(e.target.value) : e.target.value; } });
}

function select(obj, key, options, onchange) {
  const s = h("select", { onchange: (e) => { obj[key] = e.target.value; onchange && onchange(e.target.value); } },
    options.map((o) => {
      const [v, l] = Array.isArray(o) ? o : [o, o];
      return h("option", { value: v, selected: String(obj[key] ?? "") === String(v) }, l);
    }));
  return s;
}

function range(obj, key, min, max, step, fmt = (v) => v, def = min, empty = null) {
  const val = h("span", { class: "rangeval" }, obj[key] == null ? (empty ?? fmt(def)) : fmt(obj[key]));
  const inp = h("input", { type: "range", min, max, step, value: obj[key] ?? def,
    oninput: (e) => { obj[key] = Number(e.target.value); val.textContent = fmt(obj[key]); } });
  return [val, inp];
}

// The body movement style, and below it the slider that style has (redrawn when the style changes).
// wrap(label, control, help) lays out one field.
const AI_LEVELS = { 1: "Calm", 2: "Lively" };
const AI_LEVEL_HELP = "Calm: a 5-second loop, gentle breathing; on some pictures almost still. Lively: 10 seconds, more " +
  "movement, but the AI may invent an action (a hand picks something up); then try New take. Changing it makes the AI movement again.";
const STRENGTH_HELP = "How far the body moves: 0.2 = barely, 1 = natural, 2 = a lot.";
const AI_PROMPTS = [["breathe", "Breathing"], ["gesture", "Hand gesture"]];
const AI_PROMPT_HELP = "What the AI is asked to do. Hand gesture: one hand lifts a little, turns and goes back, as when " +
  "talking; it needs the hands in the picture, below the face area, and Lively (more time). With the arms hanging " +
  "down, use CFG 2: at 1 the AI tends to wave or touch the face.";
const AI_CFG = { 1: "1 (free)", 2: "2", 3: "3 (strict)" };
const AI_CFG_HELP = "How closely the AI follows the motion description, and avoids camera moves, new objects and head " +
  "movement. 1 gives it the most freedom; 2 and 3 run the model twice per step, so they take longer. It lowers the odds " +
  "of unwanted actions but does not rule them out.";
const OWN_HELP = "A video of this avatar made with another AI video generator, from this same picture. Best: it starts " +
  "(and ends) on the picture, the camera and the background stay still, and the head stays in place. Any size or format " +
  "(MP4, MOV, WEBM, GIF...): it is fitted onto the picture (lined up by matching details, so a reframed or bordered video " +
  "still fits), its colours are matched, it plays at 24 frames/s, the first 12 seconds are used, and if it does not end " +
  "where it starts, the ends are crossfaded so it loops. The talking face then covers the head, as with the AI styles.";
const OWN_SPEED_HELP = "How fast the video plays: below 1 slower (0.5 = half as fast, so the loop is twice as long), above 1 " +
  "faster. When slowed down, the frames in between are made by following the movement, so it stays smooth. Changing it " +
  "converts the video again (seconds).";
// obj._ownFile: the video chosen in the file picker (uploaded on Save / Upload); own: the one already uploaded
function bodyFields(obj, styles, wrap, styleHelp, note, own) {
  const extra = h("div");
  const cfg = () => wrap("Prompt strength (CFG)", range(obj, "body_cfg", 1, 3, 1, (v) => AI_CFG[v], 1), AI_CFG_HELP);
  const ownPick = () => {
    const now = own ? `In use: ${own.name}${own.seconds ? ` (${own.seconds} s${own.fit?.seconds ? `; the loop: ${own.fit.seconds} s` : ""})` : ""}. Choose another to replace it.`
      : "No video uploaded yet; until then Simple is used.";
    const fit = own?.fit;
    const fitText = !fit ? "" : !fit.aligned
      ? ` It could not be lined up with the picture (${fit.fit}), so it is placed centred: was it made from this picture?`
      : fit.covered < 0.98 ? ` Lined up with the picture; it covers ${Math.round(fit.covered * 100)}% of it, the picture fills the edges.`
      : " Lined up with the picture.";
    const info = h("div", { class: "help" });
    const show = () => {
      info.textContent = obj._ownFile ? `Chosen: ${obj._ownFile.name}; it is uploaded when you save.` : now + fitText;
      info.style.color = !obj._ownFile && fit && !fit.aligned ? "var(--warn)" : "";
    };
    const inp = h("input", { type: "file", accept: "video/*,.mkv,.gif", onchange: (e) => {
      obj._ownFile = e.target.files[0] || null; obj._ownChosen?.(obj._ownFile); show(); } });
    show();
    return wrap("Video", inp, OWN_HELP, info);
  };
  const drawExtra = () => extra.replaceChildren(...(
    obj.body_style === "own" ? [ownPick(), wrap("Speed", range(obj, "body_speed", 0.5, 2, 0.05, (v) => v.toFixed(2) + "x", 1), OWN_SPEED_HELP)]
      : obj.body_style === "ai" ? [wrap("Motion", select(obj, "body_prompt", AI_PROMPTS), AI_PROMPT_HELP),
                               wrap("Movement", range(obj, "body_level", 1, 2, 1, (v) => AI_LEVELS[v], 1), AI_LEVEL_HELP), cfg()]
      : obj.body_style === "ai_warp" ? [wrap("Movement strength", range(obj, "body_motion", 0.2, 2, 0.1, (v) => v.toFixed(1), 1), STRENGTH_HELP), cfg()]
      : obj.body_style === "simple" ? [wrap("Movement strength", range(obj, "body_motion", 0.2, 2, 0.1, (v) => v.toFixed(1), 1), STRENGTH_HELP)]
      : []));
  drawExtra();
  return [wrap("Body movement", select(obj, "body_style", styles, drawExtra), styleHelp, note), extra];
}

function checkbox(obj, key, label) {
  return h("label", { class: "check" }, h("input", { type: "checkbox", checked: obj[key], onchange: (e) => { obj[key] = e.target.checked; } }), label);
}

function play(url) { new Audio(url).play().catch((e) => toast(e.message, true)); }

async function voicePicker(engine, obj, key) {
  const wrap = h("div", { class: "row" });
  const sel = h("select", { onchange: (e) => { obj[key] = e.target.value; } });
  const custom = h("input", { type: "text", value: obj[key] ?? "", placeholder: "voice id", oninput: (e) => { obj[key] = e.target.value; } });
  const refresh = h("button", { class: "icon", title: "Reload the voice list", onclick: () => load(1) }, "\u21bb");
  wrap.append(sel, refresh);
  async function load(force = 0) {
    sel.innerHTML = ""; sel.append(h("option", {}, "loading voices..."));
    try {
      const vs = await api(`/api/tts/voices?engine=${engine}&refresh=${force}`);
      sel.innerHTML = "";
      if (!vs.length) { wrap.replaceChildren(custom); return; }
      const cur = obj[key] ?? "";
      if (cur && !vs.some((v) => v.id === cur)) sel.append(h("option", { value: cur, selected: true }, cur + " (current)"));
      for (const v of vs) sel.append(h("option", { value: v.id, selected: v.id === cur }, v.name + (v.lang && !v.name.includes(v.lang) ? `  (${v.lang})` : "")));
      if (!cur && vs.length) obj[key] = sel.value;
    } catch (e) {
      wrap.replaceChildren(custom, h("div", { class: "help" }, "Could not list voices: " + e.message));
    }
  }
  load();
  return wrap;
}

const fmtPitch = (v) => (v > 0 ? "+" : v < 0 ? "\u2212" : "") + Math.abs(v).toFixed(1).replace(/\.0$/, "") + " semitones";
const fmtSecs = (s) => (s < 60 ? `${s} s` : `${Math.round(s / 60)} min`);
// a value set outside these choices (e.g. in characters.json) stays selectable
const withCurrent = (opts, v, fmt) => (opts.some(([o]) => String(o) === String(v)) ? opts : [...opts, [v, `After ${fmt(v)}`]]);
const PROACTIVE_DELAYS = [[0, "Never (only answers)"], [20, "After 20 seconds"], [45, "After 45 seconds"], [60, "After 1 minute"],
  [120, "After 2 minutes"], [300, "After 5 minutes"], [600, "After 10 minutes"], [1800, "After 30 minutes"]];

// -------------------------------------------------------------------- tabs

const TABS = {
  async status() {
    const box = h("div");
    S.gpu = S.gpu || {};
    if (S.gpu.save_memory === true) S.gpu.save_memory = "on";
    if (S.gpu.save_memory === false) S.gpu.save_memory = "off";
    const saverNote = h("span", { class: "muted small" });
    setMain(h("h1", {}, "Status"), h("p", { class: "lead" }, "What is running, and its health."),
      h("div", { class: "card" },
        h("h3", {}, "GPU memory saver"),
        h("p", { class: "muted small", style: "margin:2px 0 10px" },
          "Leaves about 2 GB of GPU memory for a language model running on this computer (Ollama, LM Studio): " +
          "Kokoro and the avatar's audio analysis use the processor, and OmniVoice unloads after 2 idle minutes. " +
          "The first words come about a second later."),
        h("div", { class: "row wrap" },
          h("div", { style: "min-width:260px" }, select(S.gpu, "save_memory", [["auto", "Automatic (on when the language model runs on this PC)"], ["on", "On"], ["off", "Off"]])),
          h("button", { class: "primary", onclick: (e) => busy(e.target, async () => { await saveSettings("Saved; the avatar renderer restarts"); }) }, "Save"),
          saverNote)),
      box);
    const draw = async () => {
      let s;
      try { s = await api("/api/status"); } catch (e) { return; }
      if (!box.isConnected) return;   // the page changed while waiting
      const pill = (ok, okText, badText, warn) => h("span", { class: "pill " + (ok ? "ok" : warn ? "warn" : "bad") }, ok ? okText : badText);
      const a = s.avatar, o = s.omnivoice, f = s.flashhead, u = s.aura || {}, d = s.ditto || {}, g = s.gpu, m = s.llm || {};
      const omniInstall = o.install;
      // installing and uninstalling the avatar renderers
      const jobLog = (j) => j && j.log.length ? h("div", { class: "logbox", style: "max-height:140px;margin-top:10px" }, j.log.slice(-8).join("\n")) : null;
      const working = (j) => j && j.state === "running" ? h("p", {}, pill(false, "", j.kind === "uninstall" ? "removing..." : "installing...", true)) : null;
      const inUse = (x) => x.in_use ? h("span", { class: "pill ok", title: "To uninstall it, choose another renderer in Avatars first." }, "in use")
        : h("span", { class: "muted" }, "installed, not in use");
      const uninstallBtn = (name, what, size) => h("button", { class: "danger", title: `Deletes its model files, packages and GPU caches (about ${size}) to free disk space. You can install it again from this page.`,
        onclick: (e) => { if (confirm(`Uninstall ${what}? This deletes its files (about ${size}). You can install it again later from this page.`))
          busy(e.target, async () => { await api(`/api/engines/${name}/uninstall`, { method: "POST" }); toast(`Removing ${what}...`); draw(); }); } }, `Uninstall ${what}`);
      const installBtn = (name, what, j) => h("button", { class: "primary", onclick: (e) => busy(e.target, () => api(`/api/engines/${name}/install`, { method: "POST" })) },
        j && j.state === "failed" && j.kind !== "uninstall" ? "Retry install" : `Install ${what}`);
      saverNote.textContent = s.saver.on ? "Currently on." : "Currently off.";
      const llmCard = h("div", { class: "card" }, h("h3", {}, "Language model"),
        h("div", { class: "stat" }, h("span", { class: "muted" }, "Model"), h("span", {}, m.model || "first available")),
        m.kind === "ollama"
          ? [h("div", { class: "stat" }, h("span", { class: "muted" }, "State"),
               m.error ? pill(false, "", "Ollama not reachable") : m.loaded ? pill(true, "loaded") : h("span", { class: "muted" }, "loads when used")),
             m.loaded ? h("div", { class: "stat" }, h("span", { class: "muted" }, "On the graphics card"),
               pill(m.gpu_pct >= 100, `${m.gpu_pct}% of ${m.size_gb} GB`, `${m.gpu_pct}% of ${m.size_gb} GB`, true)) : null,
             m.loaded ? h("div", { class: "stat" }, h("span", { class: "muted" }, "Context"), h("span", {}, `${m.context} tokens`)) : null,
             m.loaded && m.gpu_pct < 100 ? h("p", { class: "small", style: "color:var(--warn)" },
               "Part of the model runs on the processor, which makes replies several times slower. Turn on the GPU memory saver above, " +
               "lower the context size on the Language model page, choose a smaller model, or click Reload.") : null,
             h("div", { class: "actions" },
               h("button", { onclick: (e) => busy(e.target, async () => { const r = await api("/api/llm/reload", { method: "POST" }); toast(r && r.loaded ? `Loaded: ${r.gpu_pct}% on the graphics card` : "Reloaded"); draw(); }) }, m.loaded ? "Reload model" : "Load model"),
               m.loaded ? h("button", { title: "Frees its memory now. It loads again by itself on the next message.",
                 onclick: (e) => busy(e.target, async () => { const r = await api("/api/llm/unload", { method: "POST" }); toast(r && r.loaded ? "Ollama still lists the model as loaded" : "Unloaded; it loads again on your next message", r && r.loaded); draw(); }) }, "Unload model") : null)]
          : h("div", { class: "stat" }, h("span", { class: "muted" }, "Server"), h("span", {}, m.kind === "openai" ? "OpenAI-compatible" : "-")));
      box.replaceChildren(
        h("div", { class: "grid" },
          llmCard,
          h("div", { class: "card" }, h("h3", {}, "Graphics card"),
            g ? [h("div", { class: "stat" }, h("span", {}, g.name)),
                 h("div", { class: "stat" }, h("span", { class: "muted" }, "Memory"), h("span", {}, `${(g.used_mb / 1024).toFixed(1)} / ${(g.total_mb / 1024).toFixed(1)} GB`)),
                 h("div", { class: "meter" }, h("div", { style: `width:${(100 * g.used_mb / g.total_mb).toFixed(0)}%` })),
                 h("div", { class: "stat" }, h("span", { class: "muted" }, "Load"), h("span", {}, g.util + "%")),
                 h("div", { class: "stat" }, h("span", { class: "muted" }, "Driver"), h("span", {}, g.driver))]
              : h("p", { class: "muted" }, "nvidia-smi not found.")),
          h("div", { class: "card" }, h("h3", {}, `Avatar renderer (${a.label || "DITTO"})`),
            h("div", { class: "stat" }, h("span", { class: "muted" }, "State"),
              a.ready ? pill(true, "ready") : a.error ? pill(false, "", "error") : a.running ? pill(false, "", "loading", true)
                : a.unloaded ? h("span", { class: "muted" }, "unloaded (loads with the next reply)") : pill(false, "", "stopped", true)),
            h("div", { class: "stat" }, h("span", { class: "muted" }, a.engine === "ditto" ? "Decoder" : "Model"), h("span", {}, a.decoder || "-")),
            h("div", { class: "stat" }, h("span", { class: "muted" }, "Speed"), h("span", {}, a.fps ? `${a.fps.toFixed(1)} frames/s (real time = ${a.realtime_fps || 25})` + (a.engine === "ditto" && ((S.avatar.half_rate === "auto" && a.fps < 22) || S.avatar.half_rate === "on") ? " \u00b7 half frame rate on" : "") : "-")),
            a.wanted && a.wanted !== a.engine ? h("p", { class: "small", style: "color:var(--warn)" }, `${a.engines[a.wanted].label} is chosen in Avatars but not installed, so ${a.label} is used. Install it below.`) : null,
            a.error ? h("p", { class: "small", style: "color:var(--bad)" }, a.error) : null,
            h("div", { class: "actions" },
              a.running ? h("button", { title: "Frees its GPU memory now. It loads again by itself with the next reply (that reply waits for it).",
                onclick: (e) => busy(e.target, async () => { await api("/api/avatar/unload", { method: "POST" }); toast("Avatar renderer unloaded"); draw(); }) }, "Unload (free GPU memory)")
                : h("button", { onclick: (e) => busy(e.target, async () => { await api("/api/avatar/load", { method: "POST" }); draw(); }) }, "Load now"),
              a.running ? h("button", { onclick: (e) => busy(e.target, () => api(`/api/engines/${a.engine || "ditto"}/restart`, { method: "POST" })) }, "Restart") : null,
              h("a", { href: "#avatars", class: "small", style: "align-self:center" }, "Change renderer"))),
          h("div", { class: "card" }, h("h3", {}, "Speech recognition"),
            h("div", { class: "stat" }, h("span", { class: "muted" }, "Engine"), h("span", {}, s.stt.engine)),
            h("div", { class: "stat" }, h("span", { class: "muted" }, "Model"), s.stt.engine === "whisper" ? (s.stt.loaded ? pill(true, s.stt.model) : pill(false, "", "loading", true)) : h("span", {}, "remote"))),
          h("div", { class: "card" }, h("h3", {}, "OmniVoice (voice cloning)"),
            o.installed
              ? [h("div", { class: "stat" }, h("span", { class: "muted" }, "State"), o.ready ? pill(true, "loaded") : o.running ? pill(false, "", "loading", true) : h("span", { class: "muted" }, "starts when used")),
                 o.error ? h("p", { class: "small", style: "color:var(--bad)" }, o.error) : null,
                 h("div", { class: "actions" },
                   o.running ? h("button", { onclick: (e) => busy(e.target, () => api("/api/engines/omnivoice/stop", { method: "POST" })) }, "Unload (free GPU memory)")
                     : h("button", { onclick: (e) => busy(e.target, () => api("/api/engines/omnivoice/restart", { method: "POST" })) }, "Load now"))]
              : [h("p", { class: "muted small" }, "Optional. Clone a voice from a short recording, or design one from a description. Downloads about 6 GB. The model is for non-commercial use only (CC BY-NC 4.0)."),
                 omniInstall && omniInstall.state === "running" ? h("p", {}, pill(false, "", "installing...", true)) :
                   h("div", { class: "actions" }, h("button", { class: "primary", onclick: (e) => busy(e.target, () => api("/api/engines/omnivoice/install", { method: "POST" })) },
                     omniInstall && omniInstall.state === "failed" ? "Retry install" : "Install OmniVoice"))],
            omniInstall && omniInstall.log.length ? h("div", { class: "logbox", style: "max-height:140px;margin-top:10px" }, omniInstall.log.slice(-8).join("\n")) : null),
          h("div", { class: "card" }, h("h3", {}, "DITTO (avatar renderer)"),
            d.installed
              ? [h("div", { class: "stat" }, h("span", { class: "muted" }, "State"), inUse(d)),
                 h("p", { class: "muted small" }, "The standard renderer: sharp, keeps the whole picture, little GPU memory."),
                 working(d.install) || (d.block ? null : h("div", { class: "actions" }, uninstallBtn("ditto", "DITTO", "3 GB")))]
              : [h("p", { class: "muted small" }, "Not installed. The standard renderer: sharp, keeps the whole picture, using little GPU memory. " +
                   "Downloads about 3 GB; its first start builds an engine optimized for your GPU (a few minutes)."),
                 working(d.install) || h("div", { class: "actions" }, installBtn("ditto", "DITTO", d.install))],
            jobLog(d.install)),
          h("div", { class: "card" }, h("h3", {}, "FlashHead (alternative avatar renderer)"),
            f.installed
              ? [h("div", { class: "stat" }, h("span", { class: "muted" }, "State"), inUse(f)),
                 h("p", { class: "muted small" }, "Switch renderers in ", h("a", { href: "#avatars" }, "Avatars"), "."),
                 working(f.install) || (f.block ? null : h("div", { class: "actions" }, uninstallBtn("flashhead", "FlashHead", "5 GB")))]
              : [h("p", { class: "muted small" }, "Optional. A livelier face than DITTO (more mouth shapes, natural blinks), a little softer, using about 6 GB of GPU memory. " +
                   "Real time needs a fast card (RTX 4070 or better); slower cards still work, the face just starts a little later. Downloads about 8 GB."),
                 working(f.install) || h("div", { class: "actions" }, installBtn("flashhead", "FlashHead", f.install))],
            jobLog(f.install)),
          h("div", { class: "card" }, h("h3", {}, "AURA (alternative avatar renderer)"),
            u.installed
              ? [h("div", { class: "stat" }, h("span", { class: "muted" }, "State"), inUse(u)),
                 h("div", { class: "stat" }, h("span", { class: "muted" }, "Models"), h("span", {}, "AURA-1.3B" + (u.has_5b ? ", AURA-5B" : ""))),
                 u.has_5b ? null : working(u.install_5b) || (() => {
                   const about = "Optional: AURA-5B, sharper (up to 960 px) at 25 frames/s. It needs about 18 GB of GPU memory (an RTX 4090), roughly 12 GB with the 8-bit options and the light decoder (an estimate), " +
                     "and renders well below real time, so replies start later. Downloads about 27 GB once (kept as 16 GB). Non-commercial license (Snap Inc.).";
                   return h("div", { class: "actions" }, h("button", { title: about, onclick: (e) => busy(e.target, () => api("/api/engines/aura5b/install", { method: "POST" })) },
                     u.install_5b && u.install_5b.state === "failed" && u.install_5b.kind !== "uninstall" ? "Retry the AURA-5B download" : "Download AURA-5B"),
                     h("span", { class: "tip", "aria-label": about, title: about }, "i"));
                 })(),
                 h("p", { class: "muted small" }, "Switch renderers and AURA models in ", h("a", { href: "#avatars" }, "Avatars"), "."),
                 working(u.install) || (u.has_5b && working(u.install_5b)) || h("div", { class: "actions" },
                   u.block ? null : uninstallBtn("aura", "AURA", u.has_5b ? "20 GB, with AURA-5B" : "4 GB"),
                   u.has_5b && !u.block_5b ? uninstallBtn("aura5b", "AURA-5B", "16 GB") : null)]
              : [h("p", { class: "muted small" }, "Optional. Kyutai's AURA animates the head and face with natural motion, and often does better than DITTO and FlashHead " +
                   "with drawn and anime characters. AURA-1.3B makes a 576 px face at 16 frames/s using about 8 GB of GPU memory; real time needs a fast card " +
                   "(RTX 4080 or better), slower cards still work, the face just starts later. Downloads about 10 GB. Non-commercial use only (CC BY-NC 4.0)."),
                 working(u.install) || h("div", { class: "actions" }, installBtn("aura", "AURA", u.install))],
            jobLog(u.install), jobLog(u.install_5b)),
          h("div", { class: "card" }, h("h3", {}, "AI body movement"),
            s.motion.installed
              ? [h("div", { class: "stat" }, h("span", { class: "muted" }, "State"), pill(true, "installed")),
                 h("p", { class: "muted small" }, "Choose a style per avatar in ", h("a", { href: "#avatars" }, "Avatars"), ". It runs once per avatar, then exits.")]
              : [h("p", { class: "muted small" }, "Optional. An AI video model (LTX-Video 2B) makes each avatar's body breathe and move naturally around the talking face. " +
                   "It runs once per avatar (one to a few minutes, about 9 GB of GPU memory, less if it has to share), not while talking. Downloads about 6 GB. " +
                   "Free to use for people and companies under $10M yearly revenue (LTX-Video Open Weights License)."),
                 s.motion.install && s.motion.install.state === "running" ? h("p", {}, pill(false, "", "installing...", true)) :
                   h("div", { class: "actions" }, h("button", { class: "primary", onclick: (e) => busy(e.target, () => api("/api/engines/motion/install", { method: "POST" })) },
                     s.motion.install && s.motion.install.state === "failed" ? "Retry install" : "Install AI body movement"))],
            s.motion.install && s.motion.install.log.length ? h("div", { class: "logbox", style: "max-height:140px;margin-top:10px" }, s.motion.install.log.slice(-8).join("\n")) : null)),
        h("h2", {}, "Log"),
        h("div", { class: "logbox", id: "logbox" }, s.logs.map((l) => h("div", { class: l.level }, `${l.t}  ${l.msg}`))),
        h("p", { class: "muted small" }, "Full logs are in the data\\logs folder."),
      );
      const lb = document.getElementById("logbox");
      if (lb) lb.scrollTop = lb.scrollHeight;
    };
    await draw();
    timer = setInterval(draw, 3000);
  },

  // ---------------------------------------------------------------------
  async characters() {
    const [chars, avatars] = await Promise.all([api("/api/characters"), api("/api/avatars")]);
    const presets = (S.llm.presets || []).map((p) => p.name);
    const list = h("div");
    setMain(
      h("h1", {}, "Characters"),
      h("p", { class: "lead" }, "A character combines a face, a voice, a personality and a language model. The talk page opens with a menu of them, in this order (change it with the arrows). Private characters are only listed on this computer and after signing in."),
      list,
      h("button", { class: "primary", onclick: () => edit({ id: "", name: "New character", avatar: avatars[0]?.id || "default", tts_engine: "edge_tts", voice: "", llm: "", personality: "" }) }, "+ New character"));

    const move = async (i, by) => {
      const ids = chars.map((x) => x.id);
      [ids[i], ids[i + by]] = [ids[i + by], ids[i]];
      await api("/api/characters/order", { json: { ids } });
      TABS.characters();
    };
    chars.forEach((c, i) => {
      const av = avatars.find((a) => a.id === c.avatar);
      const eng = ENGINES.find((e) => e.name === c.tts_engine);
      list.append(h("div", { class: "card row" },
        h("div", { class: "order" },
          h("button", { class: "icon small", title: "Move up", disabled: i === 0, onclick: () => move(i, -1) }, "\u25b2"),
          h("button", { class: "icon small", title: "Move down", disabled: i === chars.length - 1, onclick: () => move(i, 1) }, "\u25bc")),
        av ? h("img", { src: av.image_url, style: "width:56px;height:56px;border-radius:8px;object-fit:cover" }) : null,
        h("div", { class: "grow" }, h("h3", {}, c.name, c.private ? h("span", { class: "pill", style: "margin-left:8px;font-weight:400", title: "Only listed on this computer and after signing in" }, "private") : null),
          h("div", { class: "muted small" }, [eng ? eng.label : c.tts_engine, c.voice || "default voice",
          c.pitch ? fmtPitch(c.pitch) : null, c.llm || "default model", c.proactive_seconds > 0 ? `speaks up after ${fmtSecs(c.proactive_seconds)}` : null].filter(Boolean).join(" \u00b7 "))),
        h("button", { onclick: () => edit(c) }, "Edit")));
    });

    async function edit(c) {
      c = JSON.parse(JSON.stringify(c));
      const voiceSlot = h("div");
      const drawVoice = async () => {
        voiceSlot.replaceChildren(field("Voice", await voicePicker(c.tts_engine, c, "voice"),
          ENGINES.find((e) => e.name === c.tts_engine)?.available === false ? ENGINES.find((e) => e.name === c.tts_engine).reason : null));
      };
      const avatarSel = h("div", { class: "row wrap" }, avatars.map((a) => {
        const img = h("img", { src: a.image_url, title: a.name, style: `width:64px;height:64px;border-radius:8px;object-fit:cover;cursor:pointer;border:2px solid ${a.id === c.avatar ? "var(--accent)" : "transparent"}`,
          onclick: () => { c.avatar = a.id; avatarSel.querySelectorAll("img").forEach((i) => { i.style.borderColor = "transparent"; }); img.style.borderColor = "var(--accent)"; } });
        return img;
      }));
      const testText = { t: "Hi! I'm " + c.name + ". It's nice to meet you." };
      c.proactive_seconds = Number(c.proactive_seconds) || 0;
      if (c.proactive_max == null) c.proactive_max = 2;
      const maxRow = field("Times in a row", select(c, "proactive_max", [[1, "Once, then wait for you"], [2, "Twice (default)"], [3, "3 times"], [5, "5 times"], [99, "Keep going"]], (v) => { c.proactive_max = Number(v); }),
        "How often it speaks up again while you stay silent. Anything you say, type or click starts over.");
      maxRow.classList.toggle("hidden", !(c.proactive_seconds > 0));
      setMain(
        h("h1", {}, c.id ? `Edit ${c.name}` : "New character"),
        h("div", { class: "card" },
          h("div", { class: "form" },
            field("Name", text(c, "name")),
            field("Language model", select(c, "llm", [["", `Default (${S.llm.active})`], ...presets.map((p) => [p, p])])),
            field("Who can pick it", checkbox(c, "private", "Private"),
              "A private character is only listed on this computer and for signed-in users. Other devices that use the talk page without signing in do not see it."),
            h("div", { class: "field full" }, h("label", {}, "Face"), avatarSel, h("div", { class: "help" }, h("a", { href: "#avatars" }, "Add or manage avatars"))),
            field("Voice engine", select(c, "tts_engine", ENGINES.map((e) => [e.name, e.label + (e.available ? "" : " (needs setup)")]), () => { c.voice = ""; drawVoice(); })),
            voiceSlot,
            field("Speaking speed", range(c, "speed", 0.7, 1.4, 0.05, (v) => v.toFixed(2) + "x", 1.0, "default"), "Leave untouched to use the global speed."),
            field("Pitch", range(c, "pitch", -6, 6, 0.5, fmtPitch, 0, "natural"),
              "Higher or lower than the voice's natural pitch, in semitones. Edge, Azure and MiniMax change it themselves; " +
              "for the other engines the finished audio is shifted (keeps the timing, so lip sync is unaffected)."),
            field("Speak up when you are quiet", select(c, "proactive_seconds", withCurrent(PROACTIVE_DELAYS, c.proactive_seconds, fmtSecs), (v) => { c.proactive_seconds = Number(v); maxRow.classList.toggle("hidden", !(c.proactive_seconds > 0)); }),
              "The character starts talking on its own after this long without a word, key press or click from you " +
              "(only while the talk page is open and visible). With your screen or webcam shared, it can comment on what it sees."),
            maxRow,
            h("div", { class: "field full" }, h("label", {}, "Personality and instructions"),
              h("textarea", { rows: 10, value: c.personality || "", oninput: (e) => { c.personality = e.target.value; } }),
              h("div", { class: "help" }, "{name} is replaced by the character's name. Keep the rule about no markdown/emojis: everything is spoken aloud."))),
          h("div", { class: "actions" },
            h("button", { class: "primary", onclick: async (e) => busy(e.target, async () => { await api("/api/characters", { json: c }); toast("Saved"); TABS.characters(); }) }, "Save"),
            h("button", { onclick: () => TABS.characters() }, "Cancel"),
            h("span", { class: "grow" }),
            h("input", { type: "text", value: testText.t, style: "max-width:300px", oninput: (e) => { testText.t = e.target.value; } }),
            h("button", { onclick: (e) => busy(e.target, async () => { const r = await api("/api/tts/test", { json: { engine: c.tts_engine, voice: c.voice, text: testText.t, speed: c.speed, pitch: c.pitch } }); play(r.url); }) }, "Test voice"),
            c.id ? h("button", { class: "danger", onclick: async () => { if (confirm(`Delete ${c.name}?`)) { await api(`/api/characters/${c.id}`, { method: "DELETE" }); TABS.characters(); } } }, "Delete") : null)));
      drawVoice();
    }
  },

  // ---------------------------------------------------------------------
  async avatars() {
    const list = h("div", { class: "grid" });
    const renderer = h("div", { class: "card" });
    const av = S.avatar;
    av.flashhead = Object.assign({ port: 8903, compile: true, steps: 4, full_frame: true, upscale: false }, av.flashhead || {});
    av.aura = Object.assign({ port: 8904, model: "1.3b", steps: 4, compile: true, full_frame: true, int8: true, kv8: true, light_decoder: false, sage: false, min_steps: 3, int8_math: true, int8_rotate: true }, av.aura || {});
    av.engine = av.engine || "ditto";
    const startEngine = av.engine;
    const boot = await api("/api/bootstrap").catch(() => ({}));
    const fhInstalled = !!boot.avatar?.engines?.flashhead?.installed;
    const auraInstalled = !!boot.avatar?.engines?.aura?.installed;
    const dittoInstalled = boot.avatar?.engines?.ditto ? !!boot.avatar.engines.ditto.installed : true;
    // what renders while the chosen renderer is not installed
    const fallback = dittoInstalled ? "DITTO" : fhInstalled ? "FlashHead" : auraInstalled ? "AURA" : "no renderer";
    const aura5b = !!boot.avatar?.aura?.has_5b;
    const dittoOnly = (msg) => (av.engine === "ditto" ? msg : msg + ". Only used by DITTO.");
    const motionOk = !!boot.avatar?.motion_installed;
    const ni = motionOk ? "" : " (not installed)";
    const STYLES = [["off", "Off"], ["simple", "Simple"], ["ai_warp", "AI over simple" + ni], ["ai", "AI" + ni], ["own", "Your own video"]];
    const styleHelp = "Simple: gentle breathing, made in seconds. AI over simple: the same breathing redrawn by AI, good for drawings too. " +
      "AI: natural movement made by AI from the picture, best for photos; choose how much with Movement. " +
      "Your own video: upload a video made with another AI video generator. " +
      (motionOk ? "AI styles take one to a few minutes per avatar." : "AI styles need the optional install on the Status page; until then they use Simple.");
    const up = { name: "", head_motion: 1.0, body_style: "simple", body_level: 1, body_motion: 1.0, body_prompt: "breathe", body_cfg: 1, body_speed: 1, face_area: null };
    let preview = null;      // the chosen picture's face and automatic area, for the face area editor
    const areaBtn = h("button", { type: "button", title: "Optional: choose the part of the picture the talking face covers, before uploading" });
    const areaLabel = () => { areaBtn.textContent = up.face_area ? "Face area *" : "Face area (optional)"; };
    areaLabel();
    areaBtn.addEventListener("click", () => busy(areaBtn, async () => {
      if (!file.files[0]) throw new Error("choose an image first");
      if (!preview) {
        const fd = new FormData(); fd.append("image", file.files[0]);
        preview = await api("/api/avatars/preview-area", { method: "POST", body: fd });
      }
      areaEditor({ ...preview, area: up.face_area }, up.name || "new avatar", async (area) => {
        up.face_area = area;
        areaLabel();
        toast(area ? "Face area set: it is used when you upload" : "Automatic face area");
      });
    }));
    const file = h("input", { type: "file", accept: "image/png,image/jpeg,image/webp",
      onchange: () => { preview = null; up.face_area = null; areaLabel(); } });
    const upField = (label, control, help) => field(label, control, help);
    setMain(
      h("h1", {}, "Avatars"),
      h("p", { class: "lead" }, "Any portrait photo or drawing with a clearly visible face, looking roughly at the camera. Each avatar gets a short idle loop rendered once."),
      h("div", { class: "card" }, h("h3", {}, "Add an avatar"),
        h("div", { class: "form" }, field("Image", file), field("Name", text(up, "name", { placeholder: "e.g. Ava" })),
          field("Head movement", range(up, "head_motion", 0, 2, 0.1, (v) => v.toFixed(1)), dittoOnly("0 = still, 1 = natural, 2 = lively")),
          ...bodyFields(up, STYLES, upField, styleHelp),
          field("Face area", areaBtn, "Where the talking face goes; outside it, the body movement. Automatic if you skip it; you can also change it later.")),
        h("div", { class: "actions" }, h("button", { class: "primary", onclick: (e) => busy(e.target, async () => {
          if (!file.files[0]) throw new Error("choose an image");
          const fd = new FormData(); fd.append("image", file.files[0]); fd.append("name", up.name); fd.append("head_motion", up.head_motion); fd.append("body_style", up.body_style);
          fd.append("body_level", up.body_level); fd.append("body_motion", up.body_motion);
          fd.append("body_prompt", up.body_prompt); fd.append("body_cfg", up.body_cfg); fd.append("body_speed", up.body_speed);
          if (up.face_area) fd.append("face_area", JSON.stringify(up.face_area));
          const own = up.body_style === "own" ? up._ownFile : null;
          const a = await api("/api/avatars", { method: "POST", body: fd });
          if (own) {
            const vd = new FormData(); vd.append("video", own);
            try { await api(`/api/avatars/${a.id}/body-video`, { method: "POST", body: vd }); }
            catch (err) { toast(`Added, but the video was not taken: ${err.message}. Upload it again on the avatar's card.`); TABS.avatars(); return; }
          }
          toast("Added. The idle loop renders in the background."); TABS.avatars();
        }) }, "Upload"))),
      list,
      h("h2", {}, "Renderer"),
      renderer);
    function drawRenderer() {
      const fh = av.flashhead;
      renderer.replaceChildren(
        h("div", { class: "form" },
          field("Animate the face with", select(av, "engine", [
            ["ditto", "DITTO: sharp, keeps the whole picture, less GPU memory" + (dittoInstalled ? "" : " (not installed)")],
            ["flashhead", "FlashHead Lite: livelier mouth and blinks, softer face" + (fhInstalled ? "" : " (not installed)")],
            ["aura", "AURA: natural head and face motion, also good with drawings" + (auraInstalled ? "" : " (not installed)")]], drawRenderer),
            av.engine === "ditto" && !dittoInstalled
              ? h("span", { style: "color:var(--warn)" }, "DITTO is not installed: ", h("a", { href: "#status" }, "install it on the Status page"), ` (about 3 GB). Until then ${fallback} is used.`)
              : av.engine === "flashhead" && !fhInstalled
              ? h("span", { style: "color:var(--warn)" }, "FlashHead is not installed yet: ", h("a", { href: "#status" }, "install it on the Status page"), ` (about 8 GB). Until then ${fallback} is used.`)
              : av.engine === "aura" && !auraInstalled
              ? h("span", { style: "color:var(--warn)" }, "AURA is not installed yet: ", h("a", { href: "#status" }, "install it on the Status page"), ` (about 10 GB). Until then ${fallback} is used.`)
              : "Only one renderer runs at a time; switching frees the other one's GPU memory. Avatars keep their idle loops: " +
                "use Redo idle on an avatar's card to make it again with the new renderer. Only an avatar without a fitting loop gets one."),
          field("Idle loop length (s)", text(av, "idle_seconds", { type: "number" }))),
        av.engine === "aura"
          ? h("div", { class: "form", style: "margin-top:12px" },
              field("Model", select(av.aura, "model", [
                ["1.3b", "AURA-1.3B: 576 px, 16 frames/s (about 8 GB of GPU memory)"],
                ["5b", "AURA-5B: up to 960 px (720p class), 25 frames/s, much slower" + (aura5b ? "" : " (not downloaded)")]], drawRenderer),
                av.aura.model === "5b" && !aura5b
                  ? h("span", { style: "color:var(--warn)" }, "AURA-5B is not downloaded: ", h("a", { href: "#status" }, "download it on the Status page"), ` (about 27 GB). Until then ${dittoInstalled || fhInstalled ? fallback : "no renderer"} is used.`)
                  : "5B: sharper and smoother, but needs about 18 GB of GPU memory (an RTX 4090 with a small or no local language model) " +
                    "and renders well below real time, so replies start later. Both are for non-commercial use only."),
              field("Denoising steps", select(av.aura, "steps", [[4, "4 (best)"], [3, "3 (nearly as crisp, about 1.3x faster)"], [2, "2 (softer, about 1.6x faster)"]], (v) => { av.aura.steps = Number(v); }),
                "The model's work per chunk of video. 3 steps skip one of the middle steps and keep the last one, which sharpens the details; 2 steps halve the work but look softer."),
              field("When a clip would be late", select(av.aura, "min_steps", [[3, "Use 3 steps where needed"], [2, "Use 3 or 2 steps where needed"], [4, "Keep the steps (pause instead)"]], (v) => { av.aura.min_steps = Number(v); }),
                "AURA knows how long the clips already queued will play. When the next clip would not be ready in time, it makes the seconds " +
                "that would be late with fewer denoising steps (a little softer) instead of leaving a pause between phrases. " +
                "Never more steps than the setting above."),
              field("8-bit model", select(av.aura, "int8", [["true", "On (half the model's GPU memory)"], ["false", "Off"]], (v) => { av.aura.int8 = v === "true"; }),
                "Keeps the model's large layers as 8-bit numbers: about 1.4 GB less GPU memory for AURA-1.3B and 5 GB less for AURA-5B, " +
                "for example to share the card with a large language model. The video looks nearly the same. The model files stay as they are."),
              field("8-bit memory of past frames", select(av.aura, "kv8", [["true", "On (half its GPU memory)"], ["false", "Off"]], (v) => { av.aura.kv8 = v === "true"; }),
                "AURA remembers the last few chunks of video (its KV cache) to keep the motion smooth. As 8-bit numbers this takes about 1.5 GB less " +
                "GPU memory for AURA-1.3B (2 GB less for AURA-5B), about 6% slower; the video looks nearly the same."),
              field("8-bit math", select(av.aura, "int8_math", [["true", "On (about 1.5x faster)"], ["false", "Off"]], (v) => { av.aura.int8_math = v === "true"; }),
                "With the 8-bit model and Compile on: the model's large multiplications also run in 8 bits, on the GPU's fast integer units. " +
                "The inputs are first rotated (as ConvRot does) to keep it accurate; the face looks the same. Ignored when either is off."),
              field("Rotation (8-bit math)", select(av.aura, "int8_rotate", [["true", "On (more accurate)"], ["false", "Off (about 5% faster)"]], (v) => { av.aura.int8_rotate = v === "true"; }),
                "Before the 8-bit multiplications, the inputs are rotated so a few very large values do not cost the rest their precision. " +
                "Off skips it: about 5% faster, each layer's error rises from about 1.3% to 5-7% (on a whole clip about 2 dB further from full precision; " +
                "no visible difference on the faces tested, but other avatars or AURA-5B may show more). Only used with 8-bit math."),
              field("Attention", select(av.aura, "sage", [["false", "Standard"], ["true", "SageAttention (faster, experimental)"]], (v) => { av.aura.sage = v === "true"; }),
                "Attention is the largest part of AURA's work. SageAttention computes it with 8-bit numbers in fast GPU kernels, " +
                "which is usually much faster on RTX 30 and 40 cards with very little change to the picture."),
              field("Video decoder", select(av.aura, "light_decoder", [["false", "Full (sharpest)"], ["true", "Light (TAEHV: much less GPU memory, faster)"]], (v) => { av.aura.light_decoder = v === "true"; }),
                "The decoder turns the model's output into pictures. The full one needs about 6 GB of working memory at 576 px; " +
                "the light one (TAEHV, a small network trained to imitate it) about 0.7 GB, and it is about 20 times faster; fine lines are a little softer."),
              field("Compile for this GPU", select(av.aura, "compile", [["true", "On (faster)"], ["false", "Off (starts sooner)"]], (v) => { av.aura.compile = v === "true"; }),
                "On: the very first start takes a few extra minutes; later starts reuse the result. Changing a setting here restarts the renderer."),
              field("Picture", select(av.aura, "full_frame", [["true", "The whole picture, like DITTO"], ["false", "Only the animated box"]], (v) => { av.aura.full_frame = v === "true"; }),
                "AURA animates a box around the face; with the whole picture it is blended back into the image, which keeps its size and shape. " +
                "Avatars keep their idle loops when the model changes (Redo idle on a card makes it again). " +
                "Switching to only the animated box renders new ones: a whole-picture loop does not fit it."))
          : av.engine === "ditto"
          ? h("div", { class: "form", style: "margin-top:12px" },
              field("Quality steps", range(av, "sampling_timesteps", 10, 50, 5), "Motion quality. Fewer steps render faster; 50 is best."),
              field("Half frame rate", select(av, "half_rate", [["auto", "Automatic (when the GPU is too slow for real time)"], ["off", "Off (smoothest)"], ["on", "On (about 2x faster)"]])),
              field("Decoder", select(av, "decoder", [["auto", "Automatic (TensorRT if possible)"], ["tensorrt", "TensorRT (fastest)"], ["pytorch", "PyTorch (no build step)"]]), "Changing it restarts the renderer."))
          : h("div", { class: "form", style: "margin-top:12px" },
              field("Denoising steps", select(fh, "steps", [[4, "4 (best)"], [2, "2 (faster, a little rougher)"]], (v) => { fh.steps = Number(v); }),
                "Each step costs about a fifth of the render time."),
              field("Compile for this GPU", select(fh, "compile", [["true", "On (about 25% faster)"], ["false", "Off (starts in seconds)"]], (v) => { fh.compile = v === "true"; }),
                "On: the very first start takes a few extra minutes; later starts reuse the result. Changing either restarts the renderer."),
              field("Picture", select(fh, "full_frame", [["true", "The whole picture, like DITTO"], ["false", "Only the animated square (512x512)"]], (v) => { fh.full_frame = v === "true"; }),
                "FlashHead animates a square around the face; with the whole picture it is blended back into the image, which keeps its size and shape."),
              field("Sharpness", select(fh, "upscale", [["false", "Standard (face animated at 512 px)"], ["true", "AI upscaled to the picture's resolution (sharper, slower)"]], (v) => { fh.upscale = v === "true"; }),
                "Sharpens the face up to 1024 px with Real-ESRGAN. Costs about 60 ms per frame on an RTX 3060 (about half the speed), much less on an RTX 4090. " +
                "Avatars keep their idle loops when this changes (Redo idle on a card makes it again).")),
        h("div", { class: "actions" }, h("button", { class: "primary", onclick: (e) => busy(e.target, async () => {
          const switched = av.engine !== startEngine;
          await saveSettings(switched ? "Saved. Switching the renderer; the avatars keep their idle loops (Redo idle on a card makes one again)." : "Saved");
          TABS.avatars();   // idle loops may render again: show their progress
        }) }, "Save")));
    }
    drawRenderer();

    // the cards are drawn again every few seconds while something renders: an open Settings section stays open
    const openCards = new Set();
    const ownFiles = new Map();    // body videos chosen on a card but not saved yet
    const draw = async () => {
      const items = await api("/api/avatars");
      const move = async (i, by) => {
        const ids = items.map((x) => x.id);
        [ids[i], ids[i + by]] = [ids[i + by], ids[i]];
        await api("/api/avatars/order", { json: { ids } });
        draw();
      };
      list.replaceChildren(...items.map((a, i) => {
        const m = { name: a.name, head_motion: a.head_motion, body_motion: a.body_motion || 1, body_style: a.body_style || "simple", body_level: a.body_level || 1,
          body_prompt: a.body_prompt || "breathe", body_cfg: a.body_cfg || 1, body_speed: a.body_speed || 1,
          _ownFile: ownFiles.get(a.id) || null, _ownChosen: (f) => (f ? ownFiles.set(a.id, f) : ownFiles.delete(a.id)) };
        if (ownFiles.has(a.id)) m.body_style = "own";     // a video chosen but not saved yet (the card was redrawn)
        const isAi = m.body_style.startsWith("ai");
        // on the cards the explanations are tooltips (hover the field or its "i"), so the cards stay compact
        const cardField = (label, control, help, note) => h("div", { class: "field", style: "margin-top:8px", title: help || null },
          h("label", {}, label, help ? h("span", { class: "tip", "aria-label": help }, "i") : null), control, note || null);
        const bodyBusy = a.idle_status === "ready" && (a.body_status === "pending" || a.body_status === "rendering");
        const [pill, pillText] = a.idle_status === "error" ? ["bad", "idle failed"]
          : a.idle_status !== "ready" ? ["warn", "rendering idle..."]
          : bodyBusy ? ["warn", "adding body movement..."]
          : a.body_status === "error" ? ["bad", "body movement failed"] : ["ok", "ready"];
        const settings = h("details", { class: "avatar-settings", open: openCards.has(a.id),
          ontoggle: (e) => { if (e.target.open) openCards.add(a.id); else openCards.delete(a.id); } },
          h("summary", {}, "Settings"),
          h("div", { class: "field", style: "margin-top:8px" }, h("label", {}, "Name"), text(m, "name")),
          cardField("Head movement" + (av.engine === "ditto" ? "" : " (DITTO only)"), range(m, "head_motion", 0, 2, 0.1, (v) => v.toFixed(1)),
            "How much the head moves while idle: 0 = still, 1 = natural, 2 = lively. Only used by DITTO."),
          ...bodyFields(m, STYLES, cardField, styleHelp,
            (av.engine === "flashhead" && av.flashhead?.full_frame === false) || (av.engine === "aura" && av.aura?.full_frame === false)
              ? h("div", { class: "help" }, "Needs Picture: the whole picture (Renderer below).") : null, a.body_own),
          h("div", { class: "actions" },
            h("button", { onclick: (e) => busy(e.target, async () => {
              if (m.body_style === "own" && m._ownFile) {      // the video first: it switches the style itself
                const vd = new FormData(); vd.append("video", m._ownFile);
                await api(`/api/avatars/${a.id}/body-video`, { method: "POST", body: vd });
                ownFiles.delete(a.id);
              }
              const { _ownFile, _ownChosen, ...settings } = m;
              await api(`/api/avatars/${a.id}`, { method: "PUT", json: settings });
              toast(_ownFile && m.body_style === "own" ? "Saved. The video is being fitted to the picture..." : "Saved"); draw();
              clearInterval(timer); timer = setInterval(async () => { if (!(await draw())) clearInterval(timer); }, 4000);
            }) }, "Save"),
            h("button", { title: a.idle_engine ? `The idle loop was made by ${a.idle_engine}. Make it again with the renderer in use.` : "Make the idle loop again",
              onclick: (e) => busy(e.target, async () => { await api(`/api/avatars/${a.id}/idle`, { method: "POST" }); draw(); }) }, "Redo idle"),
            h("button", { title: "Choose the part of the picture the talking face covers",
              onclick: (e) => busy(e.target, () => editFaceArea(a, () => { clearInterval(timer); draw(); timer = setInterval(async () => { if (!(await draw())) clearInterval(timer); }, 4000); })) },
              a.face_area ? "Face area *" : "Face area"),
            isAi && motionOk ? h("button", { title: "Make the AI body movement again with another random take",
              onclick: (e) => busy(e.target, async () => { await api(`/api/avatars/${a.id}`, { method: "PUT", json: { ...m, new_take: true } }); toast("Making a new take..."); draw(); }) }, "New take") : null,
            h("button", { class: "danger", onclick: async () => { if (confirm(`Delete ${a.name}?`)) { await api(`/api/avatars/${a.id}`, { method: "DELETE" }); draw(); } } }, "Delete")));
        return h("div", { class: "card avatar-card" },
          a.idle_url ? h("video", { src: a.idle_url, muted: true, loop: true, autoplay: true, playsinline: true, poster: a.image_url }) : h("img", { src: a.image_url }),
          h("div", { class: "row", style: "margin-top:10px" },
            h("div", { class: "order across" },
              h("button", { class: "icon small", title: "Move earlier", disabled: i === 0, onclick: () => move(i, -1) }, "\u25c0"),
              h("button", { class: "icon small", title: "Move later", disabled: i === items.length - 1, onclick: () => move(i, 1) }, "\u25b6")),
            h("strong", { class: "grow" }, a.name),
            a.idle_engine && pill === "ok" ? h("span", { class: "pill", title: `This idle loop was made by ${a.idle_engine}; Redo idle (in Settings) makes it with the renderer in use.` }, `idle: ${a.idle_engine}`) : null,
            h("span", { class: "pill " + pill }, pillText)),
          settings);
      }));
      return items.some((a) => (a.idle_status !== "ready" && a.idle_status !== "error") ||
        (a.idle_status === "ready" && (a.body_status === "pending" || a.body_status === "rendering")));
    };
    const pending = await draw();
    if (pending) timer = setInterval(async () => { if (!(await draw())) clearInterval(timer); }, 4000);
  },

  // ---------------------------------------------------------------------
  async tts() {
    ENGINES = await api("/api/tts/engines");
    const g = S.tts;
    const list = h("div", { class: "engine-list" });
    setMain(
      h("h1", {}, "Voice engines"),
      h("p", { class: "lead" }, "Local engines run on this computer; cloud engines need an account and internet. Each character picks its engine and voice."),
      h("div", { class: "card" }, h("div", { class: "form" },
        field("Global speaking speed", range(g, "speed", 0.7, 1.4, 0.05, (v) => v.toFixed(2) + "x")),
        field("Sentence grouping (characters)", text(g, "max_chunk_chars", { type: "number" }), "How much text is voiced and animated in one piece. Larger = fewer seams, slower start.")),
        h("div", { class: "actions" }, h("button", { class: "primary", onclick: (e) => busy(e.target, () => saveSettings()) }, "Save"))),
      list);

    for (const e of ENGINES) {
      const cfg = S.tts.engines[e.name] = S.tts.engines[e.name] || {};
      const body = h("div", { class: "hidden" });
      const head = h("div", { class: "engine-head", onclick: () => { body.classList.toggle("hidden"); if (!body.dataset.built) build(); } },
        h("div", { class: "grow" }, h("h3", {}, e.label, " ", h("span", { class: "pill" }, e.kind)), h("div", { class: "muted small" }, e.description)),
        h("span", { class: "pill " + (e.available ? "ok" : "warn") }, e.available ? "ready" : e.reason));
      list.append(h("div", { class: "card" }, head, body));

      async function build() {
        body.dataset.built = "1";
        const form = h("div", { class: "form" });
        for (const f of e.fields) {
          let inp;
          if (f.type === "voice") inp = await voicePicker(e.name, cfg, f.key);
          else if (f.type === "select") inp = select(cfg, f.key, f.options);
          else if (f.type === "secret") inp = text(cfg, f.key, { type: "password", placeholder: "not set" });
          else if (f.type === "float" || f.type === "int") inp = f.min != null && f.max != null ? range(cfg, f.key, f.min, f.max, f.step || 1, (v) => v) : text(cfg, f.key, { type: "number" });
          else if (f.type === "text") inp = h("textarea", { rows: 2, value: cfg[f.key] || "", oninput: (ev) => { cfg[f.key] = ev.target.value; } });
          else if (f.type === "bool") inp = checkbox(cfg, f.key, f.label);
          else inp = text(cfg, f.key);
          form.append(field(f.label, inp, f.help));
        }
        const test = { t: "Hello! This is a quick test of this voice." };
        body.append(h("div", { style: "margin-top:12px" }, e.signup_url ? h("a", { href: e.signup_url, target: "_blank", class: "small" }, "Get an API key \u2197") : null),
          form,
          h("div", { class: "actions" },
            h("button", { class: "primary", onclick: (ev) => busy(ev.target, async () => { await saveSettings(); TABS.tts(); }) }, "Save"),
            h("span", { class: "grow" }),
            h("input", { type: "text", value: test.t, style: "max-width:320px", oninput: (ev) => { test.t = ev.target.value; } }),
            h("button", { onclick: (ev) => busy(ev.target, async () => {
              await saveSettings("Saved; testing...");
              const r = await api("/api/tts/test", { json: { engine: e.name, text: test.t } });
              play(r.url);
            }) }, "Save & test")));
      }
    }
  },

  // ---------------------------------------------------------------------
  async voicelab() {
    const st = await api("/api/status");
    const list = h("div");
    const d = { name: "", instruct: "" };
    const cl = { name: "", transcript: "" };
    const file = h("input", { type: "file", accept: "audio/*" });
    let recorded = null;
    const recBtn = h("button", {}, "Record from microphone");
    const recInfo = h("span", { class: "muted small" });
    recBtn.onclick = async () => {
      if (recBtn.rec) { recBtn.rec.stop(); return; }
      if (!navigator.mediaDevices?.getUserMedia) return toast("The microphone needs https or localhost.", true);
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const chunks = [];
      const rec = new MediaRecorder(stream);
      rec.ondataavailable = (ev) => chunks.push(ev.data);
      rec.onstop = () => { stream.getTracks().forEach((t) => t.stop()); recorded = new Blob(chunks, { type: rec.mimeType }); recBtn.rec = null; recBtn.textContent = "Record again"; recInfo.textContent = "Recorded. "; recInfo.append(h("a", { href: "#", onclick: (ev) => { ev.preventDefault(); new Audio(URL.createObjectURL(recorded)).play(); } }, "Listen")); };
      rec.start(); recBtn.rec = rec; recBtn.textContent = "Stop recording"; recInfo.textContent = "Recording: read a few natural sentences (5-15 s)...";
    };
    const presets = ["female, young adult, low pitch, british accent", "male, middle-aged, deep voice, american accent", "female, elderly, warm, soft", "male, young adult, high pitch, energetic", "female, whisper"];

    setMain(
      h("h1", {}, "Voice lab"),
      h("p", { class: "lead" }, "Create your own voices with OmniVoice, then pick them for a character (voice engine: OmniVoice). The OmniVoice model is licensed for non-commercial use only."),
      st.omnivoice.installed ? null : h("div", { class: "card", style: "border-color:#5c4712" }, "OmniVoice is not installed yet. ", h("a", { href: "#status" }, "Install it from the Status page"), " (about 6 GB). You can still create profiles now."),
      h("div", { class: "grid", style: "grid-template-columns:repeat(auto-fill,minmax(380px,1fr))" },
        h("div", { class: "card" }, h("h3", {}, "Clone a voice"),
          h("p", { class: "muted small" }, "5-15 seconds of one person speaking clearly, without music or noise. Only clone voices you have permission to use."),
          field("Name", text(cl, "name", { placeholder: "e.g. My voice" })),
          h("div", { class: "field", style: "margin-top:10px" }, h("label", {}, "Recording"), file, h("div", { class: "row", style: "margin-top:6px" }, recBtn, recInfo)),
          h("div", { style: "margin-top:10px" }, field("What is said in the recording (optional)", h("textarea", { rows: 2, oninput: (ev) => { cl.transcript = ev.target.value; } }), "Left empty, it is transcribed automatically.")),
          h("div", { class: "actions" }, h("button", { class: "primary", onclick: (ev) => busy(ev.target, async () => {
            const blob = file.files[0] || recorded;
            if (!blob) throw new Error("upload or record a sample");
            const fd = new FormData(); fd.append("name", cl.name || "Cloned voice"); fd.append("kind", "clone"); fd.append("transcript", cl.transcript); fd.append("audio_file", blob, file.files[0]?.name || "recording.webm");
            await api("/api/voices", { method: "POST", body: fd }); toast("Voice created"); TABS.voicelab();
          }) }, "Create clone"))),
        h("div", { class: "card" }, h("h3", {}, "Design a voice"),
          h("p", { class: "muted small" }, "Describe it with comma-separated attributes: gender, age, pitch, accent, style."),
          field("Name", text(d, "name", { placeholder: "e.g. Narrator" })),
          h("div", { style: "margin-top:10px" }, field("Description", (() => { const t = h("input", { type: "text", placeholder: presets[0], oninput: (ev) => { d.instruct = ev.target.value; } }); d._inp = t; return t; })())),
          h("div", { class: "row wrap", style: "margin-top:6px" }, presets.map((p) => h("a", { href: "#", class: "small pill", onclick: (ev) => { ev.preventDefault(); d.instruct = p; d._inp.value = p; } }, p))),
          h("div", { class: "actions" }, h("button", { class: "primary", onclick: (ev) => busy(ev.target, async () => {
            const fd = new FormData(); fd.append("name", d.name || "Designed voice"); fd.append("kind", "design"); fd.append("instruct", d.instruct);
            await api("/api/voices", { method: "POST", body: fd }); toast("Voice created"); TABS.voicelab();
          }) }, "Create design")))),
      h("h2", {}, "Your voices"),
      list);

    const vs = await api("/api/voices");
    if (!vs.length) list.append(h("p", { class: "muted" }, "None yet."));
    list.append(h("table", { class: "list" }, h("tbody", {}, vs.map((v) => h("tr", {},
      h("td", {}, h("strong", {}, v.name), h("div", { class: "muted small" }, v.kind === "clone" ? `clone \u00b7 "${(v.transcript || "").slice(0, 80)}"` : `design \u00b7 ${v.instruct}`)),
      h("td", { style: "white-space:nowrap;text-align:right" },
        v.kind === "clone" ? h("button", { onclick: () => play(`/api/voices/${v.id}/sample`) }, "Original") : null, " ",
        h("button", { onclick: (ev) => busy(ev.target, async () => { const r = await api("/api/tts/test", { json: { engine: "omnivoice", voice: v.id, text: "Hello! This is how my new voice sounds. Do you like it?" } }); play(r.url); }) }, "Test"), " ",
        h("button", { class: "danger", onclick: async () => { if (confirm(`Delete ${v.name}?`)) { await api(`/api/voices/${v.id}`, { method: "DELETE" }); TABS.voicelab(); } } }, "Delete")))))));
  },

  // ---------------------------------------------------------------------
  async llm() {
    const L = S.llm;
    const V = S.vision = S.vision || { max_side: 1280, history_turns: 2 };
    const list = h("div");
    setMain(
      h("h1", {}, "Language model"),
      h("p", { class: "lead" }, "Any OpenAI-compatible server: LM Studio or Ollama on this computer, or a cloud service (OpenAI, OpenRouter, Groq...)."),
      h("div", { class: "card" }, h("div", { class: "form" },
        field("Default model", select(L, "active", L.presets.map((p) => p.name))),
        field("Remembered turns", text(L, "history_turns", { type: "number" }), "How many previous exchanges the model sees."),
        h("div", { class: "field" }, h("label", {}, "Tools"), checkbox(L, "tools", "Web search, weather, web pages, memory"), h("div", { class: "help" }, "Turned off automatically if the model does not support tools.")),
        h("div", { class: "field" }, h("label", {}, "Links"), checkbox(L, "open_links", "Open web pages in a new browser tab when I ask"),
          h("div", { class: "help" }, "Search results always show as links in the conversation. With this on, the assistant can also open a page for you (on this computer: in your default browser).")),
        h("div", { class: "field" }, h("label", {}, ""), checkbox(L, "open_links_auto", "Open the page I ask for even if the model will not"),
          h("div", { class: "help" }, "Some models insist they cannot open links. With this on, the app works out which link you mean (\u201copen the second one\u201d, \u201copen it\u201d) and opens it itself. Turn it off to leave it to the model.")),
        field("Shared pictures: size", select(V, "max_side", [[768, "768 px (fewest tokens)"], [1024, "1024 px"], [1280, "1280 px (default)"], [1600, "1600 px"], [2048, "2048 px (small text)"]]), "Screen captures, webcam frames and dropped pictures are scaled down to this. Needs a vision model."),
        field("Shared pictures: remembered turns", text(V, "history_turns", { type: "number" }), "How many earlier messages' pictures the model still sees (each costs memory and time).")),
        h("div", { class: "actions" }, h("button", { class: "primary", onclick: (e) => busy(e.target, () => saveSettings()) }, "Save"))),
      list,
      h("button", { onclick: () => { L.presets.push({ name: "New model", base_url: "http://localhost:1234/v1", api_key: "", model: "", temperature: 0.7, max_tokens: 1024, think: "off", context: 8192, keep_alive: "30m" }); TABS.llm(); } }, "+ Add a model"));

    L.presets.forEach((p, i) => {
      // fill in the defaults for models saved by an older version
      if (p.think === false || p.think == null) p.think = "off";
      if (p.think === true) p.think = "on";
      if (p.context == null) p.context = 8192;
      if (p.keep_alive == null) p.keep_alive = "30m";
      if (p.api == null) p.api = "auto";
      const models = h("datalist", { id: "models" + i });
      const modelInp = h("input", { type: "text", list: "models" + i, value: p.model || "", placeholder: "empty = first loaded model", oninput: (e) => { p.model = e.target.value; } });
      list.append(h("div", { class: "card" },
        h("div", { class: "form" },
          field("Name", text(p, "name")),
          field("Base URL", text(p, "base_url"), "LM Studio: http://localhost:1234/v1 \u00b7 Ollama: http://localhost:11434/v1 (vidcomp then uses Ollama's own API)"),
          field("API key", text(p, "api_key", { type: "password", placeholder: "not needed for local servers" })),
          field("Model", h("div", { class: "row" }, modelInp, models, h("button", { onclick: (e) => busy(e.target, async () => {
            const ms = await api("/api/llm/models", { json: p });
            models.replaceChildren(...ms.map((m) => h("option", { value: m })));
            toast(`${ms.length} models found; click the model box to choose`);
            modelInp.focus();
          }) }, "List"))),
          field("Creativity (temperature)", range(p, "temperature", 0, 1.5, 0.05, (v) => v.toFixed(2))),
          field("Max reply length (tokens)", text(p, "max_tokens", { type: "number" }), "With thinking on, at least 4096 are used."),
          field("Thinking", select(p, "think", [["off", "Off: fast replies (recommended)"], ["on", "On: reasons first (slow)"], ["auto", "The model's default"]]),
            "Thinking models (Gemma 4, Qwen 3, DeepSeek R1...) can think for a long time before saying anything."),
          field("Server type", select(p, "api", [["auto", "Detect automatically"], ["ollama", "Ollama"], ["openai", "OpenAI-compatible"]])),
          field("Context size (Ollama)", select(p, "context", [[2048, "2k tokens"], [4096, "4k tokens"], [8192, "8k tokens (recommended)"], [16384, "16k tokens"], [32768, "32k tokens"], [0, "Ollama's default"]]),
            "How much of the conversation the model can see. Bigger needs more GPU memory: Ollama's default can be 32k."),
          field("Keep loaded (Ollama)", select(p, "keep_alive", [["5m", "5 minutes"], ["30m", "30 minutes"], ["2h", "2 hours"], ["-1", "Always"], ["0", "Unload after each reply"]]),
            "How long the model stays in memory after a reply; loading a large model takes a while.")),
        h("div", { class: "actions" },
          h("button", { class: "primary", onclick: (e) => busy(e.target, () => saveSettings()) }, "Save"),
          h("button", { onclick: (e) => busy(e.target, async () => { await saveSettings("Saved; testing..."); const r = await api("/api/llm/test", { json: { name: p.name } }); toast("Reply: " + r.reply); }) }, "Save & test"),
          h("span", { class: "grow" }),
          L.presets.length > 1 ? h("button", { class: "danger", onclick: async () => { if (!confirm(`Remove ${p.name}?`)) return; L.presets.splice(i, 1); if (L.active === p.name) L.active = L.presets[0].name; await saveSettings("Removed"); TABS.llm(); } }, "Remove") : null)));
    });
  },

  // ---------------------------------------------------------------------
  async stt() {
    const T = S.stt;
    T.whisper = T.whisper || {}; T.openai = T.openai || {};
    const body = h("div");
    const draw = () => body.replaceChildren(T.engine === "openai"
      ? h("div", { class: "form" },
          field("Base URL", text(T.openai, "base_url"), "OpenAI: https://api.openai.com/v1 \u00b7 Groq: https://api.groq.com/openai/v1"),
          field("API key", text(T.openai, "api_key", { type: "password", placeholder: "not set" })),
          field("Model", text(T.openai, "model"), "whisper-1, gpt-4o-mini-transcribe, whisper-large-v3-turbo (Groq)..."))
      : h("div", { class: "form" },
          field("Model", select(T.whisper, "model", [["large-v3-turbo", "large-v3-turbo (best balance)"], ["large-v3", "large-v3 (most accurate)"], ["distil-large-v3", "distil-large-v3 (English, fast)"], ["medium", "medium"], ["small", "small (fast, less accurate)"], ["base", "base"], ["tiny", "tiny"]]), "Other models download automatically the first time."),
          field("Run on", select(T.whisper, "device", [["cuda", "Graphics card"], ["cpu", "Processor (slower)"]])),
          field("Precision", select(T.whisper, "compute_type", [["int8_float16", "int8_float16 (less memory)"], ["float16", "float16"], ["int8", "int8 (CPU)"]]))));
    setMain(
      h("h1", {}, "Speech recognition"),
      h("p", { class: "lead" }, "Turns what you say into text. Whisper runs on this computer; a cloud service saves GPU memory."),
      h("div", { class: "card" },
        h("div", { class: "form" },
          field("Engine", select(T, "engine", [["whisper", "Whisper (local)"], ["openai", "OpenAI-compatible service"]], draw)),
          field("Language", text(T, "language", { placeholder: "automatic" }), "A code like en, es, de; empty detects it automatically.")),
        h("div", { style: "margin-top:14px" }, body),
        h("div", { class: "actions" }, h("button", { class: "primary", onclick: (e) => busy(e.target, () => saveSettings()) }, "Save"))));
    draw();
  },

  // ---------------------------------------------------------------------
  async memory() {
    const chars = await api("/api/characters");
    const M = S.memory;
    const sel = { c: chars[0]?.id };
    const box = h("div");
    // Double-click a memory to edit it: Enter or clicking elsewhere saves, Esc cancels.
    const edit = (td, n, i) => {
      if (td.querySelector("textarea")) return;
      let done = false;
      const ta = h("textarea", { class: "mem-edit", rows: 2, "aria-label": "Edit memory" });
      ta.value = n.text;
      const finish = async (save) => {
        if (done) return;
        done = true;
        const t = ta.value.trim();
        if (save && t && t !== n.text) await api(`/api/memory/${sel.c}/${i}`, { method: "PUT", json: { text: t } });
        draw();
      };
      ta.onkeydown = (e) => {
        if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); finish(true); }
        else if (e.key === "Escape") { e.preventDefault(); finish(false); }
      };
      ta.onblur = () => finish(true);
      td.replaceChildren(ta);
      ta.style.height = Math.max(ta.scrollHeight + 2, 40) + "px";
      ta.focus();
      ta.setSelectionRange(ta.value.length, ta.value.length);
    };
    const draw = async () => {
      const notes = await api(`/api/memory?character=${encodeURIComponent(sel.c)}`);
      const add = { t: "" };
      box.replaceChildren(
        h("table", { class: "list" }, h("tbody", {}, notes.length ? notes.map((n, i) => h("tr", { class: n.off ? "off" : null },
          h("td", { class: "mem-text", title: "Double-click to edit", ondblclick: (e) => edit(e.currentTarget, n, i) }, n.text), h("td", { class: "muted small", style: "white-space:nowrap" }, new Date(n.t * 1000).toLocaleDateString()),
          h("td", { style: "text-align:right; white-space:nowrap" },
            h("label", { class: "switch", title: n.off ? "Off: kept, but the character does not see it. Click to switch it on." : "On: the character sees this memory. Click to switch it off without deleting it." },
              h("input", { type: "checkbox", checked: !n.off, "aria-label": "Use this memory",
                onchange: async (e) => { await api(`/api/memory/${sel.c}/${i}`, { method: "PUT", json: { on: e.target.checked } }); draw(); } }),
              h("span", {})),
            h("button", { class: "danger", onclick: async () => { await api(`/api/memory/${sel.c}/${i}`, { method: "DELETE" }); draw(); } }, "Forget")))) :
          h("tr", {}, h("td", { class: "muted" }, "Nothing remembered yet. Tell the character something about yourself.")))),
        h("div", { class: "actions" }, h("input", { type: "text", placeholder: "Add a memory, e.g. The user's name is Sam", style: "max-width:420px", oninput: (e) => { add.t = e.target.value; } }),
          h("button", { onclick: async () => { if (!add.t.trim()) return; await api(`/api/memory/${sel.c}`, { json: { text: add.t } }); draw(); } }, "Add"),
          h("span", { class: "grow" }),
          h("button", { class: "danger", onclick: async () => { if (confirm("Forget everything for this character?")) { await api(`/api/memory/${sel.c}/clear`, { method: "POST" }); draw(); } } }, "Forget all"),
          h("button", { class: "danger", onclick: async () => { if (confirm("Delete the conversation history for this character?")) { const fd = new FormData(); fd.append("character", sel.c); await api("/api/history/clear", { method: "POST", body: fd }); toast("History cleared"); } } }, "Clear conversation")));
    };
    setMain(
      h("h1", {}, "Memory"),
      h("p", { class: "lead" }, "Facts each character keeps between conversations. The character saves them itself when you share something worth remembering. " +
        "Switch a memory off to keep it without the character seeing it; double-click one to edit it."),
      h("div", { class: "card" }, h("div", { class: "form" },
        h("div", { class: "field" }, h("label", {}, "Long-term memory"), checkbox(M, "enabled", "Enabled")),
        field("Maximum notes per character", text(M, "max_notes", { type: "number" }))),
        h("div", { class: "actions" }, h("button", { class: "primary", onclick: (e) => busy(e.target, () => saveSettings()) }, "Save"))),
      h("div", { class: "card" }, field("Character", select(sel, "c", chars.map((c) => [c.id, c.name]), draw)), h("div", { style: "margin-top:12px" }, box)));
    draw();
  },

  // ---------------------------------------------------------------------
  async appearance() {
    const U = S.ui = S.ui || {};
    U.theme = U.theme || "dark";
    U.accent = U.accent || "";
    const THEMES = [
      ["dark", "Dark", "The default"], ["light", "Light", "Bright and clean"], ["midnight", "Midnight", "Navy and violet"],
      ["forest", "Forest", "Deep green"], ["rose", "Rose", "Plum and pink"], ["sand", "Sand", "Warm and light"],
      ["system", "Match Windows", "Light or dark, as Windows is set"],
    ];
    const save = async (msg) => {
      window.vcTheme.apply(U, true);
      try { await saveSettings(msg); } catch (e) { toast(e.message, true); }
    };
    const cards = h("div", { class: "themes" });
    const drawCards = () => cards.replaceChildren(...THEMES.map(([id, name, sub]) => h("button", {
      class: "theme-card" + (id === "system" ? " system" : "") + (U.theme === id ? " on" : ""),
      "data-theme": id === "system" ? null : id,
      onclick: () => { U.theme = id; drawCards(); save(`Theme: ${name}`); },
    }, h("div", { class: "sw" }, h("span", { style: "background:var(--panel)" }), h("span", { style: "background:var(--panel-2)" }), h("span", { style: "background:var(--accent-2)" })),
    h("div", { class: "name" }, name), h("div", { class: "sub" }, sub))));
    drawCards();

    const picker = h("input", { type: "color", value: U.accent || getComputedStyle(document.documentElement).getPropertyValue("--accent-2").trim() || "#5b7dff",
      oninput: (e) => { U.accent = e.target.value; window.vcTheme.apply(U); },
      onchange: () => save("Accent color saved") });
    const swatches = ["#5b7dff", "#8b5cf6", "#d9497f", "#e5484d", "#f08c00", "#2a9d66", "#0ea5a4", "#3b82f6"];
    setMain(
      h("h1", {}, "Appearance"),
      h("p", { class: "lead" }, "Colors of the talk page and these settings, on every device that opens vidcomp."),
      h("div", { class: "card" }, h("h3", {}, "Theme"), h("p", { class: "muted small", style: "margin:2px 0 12px" }, "Changes apply right away."), cards),
      h("div", { class: "card" }, h("h3", {}, "Accent color"),
        h("p", { class: "muted small", style: "margin:2px 0 12px" }, "Buttons, your messages and the microphone. Leave it on the theme's color, or pick your own."),
        h("div", { class: "row wrap" }, picker,
          swatches.map((c) => h("button", { class: "icon", title: c, style: `background:${c};border-color:${c};width:34px;height:34px;padding:0`,
            onclick: () => { U.accent = c; picker.value = c; save("Accent color saved"); } })),
          h("span", { class: "grow" }),
          h("button", { onclick: () => { U.accent = ""; save("Using the theme's accent color"); setTimeout(() => { picker.value = getComputedStyle(document.documentElement).getPropertyValue("--accent-2").trim(); }, 0); } }, "Use the theme's color"))));
  },

  // ---------------------------------------------------------------------
  async security() {
    const A = S.auth, V = S.server;
    const pw = { p: "" };
    setMain(
      h("h1", {}, "Security"),
      h("p", { class: "lead" }, "Other devices on your network (phone, tablet, laptop) can open vidcomp. The settings always ask them to sign in; the talk page too, unless you allow it below. This computer never needs to sign in unless you turn that off."),
      h("div", { class: "card" }, h("div", { class: "form" },
        field("Username", text(A, "username")),
        field("New password", h("input", { type: "password", placeholder: "leave empty to keep the current one", oninput: (e) => { pw.p = e.target.value; } })),
        h("div", { class: "field" }, h("label", {}, "This computer"), checkbox(A, "trust_localhost", "No sign-in needed on this computer")),
        h("div", { class: "field" }, h("label", {}, "Other devices"), checkbox(A, "guest_talk", "Talk page without signing in (settings still need it)"))),
        h("div", { class: "actions" }, h("button", { class: "primary", onclick: (e) => busy(e.target, async () => {
          if (pw.p) { if (pw.p.length < 6) throw new Error("use at least 6 characters"); A.password = pw.p; }
          await saveSettings();
        }) }, "Save"))),
      h("h2", {}, "Network"),
      h("div", { class: "card" }, h("div", { class: "form" },
        field("Listen on", select(V, "host", [["0.0.0.0", "All networks (other devices can connect)"], ["127.0.0.1", "This computer only"]])),
        field("Port", text(V, "port", { type: "number" })),
        h("div", { class: "field" }, h("label", {}, "Start-up"), checkbox(V, "open_browser", "Open the browser when vidcomp starts"))),
        h("p", { class: "muted small" }, "Network changes apply after restarting vidcomp. Phones and other devices need https for the microphone and camera: start.bat asks whether to start in http or https mode. In https mode they show a certificate warning the first time; to remove it, install the certificate from /ca.crt on the device (see the README)."),
        h("div", { class: "actions" }, h("button", { class: "primary", onclick: (e) => busy(e.target, () => saveSettings()) }, "Save"))));
  },
};

async function route() {
  clearInterval(timer);
  const tab = (location.hash || "#status").slice(1);
  document.querySelectorAll("a.tab").forEach((a) => a.classList.toggle("active", a.getAttribute("href") === "#" + tab));
  try {
    if (!S) { S = await api("/api/settings"); window.vcTheme.apply(S.ui, true); }
    if (!ENGINES.length) ENGINES = await api("/api/tts/engines");
    await (TABS[tab] || TABS.status)();
  } catch (e) {
    setMain(h("h1", {}, "Error"), h("p", {}, e.message));
  }
}

window.addEventListener("hashchange", route);
route();
