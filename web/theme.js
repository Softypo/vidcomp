// Color theme. Loaded in <head> so the theme applies before the page paints:
// the server's setting (Settings > Appearance) is cached in this browser and
// refreshed whenever a page loads it from the server.
"use strict";

(function () {
  const KEY = "vc_ui";
  const light = window.matchMedia("(prefers-color-scheme: light)");

  function hexRgb(c) {
    const m = /^#?([0-9a-f]{3}|[0-9a-f]{6})$/i.exec(String(c || "").trim());
    if (!m) return null;
    const h = m[1].length === 3 ? m[1].replace(/./g, "$&$&") : m[1];
    return [0, 2, 4].map((i) => parseInt(h.slice(i, i + 2), 16));
  }

  // white or black text, whichever reads better on the accent color
  function onColor(rgb) {
    const [r, g, b] = rgb.map((v) => { v /= 255; return v <= 0.03928 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4; });
    return 0.2126 * r + 0.7152 * g + 0.0722 * b > 0.4 ? "#111" : "#fff";
  }

  function apply(ui, save) {
    ui = ui && typeof ui === "object" ? ui : {};
    const root = document.documentElement;
    const theme = ui.theme === "system" ? (light.matches ? "light" : "dark") : (ui.theme || "dark");
    root.dataset.theme = theme;
    const rgb = hexRgb(ui.accent);
    if (rgb) {
      root.style.setProperty("--accent-2", ui.accent);
      // lighter on dark themes, darker on light ones: mixed toward the text color
      root.style.setProperty("--accent", `color-mix(in srgb, ${ui.accent} 75%, var(--text))`);
      root.style.setProperty("--on-accent", onColor(rgb));
    } else {
      for (const p of ["--accent", "--accent-2", "--on-accent"]) root.style.removeProperty(p);
    }
    api.current = { theme: ui.theme || "dark", accent: rgb ? ui.accent : "" };
    if (save) { try { localStorage.setItem(KEY, JSON.stringify(api.current)); } catch (e) { /* private mode */ } }
  }

  const api = { apply, current: {} };
  window.vcTheme = api;
  let cached = {};
  try { cached = JSON.parse(localStorage.getItem(KEY) || "{}"); } catch (e) { /* ignore */ }
  apply(cached);
  light.addEventListener("change", () => { if (api.current.theme === "system") apply(api.current); });
})();
