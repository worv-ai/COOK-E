
window.EPISODES = (() => {
  const D = window.BOARD, RO = window.BOARD_ROLLOUTS || {}, L = window.BOARD_COPY || {};
  const $ = (s, r = document) => r.querySelector(s);
  const esc = (t) => String(t ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const MODES = ["free-off", "free-on", "aware-off", "aware-on"];
  const modeName = (k) => (L.modeNames || {})[k] || k;

  const dlg = document.createElement("dialog");
  dlg.className = "ep-dlg";
  dlg.setAttribute("aria-labelledby", "ep-title");
  const zoom = document.createElement("dialog");
  zoom.className = "ep-zoom";
  zoom.setAttribute("aria-label", "Enlarged rollout");
  document.body.append(dlg, zoom);

  const card = (t, r, mode, title, k) => r
    ? `<figure class="ep-card"><button type="button" class="ep-vid" data-src="${esc(r.src)}" data-poster="${esc(r.poster)}" data-task="${esc(t.id)}" data-mode="${esc(mode)}" data-k="${k}" data-title="${esc(t.name)}, ${esc(modeName(mode))}, ${esc(title.toLowerCase())}" aria-label="Enlarge: ${esc(t.name)}, ${esc(title)}">
        <video src="${esc(r.src)}" poster="${esc(r.poster)}" muted loop playsinline preload="none"></video><span class="ep-zoomi" aria-hidden="true">⤢</span></button>
        <figcaption><span class="ep-task">${esc(t.name)}</span><b>${esc(title)}</b></figcaption></figure>`
    : `<figure class="ep-card is-none"><div class="ep-vid"></div><figcaption><span class="ep-task">${esc(t.name)}</span><b>Not run in this mode</b></figcaption></figure>`;
  const cards = (id, mode) => D.tasks.map((t) => { const g = RO[id]?.[t.id]?.[mode];
    return `<div class="ep-row"><p class="ep-rowhead">${esc(t.name)}</p><div class="ep-grid ep-five">${g ? g.runs.map((r, k) => card(t, r, mode, `Rollout ${k + 1}`, k + 1)).join("") : card(t, null, mode)}</div></div>`; }).join("");

  const DLG = {};
  const loadDlg = (id) => (DLG[id] ||= fetch(`media/lb/${encodeURIComponent(id)}/dialogue.json?v=20261215a`).then((r) => (r.ok ? r.json() : {})).catch(() => ({})));
  const clock = (s) => { const t = Math.round(s * 4); return `${Math.floor(t / 60)}:${String(t % 60).padStart(2, "0")}`; };
  const chatHtml = (rows) => !rows ? `<p class="ep-chat-off">Loading the dialogue…</p>`
    : !rows.length ? `<p class="ep-chat-off">No messages in this rollout.</p>`
    : `<ol class="ep-log">${rows.map(([t, who, text]) => `<li class="ep-msg is-${who === "robot" ? "robot" : "human"}" data-t="${t}"><span class="ep-who">${who === "robot" ? "Robot" : "Human"}<i>${clock(t)}</i></span><p>${esc(text)}</p></li>`).join("")}</ol>`;
  const sync = (v, box) => {
    const log = box.querySelector(".ep-log");
    if (!log) return;
    let last = null;
    log.querySelectorAll(".ep-msg").forEach((li) => { const said = Number(li.dataset.t) <= v.currentTime + 0.05; li.classList.toggle("is-said", said); li.classList.remove("is-now"); if (said) last = li; });
    if (last) last.classList.add("is-now");
    if (last !== log._last) { log._last = last; box.scrollTo({ top: last ? Math.max(0, last.offsetTop - box.clientHeight * 0.55) : 0, behavior: "smooth" }); }
  };
  let curId = null;

  const RK = window.BOARD_RANK;
  const pc1 = (v) => (v == null ? "–" : `${(Math.abs(v) < 5e-4 ? 0 : v * 100).toFixed(1).replace("-", "−")}%`);
  const fmtP = (v) => (v == null ? "–" : v < 100 ? v.toFixed(2) : v.toFixed(0));
  const zeroC = (cells) => Math.round((cells?.all?.[RK.IDX.C] ?? 0) * 1000) === 0;
  const rankIn = (id, mode) => {
    if (!RK) return "";
    let n = 0;
    for (const r of RK.order({ models: D.models, mode, key: "P", track: "all", hhB: D.refs.hhB, modes: D.modes })) {
      if (r.kind !== "model") continue;
      if (zeroC(r.cells)) { if (r.m.id === id) return ""; continue; }
      n += 1;
      if (r.m.id === id) return String(n);
    }
    return "";
  };
  const statsIn = (m, mode) => {
    const all = m.modes[mode]?.all, val = (k) => (all && RK ? RK.valueOfCell(all, k) : null);
    const H = L.heads || {};
    return [[(H.P || [])[0] || "Collaboration score", fmtP(val("P"))], [(H.S || [])[2] || "Team efficiency", pc1(val("S"))], [(H.C || [])[2] || "Robot contribution", pc1(val("C"))]];
  };
  const paintHead = (m, mode) => {
    const rk = rankIn(m.id, mode), el = $(".ep-rank", dlg);
    if (el) { el.textContent = rk || "–"; el.classList.toggle("is-none", !rk); el.setAttribute("aria-label", rk ? `Rank ${rk} by collaboration score in this mode` : "Not ranked in this mode"); }
    const dl = $(".ep-stats", dlg);
    if (dl) dl.innerHTML = statsIn(m, mode).map(([k, v]) => `<div><dt>${esc(k)}</dt><dd>${esc(v)}</dd></div>`).join("");
  };
  let io = null;
  const stagger = (root) => root.querySelectorAll(".ep-card").forEach((c, i) => c.style.setProperty("--i", Math.min(i, 12)));
  const observe = (root) => root.querySelectorAll("video").forEach((v) => io.observe(v));
  const open = (id, want, info = {}) => {
    const m = D.models.find((x) => x.id === id);
    if (!m) return;
    const avail = MODES.filter((k) => D.tasks.some((t) => RO[id]?.[t.id]?.[k]?.runs?.length));
    let mode = avail.includes(want) ? want : avail[0];
    curId = id;
    dlg.innerHTML = `<div class="ep-in">
      <header class="ep-head">
        <div class="ep-id"><span class="ep-rank" title="Rank by collaboration score in this mode"></span>${info.brand || (window.COOKE_BRAND ? window.COOKE_BRAND(m) : "")}
          <div><h2 id="ep-title">${esc(m.name)}</h2><p class="ep-sub">${esc(m.org.replace(/\s*\u00b7\s*/g, " / "))}, ${esc(m.type)}</p></div></div>
        <dl class="ep-stats"></dl>
        <button type="button" class="ep-close" aria-label="Close">×</button></header>
      ${avail.length ? `<section class="ep-sec ep-roll">
        <p class="ep-note">Five rollouts per task and mode, seen through the robot's head camera in the simulator, at 4×; the scores are the mean of the five. Click a video to enlarge it; with communication on, its dialogue plays beside it.${avail.length < 4 ? " A VLA alone has no message channel, so it runs with communication off only." : ""}</p>
        <div class="ep-ctl"><div class="seg is-sm ep-modes" role="group" aria-label="Mode">${avail.map((k) => `<button type="button" data-v="${k}" aria-pressed="${k === mode}">${esc(modeName(k))}</button>`).join("")}</div></div>
        <div class="ep-body">${cards(id, mode)}</div></section>`
        : `<p class="ep-empty">No rollouts of ${esc(m.name)} yet.</p>`}
    </div>`;
    $(".ep-close", dlg).addEventListener("click", () => dlg.close());
    stagger(dlg);
    paintHead(m, mode);
    io?.disconnect();
    io = new IntersectionObserver((es) => es.forEach((e) => { if (e.isIntersecting) e.target.play().catch(() => {}); else e.target.pause(); }), { root: dlg, threshold: 0.35 });
    observe(dlg);
    const redraw = () => {
      const body = $(".ep-body", dlg);
      body.querySelectorAll("video").forEach((v) => { io.unobserve(v); v.pause(); });
      body.innerHTML = cards(id, mode);
      stagger(body);
      paintHead(m, mode);
      observe(body);
      history.replaceState(null, "", `#model=${encodeURIComponent(id)}&mode=${mode}`);
    };
    const seg = $(".ep-modes", dlg);
    seg?.addEventListener("click", (e) => {
      const b = e.target.closest("button[data-v]");
      if (!b || b.dataset.v === mode) return;
      mode = b.dataset.v;
      seg.querySelectorAll("button").forEach((x) => x.setAttribute("aria-pressed", String(x === b)));
      redraw();
    });
    if (avail.some((k) => /-on$/.test(k))) loadDlg(id);
    if (!dlg.open) dlg.showModal();
    dlg.scrollTop = 0;
    history.replaceState(null, "", `#model=${encodeURIComponent(id)}${mode ? `&mode=${mode}` : ""}`);
  };

  dlg.addEventListener("click", (e) => {
    if (e.target === dlg) { dlg.close(); return; }
    const b = e.target.closest("button.ep-vid");
    if (!b) return;
    const small = b.querySelector("video");
    const on = /-on$/.test(b.dataset.mode || "");
    zoom.classList.toggle("has-chat", on);
    zoom.innerHTML = `<div class="ep-zin"><button type="button" class="ep-close" aria-label="Close">×</button>
      <div class="ep-zmain"><video src="${b.dataset.src}" poster="${b.dataset.poster}" controls autoplay muted loop playsinline></video>${on ? `<div class="ep-chat"><p class="ep-chat-head"><b>Dialogue</b><span></span></p>${chatHtml(null)}</div>` : ""}</div>
      <p class="ep-ztitle">${b.dataset.title}</p></div>`;
    const big = $("video", zoom);
    if (on) {
      const box = $(".ep-chat", zoom), id = curId, task = b.dataset.task, mode = b.dataset.mode, k = b.dataset.k;
      loadDlg(id).then((d) => {
        if (!zoom.open || $(".ep-chat", zoom) !== box) return;
        const rows = d?.[task]?.[mode]?.[k] || [];
        box.innerHTML = `<p class="ep-chat-head"><b>Dialogue</b><span>${rows.length} message${rows.length === 1 ? "" : "s"}</span></p>${chatHtml(rows)}`;
        sync(big, box);
      });
      ["timeupdate", "seeked"].forEach((ev) => big.addEventListener(ev, () => sync(big, box)));
    }
    big.addEventListener("loadedmetadata", () => { if (small && small.currentTime) big.currentTime = small.currentTime; }, { once: true });
    $(".ep-close", zoom).addEventListener("click", () => zoom.close());
    zoom.showModal();
  });
  zoom.addEventListener("click", (e) => { if (e.target === zoom) zoom.close(); });
  zoom.addEventListener("close", () => { $("video", zoom)?.pause(); zoom.innerHTML = ""; });
  dlg.addEventListener("close", () => {
    io?.disconnect();
    dlg.querySelectorAll("video").forEach((v) => v.pause());
    if (/^#model=/.test(location.hash)) history.replaceState(null, "", location.pathname + location.search);
  });
  const fromHash = () => { const m = /^#model=([^&]+)(?:&mode=([\w-]+))?$/.exec(location.hash); if (m) open(decodeURIComponent(m[1]), m[2]); };
  window.addEventListener("hashchange", fromHash);
  setTimeout(fromHash, 0);
  return { open };
})();
