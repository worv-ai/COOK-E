
(() => {
  const C = window.CONTENT;
  const D = window.BOARD;
  const L = window.BOARD_COPY;
  const $ = (s, r = document) => r.querySelector(s);
  const $$ = (s, r = document) => [...r.querySelectorAll(s)];
  const num = (v, d = 2) => (v == null ? "–" : v.toFixed(d).replace("-", "−"));
  const pct = (v) => (v == null ? "–" : `${Math.round(v * 100)}%`);
  const sec = (v) => (v == null ? "–" : v < 1 ? v.toFixed(2) : v.toFixed(1));
  const pc1 = (v) => (v == null ? "–" : `${(Math.abs(v) < 5e-4 ? 0 : v * 100).toFixed(1).replace("-", "−")}%`);
  const fmtP = (v) => (v == null ? "–" : v < 100 ? v.toFixed(2) : v.toFixed(0));
  const fmt = (k, v) => (k === "R" ? (v == null ? "–" : `${sec(v)} s`) : k === "P" ? fmtP(v) : pc1(v));
  const R = window.BOARD_RANK;
  const IDX = R.IDX;
  let detailed = false;
  let showBW = false;
  const pool = () => (detailed ? [["partner", ["P"]], ["team", ["D", "S"]], ["human", ["B", "W"]], ["robot", ["C", "R"]]] : [["partner", ["P"]]]);
  const groupFirst = (k) => ["P", "D", "B", "C"].includes(k);
  document.body.dataset.theme = "cream";

  const wordmark = () => `<span class="wm" role="img" aria-label="COOK·E"><svg viewBox="0 0 1400 248" aria-hidden="true">
    <image class="wm-day" href="media/hero_logo.png" width="1400" height="248"/>
    <g class="wm-eye" fill="#fefdfd"><ellipse cx="560.84" cy="97.38" rx="10.82" ry="18.03"/><ellipse cx="635.68" cy="97.38" rx="10.52" ry="18.03"/></g>
  </svg></span>`;
  const seg = (id, label, options, on) => `<div class="seg is-sm" id="${id}" role="group" aria-label="${label}">${options.map(([v, l]) => `<button type="button" data-v="${v}" aria-pressed="${v === on}">${l}</button>`).join("")}</div>`;
  const typeClass = (t) => ({ "Agent": "is-agent", "VLA": "is-vla", "VLA + planner": "is-plan", "VLA + agent": "is-plan", "VLA + oracle plan": "is-oracle" }[t] || "");
  const MARKS = {
    astra: ["openai"], argon: ["gemini"], "opus-5.5": ["claude"], "fable-5.2": ["claude"],
    molmoact2: ["molmo"], "molmoact2+astra": ["molmo", "openai"], "molmoact2+seq": ["molmo", "planner"],
    pi05: ["pi"], "pi05+astra": ["pi", "openai"], "pi05+seq": ["pi", "planner"],
  };
  const mark = (name) => `<img src="media/leaderboard-marks/${name}.svg" alt="" draggable="false">`;
  const brand = (m) => {
    const [main, partner] = MARKS[m.id] || ["policy"];
    return `<span class="lb-brand${partner ? " has-partner" : ""}" data-track="${m.track}" data-model="${m.id}" aria-hidden="true">${mark(main)}${partner ? `<span class="lb-brand-partner">${mark(partner)}</span>` : ""}</span>`;
  };
  window.COOKE_BRAND = brand;
  const humanMark = (pair) => pair
    ? `<svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="8" cy="8" r="2.7"/><circle cx="16" cy="8" r="2.7"/><path d="M2.5 18v-1.5c0-2.5 2.2-4.3 5.5-4.3s5.5 1.8 5.5 4.3V18m.5-5.7c.6-.1 1.3-.1 2-.1 3.3 0 5.5 1.8 5.5 4.3V18"/></svg>`
    : `<svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="12" cy="8" r="3.25"/><path d="M5.5 19v-1.2c0-2.8 2.7-4.8 6.5-4.8s6.5 2 6.5 4.8V19"/></svg>`;


  const ready = D.models.filter((m) => !m.pending);
  const counts = { all: D.models.length, agents: D.models.filter((m) => m.track === "agents").length, vla: D.models.filter((m) => m.track === "vla").length };

  $("#app").innerHTML = `
    <a class="skip" href="#board">Skip to the leaderboard</a>
    <header class="lb-top"><div class="lb-wrap lb-top-in">
      <a class="lb-home" href="index.html" aria-label="COOK·E project page">${wordmark()}</a>
      <nav class="lb-topnav"><a class="lb-back" href="index.html">← Project page</a>${L.buttons.filter((b) => b.primary).map((b) => `<a class="lb-btn is-primary is-sm" href="${b.href}">${b.label}</a>`).join("")}</nav>
    </div></header>
    <main>
      <section class="lb-hero"><div class="lb-wrap">
        <h1>Leaderboard</h1>
        <p class="lb-meta">${L.updated} ${D.updated}</p>
      </div></section>

      <section class="lb-board" id="board"><div class="lb-wrap">
        <figure class="lb-hatcard"><div id="lb-hat"></div></figure>
        <div class="lb-bar lb-bar2">
          ${seg("lb-lat", "Latency", [["avg", "Average"], ["free", "Latency-free"], ["aware", "Latency-aware"]], "avg")}
          <div class="lb-comm"><span id="lb-comm-label">Communication</span><div class="seg" id="lb-comm" role="group" aria-labelledby="lb-comm-label"><button type="button" data-v="off" aria-pressed="false">Off</button><button type="button" data-v="on" aria-pressed="false">On</button></div></div>
        </div>
        <div class="lb-split lb-merged" id="lb-split"><div class="lb-half"><div class="lb-tablehead"><h3 class="lb-rankhead" id="lb-rankhead"></h3><button type="button" class="lb-detail" id="lb-detail" aria-pressed="false">${L.detailed}</button></div>
          <div class="lb-card"><div class="lb-scroll"><table class="lb-table" id="lb-table"></table></div></div></div></div>
        <ul class="lb-notes">${L.notes.map((n) => `<li>${n}</li>`).join("")}</ul>
      </div></section>

      <section class="lb-about"><div class="lb-wrap lb-about-grid">
        ${L.sections.map((s, i) => s.score ? rankBlock(s) : `<article class="lb-sec" id="${s.id}">
          <p class="lb-no">${String(i + 1).padStart(2, "0")}</p>
          <h2>${s.title}${s.tag ? ` <span class="lb-tag">${s.tag}</span>` : ""}</h2>
          ${s.body ? `<p>${s.body}</p>` : ""}
          ${s.tasks ? `<ul class="lb-taskchips">${C.tasks.items.map((t) => `<li><b>${t.name}</b><span>${t.behavior}</span></li>`).join("")}</ul>` : ""}
          ${s.axes ? `<div class="lb-axes">${s.axes.map(([ax, opts]) => `<div class="lb-axis"><p class="lb-axis-k">${ax}</p>${opts.map(([o, t]) => `<div class="lb-axis-o"><b>${o}</b><span>${t}</span></div>`).join("")}</div>`).join("")}</div>` : ""}
          ${s.facts ? `<ul class="lb-facts">${s.facts.map(([v, l]) => `<li><b>${v}</b><span>${l}</span></li>`).join("")}</ul>` : ""}
          ${s.items ? `<dl class="lb-defs">${s.items.map(([k, v, f]) => `<div${f ? ' class="is-key"' : ""}><dt>${k}</dt><dd>${v}</dd>${f ? `<p class="lb-formula">${f}</p>` : ""}</div>`).join("")}</dl>` : ""}
          ${s.link ? `<a class="lb-seclink" href="${s.link[1]}">${s.link[0]} →</a>` : ""}
        </article>`).join("")}
      </div></section>
    </main>
    <footer class="lb-foot"><div class="lb-wrap">${wordmark()}</div></footer>`;


  function rankBlock(s) {
    const sc = s.score;
    const score = (c, sv) => 100 * Math.pow(2, sv) * c;
    const mult = (sv) => "×" + (Math.round(Math.pow(2, sv) * 100) / 100).toString();
    const dl = (rows) => `<dl class="cb-chips">${rows.map(([k, v]) => `<div><dt>${k}</dt><dd>${v}</dd></div>`).join("")}</dl>`;
    const [lhs, rhs] = sc.formula.split(" = ");
    const rows = sc.examples.map(([lab, c, sv, kind]) => {
      const p = score(c, sv);
      return `<tr class="is-${kind}"><th scope="row">${lab}</th><td>${Math.round(c * 100)}%</td><td>${mult(sv)}</td><td class="rk-sc"><div><span class="rk-bar"><i style="width:${Math.min(100, p)}%"></i></span><b>${Math.round(p)}</b></div></td></tr>`;
    }).join("");
    return `<article class="cr-row lb-rk" id="${s.id}">
      <div class="cr-text">
        <span class="cr-role">${sc.role}</span>
        <h2>${s.title}</h2>
        <p class="rk-lead">${sc.lead}</p>
        ${dl(sc.terms)}${dl(sc.facts)}
      </div>
      <div class="cr-media"><div class="rk-panel">
        <p class="rk-f" aria-label="${sc.formula.replace(/<[^>]+>/g, "")}"><span>${lhs}</span> <i>=</i> ${rhs.split(" × ").map((t) => `<b>${t}</b>`).join(" <i>×</i> ")}</p>
        <div class="rk-why"><span class="rk-k">${sc.whyTitle}</span><p>${sc.why}</p></div>
        <table class="rk-tab"><thead><tr>${sc.head.map((h, k) => `<th scope="col"${k ? "" : ' class="rk-l"'}>${h}</th>`).join("")}</tr></thead><tbody>${rows}</tbody></table>
      </div></div>
    </article>`;
  }

  let track = "all";
  let mode = L.defaultMode;
  let showTasks = true;
  let sortKey = "P";

  const H = L.heads;
  const rankTitle = (k) => (L.ranks.find(([x]) => x === k) || [k, `Ranked by ${k}`])[1];
  const hlines = (k) => {
    const n = H[k][2] || H[k][0], i = n.indexOf(" ");
    return `<span class="lb-hname lb-h2">${i < 0 ? n : `${n.slice(0, i)}<br>${n.slice(i + 1)}`}</span><span class="lb-hsym">${H[k][2] ? `<b>${H[k][0]}</b> ` : ""}<i>${H[k][1]}</i></span>`;
  };
  const head = (k, key, name) => {
    const on = k === key;
    return `<th scope="col" class="lb-num${groupFirst(k) ? " lb-g" : ""}${on ? " is-rank" : ""}"${on ? ` aria-sort="${R.DIR[k] > 0 ? "descending" : "ascending"}"` : ""}><button type="button" class="lb-sortbtn" data-sort="${k}" title="${L.sortHint}"><span class="lb-h">${name ? `<span class="lb-hname">${name}</span>` : hlines(k)}</span></button></th>`;
  };
  const pooled = (k, v, cls) => {
    const p0 = k === "P" && v === 0;
    return `<td class="${cls}${p0 ? " lb-p0" : ""}"${p0 ? ` title="${L.noContributionHint}"` : ""}>${k === "S" || k === "P" ? `<span>${fmt(k, v)}</span>` : fmt(k, v)}</td>`;
  };

  const drawTable = () => {
    const table = $("#lb-table"), key = sortKey;
    const POOL = pool(), KEYS = POOL.flatMap(([, ks]) => ks), np = KEYS.length;
    const TASKS = showTasks ? D.tasks : [];
    const tcount = TASKS.length;
    const rows = R.order({ models: D.models, mode, key, track, hhB: D.refs.hhB, modes: D.modes });
    const model = (m, i) => `<td class="lb-rank">${i == null ? "–" : i + 1}</td>
      <th scope="row" class="lb-model"><div class="lb-model-in">${brand(m)}<div class="lb-model-copy"><b>${m.name}</b><span class="lb-model-meta">${m.org.replace(/\s*\u00b7\s*/g, " / ")}${m.open ? ", Open weights" : ""}</span></div></div></th>
      <td class="lb-type"><span class="lb-badge ${typeClass(m.type)}">${m.type}</span></td>`;
    let shown = 0;
    const modelRow = ({ m, cells }) => {
      const all = cells.all, i = zeroC(m) ? null : shown++;
      return `<tr data-id="${m.id}" title="Watch ${m.name}'s episodes"${i == null ? ' class="lb-zero"' : ""}>${model(m, i)}
        ${KEYS.map((k) => pooled(k, R.valueOfCell(all, k), `lb-num${k === key ? " lb-s is-rank" : ""}${groupFirst(k) ? " lb-g" : ""}`)).join("")}
        ${TASKS.map((t) => {
          const v = cells.tasks && cells.tasks[t.id], g = t === TASKS[0] ? " lb-g" : "";
          if (!v) return `<td class="lb-num lb-t lb-na${g}">${L.pendingTask}</td>`;
          const x = R.valueOfCell(v, key);
          return `<td class="lb-num lb-t${g}${key === "P" && x === 0 ? " lb-p0" : ""}" title="${v[3]} runs">${fmt(key, x)}</td>`;
        }).join("")}
      </tr>`;
    };
    const offRow = ({ m }) => `<tr class="lb-off" data-id="${m.id}">${model(m, null)}<td colspan="${np + tcount}" class="lb-offnote">${m.pending ? L.pending : L.notRun}</td></tr>`;
    const refShown = (k, x) => (k === "C" || k === "R" || x == null ? "–" : fmt(k, x));
    const refRow = ({ ref, v }) => `<tr class="lb-ref lb-inplace"><td class="lb-rank"></td><th scope="row" class="lb-model"><div class="lb-model-in"><span class="lb-human-icon">${humanMark(ref !== "h")}</span><div class="lb-model-copy"><b>${ref === "h" ? L.refs.h : L.refs.hh}</b></div></div></th><td class="lb-type"></td>
      ${KEYS.map((k) => `<td class="lb-num${k === "S" || k === "P" ? " lb-s" : ""}${k === key ? " is-rank" : ""}${groupFirst(k) ? " lb-g" : ""}">${(k === "S" || k === "P") && v[k] != null ? `<span>${refShown(k, v[k])}</span>` : refShown(k, v[k])}</td>`).join("")}
      ${TASKS.map((t, i) => `<td class="lb-num lb-t${i ? "" : " lb-g"}">${refShown(key, R.refValues(ref, D.refs.hhB, t.id)[key] ?? null)}</td>`).join("")}</tr>`;
    const body = rows.map((r) => (r.kind === "model" ? modelRow(r) : r.kind === "ref" ? refRow(r) : offRow(r))).join("");
    const cols = `<colgroup><col class="c-rank"><col class="c-model"><col class="c-type">${KEYS.map((k) => `<col class="c-${k.toLowerCase()}">`).join("")}${TASKS.map(() => '<col class="c-t">').join("")}</colgroup>`;
    table.style.setProperty("--lb-np", np);
    table.style.setProperty("--lb-nt", tcount);
    $("#lb-rankhead").innerHTML = `${rankTitle(key)} <small>${H[key][1]}</small>`;
    table.innerHTML = `<caption>${L.modeNames[mode]}</caption>${cols}
      <thead>
        <tr class="lb-groups"><th colspan="3"></th>${detailed ? POOL.map(([, ks]) => `<th colspan="${ks.length}" scope="colgroup" class="lb-g"></th>`).join("") : `<th colspan="${1 + tcount}" scope="colgroup" class="lb-g lb-gname">${H.P[0]}</th>`}</tr>
        <tr>
          <th scope="col" class="lb-rank">${L.cols.n}</th><th scope="col" class="lb-model">${L.cols.model}</th><th scope="col" class="lb-type">${L.cols.type}</th>
          ${KEYS.map((k) => head(k, key, !detailed && k === "P" ? L.cols.overall : null)).join("")}
          ${TASKS.map((t, j) => `<th scope="col" class="lb-num${j === 0 ? " lb-gap-l lb-t lb-g" : " lb-t"}"><span class="lb-h">${t.name}</span></th>`).join("")}
        </tr>
      </thead>
      <tbody>${body}</tbody>`;
  };
  const zeroC = (m) => Math.round((m.modes[mode]?.all?.[IDX.C] ?? 0) * 1000) === 0;
  const drawHat = () => {
    if (!window.HAT) return;
    const items = D.models.filter((m) => (track === "all" || m.track === track) && !m.pending && m.modes[mode]?.all && !zeroC(m))
      .map((m) => ({ id: m.id, name: m.name, type: m.type, track: m.track, marks: MARKS[m.id] || ["policy"], S: m.modes[mode].all[IDX.S], P: R.valueOfCell(m.modes[mode].all, "P") }));
    HAT.draw($("#lb-hat"), items, { label: L.hat.alt });
  };
  const epInfo = (id) => {
    const m = D.models.find((x) => x.id === id);
    const tr = $(`#lb-table tbody tr[data-id="${CSS.escape(id)}"]`);
    const rank = tr ? tr.querySelector(".lb-rank")?.textContent.trim() : "";
    const all = m?.modes[mode]?.all;
    const stat = (k) => (all ? fmt(k, R.valueOfCell(all, k)) : "–");
    return { rank: /^\d+$/.test(rank) ? rank : "", brand: m ? brand(m) : "", modeName: L.modeNames[mode],
      stats: [[H.P[0], stat("P")], [H.S[2], stat("S")], [H.C[2], stat("C")]] };
  };
  const openEp = (id) => window.EPISODES && id && EPISODES.open(id, mode === "avg" ? undefined : mode, epInfo(id));
  $("#lb-split").addEventListener("click", (e) => {
    const b = e.target.closest("thead button[data-sort]");
    if (b) { sortKey = b.dataset.sort; draw(); $(`#lb-table thead button[data-sort="${sortKey}"]`)?.focus(); return; }
    const tr = e.target.closest("tbody tr[data-id]"); if (tr) openEp(tr.dataset.id);
  });
  const goRank = (id) => {
    const tr = $(`#lb-table tbody tr[data-id="${CSS.escape(id)}"]`);
    if (!tr) { openEp(id); return; }
    tr.scrollIntoView({ block: "center", behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth" });
    tr.classList.remove("lb-go"); void tr.offsetWidth; tr.classList.add("lb-go");
    clearTimeout(tr._go); tr._go = setTimeout(() => tr.classList.remove("lb-go"), 2600);
  };
  let hatDown = null;
  $("#lb-hat").addEventListener("pointerdown", (e) => { hatDown = e.target.closest(".hat-m")?.dataset.id || null; });
  $("#lb-hat").addEventListener("click", (e) => { const id = e.target.closest(".hat-m")?.dataset.id || hatDown; hatDown = null; if (id) goRank(id); });
  $("#lb-hat").addEventListener("keydown", (e) => { const g = e.target.closest(".hat-m"); if (g && (e.key === "Enter" || e.key === " ")) { e.preventDefault(); goRank(g.dataset.id); } });
  const still = matchMedia("(prefers-reduced-motion: reduce)").matches;
  let drawn = false;
  const rowKey = (tr) => tr.dataset.id || (tr.classList.contains("lb-inplace") ? "ref" : "");
  const flipTable = (redraw) => {
    const tb = () => $("#lb-table tbody");
    const before = new Map();
    if (drawn && !still) tb()?.querySelectorAll("tr").forEach((tr) => before.set(rowKey(tr), tr.getBoundingClientRect().top));
    redraw();
    const rows = [...(tb()?.querySelectorAll("tr") || [])];
    if (still) { drawn = true; return; }
    if (!drawn) {
      rows.forEach((tr, i) => { tr.classList.add("lb-rise"); tr.style.setProperty("--i", i); });
      drawn = true;
      return;
    }
    rows.forEach((tr) => {
      const old = before.get(rowKey(tr));
      if (old == null) { tr.classList.add("lb-fadein"); return; }
      const dy = old - tr.getBoundingClientRect().top;
      if (Math.abs(dy) < 1) return;
      tr.style.transform = `translateY(${dy}px)`;
      tr.style.transition = "none";
      requestAnimationFrame(() => requestAnimationFrame(() => {
        tr.style.transition = "transform .55s cubic-bezier(.2, .8, .2, 1)";
        tr.style.transform = "";
      }));
    });
  };
  const draw = () => {
    $("#lb-split").classList.toggle("has-tasks", showTasks);
    $("#lb-split").classList.toggle("has-bw", showBW);
    flipTable(drawTable);
    drawHat();
  };

  const toggle = (id, get, set, on, off) => $(id).addEventListener("click", (e) => {
    set(!get()); e.currentTarget.setAttribute("aria-pressed", String(get())); e.currentTarget.textContent = get() ? on : off; draw();
  });
  toggle("#lb-detail", () => detailed, (v) => { detailed = v; showTasks = !v; showBW = v; if (!v) sortKey = "P"; }, L.detailed, L.detailed);
  const segment = (el, onChange) => el.addEventListener("click", (e) => {
    const b = e.target.closest("button");
    if (!b) return;
    $$("button", el).forEach((x) => x.setAttribute("aria-pressed", x === b));
    onChange(b.dataset.v);
  });
  let lat = "avg", comm = "off";
  const setMode = () => {
    mode = lat === "avg" ? "avg" : `${lat}-${comm}`;
    $$("#lb-comm button").forEach((b) => { b.disabled = false; b.setAttribute("aria-pressed", String(lat !== "avg" && b.dataset.v === comm)); });
    draw();
  };
  segment($("#lb-lat"), (v) => { lat = v; setMode(); });
  segment($("#lb-comm"), (v) => {
    comm = v;
    if (lat === "avg") { lat = "free"; $$("#lb-lat button").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.v === lat))); }
    setMode();
  });
  const reveal = $$(".lb-hero h1, .lb-hero .lb-meta, .lb-hatcard, .lb-bar2, .lb-rankhead, .lb-card, .lb-notes, .lb-sec");
  if (!still && "IntersectionObserver" in window) {
    reveal.forEach((el, i) => { el.classList.add("lb-reveal"); el.style.setProperty("--d", `${Math.min(i, 4) * 70}ms`); });
    const ioR = new IntersectionObserver((es) => es.forEach((e) => { if (e.isIntersecting) { e.target.classList.add("is-in"); ioR.unobserve(e.target); } }), { threshold: 0.08 });
    reveal.forEach((el) => ioR.observe(el));
  }
  draw();
})();
