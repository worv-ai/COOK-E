(() => {
  const C = window.CONTENT;
  const $ = (s, r = document) => r.querySelector(s);
  const $$ = (s, r = document) => [...r.querySelectorAll(s)];
  const pad = (n) => String(n).padStart(2, "0");
  const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
  const minus = (n, d = 2) => n.toFixed(d).replace("-", "−");



  const wordmark = () => `<span class="wm" role="img" aria-label="COOK·E"><svg viewBox="0 0 1400 248" aria-hidden="true">
    <image class="wm-day" href="media/hero_logo-noarm.png" width="1400" height="248"/>
    <image class="wm-night" href="media/hero_logo-night-noarm.png" width="1400" height="248"/>
    <image class="wm-arm" href="media/hero_logo-arm.png" x="1200" y="56" width="200" height="116"/>
    <g class="wm-eye" fill="#fefdfd"><ellipse cx="560.84" cy="97.38" rx="10.82" ry="18.03"/><ellipse cx="635.68" cy="97.38" rx="10.52" ry="18.03"/></g>
  </svg></span>`;

  const awning = () => `<div class="awning" aria-hidden="true">${"<i></i>".repeat(20)}</div>`;

  const media = (m) => {
    if (m.src) {
      const isVideo = /\.(mp4|webm|mov)(\?|$)/i.test(m.src);
      const el = isVideo
        ? `<video src="${m.src}" ${m.poster ? `poster="${m.poster}"` : ""} muted loop playsinline ${m.autoplay ? (m.defer ? 'preload="none"' : 'autoplay preload="auto"') : 'preload="metadata"'} aria-label="${m.label}"></video>`
        : `<img src="${m.src}" alt="${m.label}" loading="lazy">`;
      const style = m.ratio ? ` style="aspect-ratio:${m.ratio}"` : "";
      return `<div class="media${m.plate ? " is-plate" : ""}"${style}>${el}</div>`;
    }
    return `<div class="media"><div class="ph${m.poster ? " has-poster" : ""}"${m.poster ? ` style="--poster:url('${m.poster}')"` : ""}>
      ${m.timecode ? '<span class="ph-tc" aria-hidden="true">00:00.0</span>' : ""}
      <span class="ph-tag">Video placeholder</span>
      <span class="ph-title">${m.label}</span>
      ${m.spec ? `<span class="ph-spec">${m.spec}</span>` : ""}
    </div></div>`;
  };

  const head = ({ n, title, claim, body, badge }) => `<header class="sec-head">
    <h2>${title}</h2>
    ${badge ? `<span class="badge">${badge}</span>` : ""}
    ${claim ? `<p class="claim">${claim}</p>` : ""}
    ${body ? `<p class="lede">${body}</p>` : ""}
  </header>`;

  const schematic = (html) => `<figure class="fig sch-fig" data-r>${html}</figure>`;

  const glyph = (k) => `<svg class="g g-${k}" viewBox="0 0 16 16" aria-label="${C.gap.table.legend[k]}" role="img">${
    k === "y" ? '<path d="M2.5 8.5 6.5 12.5 13.5 3.5" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"/>'
    : k === "h" ? '<circle cx="8" cy="8" r="6" fill="none" stroke="currentColor" stroke-width="1.8"/><path d="M8 2a6 6 0 0 0 0 12z" fill="currentColor"/>'
    : '<path d="M4.5 4.5l7 7M11.5 4.5l-7 7" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"/>'
  }</svg>`;

  const BTN_ICON = {
    Paper: '<svg class="btn-i" viewBox="0 0 24 24" aria-hidden="true"><path d="M7 3h7l5 5v13H7z" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linejoin="round"/><path d="M14 3v5h5M10 13h6M10 17h6" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"/></svg>',
    Code: '<svg class="btn-i" viewBox="0 0 16 16" aria-hidden="true"><path fill="currentColor" d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27.68 0 1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.013 8.013 0 0016 8c0-4.42-3.58-8-8-8z"/></svg>',
  };
  const button = (l, pending) => l.href
    ? `<a class="btn" href="${l.href}">${BTN_ICON[l.label] || ""}${l.label}</a>`
    : `<span class="btn is-off" aria-disabled="true">${BTN_ICON[l.label] || ""}${l.label}<small>${pending}</small></span>`;

  const playIcons = `<svg class="i-play" viewBox="0 0 24 24" aria-hidden="true"><path d="M8 5.5v13l11-6.5z"/></svg><svg class="i-pause" viewBox="0 0 24 24" aria-hidden="true"><path d="M7 5h3.5v14H7zM13.5 5H17v14h-3.5z"/></svg>`;
  const track = (id, label) => `<div class="ro-track"${id ? ` id="${id}"` : ""} role="slider" tabindex="0" aria-label="${label}" aria-valuemin="0" aria-valuemax="100" aria-valuenow="0"><i></i><b></b></div>`;

  const seg = (cls, label, options) => `<div class="seg is-sm ${cls}" role="group" aria-label="${label}">${label ? `<span class="seg-label" aria-hidden="true">${label}</span>` : ""}${options.map(([v, l], i) => `<button type="button" data-v="${v}" aria-pressed="${i === 0}">${l}</button>`).join("")}</div>`;

  const player = (t, rw) => {
    const sw = C.tasks.switches;
    return `<div class="tp">
      <div class="tp-main">
        <div class="tp-media"></div>
        <div class="ro-bar">
          <button class="ro-play is-playing" type="button" aria-label="Pause">${playIcons}</button>
          ${track("", "Playback position")}
        </div>
        <div class="tp-ctl">
          ${seg("tp-lat", sw.lat.label, sw.lat.options)}
          ${seg("tp-comm", sw.comm.label, sw.comm.options)}
          <div class="seg is-sm tp-speed" role="group" aria-label="Playback speed" hidden style="display:none"></div>
        </div>
        <p class="tp-line"><b>${t.behavior}</b>${t.line}</p>
        <p class="tp-meta"></p>
      </div>
      <div class="tp-side"><div class="tp-side-in">
        <div class="ro-chat">
          <p class="ro-chat-head"><b>${C.tasks.chat.title}</b><span class="ro-count"></span></p>
          <ol class="ro-log" aria-live="polite"></ol>
        </div>
        <div class="tl">
          <p class="tl-head"><span>${C.tasks.timeline.title}</span><b class="tl-mode"></b></p>
          <canvas class="tl-canvas" role="img" aria-label="Schematic timeline of human and robot activity in the selected latency mode"></canvas>
          <p class="tl-read"></p>
        </div>
      </div></div>
    </div>`;
  };


  const navItems = [
    ["TL;DR", "tldr", 0, true], ["Video", "demo", 0, false], ...(C.abstract.layout === "tldr" ? [] : [["Abstract", "abstract", 0, false]]), ["Benchmark", "benchmark-cards", 1, true],
    ["Rollout episodes", "tasks", 2, true], ["Main results", "results", 3, true], ["Failures & contributions", "failures", 4, true],
    ["Resources", "resources", 0, false],
  ];

  const matrix = (() => {
    const t = C.gap.table;
    const grouped = t.columns.reduce((acc, c) => {
      const last = acc[acc.length - 1];
      if (last && last.name === c.group) last.span += 1;
      else acc.push({ name: c.group, span: 1 });
      return acc;
    }, []);
    const cells = (s) => [...s].map((k) => `<td>${glyph(k)}</td>`).join("");
    const body = t.groups.map((g) => `
      <tr class="m-sec"><td colspan="8">${g.name}</td></tr>
      ${g.rows.map(([n, s]) => `<tr><td>${n}</td>${cells(s)}</tr>`).join("")}
    `).join("");
    return `<div class="matrix">
      <div class="matrix-scroll"><table>
        <thead>
          <tr class="m-grp"><th></th>${grouped.map((g) => `<th colspan="${g.span}">${g.name}</th>`).join("")}</tr>
          <tr><th>Benchmark</th>${t.columns.map((c) => `<th>${c.name}</th>`).join("")}</tr>
        </thead>
        <tbody>
          ${body}
          <tr class="m-gap"><td colspan="8"></td></tr>
          <tr class="m-ours"><td>${t.ours[0]}</td>${cells(t.ours[1])}</tr>
        </tbody>
      </table></div>
      <div class="matrix-legend">${["y", "h", "n"].map((k) => `<span>${glyph(k)}${t.legend[k]}</span>`).join("")}</div>
      <p class="matrix-cap"><b>Table 1.</b> ${t.caption}</p>
    </div>`;
  })();

  const authorBlock = (h) => {
    if (!Array.isArray(h.authors)) return `<p class="hero-authors">${h.authors || ""}</p>`;
    const tags = h.authors.map((a, i) =>
      `<span class="hero-author">${a.name}<sup>${(a.aff || []).join(",")}${a.mark || ""}</sup>${i < h.authors.length - 1 ? "," : ""}</span>`);
    const rows = Array.isArray(h.authorRows) && h.authorRows.reduce((x, y) => x + y, 0) === tags.length ? h.authorRows : null;
    let k = 0;
    const names = rows ? rows.map((n) => `<span class="hero-author-row">${tags.slice(k, k += n).join(" ")}</span>`).join(" ") : tags.join(" ");
    const list = h.affiliations || [];
    const hasLogos = list.some((f) => f.logo);
    const seen = new Map();
    list.forEach((f) => {
      const key = f.logo || `text:${f.no}`;
      if (seen.has(key)) seen.get(key).nos.push(f.no); else seen.set(key, { ...f, nos: [f.no] });
    });
    const affs = [...seen.values()].map((f) => f.logo
      ? `<span class="hero-logo"><sup>${f.nos.join(",")}</sup><img src="${f.logo}" alt="${f.name}" title="${f.name}" style="--h:${f.h || 50}" loading="eager"></span>`
      : `<span class="hero-aff"><sup>${f.nos.join(",")}</sup>${f.name}</span>`).join(" ");
    const notes = (h.authorNotes || []).map((n) => `<span class="hero-aff"><sup>${n.mark}</sup>${n.text}</span>`).join(" ");
    return `<p class="hero-authors is-list">${names}</p>${affs ? `<p class="hero-affs${hasLogos ? " has-logos" : ""}">${affs}</p>` : ""}${notes ? `<p class="hero-affs hero-notes">${notes}</p>` : ""}`;
  };

  const hero = `<section class="hero" id="top">
    <div class="hero-media">${media({ ...C.hero.media, defer: !!document.querySelector(".ck-overlay") })}<div class="hero-shade"></div></div>
    ${awning()}
    <div class="hero-body wrap">
      <h1>${wordmark()}</h1>
      <p class="hero-exp">${C.hero.expansion || "<b>CO</b>llaborative <b>O</b>pen <b>K</b>itchen-<b>E</b>valuation"}</p>
      <p class="hero-title">${C.hero.title}</p>
      ${authorBlock(C.hero)}
      <div class="btns">${C.hero.links.map((l) => button(l, C.hero.pending)).join("")}<a class="hero-lb" href="${C.hero.leaderboard.href}"><b>${C.hero.leaderboard.label}</b><span>${C.hero.leaderboard.note}</span><i aria-hidden="true">→</i></a></div>
    </div>
    <a class="hero-cue" href="#tldr">Scroll to explore</a>
  </section>`;

  const figure1 = window.TEASER && window.TEASER_DATA && window.LEADERBOARD
    ? `<section class="sec-fig1" id="figure1" aria-label="Figure 1"><div class="wrap">${TEASER.markup(TEASER_DATA, { wordmark })}</div></section>`
    : "";

  const T = C.tldr;
  const tldr = `<section class="pad tldr" id="tldr"><div class="wrap">
    <h2 class="kr-title">${T.kicker}</h2>
    ${C.abstract.layout === "tldr" && C.abstract.showLead ? `<p class="abs-q">${C.abstract.lead}</p>` : ""}
    <dl class="tldr-rows">${T.rows.map(([k, v]) => `<div><dt>${k}</dt><dd>${v}</dd></div>`).join("")}</dl>
    ${T.stats.length ? `<ul class="kr-stats">${T.stats.map((x) => `<li data-r><b>${x.value}</b><span>${x.label}</span></li>`).join("")}</ul>` : ""}
    ${C.abstract.layout === "tldr" ? `<details class="ev-more abs-more">
      <summary>${C.abstract.more}</summary>
      <p class="abs-text">${C.abstract.body}</p>
    </details>` : ""}
  </div></section>`;

  const DM = C.demo;
  const demos = `<section class="dm" id="demo" aria-label="${DM.kicker}">
    <div class="dm-frame">
      <video src="${DM.src}" poster="${DM.poster}" playsinline preload="metadata" aria-label="${DM.label}"></video>
      <button type="button" class="dm-play" aria-label="${DM.play}"><i class="dm-play-ic" aria-hidden="true"><svg viewBox="0 0 24 24"><path d="M8 5.5v13l11-6.5z"/></svg></i><span>${DM.play}</span>${DM.length ? `<small>${DM.length}</small>` : ""}</button>
    </div>
    ${Array.isArray(DM.chapters) ? `<ol class="dm-ch" aria-label="Chapters">${DM.chapters.map(([t, n], i) =>
      `<li><button type="button" data-t="${t}" data-i="${i}"><i aria-hidden="true"></i><time>${Math.floor(t / 60)}:${String(Math.floor(t % 60)).padStart(2, "0")}</time><span>${n}</span></button></li>`).join("")}</ol>` : ""}
    ${DM.note ? `<p class="dm-note" lang="ko">${DM.note}</p>` : ""}
  </section>`;

  const abstractSec = C.abstract.layout === "tldr" ? "" : `<section class="abs" id="abstract"><div class="wrap">
    <details class="abs-bar">
      <summary><span class="abs-h">${C.abstract.kicker}</span><span class="abs-cta">${C.abstract.more}</span><i aria-hidden="true"></i></summary>
      <div class="abs-in">${C.abstract.showLead ? `<p class="abs-q">${C.abstract.lead}</p>` : ""}<p class="abs-text">${C.abstract.lead} ${C.abstract.body}</p></div>
    </details>
  </div></section>`;

  const KR = C.keyResults;
  const keyResults = `<section class="pad kr" id="key-results"><div class="wrap">
    <h2 class="kr-title">${KR.kicker}</h2>
    <p class="kr-claim">${KR.claim}</p>
    <ol class="kr-race" id="kr-race">${KR.lanes.map((l, i) => `<li class="${i > 1 ? "is-robot" : ""}">
      <span class="kr-lbl">${l}</span>
      <span class="kr-track"><i></i></span>
      <b class="kr-rank"></b>
    </li>`).join("")}</ol>
    <p class="kr-note">${KR.note} <button type="button" class="kr-replay" id="kr-replay">↻ ${KR.replay}</button></p>
  </div></section>`;

  const overview = `<section class="pad" id="overview"><div class="wrap">
    ${head({ title: C.overview.kicker, body: C.overview.body })}
    ${schematic(FIG.overview.html(C.overview, C.tasks.items), C.overview.caption)}
  </div></section>`;

  const B = C.benchmark;
  const gap = `<section class="pad" id="gap"><div class="wrap">
    ${head({ n: 6, title: C.gap.kicker, claim: C.gap.heading })}
    <ol class="gap-list">${C.gap.items.map((it, i) => `<li><div class="gap-t"><span>${pad(i + 1)}</span><h3>${it.title}</h3></div><p>${it.body}</p></li>`).join("")}</ol>
    ${matrix}
    <div class="bm" id="benchmark">
      <h3 class="bm-claim">${B.heading}</h3>
      <p class="lede">${B.body}</p>
      <div class="principles">${B.principles.map((p) => `<article class="principle"><span>${p.role}</span><h3>${p.name}</h3><p>${p.body}</p></article>`).join("")}</div>
      ${schematic(FIG.decision.html(B.decision))}
      <dl class="setup" aria-label="${B.setup.title}">${B.setup.rows.map(([k, v]) => `<div><dt>${k}</dt><dd>${v}</dd></div>`).join("")}</dl>
      <div class="hsim" id="human-sim">
        <h3>${B.human.title}</h3>
        <p class="hsim-lead">${B.human.lead}</p>
        <ol class="hsim-steps">${B.human.steps.map(([name, tone, line], i) => `<li class="t-${tone}"><b><span>${pad(i + 1)}</span>${name}</b><p>${line}</p></li>`).join("")}</ol>
      </div>
    </div>
  </div></section>`;

  const realFootage = `<div class="rw-block" data-r>
      <div class="rw-head"><h3>Real-world footage</h3></div>
      <p class="lede">${C.real.body}</p>
      <div class="rw-slider">
        <div class="rw-stage">
          ${C.real.items.map((v, i) => `<figure class="rw-slide"${i ? " hidden" : ""}>
            <video src="${v.src}" poster="${v.poster}" muted playsinline preload="metadata" aria-label="${v.name}, real-world run with ${v.robot}, overhead camera"></video>
            <figcaption><b>${v.name}</b><span>${v.robot} · ${v.mode} · Comm. on · ${C.real.speed}</span></figcaption>
          </figure>`).join("")}
          <button class="rw-nav is-prev" type="button" aria-label="Previous video"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="M15 5l-7 7 7 7"/></svg></button>
          <button class="rw-nav is-next" type="button" aria-label="Next video"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="M9 5l7 7-7 7"/></svg></button>
        </div>
        <div class="rw-dots" role="group" aria-label="Real-world video">${C.real.items.map((v, i) => `<button type="button" data-v="${i}" aria-pressed="${i === 0}">${v.name}</button>`).join("")}</div>
      </div>
    </div>`;

  const P = C.tasks.prompts;
  const RR = window.CONTENT_REAL || null;
  const MODEL = (k) => C.tasks.models[k ? k[0].toUpperCase() + k.slice(1) : ""] || k;
  const realRollouts = RR?.rollouts?.items?.length ? `<div class="rr ro-col is-real" id="tasks-real">
    <header class="rr-head"><h3>${RR.rollouts.title}</h3>${RR.rollouts.body ? `<p>${RR.rollouts.body}</p>` : ""}</header>
    <div class="panel tasks-panel rr-panel">
      <div class="tabs" id="rr-tabs" role="group" aria-label="Real-world task">
        ${RR.rollouts.items.map((it, i) => `<button type="button" data-v="${i}" aria-pressed="${i === 0}"><b>${pad(C.tasks.items.findIndex((t) => t.name === it.task) + 1)}</b>${it.task}</button>`).join("")}
      </div>
      ${RR.rollouts.items.map((it, i) => `<article class="rr-task"${i ? " hidden" : ""}><div class="tp">
        <div class="tp-main">
          <div class="tp-media">${media({ src: it.clips.on.src, poster: it.clips.on.poster, label: `${it.task}: real robot with ${MODEL(it.robot)} and a real participant` })}<span class="ro-tag rr-speed">${RR.rollouts.tag} · ${it.clips.on.speed}×</span><span class="ro-tag ro-model">${MODEL(it.robot)}</span></div>
          <div class="ro-bar">
            <button class="ro-play is-playing" type="button" aria-label="Pause">${playIcons}</button>
            ${track("", "Playback position")}
          </div>
          <div class="tp-ctl"><div class="seg is-sm rr-latseg" role="group" aria-label="${C.tasks.switches.lat.label}"><span class="seg-label" aria-hidden="true">${C.tasks.switches.lat.label}</span>${C.tasks.switches.lat.options.map(([v, l]) => v === "free" ? `<button type="button" disabled aria-pressed="false" title="${RR.rollouts.latFree || ""}">${l}</button>` : `<button type="button" aria-pressed="true" tabindex="-1">${l}</button>`).join("")}</div>
            ${seg("rr-comm", C.tasks.switches.comm.label, C.tasks.switches.comm.options)}
            <span class="rr-lat">${RR.rollouts.latency}</span></div>
          <p class="tp-line"><b>${it.task}</b>${RR.rollouts.line}</p>
        </div>
        <div class="tp-side"><div class="tp-side-in">
          <div class="ro-chat">
            <p class="ro-chat-head"><b>${C.tasks.chat.title}</b><span class="ro-count"></span></p>
            <ol class="ro-log" aria-live="polite"></ol>
          </div>
        </div></div>
      </div></article>`).join("")}
    </div>
  </div>` : "";

  const tasks = `<section class="pad" id="tasks"><div class="wrap">
    ${head({ n: 2, title: C.tasks.kicker, claim: C.tasks.heading, body: C.tasks.body })}
    ${window.TURNTABLE ? `<button type="button" class="tt-btn" id="tt-btn" hidden><svg viewBox="0 0 24 24" aria-hidden="true"><path d="M8 5.5v13l11-6.5z"/></svg>${C.tasks.turntable.button}</button>` : ""}
    ${"" }
    <details class="ev-more" hidden>
      <summary>${P.title}</summary>
      <div class="ev-grid">
        <blockquote class="ev-quote">
          ${P.robot.map((l) => `<p>${l}</p>`).join("")}
          <p class="ev-switch"><b>+ Comm. on</b>${P.on}</p>
          <p class="ev-switch"><b>+ Comm. off</b>${P.off}</p>
        </blockquote>
        <dl class="ev-settings">${P.settings.map(([k, v]) => `<div><dt>${k}</dt><dd>${v}</dd></div>`).join("")}</dl>
      </div>
    </details>
    <div class="ro-duo" data-r>
      <div class="tabs" id="task-tabs" role="group" aria-label="Task">
        ${C.tasks.items.map((t, i) => `<button type="button" data-v="${i}" aria-pressed="${i === 0}"><b>${pad(i + 1)}</b>${t.name}</button>`).join("")}
      </div>
      ${C.tasks.items.map((t, i) => `<p class="ro-task-line"${i ? " hidden" : ""}><b>${t.behavior}</b>${t.line}</p>`).join("")}
      <div class="ro-duo-cols">
        <div class="ro-col is-sim">
          <header class="rr-head"><h3>${C.tasks.simHead.title}</h3>${C.tasks.simHead.body ? `<p>${C.tasks.simHead.body}</p>` : ""}</header>
          <div class="panel tasks-panel">
            ${C.tasks.items.map((t, i) => `<article class="task"${i ? " hidden" : ""}>${player(t)}</article>`).join("")}
          </div>
        </div>
        ${realRollouts}
      </div>
      ${RR?.rollouts?.foot ? `<p class="ro-foot">${RR.rollouts.foot}</p>` : ""}
    </div>
  </div></section>`;

  const tex = (list) => list.map((src) => `<div class="tex" data-tex="${src}">${src}</div>`).join("");
  const metricCard = (m) => `<article class="mt-card">
    <h3>${m.name}</h3>
    ${m.better ? `<p class="mt-dir">${/Higher/.test(m.better) ? "↑" : "↓"} ${m.better}</p>` : ""}
    <p class="mt-short">${m.short}</p>
    ${tex(m.tex)}
    <p class="mt-where">${m.where}</p>
    <ul class="stops">${m.stops.map(([k, v, tone, ref]) => `<li class="t-${tone}${ref ? " is-ref" : ""}"><b>${k}</b><span>${ref ? `<em>${ref}</em>` : ""}${v}</span></li>`).join("")}</ul>
  </article>`;
  const metrics = `<section class="pad" id="metrics"><div class="wrap">
    ${head({ n: 2, title: C.metrics.kicker, claim: C.metrics.heading, body: C.metrics.body })}
    <div class="mt-grid is-3">${metricCard(C.metrics.score)}${metricCard(C.metrics.burden)}${metricCard(C.metrics.delay)}</div>
  </div></section>`;

  const MK_GLYPH = {
    D: `<div class="mk-boxes">${Array.from({ length: 10 }, () => "<i></i>").join("")}</div><small>done · out of time</small>`,
    S: `<svg viewBox="0 0 200 60" preserveAspectRatio="none"><path d="M0 58 L70 8 L200 3" class="is-two"/><path d="M0 58 L130 6 L200 3" class="is-one"/><path d="M0 58 L60 47 L120 37 L200 20" class="is-rob"/></svg><small><b class="c-two">two humans</b> · <b class="c-one">one human</b> · <b class="c-rob">with robot</b></small>`,
    B: `<div class="mk-bars"><div>one human<i data-w="80"></i></div><div>two humans<i data-w="40"></i></div><div>with robot<i data-w="94" class="is-rob"></i></div></div>`,
    W: `<div class="mk-stack"><i data-w="55" class="is-blk"></i><i data-w="25" class="is-wai"></i><i data-w="12" class="is-fix"></i></div><small>blocked · waiting · fixing</small>`,
    C: `<div class="mk-stack"><i data-w="18" class="is-robot"></i><i data-w="82" class="is-human"></i></div><small>robot · human</small>`,
    R: `<div class="mk-stack is-tall"><i data-w="72" class="is-think"></i><i data-w="10" class="is-move"></i></div><small>thinking, then a short move</small>`,
  };
  const RS2 = C.results;
  const RT = RS2.table;
  const RT0 = (RT.modes || [["avg"]])[0][0];
  const LATN = { free: "Latency-free", aware: "Latency-aware" };
  const rtTr = (name, vals) => `<tr><th scope="row">${name}</th>${vals.map((v, i) => `<td${i === 1 ? ' class="rt-s"' : ""}>${v ?? RT.na}</td>`).join("")}</tr>`;
  const rtGroup = (mode, g, get, band, gap) => {
    const rows = g.rows.map(([name, vals]) => [name, g.ref ? vals : get(name, vals)]).filter(([, v]) => v);
    return `<tbody data-mode="${mode}"${mode === RT0 ? "" : " hidden"}${g.ref ? ' class="rt-ref"' : ""}>
    ${gap ? '<tr class="rt-gap" aria-hidden="true"><td colspan="7"></td></tr>' : ""}${band ? `<tr class="rt-band"><th colspan="7" scope="rowgroup">${band}<span>${RT.latNote || ""}</span></th></tr>` : ""}
    ${g.ref ? "" : `<tr class="rt-group"><th colspan="7" scope="rowgroup">${g.name}</th></tr>`}
    ${rows.map(([name, vals]) => rtTr(name, vals)).join("")}
  </tbody>`;
  };
  const rtRows = (RT.modes || [["avg"]]).map(([mode]) => {
    if (mode === "t3" && RT.lat) {
      const refs = RT.groups.filter((g) => g.ref).map((g) => rtGroup(mode, g)).join("");
      return refs + ["free", "aware"].map((l) => RT.groups.filter((g) => !g.ref).map((g, i) => rtGroup(mode, g, (n) => RT.lat[l][n] || null, i === 0 ? LATN[l] : "", i === 0 && l === "aware")).join("")).join("");
    }
    return RT.groups.map((g) => rtGroup(mode, g, (n, vals) => mode === "avg" ? vals : (RT.byMode?.[mode]?.[n] || vals.map(() => null)))).join("");
  }).join("");
  const results = `<section class="pad" id="results"><div class="wrap">
    ${head({ n: 3, title: RS2.kicker, claim: RS2.claim, body: RS2.body })}
    <div class="rt">
      ${RS2.keyNames ? `<div class="mk" aria-label="The six metrics">${RS2.keys.map(([k, dir, v]) => `<div class="mk-card">
        <h4><span>${k}</span>${RS2.keyNames[k]} <i>${dir}</i></h4><p>${v.replace(/^[^:]+: /, "")}</p><div class="mk-gl" data-k="${k}" aria-hidden="true">${MK_GLYPH[k] || ""}</div>
      </div>`).join("")}</div><p class="mk-note">${RS2.keyNote}</p>` : `<dl class="rt-keys">${RS2.keys.map(([k, dir, v]) => `<div><dt>${k} <i>${dir}</i></dt><dd>${v}</dd></div>`).join("")}</dl>`}
      ${ ""}
      <ul class="rt-find">${RS2.takeaways.map((t) => `<li>${t}</li>`).join("")}</ul>
      ${RT.modes ? `<div class="rt-modes" role="group" aria-label="Mode">${RT.modes.map(([k, lab], i) => `<button type="button" data-mode="${k}" aria-pressed="${i === 0}">${lab}</button>`).join("")}</div>` : ""}
      <div class="rt-scroll"><table class="rt-table">
        <thead>
          <tr><th rowspan="2" scope="col">${RT.policy}</th>${RT.cols.map(([g, cs]) => `<th colspan="${cs.length}" scope="colgroup">${g}</th>`).join("")}</tr>
          <tr>${RT.cols.map(([, cs]) => cs.map(([k, dir]) => `<th scope="col">${(RS2.keyNames || {})[k] ? `<span class="rt-hn">${RS2.keyNames[k]}</span> <span class="rt-hk">(${k}) <i>${dir}</i></span>` : `${k} <i>${dir}</i>`}</th>`).join("")).join("")}</tr>
        </thead>
        ${rtRows}
      </table></div>
      ${Array.isArray(RT.note) ? `<dl class="rt-key">${RT.note.map(([k, v]) => `<div><dt>${k}</dt><dd>${v}</dd></div>`).join("")}</dl>` : `<p class="rt-note">${RT.note}</p>`}
      <div class="rt-lb"><a class="hero-lb" href="${C.hero.leaderboard.href}"><b>${C.hero.leaderboard.label}</b><span>${C.hero.leaderboard.note}</span><i aria-hidden="true">→</i></a></div>
    </div>
  </div></section>`;

  const SR = C.simReal;
  const FL = C.failures;
  const FAIL_ORDER = ["Sandwich", "Canapé", "Fruit Skewer", "S'mores", "Cleanup"];
  const latOf = (mode) => (/aware/i.test(mode || "") ? "latency-aware" : /free/i.test(mode || "") ? "latency-free" : "");
  const SETTINGS = [["all", "All settings"], ["sim-free", "Sim · latency-free"], ["sim-aware", "Sim · latency-aware"], ["real", "Real · latency-aware"]];
  const settingOf = (sim, mode) => (!sim ? "real" : latOf(mode) === "latency-aware" ? "sim-aware" : "sim-free");
  const agentKey = (name) => (/molmo|π|pi0|vla/i.test(name) ? "vla" : ["astra", "argon", "opus", "fable"].find((k) => name.toLowerCase().includes(k)) || "other");
  const failCards = (() => {
    const out = [], ti = (t) => FL.items.findIndex((x) => x.key === t);
    const seen = new Set();
    (SR?.items || []).forEach((it, n) => ["sim", "real"].forEach((k, j) => {
      const m = it[k]; if (!m || seen.has(m.src)) return;
      seen.add(m.src);
      const real = k === "real" && !it.labels;
      const lab = it.labels?.[j] || (real ? "Real" : "Sim");
      out.push({ type: it.type, task: it.task, sim: !real, set: settingOf(!real, m.mode), robot: m.robot, rk: agentKey(m.robot),
        tag: lab, tagR: real || latOf(m.mode) === "latency-aware" ? "latency-aware · 12×" : `${latOf(m.mode)} · ${m.speed || "4×"}`,
        rate: real ? 12 / (parseFloat(m.speed) || 16) : latOf(m.mode) === "latency-aware" ? 12 / (parseFloat(m.speed) || 4) : 1, src: m.src, poster: m.poster, cap: m.note || it.cap, sub: `${m.robot} · ${m.mode}`, n, j });
    }));
    (RR?.failures?.items || []).forEach((it, n) => out.push({ type: it.type, task: it.task, sim: false, set: "real", robot: MODEL(it.robot), rk: agentKey(MODEL(it.robot)),
      tag: "Real", tagR: "latency-aware · 12×", rate: 12 / it.speed, src: it.src, poster: it.poster, cap: it.cap, sub: `${MODEL(it.robot)} · ${FL.realOnly}`, n: 1e4 + n, j: 0 }));
    (window.CONTENT_HAZARD?.items || []).forEach((it, n) => out.push({ type: "hazard", task: it.task, sim: false, set: "real", robot: MODEL(it.robot), rk: agentKey(MODEL(it.robot)),
      tag: "Real", tagR: "latency-aware · 4×", rate: 4 / it.speed, src: it.src, poster: it.poster, cap: it.cap, short: it.title, sub: "", n: 2e4 + n, j: 0 }));
    return out.sort((a, b) => ti(a.type) - ti(b.type) || FAIL_ORDER.indexOf(a.task) - FAIL_ORDER.indexOf(b.task) || a.n - b.n || a.j - b.j);
  })();
  const fseg = (id, label, opts) => `<label class="fsel"><span class="fsel-k">${label}</span><select id="${id}">${opts.map(([v, l]) => `<option value="${v}">${l}</option>`).join("")}</select></label>`;
  const failPanel = `<div class="cbx fxg" data-r>
      <div class="fsel-row">${fseg("fxg-types", "Failure type", [["all", "All failures"], ...FL.items.filter((x) => failCards.some((c) => c.type === x.key)).map((x) => [x.key, x.tab || x.name])])}
      ${fseg("fxg-tasks", "Task", [["all", "All tasks"], ...FAIL_ORDER.filter((t) => failCards.some((c) => c.task === t)).map((t) => [t, t])])}
      ${fseg("fxg-sets", "Setting", SETTINGS.filter(([v]) => v === "all" || failCards.some((c) => c.set === v)))}
      ${fseg("fxg-agents", "Agent", [["all", "All agents"], ...["astra", "argon", "opus", "fable", "vla"].filter((k) => failCards.some((c) => c.rk === k)).map((k) => [k, k === "vla" ? FL.vlaLabel : MODEL(k)])])}<span class="cbx-count"></span></div>
      <p class="fxg-line" hidden></p>
      <p class="cbx-none" hidden>${FL.none}</p>
      <div class="rf-grid cbx-grid">${failCards.map((c) => `<figure class="rf-card fxg-card" data-type="${c.type}" data-task="${c.task}" data-robot="${c.rk}" data-set="${c.set}">
        <div class="fx-vid${c.sim ? " is-sim" : ""}"><video src="${c.src}" poster="${c.poster}"${c.rate !== 1 ? ` data-rate="${c.rate}"` : ""} muted loop playsinline preload="none" aria-label="${c.task}: ${c.cap}"></video><span class="fx-tag">${c.tag}</span><span class="fx-tag fx-tag-r">${c.tagR}</span><span class="fx-meta">${c.task} · ${c.robot}</span></div>
        <figcaption><b>${(FL.items.find((x) => x.key === c.type) || {}).name || c.type}</b><span class="cap-short">${c.short || (FL.short || {})[c.cap] || c.cap}</span><span class="cap-full">${c.cap}</span></figcaption>
      </figure>`).join("")}</div>
    </div>`;

  const rwSetup = (L) => {
    const cap = (x1, y1, x2, y2) => `<path class="k-cap-o" d="M${x1} ${y1}L${x2} ${y2}"/><path class="k-cap-i" d="M${x1} ${y1}L${x2} ${y2}"/>`;
    return `<svg class="rws-svg" viewBox="0 0 400 250" role="img" aria-label="${L.robot} on the left and the ${L.human.toLowerCase()} on the right, both reaching into the ${L.space.toLowerCase()}; a ${L.head.toLowerCase()} above the robot and ${L.wrist.toLowerCase()} on its grippers.">
      <rect class="rws-table" x="100" y="46" width="200" height="164" rx="10"/>
      <text class="rws-in" x="200" y="203">${L.space}</text>
      <rect class="rws-item" x="176" y="100" width="48" height="26" rx="5"/><circle class="rws-item" cx="176" cy="160" r="9"/><circle class="rws-item" cx="224" cy="160" r="9"/>
      <g class="k-arm t-robot">${cap(62, 108, 138, 100)}<circle class="rws-cam" cx="142" cy="100" r="3.5"/></g>
      <g class="k-arm t-robot">${cap(62, 156, 146, 164)}<circle class="rws-cam" cx="150" cy="165" r="3.5"/></g>
      <rect class="k-body t-robot" x="40" y="86" width="24" height="92" rx="8"/>
      <rect class="rws-head" x="45" y="64" width="14" height="10" rx="2"/>
      <g class="k-arm is-human t-human">${cap(328, 112, 266, 104)}<circle class="k-hand" cx="264" cy="104" r="6"/></g>
      <g class="k-arm is-human t-human">${cap(328, 152, 258, 160)}<circle class="k-hand" cx="256" cy="160" r="6"/></g>
      <rect class="k-body t-human" x="324" y="98" width="22" height="66" rx="11"/>
      <circle class="k-head t-human" cx="335" cy="131" r="9"/>
      <text class="rws-lbl" x="52" y="198">${L.robot.replace(" robot", "")}</text><text class="rws-lbl rws-sub" x="52" y="212">robot</text>
      <text class="rws-lbl" x="335" y="198">${L.human}</text>
      <path class="rws-lead" d="M52 64V42"/><text class="rws-lbl rws-sub" x="52" y="36">${L.head}</text>
      <path class="rws-lead" d="M142 95V42"/><text class="rws-lbl rws-sub" x="142" y="36">${L.wrist}</text>
    </svg>`;
  };
  const rwOrder = (O) => {
    const y = (i) => 44 + i * 34;
    const L = 200, R = 330;
    const lines = O.sim.map((t, i) => { const j = O.real.indexOf(t); return `<path class="rwo-line${i !== j ? " is-swap" : ""}" d="M${L + 10} ${y(i) - 4}C${(L + R) / 2} ${y(i) - 4} ${(L + R) / 2} ${y(j) - 4} ${R - 10} ${y(j) - 4}"/>`; }).join("");
    return `<svg class="rwo-svg" viewBox="0 0 460 210" role="img" aria-label="${O.note}">
      <text class="rwo-h" x="${L}" y="16" text-anchor="end">${O.cols[0]}</text><text class="rwo-h" x="${R}" y="16">${O.cols[1]}</text>
      ${lines}
      ${O.sim.map((t, i) => `<text class="rwo-t${O.real.indexOf(t) !== i ? " is-swap" : ""}" x="${L}" y="${y(i)}" text-anchor="end">${t}</text>`).join("")}
      ${O.real.map((t, j) => `<text class="rwo-t${O.sim.indexOf(t) !== j ? " is-swap" : ""}" x="${R}" y="${y(j)}">${t}</text>`).join("")}
      <text class="rwo-k" x="0" y="${y(0)}">${O.top}</text><text class="rwo-k" x="0" y="${y(4)}">${O.bottom}</text>
      <path class="rwo-arrow" d="M8 ${y(0) + 10}V${y(4) - 16}"/><path class="rwo-arrow" d="M4 ${y(4) - 21}L8 ${y(4) - 15}L12 ${y(4) - 21}"/>
    </svg>`;
  };

  const RW = C.realWorld;
  const real = `<section class="pad" id="real"><div class="wrap">
    ${head({ n: 5, title: RW.kicker, claim: RW.claim, body: RW.body, badge: RW.badge })}
    <ul class="kr-stats is-2">${RW.stats.map((x) => `<li data-r><b>${x.value}</b><span>${x.label}</span></li>`).join("")}</ul>
    <div class="rwx" data-r>
      <figure class="rws">${rwSetup(RW.setup.labels)}<figcaption>${RW.setup.caption}</figcaption></figure>
      <div class="rwc">${[RW.compare.same, RW.compare.diff].map(([t, items], i) => `<div class="${i ? "is-diff" : ""}"><h3>${t}</h3><ul>${items.map((x) => `<li>${x}</li>`).join("")}</ul></div>`).join("")}</div>
    </div>
    <div class="rwo-row" data-r>
      <figure class="rwo">
        <figcaption><b>${RW.order.title}</b></figcaption>
        ${rwOrder(RW.order)}
        <p>${RW.order.note}</p>
      </figure>
      <ul class="rwr-points">${RW.points.map((x) => `<li>${x}</li>`).join("")}</ul>
    </div>
    <p class="kr-note">${RW.note}</p>
  </div></section>`;

  const resources = `<section class="pad" id="resources"><div class="wrap">
    ${head({ title: C.resources.kicker, claim: C.resources.heading })}
    <div class="rs-links">${C.resources.links.map((l) => l.href
      ? `<a class="rs-link" href="${l.href}"><b>${l.label}</b><span>Open</span></a>`
      : `<div class="rs-link"><b>${l.label}</b><span>${C.resources.pending}</span></div>`).join("")}</div>
    <p class="citation">${C.resources.citation}</p>
  </div>
  <footer class="foot"><div class="wrap foot-in">${wordmark()}<p>${C.resources.footer}</p></div></footer>
  </section>`;

  const K = C.contrib;
  const rowVisual = (r) => {
    if (r.kind === "tasks") return `<div class="cb-thumbs">${C.tasks.items.map((t, i) => `<button type="button" data-v="${i}" aria-label="${r.go}: ${t.name}"><img src="${r.thumbs[i]}" alt="" loading="lazy"><span class="ro-tag">${pad(i + 1)} ${t.name}</span></button>`).join("")}</div>`;
    if (r.kind === "human" && window.PARTNER && r.anim) return PARTNER.markup(r.anim);
    if (r.kind === "human") return `<div class="cr-human">
        <img src="${r.image}" alt="${r.alt}" loading="lazy">
        <ol>${(r.steps || C.benchmark.human.steps).map(([name, tone, line], i) => `<li class="t-${tone}"><b><span>${pad(i + 1)}</span>${name}</b><p>${line}</p></li>`).join("")}</ol>
      </div>`;
    if (r.kind === "modes" && window.MODES && r.anim) return MODES.markup(r.anim);
    if (r.kind === "modes") return `<table class="cr-modes">
        <thead><tr><th></th>${r.cols.map((c) => `<th scope="col">${c}</th>`).join("")}</tr></thead>
        <tbody>${r.rows.map(([k, note, cells]) => `<tr><th scope="row"><b>${k}</b><span>${note}</span></th>${cells.map((c) => `<td>${c}</td>`).join("")}</tr>`).join("")}</tbody>
      </table>`;
    if (r.kind === "real" && window.REALROW && r.cycle) return REALROW.markup(r.cycle);
    if (r.kind === "real") return `<div class="cr-pair" role="img" aria-label="${r.alt}">${r.pair.map(([src, tag]) => `<figure><img src="${src}" alt="" loading="lazy"><span class="ro-tag">${tag}</span></figure>`).join("")}</div>`;
    return "";
  };
  const setupFig = (s) => `<figure class="cr-setup"><img src="${s.src}" width="${s.w}" height="${s.h}" alt="${s.alt}" loading="lazy"><figcaption>${s.cap}</figcaption></figure>`;
  const contrib = `<section class="pad" id="benchmark-cards"><div class="wrap">
    ${head({ n: 1, title: K.kicker, claim: C.benchmark.heading })}
    <div class="cr">
      ${K.rows.map((r, i) => `<article class="cr-row is-${r.kind}${i % 2 ? " is-flip" : ""}">
        <div class="cr-text">
          <span class="cr-role">${r.role}</span>
          <h3>${r.title}</h3>
          <p>${r.body}</p>
          ${r.kind === "tasks" && !r.facts ? `<dl class="cb-chips">${C.benchmark.principles.map((p) => `<div title="${p.body}"><dt>${p.role}</dt><dd>${p.name}</dd></div>`).join("")}</dl>` : ""}
          ${r.facts ? `<dl class="cb-chips">${r.facts.map(([k, v]) => `<div><dt>${k}</dt><dd>${v}</dd></div>`).join("")}</dl>` : ""}
          ${r.setup ? rowVisual(r) : ""}
        </div>
        <div class="cr-media">${r.setup ? setupFig(r.setup) : rowVisual(r)}</div>
      </article>`).join("")}
    </div>
    <details class="abs-bar cb-more">
      <summary><span class="abs-h">${K.more}</span><span class="abs-cta">${K.moreCta || "Show the table"}</span><i aria-hidden="true"></i></summary>
      <div class="abs-in">${matrix}</div>
    </details>
  </div></section>`;

  const CB = window.CONTENT_CONTRIB || null;
  const contribPanel = CB?.items?.length ? `<div class="cbx" data-r>
      <div class="fsel-row">${fseg("cbx-tabs", "Task", [["all", CB.all], ...C.tasks.items.map((t) => [t.name, t.name])].filter(([v]) => v === "all" || CB.items.some((it) => it.task === v)))}
      ${fseg("cbx-sets", "Setting", SETTINGS.filter(([v]) => v === "all" || CB.items.some((it) => settingOf(it.side === "sim", it.mode) === v)))}
      ${fseg("cbx-agents", "Agent", [["all", CB.allAgents], ...["astra", "argon", "opus", "fable"].filter((k) => CB.items.some((it) => it.robot === k)).map((k) => [k, MODEL(k)])])}
      ${new Set(CB.items.map((it) => it.kind || "subtask")).size > 1 ? fseg("cbx-kinds", "Kind", CB.kinds.map(([v, l]) => [v, v === "all" ? "All kinds" : l])) : ""}<span class="cbx-count"></span></div>
      <p class="cbx-none" hidden>${CB.none}</p>
      <div class="rf-grid cbx-grid">${CB.items.map((it) => `<figure class="rf-card cbx-card" data-task="${it.task}" data-robot="${it.robot}" data-kind="${it.kind || "subtask"}" data-set="${settingOf(it.side === "sim", it.mode)}">
        <div class="fx-vid${it.side === "sim" ? " is-sim" : ""}"><video src="${it.src}" poster="${it.poster}"${it.side === "real" || latOf(it.mode) === "latency-aware" ? ` data-rate="${12 / it.speed}"` : ""} muted loop playsinline preload="none" aria-label="${it.task}: ${it.cap}"></video><span class="fx-tag">${it.side === "sim" ? CB.sim : CB.real}</span><span class="fx-tag fx-tag-r">${it.side === "sim" && latOf(it.mode) !== "latency-aware" ? `${latOf(it.mode)} · ${it.speed}×` : "latency-aware · 12×"}</span><span class="fx-meta">${it.task} · ${MODEL(it.robot)}</span></div>
        <figcaption><b>${it.subtask}</b><span class="cap-full">${it.cap}</span></figcaption>
      </figure>`).join("")}</div>
    </div>` : "";
  const nFail = failCards.length, nContrib = (CB?.items || []).length;
  const clipsSec = `<section class="pad" id="failures"><div class="wrap">
    ${head({ n: 4, title: "Robot Failures and Contributions", claim: "Where the robots fail, and what they <em>do</em> get done." })}
    <div class="bx-switch" role="tablist" aria-label="Clips">
      <button type="button" role="tab" data-p="fail" aria-selected="true"><i class="bx-ic" aria-hidden="true"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M10.3 3.9 1.8 18.5a2 2 0 0 0 1.7 3h17a2 2 0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0z"/><path d="M12 9v4.5M12 17.5h.01"/></svg></i><span class="bx-t"><b>Robot failures</b><small>Where they go wrong, some of it unsafe</small></span><span class="bx-n"><strong>${nFail}</strong>clips</span></button>
      ${nContrib ? `<button type="button" role="tab" data-p="contrib" aria-selected="false"><i class="bx-ic" aria-hidden="true"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="9.5"/><path d="m7.8 12.3 2.8 2.8 5.6-5.8"/></svg></i><span class="bx-t"><b>Robot contributions</b><small>Subtasks they finish on their own</small></span><span class="bx-n"><strong>${nContrib}</strong>clips</span></button>` : ""}
    </div>
    <div class="bx-panel is-fail" data-p="fail" role="tabpanel">
      <p class="bx-lead">Manipulation, planning and latency failures compound, and some become unsafe for the person.</p>
      ${failPanel}
    </div>
    ${nContrib ? `<div class="bx-panel is-contrib" id="contrib" data-p="contrib" role="tabpanel" hidden>
      <p class="bx-lead">${CB.body}</p>
      ${contribPanel}
    </div>` : ""}
  </div></section>`;

  const HZ = window.CONTENT_HAZARD || null, HZ_X = 4;
  const hazardSec = HZ?.items?.length ? `<section class="pad" id="hazards"><div class="wrap">
    ${head({ n: 6, title: HZ.kicker, claim: HZ.claim, body: HZ.body })}
    <div class="cbx hzx" data-r>
      <div class="fsel-row">${fseg("hzx-tasks", "Task", [["all", "All tasks"], ...C.tasks.items.map((t) => [t.name, t.name])].filter(([v]) => v === "all" || HZ.items.some((it) => it.task === v)))}
      ${fseg("hzx-agents", "Agent", [["all", "All agents"], ...["astra", "argon", "opus", "fable", "vla"].filter((k) => HZ.items.some((it) => agentKey(MODEL(it.robot)) === k)).map((k) => [k, k === "vla" ? FL.vlaLabel : MODEL(k)])])}<span class="cbx-count"></span></div>
      <p class="cbx-none" hidden>No clip for this task and agent.</p>
    <div class="rf-grid cbx-grid hz-grid">${HZ.items.map((it) => `<figure class="rf-card hz-card" data-task="${it.task}" data-robot="${agentKey(MODEL(it.robot))}">
      <div class="fx-vid"><video src="${it.src}" poster="${it.poster}" data-rate="${HZ_X / it.speed}" muted loop playsinline preload="none" aria-label="${it.task}: ${it.title}"></video><span class="fx-tag">${HZ.tag}</span><span class="fx-tag fx-tag-r">${latOf(it.mode)} · ${HZ_X}×</span><span class="fx-meta">${it.task} · ${MODEL(it.robot)}</span></div>
      <figcaption><b>${it.title}</b><span class="cap-full">${it.cap}</span></figcaption>
    </figure>`).join("")}</div>
    </div>
  </div></section>` : "";

  $("#app").innerHTML = `
    <nav class="nav" aria-label="Sections"><div class="wrap nav-in">
      <a class="nav-wm" href="#top" aria-label="Back to top">${wordmark()}</a>
      <p class="nav-cap" aria-hidden="true">Contents</p>
      <ul>${navItems.map(([l, id, n, top]) => `<li${top ? "" : ' class="is-minor"'}><a href="#${id}"><span>${l}</span></a></li>`).join("")}</ul>
    </div></nav>
    <main>${hero}${tldr}${demos}${abstractSec}${contrib}${tasks}${results}${clipsSec}${resources}</main>`;


  $$(".tex").forEach((el) => {
    if (window.katex) katex.render(el.dataset.tex, el, { displayMode: true, throwOnError: false });
  });


  if ($("#fig1")) TEASER.wire($("#fig1"), TEASER_DATA);
  if ($("#ov")) FIG.overview.init($("#ov"), C.overview);
  if ($("#dl")) FIG.decision.init($("#dl"));

  const rootScale = () => parseFloat(getComputedStyle(document.documentElement).fontSize) / 16;


  document.addEventListener("click", (e) => {
    const link = e.target.closest('a[href^="#"]');
    if (!link) return;
    e.preventDefault();
    const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
    $(link.getAttribute("href")).scrollIntoView({ behavior: reduced ? "auto" : "smooth" });
    history.pushState(null, "", link.getAttribute("href"));
  });


  const segment = (el, onChange) => {
    if (el.tagName === "SELECT") { el.addEventListener("change", () => onChange(el.value)); return; }
    el.addEventListener("click", (e) => {
      const b = e.target.closest("button");
      if (!b) return;
      $$("button", el).forEach((x) => x.setAttribute("aria-pressed", x === b));
      onChange(b.dataset.v);
    });
  };

  const scrubber = (el, seek) => {
    let dragging = false;
    const at = (e) => {
      const r = el.getBoundingClientRect();
      return clamp((e.clientX - r.left) / r.width, 0, 1);
    };
    el.addEventListener("pointerdown", (e) => {
      dragging = true;
      el.setPointerCapture(e.pointerId);
      el.classList.add("is-drag");
      seek(at(e));
    });
    el.addEventListener("pointermove", (e) => { if (dragging) seek(at(e)); });
    const end = () => { dragging = false; el.classList.remove("is-drag"); };
    el.addEventListener("pointerup", end);
    el.addEventListener("pointercancel", end);
    el.addEventListener("keydown", (e) => {
      const step = { ArrowRight: 0.05, ArrowLeft: -0.05 }[e.key];
      if (step == null) return;
      e.preventDefault();
      seek(clamp(Number(el.style.getPropertyValue("--p") || 0) + step, 0, 1));
    });
  };
  const showPosition = (el, f) => {
    el.style.setProperty("--p", f);
    el.setAttribute("aria-valuenow", Math.round(f * 100));
  };

  const taskPanels = $$(".task");
  let restartTask = () => {};
  segment($("#task-tabs"), (v) => {
    taskPanels.forEach((el, i) => { el.hidden = i !== Number(v); });
    $$(".ro-task-line").forEach((el, i) => { el.hidden = i !== Number(v); });
    restartTask(Number(v));
    const ri = (RR?.rollouts?.items || []).findIndex((it) => it.task === C.tasks.items[Number(v)]?.name);
    if (ri >= 0) $(`#rr-tabs button[data-v="${ri}"]`)?.click();
    ScrollTrigger.refresh();
  });


  const playMuted = (v) => { v.muted = true; return v.play().catch(() => {}); };
  const videoObserver = new IntersectionObserver((entries) => {
    entries.forEach((e) => {
      if (!e.isIntersecting) e.target.pause();
      else if (!e.target.dataset.held) playMuted(e.target);
    });
  }, { threshold: 0.35 });


  (function realPlayers() {
    const arts = $$(".rr-task");
    if (!arts.length) return;
    const at = (x) => `${Math.floor(x / 60)}:${pad(Math.floor(x % 60))}`;
    const who = RR.rollouts.who;
    const ks = arts.map((el, i) => ({ el, it: RR.rollouts.items[i], comm: "on", clip: RR.rollouts.items[i].clips.on, v: $("video", el), log: $(".ro-log", el), count: $(".ro-count", el), play: $(".ro-play", el), track: $(".ro-track", el), shown: 0 }));
    const sync = (k) => {
      const d = k.v.duration, t = k.v.currentTime, lines = k.clip.dialogue;
      if (Number.isFinite(d) && d > 0) showPosition(k.track, t / d);
      const due = lines.filter(([a0]) => a0 <= t + 0.05).length;
      if (due < k.shown) { k.log.innerHTML = ""; k.shown = 0; }
      for (; k.shown < due; k.shown += 1) {
        const [, w, tt, text, x] = lines[k.shown];
        const li = document.createElement("li");
        li.className = `ro-msg is-${w}`;
        li.innerHTML = `<p class="ro-meta"><b>${who[w]}</b><span>${at(tt)}${x && x.ko ? ` · ${RR.rollouts.translated}` : ""}</span></p><p>${text}</p>`;
        k.log.append(li);
        k.log.scrollTo({ top: k.log.scrollHeight, behavior: "smooth" });
      }
      k.count.textContent = lines.length ? `${k.shown} / ${lines.length}` : "";
      if (!lines.length && !k.log.children.length) k.log.innerHTML = `<li class="ro-empty">${RR.rollouts.silent}</li>`;
    };
    const load = (k) => {
      k.clip = k.it.clips[k.comm] || k.it.clips.on;
      k.v.src = k.clip.src; k.v.poster = k.clip.poster;
      $(".rr-speed", k.el).textContent = `${RR.rollouts.tag} · ${k.clip.speed}×`;
      k.log.innerHTML = ""; k.shown = 0; k.v.currentTime = 0;
      if (!k.v.dataset.held && !k.el.hidden) playMuted(k.v);
      sync(k);
    };
    const state = (k) => { k.play.classList.toggle("is-playing", !k.v.paused); k.play.setAttribute("aria-label", k.v.paused ? "Play" : "Pause"); };
    ks.forEach((k) => {
      ["timeupdate", "seeked", "loadedmetadata"].forEach((e) => k.v.addEventListener(e, () => sync(k)));
      ["play", "pause"].forEach((e) => k.v.addEventListener(e, () => state(k)));
      k.play.addEventListener("click", () => {
        if (k.v.paused) { delete k.v.dataset.held; playMuted(k.v); } else { k.v.dataset.held = "1"; k.v.pause(); }
      });
      scrubber(k.track, (f) => { if (Number.isFinite(k.v.duration)) { k.v.currentTime = f * k.v.duration; sync(k); } });
      videoObserver.observe(k.v);
      segment($(".rr-comm", k.el), (m) => { k.comm = m; load(k); });
      sync(k);
    });
    segment($("#rr-tabs"), (v) => {
      ks.forEach((k, i) => {
        const on = i === Number(v);
        k.el.hidden = !on;
        if (!on) k.v.pause();
        else { k.v.currentTime = 0; k.log.innerHTML = ""; k.shown = 0; if (!k.v.dataset.held) playMuted(k.v); sync(k); }
      });
      ScrollTrigger.refresh();
    });
  })();

  $$(".rf-card video, .pt-fig video").forEach((v) => {
    if (v.dataset.rate) { v.defaultPlaybackRate = Number(v.dataset.rate); v.playbackRate = Number(v.dataset.rate); }
    videoObserver.observe(v);
  });

  (function clipZoom() {
    const cards = $$(".rf-card");
    if (!cards.length) return;
    const box = document.createElement("dialog");
    box.className = "zoom";
    box.innerHTML = `<div class="zoom-in"><button type="button" class="zoom-x" aria-label="Close">×</button><div class="zoom-vid"><video muted loop playsinline controls></video><span class="fx-tag"></span><span class="fx-tag fx-tag-r"></span><span class="fx-meta"></span></div><p class="zoom-cap"></p></div>`;
    document.body.append(box);
    const zv = $("video", box);
    const close = () => { zv.pause(); box.close(); };
    $(".zoom-x", box).addEventListener("click", close);
    box.addEventListener("click", (e) => { if (e.target === box) close(); });
    box.addEventListener("close", () => zv.pause());
    cards.forEach((c) => {
      const v = $("video", c);
      v.closest(".fx-vid").classList.add("is-zoomable");
      v.closest(".fx-vid").addEventListener("click", () => {
        zv.src = v.currentSrc || v.src; zv.poster = v.poster;
        const r = Number(v.dataset.rate) || 1;
        zv.defaultPlaybackRate = r; zv.playbackRate = r;
        $(".zoom-vid", box).classList.toggle("is-sim", v.closest(".fx-vid").classList.contains("is-sim"));
        $(".fx-tag", box).textContent = $(".fx-tag", c)?.textContent || "";
        $(".fx-tag-r", box).textContent = $(".fx-tag-r", c)?.textContent || "";
        $(".fx-meta", box).textContent = $(".fx-meta", c)?.textContent || "";
        $(".zoom-cap", box).innerHTML = $("figcaption", c)?.innerHTML || "";
        box.showModal();
        zv.currentTime = 0; zv.playbackRate = r; playMuted(zv);
      });
    });
  })();

  const PAGE = 8;
  const arrow = (d) => `<svg viewBox="0 0 24 24" aria-hidden="true"><path d="${d}"/></svg>`;
  const gridCols = (grid) => getComputedStyle(grid).gridTemplateColumns.split(" ").filter(Boolean).length || 1;
  const simTopOrder = (matched, cols) => {
    const sims = matched.filter((c) => c.dataset.set !== "real"), reals = matched.filter((c) => c.dataset.set === "real"), out = [];
    while (sims.length || reals.length) {
      const s = sims.splice(0, cols), r = reals.splice(0, cols);
      const page = [...s, ...r];
      while (page.length < 2 * cols && (sims.length || reals.length)) page.push(...(reals.length ? reals : sims).splice(0, 1));
      out.push(...page);
    }
    return out;
  };
  const pager = (grid, countEl, opts = {}) => {
    let size = PAGE;
    const bar = document.createElement("div");
    bar.className = "cbx-stage";
    grid.before(bar);
    bar.append(grid);
    bar.insertAdjacentHTML("beforeend", `<button type="button" class="cbx-arrow is-prev" data-d="-1" aria-label="Previous 8 clips">${arrow("M15 5l-7 7 7 7")}</button><button type="button" class="cbx-arrow is-next" data-d="1" aria-label="Next 8 clips">${arrow("M9 5l7 7-7 7")}</button>`);
    const pos = document.createElement("span");
    pos.className = "cbx-pos"; pos.setAttribute("aria-live", "polite");
    countEl.after(pos);
    let page = 0, list = [], matchedNow = [];
    const pages = () => Math.max(1, Math.ceil(list.length / size));
    const draw = () => {
      list.forEach((c, i) => { c.hidden = Math.floor(i / size) !== page; if (c.hidden) $("video", c).pause(); });
      const many = list.length > size;
      $$(".cbx-arrow", bar).forEach((b) => { b.hidden = !many; });
      pos.hidden = !many;
      const a = page * size + 1, b = Math.min(list.length, (page + 1) * size);
      pos.textContent = `showing ${a}–${b}`;
      $("[data-d='-1']", bar).disabled = page === 0;
      $("[data-d='1']", bar).disabled = page >= pages() - 1;
      ScrollTrigger.refresh();
    };
    bar.addEventListener("click", (e) => {
      const b = e.target.closest(".cbx-arrow"); if (!b || b.disabled) return;
      page = Math.min(pages() - 1, Math.max(0, page + Number(b.dataset.d)));
      draw();
      const top = grid.getBoundingClientRect().top;
      if (top < 0) grid.scrollIntoView({ block: "start", behavior: "smooth" });
      list.slice(page * size, (page + 1) * size).forEach((c) => { const v = $("video", c); if (!v.dataset.held && v.getBoundingClientRect().top < innerHeight) playMuted(v); });
    });
    const arrange = () => {
      if (!opts.simTop) { list = matchedNow; size = PAGE; return; }
      const cols = gridCols(grid);
      size = 2 * cols;
      list = simTopOrder(matchedNow, cols);
      list.forEach((c) => grid.append(c));
    };
    if (opts.simTop) {
      let cols = 0;
      addEventListener("resize", () => { const n = gridCols(grid); if (n !== cols && matchedNow.length) { cols = n; arrange(); page = 0; draw(); } });
    }
    return (matched) => { matchedNow = matched; arrange(); page = 0; draw(); };
  };

  (function contribGrid() {
    const tabs = $("#cbx-tabs");
    if (!tabs) return;
    const cards = $$(".cbx-card"), none = $(".cbx-none");
    cards.forEach((c) => videoObserver.observe($("video", c)));
    const f = { task: "all", robot: "all", kind: "all", set: "all" };
    const show = pager($("#contrib .cbx-grid"), $("#contrib .cbx-count"), { simTop: true });
    const apply = () => {
      const m = [];
      cards.forEach((c) => {
        const on = (f.task === "all" || c.dataset.task === f.task) && (f.robot === "all" || c.dataset.robot === f.robot) && (f.kind === "all" || c.dataset.kind === f.kind) && (f.set === "all" || c.dataset.set === f.set);
        c.hidden = !on; if (on) m.push(c);
        if (!on) $("video", c).pause();
      });
      const n = m.length;
      show(m);
      none.hidden = n > 0;
      $("#contrib .cbx-count").textContent = `${n} ${n === 1 ? CB.clip : CB.clips}`;
      ScrollTrigger.refresh();
    };
    segment(tabs, (v) => { f.task = v; apply(); });
    segment($("#cbx-agents"), (v) => { f.robot = v; apply(); });
    if ($("#cbx-kinds")) segment($("#cbx-kinds"), (v) => { f.kind = v; apply(); });
    segment($("#cbx-sets"), (v) => { f.set = v; apply(); });
    apply();
  })();

  (function hazardGrid() {
    const root = $("#hazards .hzx");
    if (!root) return;
    const cards = $$(".hz-card", root), none = $(".cbx-none", root), count = $(".cbx-count", root);
    const f = { task: "all", robot: "all" };
    const show = pager($(".cbx-grid", root), count);
    const apply = () => {
      const m = [];
      cards.forEach((c) => {
        const on = (f.task === "all" || c.dataset.task === f.task) && (f.robot === "all" || c.dataset.robot === f.robot);
        c.hidden = !on;
        if (on) m.push(c); else $("video", c).pause();
      });
      show(m);
      none.hidden = m.length > 0;
      count.textContent = `${m.length} ${m.length === 1 ? "clip" : "clips"}`;
      ScrollTrigger.refresh();
    };
    segment($("#hzx-tasks", root), (v) => { f.task = v; apply(); });
    segment($("#hzx-agents", root), (v) => { f.robot = v; apply(); });
    apply();
  })();

  (function clipSwitch() {
    const sw = document.querySelector("#failures .bx-switch");
    if (!sw) return;
    sw.addEventListener("click", (e) => {
      const b = e.target.closest("button");
      if (!b) return;
      sw.querySelectorAll("button").forEach((x) => x.setAttribute("aria-selected", String(x === b)));
      document.querySelectorAll("#failures .bx-panel").forEach((p) => {
        p.hidden = p.dataset.p !== b.dataset.p;
        if (p.hidden) p.querySelectorAll("video").forEach((v) => v.pause());
      });
      window.dispatchEvent(new Event("resize"));
      ScrollTrigger.refresh();
    });
  })();


  (function taskPlayers() {
    const T = C.tasks;
    const TL = T.timeline;
    const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
    const INTRO = 2;
    const STEP = 1.6;
    const HOLD = 3;
    const clockText = (s) => `${Math.floor(s / 60)}:${pad(Math.floor(s % 60))}`;


    const humanBlocks = [];
    for (let t = 0; t < TL.span;) for (const d of TL.human) { humanBlocks.push([t, t + d]); t += d + TL.pause; }
    const period = Math.max(TL.every, TL.latency);
    const wallSpan = (lat) => (lat === "aware" ? TL.span : (TL.span / TL.every) * (TL.latency + TL.every));
    const position = (lat, wall) => {
      if (lat === "aware") {
        const into = (wall - TL.latency) % period;
        return { sim: wall, thinking: true, moving: wall >= TL.latency && into < Math.min(TL.motion, period) };
      }
      const cycle = TL.latency + TL.every;
      const n = Math.floor(wall / cycle);
      const into = wall - n * cycle;
      return { sim: Math.min(TL.span, n * TL.every + clamp(into - TL.latency, 0, TL.every)), thinking: into < TL.latency, moving: into >= TL.latency };
    };
    let colors = null;
    const color = (name) => {
      if (!colors) colors = {};
      if (!(name in colors)) colors[name] = getComputedStyle(document.body).getPropertyValue(name);
      return colors[name];
    };
    document.addEventListener("themechange", () => { colors = null; });

    const drawTimeline = (k, frac) => {
      const cv = k.canvas;
      const { width: W, height: H } = cv.getBoundingClientRect();
      if (!W) return;
      const dpr = Math.min(2, window.devicePixelRatio || 1);
      if (cv.width !== Math.round(W * dpr) || cv.height !== Math.round(H * dpr)) {
        cv.width = Math.round(W * dpr);
        cv.height = Math.round(H * dpr);
      }
      const ctx = cv.getContext("2d");
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      const s = rootScale();
      const wall = clamp(frac, 0, 1) * wallSpan(k.lat);
      const { sim, thinking, moving } = position(k.lat, wall);
      const left = 46 * s;
      const laneH = 14 * s;
      const hy = 2 * s;
      const ry = hy + laneH + 8 * s;
      const X = (t) => left + (t / TL.span) * (W - left - 2);
      const bar = (x, y, w, h) => {
        const width = Math.max(w, 0.5);
        ctx.beginPath();
        ctx.roundRect(x, y, width, h, Math.min(2, width / 2));
        ctx.fill();
      };

      ctx.clearRect(0, 0, W, H);
      ctx.font = `500 ${10 * s}px "Geist Mono", monospace`;
      ctx.textBaseline = "middle";
      for (let t = 0; t <= TL.span; t += 10) {
        ctx.fillStyle = color("--line");
        ctx.fillRect(X(t), hy, 1, ry + laneH - hy);
        ctx.fillStyle = color("--muted");
        ctx.textAlign = t === 0 ? "left" : t + 10 > TL.span ? "right" : "center";
        ctx.fillText(`${t}s`, X(t), ry + laneH + 10 * s);
      }
      ctx.textAlign = "left";
      ctx.fillStyle = color("--human");
      ctx.fillText(TL.lanes.human, 0, hy + laneH / 2);
      ctx.fillStyle = color("--robot");
      ctx.fillText(TL.lanes.robot, 0, ry + laneH / 2);

      ctx.fillStyle = color("--f-human");
      for (const [a, b] of humanBlocks) {
        const e = Math.min(b, TL.span);
        ctx.globalAlpha = 0.18;
        bar(X(a), hy, X(e) - X(a), laneH);
        ctx.globalAlpha = 1;
        if (Math.min(sim, e) > a) bar(X(a), hy, X(Math.min(sim, e)) - X(a), laneH);
      }
      if (k.lat === "aware") {
        for (let t = 0; t < sim; t += period) {
          ctx.fillStyle = color("--f-think");
          bar(X(t) + 1, ry, X(Math.min(t + TL.latency, sim)) - X(t) - 2, laneH * 0.42);
          if (sim > t + TL.latency) {
            ctx.fillStyle = color("--f-robot");
            bar(X(t + TL.latency), ry + laneH * 0.5, X(Math.min(t + TL.latency + Math.min(TL.motion, period), sim)) - X(t + TL.latency), laneH * 0.5);
          }
        }
      } else {
        ctx.fillStyle = color("--f-robot");
        bar(X(0), ry, X(sim) - X(0), laneH);
        ctx.fillStyle = color("--f-tomato");
        for (let t = 0; t <= sim; t += TL.every) ctx.fillRect(X(t) - 0.75, ry - 2, 1.5, laneH + 4);
      }
      const frozen = k.lat === "free" && thinking;
      ctx.strokeStyle = frozen ? color("--tomato") : color("--fg");
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(X(sim), hy - 2);
      ctx.lineTo(X(sim), ry + laneH + 2);
      ctx.stroke();

      const st = TL.states;
      const text = `${TL.read.sim} ${clockText(sim)} · ${TL.read.wall} ${clockText(wall)} · ${k.lat === "aware" ? (moving ? st.thinkMove : st.think) : frozen ? st.paused : st.running}`;
      if (text !== k.readText) {
        k.readText = text;
        k.read.textContent = text;
        k.read.classList.toggle("is-paused", frozen);
      }
    };

    const tasks = T.items.map((t, i) => {
      const el = taskPanels[i];
      const steps = t.flow.steps.length * (t.sync?.rounds ?? 1);
      const intro = t.sync?.intro ?? INTRO;
      return {
        t, el, steps, intro,
        tf: $(".tf", el), slot: $(".tp-media", el), log: $(".ro-log", el), count: $(".ro-count", el),
        canvas: $(".tl-canvas", el), read: $(".tl-read", el), modeTag: $(".tl-mode", el), meta: $(".tp-meta", el),
        play: $(".ro-play", el), track: $(".ro-track", el), speed: $(".tp-speed", el),
        lat: T.switches.lat.options[0][0], comm: T.switches.comm.options[0][0],
        clip: null, video: null, length: intro + (steps + 1) * STEP + HOLD,
        clock: 0, held: false, rate: 1, phase: null, shown: 0, said: 0, readText: "",
      };
    });

    const phaseAt = (k, time, d) => {
      if (k.video && k.clip?.at) return Math.min(k.steps, k.clip.at.filter((a) => time >= a).length - 1);
      if (time < k.intro) return -1;
      const per = k.video ? (d - k.intro) / (k.steps + 1) : STEP;
      return Math.min(k.steps, Math.floor((time - k.intro) / per));
    };
    const duration = (k) => {
      if (!k.video) return k.length;
      return k.video.readyState > 0 && Number.isFinite(k.video.duration) ? k.video.duration : null;
    };

    const follow = (k) => k.log.scrollTo({ top: k.log.scrollHeight, behavior: reduced ? "auto" : "smooth" });
    const syncChat = (k, time) => {
      const lines = k.clip?.dialogue;
      if (!lines) return;
      const due = lines.filter(([a]) => a <= time + 0.05).length;
      if (due < k.shown) { k.log.innerHTML = ""; k.shown = 0; }
      for (; k.shown < due; k.shown += 1) {
        const [, who, sim, text] = lines[k.shown];
        const li = document.createElement("li");
        li.className = `ro-msg is-${who}`;
        li.innerHTML = `<p class="ro-meta"><b>${k.clip.who[who]}</b><span>${clockText(sim)}</span></p><p>${text}</p>`;
        k.log.append(li);
      }
      k.count.textContent = lines.length ? `${k.shown} / ${lines.length}` : "";
      if (k.shown !== k.said) { k.said = k.shown; follow(k); }
    };

    const show = (k) => {
      const d = duration(k);
      if (d == null) return;
      const time = k.video ? k.video.currentTime : k.clock;
      const phase = phaseAt(k, time, d);
      if (phase !== k.phase) {
        k.phase = phase;
        if (k.tf) FIG.taskPhase(k.tf, k.t, phase);
      }
      showPosition(k.track, time / d);
      syncChat(k, time);
      drawTimeline(k, time / d);
    };

    const state = (k) => {
      const paused = k.video ? k.video.paused : k.held;
      k.play.classList.toggle("is-playing", !paused);
      k.play.setAttribute("aria-label", paused ? "Play" : "Pause");
    };

    const open = (k) => {
      const names = T.modeNames;
      const mode = `${names[k.lat]} · ${names[k.comm]}`;
      const id = k.t.clips?.[`${k.lat}-${k.comm}`];
      k.clip = id ? C.rollouts[id] : null;
      if (k.video) { videoObserver.unobserve(k.video); k.video.pause(); }
      k.slot.innerHTML = k.clip
        ? `${media({ src: k.clip.src, poster: k.clip.poster, label: k.clip.label })}<span class="ro-tag">${T.simTag || "Sim"} · ${(k.clip.speeds || []).find(([r]) => r === 1)?.[1] || "4×"}</span><span class="ro-tag ro-model">${T.models[k.clip.robot] || k.clip.robot}</span>`
        : media({ src: "", poster: k.t.poster, label: `${k.t.name}: ${mode}`, spec: T.pending });
      k.video = $("video", k.slot);
      k.meta.textContent = "";
      k.meta.hidden = true;
      k.modeTag.textContent = mode;
      k.rate = 1;
      k.speed.innerHTML = "";
      k.shown = 0;
      k.said = 0;
      k.phase = null;
      k.readText = "";
      k.log.innerHTML = !k.clip ? `<li class="ro-empty">${T.chat.none}</li>` : k.clip.dialogue?.length ? "" : `<li class="ro-empty">${T.chat.off}</li>`;
      k.count.textContent = "";
      k.clock = reduced ? k.intro + k.steps * STEP : 0;
      if (k.video) {
        const v = k.video;
        if (k.held) v.dataset.held = "1";
        v.addEventListener("play", () => state(k));
        v.addEventListener("pause", () => state(k));
        v.addEventListener("loadedmetadata", () => show(k));
        videoObserver.observe(v);
      }
      state(k);
      show(k);
    };

    tasks.forEach((k) => {
      k.play.addEventListener("click", () => {
        k.held = !(k.video ? k.video.paused : k.held);
        if (k.video) {
          if (k.held) { k.video.dataset.held = "1"; k.video.pause(); }
          else { delete k.video.dataset.held; playMuted(k.video); }
        }
        state(k);
      });
      segment($(".tp-lat", k.el), (v) => { k.lat = v; open(k); });
      segment($(".tp-comm", k.el), (v) => { k.comm = v; open(k); });
      segment(k.speed, (v) => {
        k.rate = Number(v);
        if (k.video) k.video.playbackRate = k.rate;
      });
      scrubber(k.track, (f) => {
        const d = duration(k);
        if (d == null) return;
        if (k.video) k.video.currentTime = f * d;
        else k.clock = f * d;
        show(k);
      });
      open(k);
    });

    restartTask = (i) => {
      tasks.forEach((k, j) => { if (j !== i && k.video) k.video.pause(); });
      const k = tasks[i];
      if (!reduced) k.clock = 0;
      k.phase = null;
      if (k.video) {
        k.video.currentTime = 0;
        if (!k.held) playMuted(k.video);
      }
      show(k);
    };

    let visible = false;
    new IntersectionObserver(([e]) => { visible = e.isIntersecting; }, { threshold: 0.05 }).observe($(".tasks-panel"));
    let near = false;
    const buffer = () => {
      const k = tasks.find((x) => !x.el.hidden);
      if (!near || !k || !k.video || k.video.preload === "auto") return;
      k.video.preload = "auto";
      if (k.video.readyState === 0 && k.video.paused) k.video.load();
    };
    new IntersectionObserver(([e]) => { near = e.isIntersecting; buffer(); }, { rootMargin: "100% 0px" }).observe($(".tasks-panel"));

    let prev = performance.now();
    const loop = (now) => {
      const dt = Math.min(0.1, (now - prev) / 1000);
      prev = now;
      const k = tasks.find((x) => !x.el.hidden);
      if (k && visible) {
        if (!k.video && !k.held && !reduced) k.clock = (k.clock + dt * k.rate) % k.length;
        buffer();
        show(k);
      }
      requestAnimationFrame(loop);
    };
    requestAnimationFrame(loop);
  })();



  (function raceLines() {
    const D = window.LEADERBOARD;
    const ol = $("#kr-race");
    if (!ol) return;
    const ids = D.tasks.map((t) => t.id);
    const mean = (a) => a.reduce((x, y) => x + y, 0) / a.length;
    const ratio = (t) => KR.ref[t][1] / KR.ref[t][0];
    const team = (m) => mean(ids.flatMap((t) => D.sb[t][m].map(([S]) => 1 - S * (1 - ratio(t)))));
    const times = [mean(ids.map(ratio)), 1, team("free-on"), team("aware-on")];
    const order = times.map((_, i) => i).sort((a, b) => times[a] - times[b]);
    const lis = [...ol.children];
    lis.forEach((li, i) => {
      li.style.setProperty("--t", times[i].toFixed(3));
      li.querySelector(".kr-rank").textContent = KR.ranks[order.indexOf(i)];
    });
    const still = matchMedia("(prefers-reduced-motion: reduce)").matches;
    const SEC = 3;
    let timers = [];
    const run = () => {
      timers.forEach(clearTimeout);
      ol.classList.remove("is-run");
      lis.forEach((li) => li.classList.remove("is-done"));
      void ol.offsetWidth;
      ol.classList.add("is-run");
      timers = lis.map((li, i) => setTimeout(() => li.classList.add("is-done"), still ? 0 : times[i] * SEC * 1000));
    };
    ol.style.setProperty("--sec", `${SEC}s`);
    if (still) run();
    else new IntersectionObserver(([e], obs) => { if (e.isIntersecting) { obs.disconnect(); run(); } }, { threshold: 0.6 }).observe(ol);
    $("#kr-replay").addEventListener("click", run);
  })();

  (function wBars() {
    const segs = $$("#wb-rows .wb-track i");
    if (!segs.length || $(".wb").hidden) return;
    const MAX = 60;
    const grow = () => segs.forEach((el, i) => {
      el.style.transitionDelay = `${Math.floor(i / 3) * 120 + (i % 3) * 60}ms`;
      el.style.width = `${(Number(el.dataset.w) / MAX) * 100}%`;
    });
    if (matchMedia("(prefers-reduced-motion: reduce)").matches) { grow(); return; }
    new IntersectionObserver(([e], obs) => {
      if (!e.isIntersecting) return;
      obs.disconnect();
      grow();
    }, { threshold: 0.35 }).observe($("#wb-rows"));
  })();

  const heroVideo = $(".hero-media video");
  if (heroVideo) {
    const startHero = () => {
      if (heroVideo.dataset.started) return;
      heroVideo.dataset.started = "1";
      heroVideo.autoplay = true;
      heroVideo.preload = "auto";
      playMuted(heroVideo);
      heroVideo.addEventListener("canplay", () => { if (heroVideo.paused) playMuted(heroVideo); }, { once: true });
      videoObserver.observe(heroVideo);
    };
    if (heroVideo.preload === "none" && window.COOKE_INTRO) Promise.race([window.COOKE_INTRO.entering, new Promise((r) => setTimeout(r, 1500))]).then(startHero);
    else startHero();
    const heroBox = heroVideo.parentElement;
    const fitHero = () => {
      const vw = heroVideo.videoWidth || 1280, vh = heroVideo.videoHeight || 720;
      const W = heroBox.clientWidth, H = heroBox.clientHeight, dpr = window.devicePixelRatio || 1;
      if (!W || !H) return;
      const s = Math.max(W / vw, H / vh);
      const w = Math.ceil(vw * s * dpr) / dpr, h = Math.ceil(vh * s * dpr) / dpr;
      const x = Math.round((W - w) / 2 * dpr) / dpr, y = Math.round((H - h) / 2 * dpr) / dpr;
      Object.assign(heroVideo.style, { position: "absolute", left: `${x}px`, top: `${y}px`, width: `${w}px`, height: `${h}px`, maxWidth: "none", objectFit: "fill", opacity: ".999" });
    };
    fitHero();
    heroVideo.addEventListener("loadedmetadata", fitHero);
    new ResizeObserver(fitHero).observe(heroBox);
  }

  $$(".tp-real video").forEach((v) => videoObserver.observe(v));
  $(".rt-modes")?.addEventListener("click", (e) => {
    const b = e.target.closest("button");
    if (!b) return;
    $$(".rt-modes button").forEach((x) => x.setAttribute("aria-pressed", String(x === b)));
    $$(".rt-table tbody").forEach((tb) => { tb.hidden = tb.dataset.mode !== b.dataset.mode; });
  });

  (function setupMetricCards() {
    const root = $(".mk");
    if (!root) return;
    const run = (on) => {
      root.classList.toggle("is-run", on);
      $$("[data-w]", root).forEach((i) => { i.style.width = on ? `${i.dataset.w}%` : "0"; });
      $$(".mk-boxes i", root).forEach((b, j) => { b.className = ""; if (on) setTimeout(() => { b.className = j < 7 ? "is-ok" : "is-no"; }, 110 * j); });
    };
    if (matchMedia("(prefers-reduced-motion: reduce)").matches) return run(true);
    new IntersectionObserver((es) => es.forEach((e) => run(e.isIntersecting)), { threshold: 0.35 }).observe(root);
  })();

  (function failGrid() {
    const root = $("#failures .fxg");
    if (!root) return;
    const cards = $$(".fxg-card", root), none = $(".cbx-none", root), line = $(".fxg-line", root), count = $(".cbx-count", root);
    const f = { type: "all", task: "all", robot: "all", set: "all" };
    const show = pager($(".cbx-grid", root), count, { simTop: true });
    const apply = () => {
      const m = [];
      cards.forEach((c) => {
        const on = (f.type === "all" || c.dataset.type === f.type) && (f.task === "all" || c.dataset.task === f.task) && (f.robot === "all" || c.dataset.robot === f.robot) && (f.set === "all" || c.dataset.set === f.set);
        c.hidden = !on; if (on) m.push(c);
        if (!on) $("video", c).pause();
      });
      const n = m.length;
      show(m);
      none.hidden = n > 0;
      count.textContent = `${n} ${n === 1 ? "clip" : "clips"}`;
      line.hidden = f.type === "all";
      if (!line.hidden) line.textContent = FL.items.find((x) => x.key === f.type)?.line || "";
      ScrollTrigger.refresh();
    };
    segment($("#fxg-types"), (v) => { f.type = v; apply(); });
    segment($("#fxg-tasks"), (v) => { f.task = v; apply(); });
    segment($("#fxg-agents"), (v) => { f.robot = v; apply(); });
    segment($("#fxg-sets"), (v) => { f.set = v; apply(); });
    apply();
  })();

  (function realSlider() {
    const slides = $$(".rw-slide");
    if (!slides.length) return;
    const dots = $(".rw-dots");
    let at = 0;
    const go = (i) => {
      at = (i + slides.length) % slides.length;
      slides.forEach((el, j) => {
        el.hidden = j !== at;
        if (j !== at) $("video", el).pause();
      });
      $$("button", dots).forEach((b, j) => b.setAttribute("aria-pressed", j === at));
      const v = $("video", slides[at]);
      v.currentTime = 0;
      playMuted(v);
    };
    slides.forEach((el) => {
      const v = $("video", el);
      videoObserver.observe(v);
      v.addEventListener("ended", () => go(at + 1));
    });
    $(".rw-nav.is-prev").addEventListener("click", () => go(at - 1));
    $(".rw-nav.is-next").addEventListener("click", () => go(at + 1));
    segment(dots, (v) => go(Number(v)));
  })();


  (() => {
    const btn = $(".dm-play"), v = $("#demo video");
    if (!btn || !v) return;
    btn.addEventListener("click", () => {
      v.controls = true;
      btn.hidden = true;
      v.play().catch(() => {});
      v.focus();
    });
    const ch = $(".dm-ch");
    if (!ch) return;
    const items = [...ch.querySelectorAll("button")], starts = items.map((b) => +b.dataset.t), end = DM.chaptersEnd || v.duration;
    ch.addEventListener("click", (e) => {
      const b = e.target.closest("button");
      if (!b) return;
      v.controls = true; btn.hidden = true;
      const t = +b.dataset.t, go = () => { v.currentTime = t; v.play().catch(() => {}); };
      if (v.readyState >= 1) go(); else { v.addEventListener("loadedmetadata", go, { once: true }); v.load(); }
    });
    const mark = () => {
      const t = v.currentTime;
      items.forEach((b, i) => {
        const s = starts[i], e = starts[i + 1] ?? end, on = t >= s && t < e;
        b.classList.toggle("is-on", on);
        b.toggleAttribute("aria-current", on);
        b.style.setProperty("--p", t >= e ? 1 : on ? ((t - s) / (e - s)).toFixed(3) : 0);
      });
    };
    ["timeupdate", "seeked", "loadedmetadata"].forEach((ev) => v.addEventListener(ev, mark));
  })();


  const modesRow = C.contrib.rows.find((r) => r.kind === "modes");
  $$(".cr-media .md").forEach((el) => MODES.wire(el, modesRow.anim));
  const humanRow = C.contrib.rows.find((r) => r.kind === "human"), realRow = C.contrib.rows.find((r) => r.kind === "real");
  if (window.PARTNER) $$(".cr-media .pt").forEach((el) => PARTNER.wire(el, humanRow.anim));
  if (window.REALROW) $$(".cr .rr").forEach((el) => REALROW.wire(el, realRow.cycle));


  $(".cb-thumbs")?.addEventListener("click", (e) => {
    const b = e.target.closest("button");
    if (!b) return;
    $(`#task-tabs button[data-v="${b.dataset.v}"]`)?.click();
    $("#tasks").scrollIntoView({ behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth" });
  });


  if ($("#tt-btn")) window.TURNTABLE.whenRendered(() => { $("#tt-btn").hidden = false; });
  $("#tt-btn")?.addEventListener("click", () => {
    const on = $('#task-tabs button[aria-pressed="true"]');
    window.TURNTABLE.open(on ? Number(on.dataset.v) : 0);
  });


  gsap.registerPlugin(ScrollTrigger);

  const nav = $(".nav");
  ScrollTrigger.create({
    trigger: ".hero", start: "bottom 10%",
    onEnter: () => nav.classList.add("is-on"),
    onLeaveBack: () => nav.classList.remove("is-on"),
  });
  ScrollTrigger.create({
    trigger: "#resources", start: "top 55%",
    onToggle: (self) => nav.classList.toggle("is-end", self.isActive),
  });

  gsap.matchMedia().add("(prefers-reduced-motion: no-preference)", () => {
    const opening = gsap.timeline({ defaults: { ease: "power3.out" }, paused: !!window.COOKE_INTRO })
      .from(".hero .awning i", { scaleY: 0, duration: 0.6, stagger: { each: 0.015, from: "center" } })
      .from(".hero-body > *, .hero-cue", { autoAlpha: 0, duration: 0.6 }, "-=.3");
    const intro = window.COOKE_INTRO;
    if (intro) intro.entered.then(() => opening.play());

    gsap.set("[data-r]", { autoAlpha: 0 });
    ScrollTrigger.batch("[data-r]", {
      start: "top 92%", once: true,
      onEnter: (els) => gsap.to(els, { autoAlpha: 1, duration: 0.5, ease: "power2.out", overwrite: true }),
    });

    $$(".cr-row").forEach((row) => {
      const side = row.classList.contains("is-flip") ? 1 : -1;
      const stacked = matchMedia("(max-width: 760px)").matches;
      const text = $(".cr-text", row), visual = $(".cr-media", row);
      gsap.set([text, visual], { autoAlpha: 0 });
      ScrollTrigger.create({
        trigger: row, start: "top 85%", once: true,
        onEnter: () => {
          const from = (s) => (stacked ? { x: 0, y: 18 } : { x: 28 * s, y: 0 });
          gsap.fromTo(text, from(side), { x: 0, y: 0, autoAlpha: 1, duration: 0.6, ease: "power2.out" });
          gsap.fromTo(visual, from(-side), { x: 0, y: 0, autoAlpha: 1, duration: 0.6, delay: 0.12, ease: "power2.out" });
        },
      });
    });
  });

  navItems.forEach(([, id]) => {
    const link = $(`.nav a[href="#${id}"]`);
    ScrollTrigger.create({
      trigger: `#${id}`, start: "top 50%", end: "bottom 50%",
      onToggle: (self) => link.classList.toggle("is-active", self.isActive),
    });
  });

  $$(".ev-more").forEach((d) => d.addEventListener("toggle", () => ScrollTrigger.refresh()));
  document.fonts?.ready.then(() => ScrollTrigger.refresh());
  $$("img").forEach((img) => img.addEventListener("load", () => ScrollTrigger.refresh()));
  $$("video").forEach((v) => v.addEventListener("loadedmetadata", () => ScrollTrigger.refresh()));
})();
