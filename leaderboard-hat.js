
window.HAT = (() => {
  const W = 1536, IMG_W = 1024, IMG_H = 1536, S = W / IMG_W;
  const IW = W, IH = IMG_H * S, IX = 0, H = 1000;
  const Y_HH = 170 * S, Y_ZERO = 392 * S, Y_BOT = H - 40;
  const Y_OPEN = 70;
  const IMG_REM = 58;
  let PAD = 0;
  const BROWN = "#4f3127", ORANGE = "#ae492e", ORANGE_TEXT = "#8e3a24";
  const esc = (t) => String(t).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const pct = (v) => `${(v * 100).toFixed(1).replace("-", "−")}%`;
  const tickText = (v) => (v >= 1 ? String(Math.round(v)) : String(+v.toPrecision(1)));
  const fmtP = (v) => (v == null ? "–" : v < 100 ? v.toFixed(2) : v.toFixed(0));
  const short = (name) => String(name).replace(/\bClaude\s+/g, "").replace(/\bGemini\s+\d+\s+/g, "").replace(/\bGPT-\d+\s+/g, "");

  const scaleFor = () => {
    const unit = (Y_BOT - Y_HH) / 100, top = 100 + (Y_HH - Y_OPEN) / unit;
    const y = (v) => Y_BOT - unit * Math.max(0, Math.min(v, top));
    return { ticks: [0, 20, 40, 60, 80, 100], y, lo: 0, max: 100, top };
  };

  const ART = "media/leaderboard_chef_v5.webp?v=20261203a", FADE = 72;
  const SEAM = 40, EXT_TOP = IH - SEAM;
  const scene = () => `
      <defs>
        <filter id="ck-sh" x="-30%" y="-30%" width="160%" height="160%"><feDropShadow dx="0" dy="2" stdDeviation="2.4" flood-color="${BROWN}" flood-opacity=".22"/></filter>
        <filter id="ck-grain" x="0" y="0" width="1" height="1"><feTurbulence type="fractalNoise" baseFrequency=".85" numOctaves="2" seed="7"/><feColorMatrix type="matrix" values="0 0 0 0 .31  0 0 0 0 .19  0 0 0 0 .15  0 0 0 .7 -.27"/></filter>
        <filter id="ck-hblur" x="-2%" y="0" width="104%" height="1"><feGaussianBlur stdDeviation="7 0"/></filter>
        <linearGradient id="ck-seam" gradientUnits="userSpaceOnUse" x1="0" y1="${EXT_TOP}" x2="0" y2="${EXT_TOP + SEAM}"><stop offset="0" stop-color="#fff" stop-opacity="0"/><stop offset="1" stop-color="#fff"/></linearGradient>
        <mask id="ck-ms" maskUnits="userSpaceOnUse" x="0" y="${EXT_TOP}" width="${W}" height="6000"><rect y="${EXT_TOP}" width="${W}" height="6000" fill="url(#ck-seam)"/></mask>
        <linearGradient id="ck-fh"><stop offset="0" stop-color="#fff" stop-opacity="0"/><stop offset=".09" stop-color="#fff"/><stop offset=".91" stop-color="#fff"/><stop offset="1" stop-color="#fff" stop-opacity="0"/></linearGradient>
        <linearGradient id="ck-fv" gradientUnits="userSpaceOnUse" x1="0" y1="0" x2="0" y2="${H}"><stop offset="0" stop-color="#fff" stop-opacity="0"/><stop class="fv-a" offset="${FADE / H}" stop-color="#fff"/><stop class="fv-b" offset="${1 - FADE / H}" stop-color="#fff"/><stop offset="1" stop-color="#fff" stop-opacity="0"/></linearGradient>
        <mask id="ck-mh" class="hat-mask" maskUnits="userSpaceOnUse" x="0" y="0" width="${W}" height="${H}"><rect x="${IX}" width="${IW}" height="${H}" fill="url(#ck-fh)"/></mask>
        <mask id="ck-mv" class="hat-mask" maskUnits="userSpaceOnUse" x="0" y="0" width="${W}" height="${H}"><rect width="${W}" height="${H}" fill="url(#ck-fv)"/></mask>
      </defs>
      <g class="hat-art" mask="url(#ck-mv)" style="mix-blend-mode:darken"><g mask="url(#ck-mh)">
        <image href="${ART}" x="${IX}" width="${IW}" height="${IH}"/>
        <g mask="url(#ck-ms)">
          <g filter="url(#ck-hblur)"><svg class="hat-ext" x="${IX}" y="${EXT_TOP}" width="${IW}" height="0" viewBox="0 ${IMG_H - 8} ${IMG_W} 6" preserveAspectRatio="none"><image href="${ART}" width="${IMG_W}" height="${IMG_H}"/></svg></g>
          <rect class="hat-grain" x="${IX}" y="${EXT_TOP}" width="${IW}" height="0" fill="#000" filter="url(#ck-grain)" style="mix-blend-mode:multiply"/>
        </g>
      </g></g>
      <g class="hat-axis"></g>
      <g class="hat-ms"></g>`;

  const setHeight = (host, vb) => {
    const svg = host.querySelector(".hat-svg");
    if (!svg) return;
    host._vb = vb;
    const ext = vb > IH + 0.5 ? vb - EXT_TOP : 0;
    svg.setAttribute("viewBox", `${(-PAD).toFixed(1)} 0 ${(W + 2 * PAD).toFixed(1)} ${vb.toFixed(1)}`);
    svg.querySelector(".hat-ext").setAttribute("height", ext.toFixed(1));
    svg.querySelector(".hat-grain").setAttribute("height", ext.toFixed(1));
    svg.querySelectorAll(".hat-mask").forEach((m) => { m.setAttribute("height", vb.toFixed(1)); m.firstElementChild.setAttribute("height", vb.toFixed(1)); });
    svg.querySelector("#ck-fv").setAttribute("y2", vb.toFixed(1));
    svg.querySelector(".fv-a").setAttribute("offset", (FADE / vb).toFixed(4));
    svg.querySelector(".fv-b").setAttribute("offset", (1 - FADE / vb).toFixed(4));
  };
  const ease = (x) => 1 - Math.pow(1 - x, 4);
  const growTo = (host, target) => {
    if (host._vbTarget === target) return;
    host._vbTarget = target;
    cancelAnimationFrame(host._raf);
    const from = host._vb || H, t0 = performance.now(), dur = 700;
    if (matchMedia("(prefers-reduced-motion: reduce)").matches || Math.abs(from - target) < 1) { setHeight(host, target); return; }
    const step = (now) => {
      const x = Math.min(1, (now - t0) / dur);
      setHeight(host, from + (target - from) * ease(x));
      if (x < 1) host._raf = requestAnimationFrame(step);
    };
    host._raf = requestAnimationFrame(step);
  };

  const M_INK = "#c98f55", M_FUR = "#f3cf98", M_FUR_D = "#e6b77a", M_BELLY = "#fffaf3";
  const mouse = (r, rot = 0) => `<g class="hat-mouse" filter="url(#ck-sh)">
      <circle r="${(r * 1.2).toFixed(1)}" fill="${M_FUR}"/>
      <circle r="${r.toFixed(1)}" fill="${M_BELLY}"/>
    </g>`;

  const draw = (host, items, opts = {}) => {
    host._hat = [items, opts];
    const wpx = host.clientWidth || 1200, rem = parseFloat(getComputedStyle(document.documentElement).fontSize) || 16;
    const imgPx = Math.min(wpx, IMG_REM * rem), k = imgPx / W;
    PAD = Math.max(0, (wpx / k - W) / 2);
    const key = k.toFixed(3) + "|" + Math.round(PAD), first = !host.dataset.key;
    if (host.dataset.key !== key) {
      host.innerHTML = `<svg class="hat-svg" viewBox="${(-PAD).toFixed(1)} 0 ${(W + 2 * PAD).toFixed(1)} ${H}" role="img" aria-label="${esc(opts.label || "")}">${scene()}</svg>`;
      host.dataset.key = key;
      const keep = host._vbTarget;
      host._vb = H; host._vbTarget = null;
      if (keep) setHeight(host, keep);
      if (!host._ro) {
        let t = 0, lastW = host.clientWidth;
        host._ro = new ResizeObserver(() => {
          if (host.clientWidth === lastW) return;
          lastW = host.clientWidth;
          clearTimeout(t); t = setTimeout(() => draw(host, ...host._hat), 120);
        });
        host._ro.observe(host);
      }
    }
    const small = wpx < 520;
    const r = Math.max((small ? 10 : 11.5) / k, 14), fs = 15 / k, tfs = 14 / k, gap = 6 / k, sw = 1.5 / k;
    const lfs = (small ? 9.5 : 10.5) / k, labelW = (t) => t.length * lfs * 0.56 + 10 / k;
    const { ticks, y, lo, max } = scaleFor();
    const yLow = y(lo);
    growTo(host, Math.max(H, Math.ceil(yLow + r * 2.4 + 24 / k)));

    const yTop = Y_OPEN, AXIS_X = -PAD + sw / 2, LINE_X1 = W + PAD - 2 / k;
    host.querySelector(".hat-axis").innerHTML = `
      <defs><linearGradient id="ck-open" gradientUnits="userSpaceOnUse" x1="0" y1="${y(max).toFixed(1)}" x2="0" y2="${yTop}"><stop offset="0" stop-color="${BROWN}" stop-opacity=".55"/><stop offset="1" stop-color="${BROWN}" stop-opacity="0"/></linearGradient></defs>
      <line x1="${AXIS_X}" x2="${AXIS_X}" y1="${yLow.toFixed(1)}" y2="${y(max).toFixed(1)}" stroke="${BROWN}" stroke-opacity=".55" stroke-width="${sw.toFixed(2)}"/>
      <line x1="${AXIS_X}" x2="${AXIS_X}" y1="${y(max).toFixed(1)}" y2="${yTop}" stroke="url(#ck-open)" stroke-width="${sw.toFixed(2)}"/>
      ${ticks.map((t) => `<line x1="${AXIS_X}" x2="${(AXIS_X + 7 / k).toFixed(1)}" y1="${y(t).toFixed(1)}" y2="${y(t).toFixed(1)}" stroke="${BROWN}" stroke-opacity=".55" stroke-width="${sw.toFixed(2)}"/>
        <text class="hat-tick" x="${(AXIS_X + 11 / k).toFixed(1)}" y="${(y(t) + tfs * 0.36).toFixed(1)}" style="font-size:${tfs.toFixed(1)}px;text-anchor:start !important">${tickText(t)}</text>`).join("")}
      <text class="hat-axisname" x="${AXIS_X.toFixed(1)}" y="${(yTop - 8 / k).toFixed(1)}" style="font-size:${(tfs * .9).toFixed(1)}px;text-anchor:start !important">Collaboration score</text>
      ${[[100, "Two humans (H-H)"]] .map(([v, name]) => `<line x1="${(AXIS_X + 11 / k + tfs * 1.9 + 6 / k).toFixed(1)}" x2="${LINE_X1}" y1="${y(v).toFixed(1)}" y2="${y(v).toFixed(1)}" stroke="${ORANGE}" stroke-width="${(2 / k).toFixed(2)}" stroke-dasharray="${(6 / k).toFixed(1)} ${(5 / k).toFixed(1)}"/>
        <text class="hat-base" x="${LINE_X1}" y="${(y(v) - 7 / k).toFixed(1)}" fill="${ORANGE_TEXT}" style="font-size:${fs.toFixed(1)}px">${name}</text>`).join("")}`;

    const jitter = (id, salt = 7) => { let h = salt; for (const c of id) h = (h * 31 + c.charCodeAt(0)) % 9973; return (h / 9973) * 2 - 1; };
    const SPREAD = 300, stepX = Math.max(2.9 * r, ...items.map((m) => labelW(short(m.name))));
    const dealt = [...items].sort((a, b) => jitter(a.id, 29) - jitter(b.id, 29)).map((m) => m.id);
    const slotX = (m) => {
      const n = Math.max(1, items.length), i = dealt.indexOf(m.id);
      return W / 2 - SPREAD + (2 * SPREAD) * (i + 0.5 + jitter(m.id, 13) * 0.25) / n;
    };
    const done = [];
    const placed = [...items].sort((a, b) => b.P - a.P).map((m) => {
      const cy = y(m.P);
      let cx = items.length > 1 ? slotX(m) : W / 2;
      const out = Math.sign(cx - W / 2) || 1;
      for (let i = 0; i < 24 && done.some((o) => Math.abs(o.cx - cx) < stepX && Math.abs(o.cy - cy) < 4.7 * r); i += 1) {
        cx += (i % 2 ? -out : out) * stepX * (i + 1);
      }
      const edge = Math.max(1.6 * r, labelW(short(m.name)) / 2 + 1.1 * r);
      cx = Math.max(-PAD + edge, Math.min(W + PAD - edge, cx));
      const p = { ...m, cx, cy };
      done.push(p);
      return p;
    });

    const g = host.querySelector(".hat-ms");
    const seen = new Set();
    const mid = placed.length ? { x: placed.reduce((s, m) => s + m.cx, 0) / placed.length, y: placed.reduce((s, m) => s + m.cy, 0) / placed.length } : { x: 0, y: 0 };
    const facing = (m) => {
      const lean = Math.max(-30, Math.min(30, (mid.x - m.cx) / (4 * r) * 30));
      return lean + jitter(m.id) * 12;
    };
    placed.forEach((m, rank) => {
      seen.add(m.id);
      let el = g.querySelector(`[data-id="${m.id}"]`);
      const ring = m.id === "fable-5.2" ? "#cca3bc" : m.track === "agents" ? "#adbed9" : "#bdaddc";
      const [main, partner] = m.marks || ["policy"];
      const logo = (name, cx, cy, s) => `<image href="media/leaderboard-marks/${name}.svg" x="${(cx - s / 2).toFixed(1)}" y="${(cy - s / 2).toFixed(1)}" width="${s.toFixed(1)}" height="${s.toFixed(1)}"/>`;
      const pr = r * 0.46, pc = r * 0.68;
      const tw = (m.name.length + fmtP(m.P).length + 1) * fs * 0.56 + 14 / k;
      const label = `${m.name}, collaboration score ${fmtP(m.P)}: go to its rank in the table`;
      const inner = `<title>${rank + 1}. ${esc(m.name)}: collaboration score ${fmtP(m.P)}</title>
        ${mouse(r, facing(m))}
        ${partner ? logo(main, -r * 0.12, -r * 0.12, r * 1.15) : logo(main, 0, 0, r * 1.3)}
        ${partner ? `<circle cx="${pc.toFixed(1)}" cy="${pc.toFixed(1)}" r="${pr.toFixed(1)}" fill="#fff" stroke="${M_FUR_D}" stroke-width="${(1.4 / k).toFixed(1)}"/>${logo(partner, pc, pc, pr * 1.3)}` : ""}
        ${(() => {
          const tx = 0, ty = r * 1.2 + lfs * 1.05;
          const s = short(m.name), pw = labelW(s), ph = lfs * 1.55;
          return `<g class="hat-short" transform="translate(${tx.toFixed(1)} ${ty.toFixed(1)})"><rect x="${(-pw / 2).toFixed(1)}" y="${(-ph / 2).toFixed(1)}" width="${pw.toFixed(1)}" height="${ph.toFixed(1)}" rx="${(ph / 2).toFixed(1)}"/><text y="${(lfs * 0.36).toFixed(1)}" style="font-size:${lfs.toFixed(1)}px">${esc(s)}</text></g>`;
        })()}
        <g class="hat-tip"><rect x="${(-tw / 2).toFixed(1)}" y="${(-r * 1.3 - gap - fs * 1.6).toFixed(1)}" width="${tw.toFixed(1)}" height="${(fs * 1.6).toFixed(1)}" rx="${(4 / k).toFixed(1)}" fill="#fff" stroke="${BROWN}" stroke-opacity=".16" stroke-width="${(1 / k).toFixed(1)}"/>
          <text class="hat-name" x="0" y="${(-r * 1.3 - gap - fs * 0.45).toFixed(1)}" style="font-size:${fs.toFixed(1)}px">${esc(m.name)} <tspan class="hat-score">${fmtP(m.P)}</tspan></text></g>`;
      const at = `translate(${m.cx.toFixed(1)}px, ${m.cy.toFixed(1)}px)`;
      if (!el) {
        el = document.createElementNS("http://www.w3.org/2000/svg", "g");
        el.setAttribute("class", "hat-m"); el.dataset.id = m.id;
        el.setAttribute("tabindex", "0"); el.setAttribute("role", "button");
        g.appendChild(el);
        el.addEventListener("pointerenter", () => { if (g.lastElementChild !== el) g.appendChild(el); });
        if (first) {
          el.style.transform = `translate(${m.cx.toFixed(1)}px, ${H + 60}px)`; el.style.opacity = "0";
          requestAnimationFrame(() => requestAnimationFrame(() => { el.style.transform = at; el.style.opacity = "1"; }));
        } else { el.style.transform = at; }
      } else { el.style.transform = at; el.style.opacity = "1"; }
      el.setAttribute("aria-label", label);
      el.innerHTML = inner;
    });
    g.querySelectorAll(".hat-m").forEach((el) => { const on = seen.has(el.dataset.id); el.style.pointerEvents = on ? "" : "none"; if (!on) el.style.opacity = "0"; });
  };
  return { draw, short };
})();
