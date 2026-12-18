
window.MODES = (() => {
  const icon = {
    robot: '<svg class="md-ico" viewBox="0 0 16 16" aria-hidden="true"><rect x="2.5" y="5.5" width="11" height="8.5" rx="2" fill="currentColor"/><path d="M8 5.5V2.8" stroke="currentColor" stroke-width="1.6"/><circle cx="8" cy="2.4" r="1.3" fill="currentColor"/><circle cx="5.8" cy="9.6" r="1.1" fill="#fff"/><circle cx="10.2" cy="9.6" r="1.1" fill="#fff"/></svg>',
    human: '<svg class="md-ico" viewBox="0 0 16 16" aria-hidden="true"><circle cx="8" cy="4.8" r="3" fill="currentColor"/><path d="M2.4 15a5.6 5.6 0 0 1 11.2 0z" fill="currentColor"/></svg>',
    free: '<svg class="md-ico is-line" viewBox="0 0 24 24" aria-hidden="true"><circle cx="12" cy="12" r="8.5"/><path d="M10 9v6M14 9v6"/></svg>',
    aware: '<svg class="md-ico is-line" viewBox="0 0 24 24" aria-hidden="true"><circle cx="12" cy="12" r="8.5"/><path d="M12 7.5V12l3 2"/></svg>',
  };
  const mmss = (t) => `${Math.floor(t / 60)}:${String(Math.floor(t % 60)).padStart(2, "0")}`;
  const pc = (s, span) => `${(100 * s) / span}%`;
  const seg = (cls, a, b, span, label = "", comm = "") =>
    `<i class="md-seg is-${cls}"${comm ? ` data-comm="${comm}"` : ""} style="left:${pc(a, span)};width:${pc(b - a, span)}">${label ? `<span>${label}</span>` : ""}</i>`;

  const robotLane = (S, span, L) => {
    if (S.robot.every) {
      const n = Math.round(span / S.robot.every);
      return Array.from({ length: n }, (_, k) => `<i class="md-tick" style="left:${pc(k * S.robot.every + S.robot.every / 2, span)}"></i>`).join("");
    }
    const { think, act } = S.robot;
    let out = "", t = 0, first = true;
    while (t < span) {
      out += seg("think", t, Math.min(t + think, span), span, first ? L.thinking : "");
      first = false;
      t += think;
      if (t < span) out += seg("act", t, Math.min(t + act, span), span);
      t += act;
    }
    return out;
  };

  const humanLane = (S, span, L) => ["on", "off"].map((c) =>
    S.human[c].map(([k, a, b]) => seg(k, a, b, span, k === "blocked" && b - a >= 5 ? L.blocked : k === "paused" ? L.paused || "" : "", c)).join("")).join("");

  const asks = (S, span, L) => S.ask.map(([a, b, w]) => `
    <i class="md-ask" data-t="${a}" style="left:${pc(a, span)}" title="${L.ask}"></i>
    <i class="md-wait" data-t="${b}" style="left:${pc(a, span)};width:${pc(b - a, span)}"><span>${w || L.wait.replace("{s}", b - a)}</span></i>
    <i class="md-ans" data-t="${b}" style="left:${pc(b, span)}" title="${L.answer}"></i>`).join("");

  const note = (S, span) => ["on", "off"].map((c) => S.notes[c]
    ? `<p class="md-note" data-comm="${c}" data-t="${S.notes[c][0]}" style="--x:${pc(S.notes[c][0], span)}">${S.notes[c][1]}</p>` : "").join("");

  const strip = (S, A) => `<section class="md-strip is-${S.id}" aria-label="${S.name}">
      <header class="md-head"><b>${icon[S.id]}${S.name}</b>${A.labels.world ? `<i class="md-wc">${A.labels.world} <b>0:00</b></i>` : ""}<span>${S.note}</span><em>${S.rate}</em></header>
      <div class="md-lanes">
        <div class="md-lane is-robot"><span class="md-lab">${icon.robot}<span>${A.lanes.robot}</span></span><div class="md-track"><div class="md-fill">${robotLane(S, A.span, A.labels)}</div></div></div>
        <div class="md-lane is-human"><span class="md-lab">${icon.human}<span>${A.lanes.human}</span></span><div class="md-track">
          <div class="md-asks" data-comm="on">${asks(S, A.span, A.labels)}</div>
          <div class="md-fill">${humanLane(S, A.span, A.labels)}</div>
        </div></div>
        <div class="md-head-line" aria-hidden="true"></div>
      </div>
      <div class="md-notes">${note(S, A.span)}</div>
    </section>`;

  const markup = (A) => `<div class="md" data-comm="on" style="--p:100%;--f:1">
    <div class="md-top">
      <p class="md-clock">${A.clock} <b>${mmss(A.span)}</b><span>/ ${mmss(A.span)} · ${A.illustration}</span></p>
      <div class="seg is-sm md-comm" role="group" aria-label="${A.comm.label}"><span class="seg-label" aria-hidden="true">${A.comm.label}</span>${A.comm.options.map(([v, l], i) => `<button type="button" data-v="${v}" aria-pressed="${i === 0}">${l}</button>`).join("")}</div>
    </div>
    ${A.strips.map((S) => strip(S, A)).join("")}
    <div class="md-out">
      <div class="md-ign" data-comm="on">
        <p>${A.ignored.title}</p>
        ${A.ignored.rows.map(([name, text], i) => `${i ? '<span class="md-arrow" aria-hidden="true">→</span>' : ""}<div class="md-num${i ? " is-hi" : ""}"><b>${text}</b><span>${name}</span></div>`).join("")}
      </div>
      <p class="md-silent" data-comm="off">${A.silent}</p>
    </div>
  </div>`;

  const wire = (root, A) => {
    const SWEEP = A.span <= 40 ? 6500 : 9000, HOLD = A.span <= 40 ? 2500 : 3500, FADE = 450;
    const still = matchMedia("(prefers-reduced-motion: reduce)").matches;
    const clock = root.querySelector(".md-clock b");
    const timed = [...root.querySelectorAll("[data-t]")];
    const strips = A.strips.map((S, i) => {
      const el = root.querySelectorAll(".md-strip")[i], think = [];
      if (S.pause && S.robot.think) for (let t = 0; t < A.span; t += S.robot.think + S.robot.act) think.push([t, Math.min(t + S.robot.think, A.span)]);
      return { el, wc: el.querySelector(".md-wc b"), think };
    });
    let start = 0, raf = 0, seen = false;
    const set = (t) => {
      root.style.setProperty("--p", `${(100 * t) / A.span}%`);
      root.style.setProperty("--f", t / A.span);
      clock.textContent = mmss(Math.min(t, A.span));
      strips.forEach(({ el, wc, think }) => {
        const inThink = think.some(([a, b]) => t >= a && t < b && t < A.span);
        const w = t - think.reduce((s, [a, b]) => s + Math.max(0, Math.min(t, b) - a), 0);
        if (wc) wc.textContent = mmss(Math.max(0, w));
        el.classList.toggle("is-paused", inThink);
      });
      timed.forEach((el) => el.classList.toggle("is-on", t >= Number(el.dataset.t)));
    };
    const frame = (now) => {
      if (!start) start = now;
      const e = (now - start) % (SWEEP + HOLD + FADE);
      root.classList.toggle("is-fading", e > SWEEP + HOLD);
      set(Math.min(e / SWEEP, 1) * A.span);
      raf = requestAnimationFrame(frame);
    };
    const sync = () => {
      cancelAnimationFrame(raf);
      raf = 0;
      root.classList.remove("is-fading");
      if (seen && !still && !document.hidden) { start = 0; raf = requestAnimationFrame(frame); }
    };
    set(A.span);
    const labels = [...root.querySelectorAll(".md-seg > span")];
    const fit = () => labels.forEach((s) => { s.hidden = false; s.hidden = s.offsetWidth > s.parentElement.clientWidth - 4; });
    fit();
    new ResizeObserver(fit).observe(root);
    if (!still) new IntersectionObserver(([e]) => { seen = e.isIntersecting; sync(); }, { threshold: 0.35 }).observe(root);
    document.addEventListener("visibilitychange", sync);
    const buttons = [...root.querySelectorAll(".md-comm button")];
    buttons.forEach((b) => b.addEventListener("click", () => {
      buttons.forEach((x) => x.setAttribute("aria-pressed", String(x === b)));
      root.dataset.comm = b.dataset.v;
      sync();
    }));
  };

  return { markup, wire };
})();
