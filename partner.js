
(() => {
  const reduced = () => matchMedia("(prefers-reduced-motion: reduce)").matches;
  const onScreen = (el, fn) => new IntersectionObserver((es) => es.forEach((e) => fn(e.isIntersecting)), { threshold: 0.3 }).observe(el);
  const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);

  window.PARTNER = {
    markup: (A) => `<div class="pt" data-step="0" data-scene="0">
      <figure class="pt-fig">${A.video ? `<video src="${A.video}" poster="${A.poster || A.image}" muted loop playsinline autoplay preload="auto" aria-label="${esc(A.alt)}"></video>` : `<img src="${A.image}" alt="${esc(A.alt)}" loading="lazy">`}<span class="pt-say" hidden></span></figure>
      <ol class="pt-steps">${A.steps.map(([name, who], i) => `<li class="pt-step t-${who}" data-i="${i}">
        <span class="pt-no">${String(i + 1).padStart(2, "0")}</span>
        <div><b>${name}</b><span class="pt-who">${esc(A.who[who])}</span><p class="pt-txt"></p></div>
        <i class="pt-bar"></i>
      </li>`).join("")}</ol>
      <div class="pt-foot"><span class="pt-count"></span><span class="pt-rule">${esc(A.rule)}</span></div>
    </div>`,
    wire(el, A) {
      const steps = [...el.querySelectorAll(".pt-step")], say = el.querySelector(".pt-say"), count = el.querySelector(".pt-count");
      let scene = 0, step = 0, timer = null;
      const paint = () => {
        const S = A.scenes[scene];
        el.dataset.ok = String(S.ok);
        steps.forEach((li, i) => {
          li.classList.toggle("is-on", i === step);
          li.classList.toggle("is-done", i < step);
          li.querySelector(".pt-txt").innerHTML = i <= step ? S.text[i] : "";
          li.classList.toggle("is-bad", i === 2 && i <= step && !S.ok);
          li.classList.toggle("is-good", i === 2 && i <= step && S.ok);
        });
        say.textContent = step === 3 && S.say ? S.say : "";
        say.classList.toggle("is-on", false);
        count.textContent = `Decision ${scene + 1} of ${A.scenes.length}: ${S.ok ? "accepted" : "rejected"}`;
      };
      const tick = () => { step += 1; if (step > 3) { step = 0; scene = (scene + 1) % A.scenes.length; } paint(); };
      paint();
      if (reduced()) { step = 3; paint(); return; }
      onScreen(el, (vis) => { clearInterval(timer); timer = vis ? setInterval(tick, A.every * 1000) : null; });
    },
  };

  window.REALROW = {
    markup: (R) => `<div class="rr">
      <div class="rr-stage">${R.items.map((it, i) => `<div class="rr-slide${i ? "" : " is-on"}" data-i="${i}">
        <figure><img src="${it.sim}" alt="${esc(it.name)} in simulation" loading="lazy"><span class="rr-tag">${esc(R.simLabel)}</span></figure>
        <figure><img src="${it.real}" alt="${esc(it.name)} in the real world" loading="lazy"><span class="rr-tag is-real">${esc(R.realLabel)}</span>${it.note ? `<span class="rr-note">${esc(it.note)}</span>` : ""}</figure>
      </div>`).join("")}</div>
      <div class="rr-nav" role="group" aria-label="Task">${R.items.map((it, i) => `<button type="button" data-i="${i}" aria-pressed="${i === 0}"><i></i>${esc(it.name)}</button>`).join("")}</div>
      ${"" }
    </div>`,
    wire(el, R) {
      const slides = [...el.querySelectorAll(".rr-slide")], btns = [...el.querySelectorAll(".rr-nav button")];
      let i = 0, timer = null, paused = false;
      const go = (k) => {
        i = (k + slides.length) % slides.length;
        slides.forEach((s, j) => s.classList.toggle("is-on", j === i));
        btns.forEach((b, j) => { b.setAttribute("aria-pressed", String(j === i)); b.classList.remove("is-run"); });
        if (!paused && !reduced()) { void btns[i].offsetWidth; btns[i].classList.add("is-run"); btns[i].style.setProperty("--dur", `${R.every}s`); }
      };
      const start = () => { clearInterval(timer); if (!paused && !reduced()) timer = setInterval(() => go(i + 1), R.every * 1000); };
      el.querySelector(".rr-nav").addEventListener("click", (e) => {
        const b = e.target.closest("button"); if (!b) return;
        paused = true; clearInterval(timer); go(+b.dataset.i);
      });
      go(0);
      onScreen(el, (vis) => { if (vis) { go(i); start(); } else clearInterval(timer); });
    },
  };
})();
