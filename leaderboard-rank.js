
(function (root) {
  const IDX = { S: 0, B: 1, W: 2, C: 4, D: 5, R: 6 };
  const DIR = { P: 1, S: 1, C: 1, D: 1, B: -1, W: -1, R: -1 };
  const SORTABLE = Object.keys(DIR);

  const partner = (S, C) => (S == null || C == null ? null : 100 * Math.pow(2, S) * C);

  const meanCell = (cells) => {
    const xs = cells.filter(Boolean);
    if (!xs.length) return null;
    return xs[0].map((_, i) => (i === 3 ? xs.reduce((a, c) => a + c[i], 0)

      : xs.some((c) => c[i] == null) ? null : xs.reduce((a, c) => a + c[i], 0) / xs.length));
  };
  const cellsOf = (m, mode, modes) => {
    if (!m || !m.modes) return null;
    if (m.modes[mode] || mode !== "avg") return m.modes[mode] || null;
    const ran = (modes || Object.keys(m.modes)).filter((k) => k !== "avg" && m.modes[k]).map((k) => m.modes[k]);
    if (!ran.length) return null;
    const tasks = {};
    Object.keys(ran[0].tasks || {}).forEach((t) => { tasks[t] = meanCell(ran.map((c) => c.tasks && c.tasks[t])); });
    return { all: meanCell(ran.map((c) => c.all)), tasks };
  };
  const valueOfCell = (cell, key) => {
    if (!cell) return null;
    if (key === "P") return partner(cell[IDX.S], cell[IDX.C]);
    return key in IDX ? cell[IDX[key]] : null;
  };

  const refValues = (which, hhB, task) => (which === "h"
    ? { P: 0, S: 0, B: 1, W: 0, C: 0, D: 1, R: null }
    : { P: 100, S: 1, B: hhB ? hhB[task || "all"] : null, W: 0, C: 0.5, D: 1, R: null });

  const better = (key) => ({ v: a }, { v: b }) => {
    const x = a[key], y = b[key];
    if (x == null || y == null) {
      if (x == null && y == null) return 0;
      return x == null ? 1 : -1;
    }
    if (x !== y) return DIR[key] * (y - x);
    if (key === "S") return 0;
    const sx = a.S == null ? -Infinity : a.S, sy = b.S == null ? -Infinity : b.S;
    return sy - sx;
  };


  const order = (opts) => {
    const key = SORTABLE.includes(opts.key) ? opts.key : "P";
    const rows = opts.models.filter((m) => !opts.track || opts.track === "all" || m.track === opts.track);
    const vals = (cell) => Object.fromEntries(SORTABLE.map((k) => [k, valueOfCell(cell, k)]));
    const has = [], off = [];
    rows.forEach((m) => {
      const cells = !m.pending && cellsOf(m, opts.mode, opts.modes);
      if (cells) has.push({ kind: "model", m, cells, v: vals(cells.all) }); else off.push({ kind: "off", m });
    });
    const cmp = better(key);
    has.sort(cmp);
    const unranked = (r) => Math.round((r.v.C ?? 0) * 1000) === 0;
    const ranked = has.filter((r) => !unranked(r)), zero = has.filter(unranked);
    ranked.forEach((r, i) => { r.rank = i + 1; });
    zero.forEach((r) => { r.rank = null; });
    const refs = ["hh"].map((ref) => ({ kind: "ref", ref, v: refValues(ref, opts.hhB, opts.task) }));
    const placed = [], tail = [];
    refs.forEach((r) => (r.v[key] == null ? tail : placed).push(r));
    const out = [];
    let pending = placed.slice().sort(cmp);
    ranked.forEach((r) => {
      while (pending.length && cmp(pending[0], r) < 0) out.push(pending.shift());
      out.push(r);
    });
    return out.concat(pending, zero, off, tail);
  };

  const api = { IDX, DIR, SORTABLE, partner, cellsOf, valueOfCell, refValues, better, order };
  if (typeof module === "object" && module.exports) module.exports = api;
  else root.BOARD_RANK = api;
})(typeof window !== "undefined" ? window : globalThis);
