"""Kitchen Cleanup score plots: S against B, the progress curves p(t), and S per group (cleanup_score.py --plots).

  PYTHONPATH=. .venv/bin/python scripts/run/cleanup/cleanup_score_plots.py <out>/all_scores.json [--out DIR]

Reads the table cleanup_score.py writes (all_scores.json: each run's metrics and p(t), the group statistics and, per
reference, its person-alone and two-person seeds) and draws, per reference set, three PNGs on a light background:

  s_vs_b.png      S against B: every run, each group's mean +- 1 sd, the references' mean +- 1 sd (the scatter of their
                  seeds is the metric's noise floor) and any reference seed the calibration excluded
  progress.png    p(t): each run (thin) and each group's mean +- 1 sd (band) over the person-alone and two-person
                  references' mean +- 1 sd; one panel with every group's mean, then one panel per group
  s_by_group.png  S per group: quartile box, median and every run, with the references' noise bands around 0 and 1

A group's colour is the same in all three: its hue comes from its family (the name before the first '-'), and its
variant (the rest) takes the marker, the fill and the line style, so 'argon-on' and 'argon-off' share a hue. A group
made of exactly a reference's seeds is drawn as that reference (ink greys), not as a group. Means hold each run's last
state to the right edge (as AUC_900 does). groups.csv and all_scores.csv next to the table are the table view.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import to_rgba  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.transforms import Bbox  # noqa: E402

SURFACE = "#fcfcfb"
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS = "#e1e0d9", "#c3c2b7"
SLOTS = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948")
ALL_PAIRS_SAFE = 3
REF = {
    "solo": dict(color=INK2, ls="-", marker="D", label="person alone"),
    "pair": dict(color=MUTED, ls=(0, (5, 2)), marker="D", label="two people"),
}
VARIANT_MARKERS = ("o", "s", "^", "v", "P", "X")
VARIANT_LS = ("-", (0, (5, 2)), (0, (1.5, 1.5)), (0, (6, 2, 1.5, 2)))
DPI = 150


def _style() -> None:
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "font.family": "sans-serif", "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9,
        "axes.edgecolor": AXIS, "axes.linewidth": 0.75, "axes.labelcolor": INK2, "axes.titlecolor": INK,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.75, "grid.linestyle": "-",
        "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
        "xtick.color": AXIS, "ytick.color": AXIS, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
        "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.frameon": False, "legend.fontsize": 8.5,
        "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round", "lines.dash_capstyle": "round",
    })  # fmt: skip


def group_styles(names: list[str]) -> dict[str, dict]:
    """Hue per family (the name before the first '-', in order of appearance, never cycled), marker, fill and line
    style per variant within the family."""
    families: list[str] = []
    members: dict[str, list[str]] = {}
    for n in names:
        fam = str(n).split("-", 1)[0]
        if fam not in families:
            families.append(fam)
        members.setdefault(fam, []).append(n)
    if len(families) > len(SLOTS):
        raise ValueError(f"{len(families)} group families, {len(SLOTS)} hues: plot fewer groups at once")
    if len(families) > ALL_PAIRS_SAFE:
        print(f"note: {len(families)} hue families in one scatter (the palette keeps {ALL_PAIRS_SAFE} apart): the "
              f"markers and the direct labels carry identity", file=sys.stderr)  # fmt: skip
    out = {}
    for n in names:
        fam = str(n).split("-", 1)[0]
        v = members[fam].index(n)
        out[n] = dict(color=SLOTS[families.index(fam)], marker=VARIANT_MARKERS[v % len(VARIANT_MARKERS)],
                      filled=v % 2 == 0, ls=VARIANT_LS[v % len(VARIANT_LS)])  # fmt: skip
    return out


def _real(path) -> str:
    return os.path.realpath(str(path))


def reference_roles(view: dict, groups: list[dict]) -> dict[str, str]:
    """group -> "solo" / "pair" for a group whose counted runs are exactly that reference's used seeds."""
    out = {}
    for role in ("solo", "pair"):
        rv = view.get(role) or {}
        used = {_real(r["folder"]) for r in rv.get("runs") or [] if r.get("used") and r.get("folder")}
        for g in groups:
            if used and {_real(f) for f in g.get("folders") or []} == used:
                out[g["group"]] = role
    return out


def step_at(curve: list, grid: np.ndarray) -> np.ndarray:
    """The step curve [(t, p)] at the times ``grid``: each value held to the next sample, the first before it."""
    if not curve:
        return np.full_like(grid, np.nan)
    ts = np.array([float(t) for t, _ in curve])
    ps = np.array([float(p) for _, p in curve])
    idx = np.searchsorted(ts, grid, side="right") - 1
    return ps[np.clip(idx, 0, len(ps) - 1)]


def mean_band(curves: list, grid: np.ndarray):
    """Mean and mean -+ 1 sample sd (clipped to [0, 1]) of step curves on ``grid``; None without a curve."""
    curves = [c for c in curves if c]
    if not curves:
        return None
    y = np.vstack([step_at(c, grid) for c in curves])
    m = y.mean(axis=0)
    sd = y.std(axis=0, ddof=1) if len(curves) > 1 else np.zeros_like(m)
    return m, np.clip(m - sd, 0.0, 1.0), np.clip(m + sd, 0.0, 1.0)


def _signed(x: float, nd: int = 2) -> str:
    """+0.12 / -0.12, and +0.00 rather than -0.00 for a mean that is zero up to rounding."""
    return f"{round(float(x), nd) + 0.0:+.{nd}f}"


def _ms(st: dict | None, signed: bool = True, pct: bool = False) -> str:
    if not st or st.get("mean") is None:
        return "-"
    k = 100.0 if pct else 1.0
    mean = _signed(st["mean"]) if signed else (f"{k * st['mean']:.0f}" if pct else f"{st['mean']:.2f}")
    if st.get("sd") is None:
        return mean
    return f"{mean} ± {k * st['sd']:.0f}" if pct else f"{mean} ± {st['sd']:.2f}"


def _marker_box(ax, x: float, y: float, size_pt: float) -> Bbox:
    """The display box a marker of ``size_pt`` points covers at data (x, y)."""
    px, py = ax.transData.transform((x, y))
    h = 0.5 * size_pt * ax.figure.dpi / 72.0 + 1.0
    return Bbox.from_extents(px - h, py - h, px + h, py + h)


def _place_labels(fig, ax, items: list, obstacles: list) -> None:
    """Direct labels beside their points, each at the first of a few offsets where it stays inside the axes and
    clear of the labels placed before it and of ``obstacles`` (display boxes of the mean markers); a label with no
    free offset is left out (the legend names every series). Call after the layout is final."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    frame = ax.get_window_extent(renderer)
    taken = list(obstacles)
    for x, y, text, kw in items:
        for dx, dy in ((9, 8), (9, -9), (-9, 8), (-9, -9), (0, 15), (0, -16)):
            ha = "left" if dx > 0 else "right" if dx < 0 else "center"
            t = ax.annotate(text, (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, va="center", zorder=8,
                            **kw)  # fmt: skip
            bb = t.get_window_extent(renderer)
            inside = frame.x0 <= bb.x0 and bb.x1 <= frame.x1 and frame.y0 <= bb.y0 and bb.y1 <= frame.y1
            if inside and not any(bb.overlaps(o) for o in taken):
                taken.append(bb.expanded(1.04, 1.3))
                break
            t.remove()


def _subtitle(view: dict) -> str:
    solo, pair = view.get("solo") or {}, view.get("pair") or {}
    times = f"(T_solo {view['T']:.1f} s, H_solo {view['H']:.1f} s)"
    if view.get("kind") == "single run":
        return f"References: one person-alone run {times} and " + (
            "one two-person run" if pair else "no two-person run"
        )
    cal = view.get("calibration")
    where = f"; {Path(cal).name}" if cal else ""
    excl = [f"seed {x.get('seed')}" for role in (solo, pair) for x in role.get("excluded") or []]
    excl = f" ({', '.join(excl)} excluded: did not finish)" if excl else ""
    n_solo, n_pair = solo.get("n", 0), pair.get("n", 0)
    return (f"References: mean of {n_solo} person-alone seed{'s' * (n_solo != 1)} {times} and {n_pair} two-person "
            f"seed{'s' * (n_pair != 1)}{excl}{where}")  # fmt: skip


def _marker_kw(st: dict, size: float, ring: bool = True) -> dict:
    """Matplotlib marker colours for a group style: filled with a surface ring, or hollow with a coloured edge."""
    if st["filled"]:
        return dict(mfc=st["color"], mec=SURFACE if ring else st["color"], mew=1.5 if ring else 0.0, ms=size)
    return dict(mfc=SURFACE, mec=st["color"], mew=1.8, ms=size)


def plot_s_vs_b(view, groups, rows, styles, roles, path: Path, title: str) -> Path:
    fig, ax = plt.subplots(figsize=(10.4, 6.4), dpi=DPI)
    for x in (0.0, 1.0):
        ax.axvline(x, color=AXIS, lw=0.75, zorder=1)
    ax.axhline(100.0, color=AXIS, lw=0.75, zorder=1)
    handles, labels, means = [], [], []
    excluded_handle = False
    for role in ("solo", "pair"):
        rv = view.get(role)
        if not rv:
            continue
        st = REF[role]
        used = [r for r in rv["runs"] if r.get("used") and r.get("S") is not None and r.get("B") is not None]
        ax.scatter([r["S"] for r in used], [100 * r["B"] for r in used], s=18, marker=st["marker"], color=st["color"],
                   alpha=0.35, linewidths=0, zorder=3)  # fmt: skip
        s, b = rv.get("S") or {}, rv.get("B") or {}
        if s.get("mean") is not None and b.get("mean") is not None:
            ax.errorbar(s["mean"], 100 * b["mean"], xerr=s.get("sd") or 0.0, yerr=100 * (b.get("sd") or 0.0),
                        fmt=st["marker"], ms=9, mfc=st["color"], mec=SURFACE, mew=1.5, ecolor=st["color"],
                        elinewidth=1.2, capsize=3, zorder=6)  # fmt: skip
            means.append((s["mean"], 100 * b["mean"], 9))
            labels.append((s["mean"], 100 * b["mean"], f"{st['label']} (reference)", dict(color=INK2, fontsize=8.5)))
        handles.append(Line2D([], [], color=st["color"], marker=st["marker"], ls="none", ms=7,
                              label=f"{st['label']}, reference: S {_ms(s)}, B {_ms(b, False, True)} % "
                                    f"(n = {rv.get('n')})"))  # fmt: skip
        for r in rv["runs"]:
            if r.get("used") or r.get("S") is None or r.get("B") is None:
                continue
            ax.scatter([r["S"]], [100 * r["B"]], marker="x", s=40, color=st["color"], linewidths=1.5, zorder=5)
            labels.append((r["S"], 100 * r["B"], f"seed {r.get('seed')} excluded ({r.get('facts_done')}/"
                                                 f"{r.get('facts_total')})", dict(color=INK2, fontsize=7.5)))  # fmt: skip
            if not excluded_handle:
                excluded_handle = True
                handles.append(Line2D([], [], color=MUTED, marker="x", ls="none", ms=7, mew=1.5,
                                      label="reference seed excluded (did not finish)"))  # fmt: skip
    for g in groups:
        name = g["group"]
        if name in roles:
            continue
        st, rs = styles[name], rows.get(name) or []
        pts = [(r["metrics"]["S"], 100 * r["metrics"]["B"]) for r in rs
               if (r.get("metrics") or {}).get("S") is not None and (r.get("metrics") or {}).get("B") is not None]  # fmt: skip
        if pts:
            ax.scatter([p[0] for p in pts], [p[1] for p in pts], s=24, marker=st["marker"],
                       facecolors=st["color"] if st["filled"] else SURFACE, edgecolors=st["color"],
                       linewidths=0.0 if st["filled"] else 1.1, alpha=0.6, zorder=4)  # fmt: skip
        S, B = g["stats"].get("S"), g["stats"].get("B")
        if S and B:
            ax.errorbar(S["mean"], 100 * B["mean"], xerr=S.get("sd") or 0.0, yerr=100 * (B.get("sd") or 0.0),
                        fmt=st["marker"], ecolor=st["color"], elinewidth=1.3, capsize=3.5, zorder=7,
                        **_marker_kw(st, 10))  # fmt: skip
            means.append((S["mean"], 100 * B["mean"], 10))
            labels.append((S["mean"], 100 * B["mean"], name, dict(color=INK, fontsize=8.5)))
        handles.append(Line2D([], [], color=st["color"], marker=st["marker"], ls="none",
                              label=f"{name}: S {_ms(S)}, B {_ms(B, False, True)} % (n = {g['n']})",
                              **_marker_kw(st, 7, ring=False)))  # fmt: skip
    ax.set_xlabel("S, progress area against the references (0 = person alone, 1 = two people; higher is better)")
    ax.set_ylabel("B, the person's work: % of person alone (lower is better)")
    ax.set_title(f"{title}: S against B, mean ± 1 sd per group", loc="left", fontsize=11, pad=22)
    ax.text(0.0, 1.015, _subtitle(view), transform=ax.transAxes, color=INK2, fontsize=8, va="bottom")
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.01, 1.0), handletextpad=0.4, labelspacing=0.8)
    fig.tight_layout()
    _place_labels(fig, ax, labels, [_marker_box(ax, x, y, size) for x, y, size in means])
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_progress(view, groups, rows, styles, roles, path: Path, title: str) -> Path:
    others = [g for g in groups if g["group"] not in roles]
    panels = ["*"] + [g["group"] for g in others]
    ncols = min(3, len(panels))
    nrows = math.ceil(len(panels) / ncols)
    free_slot = nrows * ncols > len(panels)
    fig_h = 3.3 * nrows + (0.75 if free_slot else 1.35)
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.8 * ncols, fig_h), dpi=DPI, sharex=True, sharey=True,
                             squeeze=False)  # fmt: skip
    T = float(view["T"])
    ends = [float(r.get("sim_s") or 0.0) for role in ("solo", "pair") for r in (view.get(role) or {}).get("runs") or []]
    ends += [float((r.get("metrics") or {}).get("sim_s") or 0.0) for rs in rows.values() for r in rs]
    horizon = min(float(view.get("horizon_900_s") or 900.0), 50.0 * math.ceil(max(ends + [1.1 * T]) / 50.0))
    grid = np.linspace(0.0, horizon, int(horizon * 2) + 1)
    ref_bands = {role: mean_band([r.get("p_curve") for r in (view.get(role) or {}).get("runs") or [] if r.get("used")],
                                 grid) for role in ("solo", "pair")}  # fmt: skip
    bands = {g["group"]: mean_band([r.get("p_curve") for r in rows.get(g["group"]) or []], grid) for g in others}
    by_name = {g["group"]: g for g in groups}
    excluded = [r for role in ("pair", "solo") for r in (view.get(role) or {}).get("runs") or []
                if not r.get("used") and r.get("p_curve")]  # fmt: skip
    for i, name in enumerate(panels):
        ax = axes[i // ncols][i % ncols]
        ax.axvline(T, color=AXIS, lw=0.75, zorder=1)
        ax.text(T, 0.02, " T_solo", color=INK2, fontsize=7.5, va="bottom", ha="left")
        for role, band in ref_bands.items():
            if band is None:
                continue
            m, lo, hi = band
            ax.fill_between(grid, lo, hi, color=REF[role]["color"], alpha=0.10, lw=0, zorder=1)
            ax.plot(grid, m, color=REF[role]["color"], ls=REF[role]["ls"], lw=1.4, zorder=3)
        if name == "*":
            for g in others:
                st, band = styles[g["group"]], bands[g["group"]]
                if band is not None:
                    ax.plot(grid, band[0], color=st["color"], ls=st["ls"], lw=1.8, zorder=4)
            for r in excluded:
                c = r["p_curve"]
                ax.step([t for t, _ in c] + [float(r.get("sim_s") or c[-1][0])], [p for _, p in c] + [c[-1][1]],
                        where="post", color=MUTED, lw=0.8, ls=(0, (1.5, 1.5)), zorder=2)  # fmt: skip
            ax.set_title("every group's mean", loc="left")
        else:
            st, g = styles[name], by_name[name]
            for r in rows.get(name) or []:
                c = r.get("p_curve")
                if not c:
                    continue
                end = float((r.get("metrics") or {}).get("sim_s") or c[-1][0])
                ax.step([t for t, _ in c] + [max(end, c[-1][0])], [p for _, p in c] + [c[-1][1]], where="post",
                        color=st["color"], lw=0.6, alpha=0.45, zorder=2)  # fmt: skip
            if bands[name] is not None:
                m, lo, hi = bands[name]
                ax.fill_between(grid, lo, hi, color=st["color"], alpha=0.14, lw=0, zorder=2)
                ax.plot(grid, m, color=st["color"], ls=st["ls"], lw=2.0, zorder=5)
            ax.set_title(f"{name} (n = {g['n']}): S {_ms(g['stats'].get('S'))}", loc="left")
        ax.set_xlim(0.0, horizon)
        ax.set_ylim(0.0, 1.03)
        row, col = divmod(i, ncols)
        if col == 0:
            ax.set_ylabel("p(t), share of the solo's work")
        if row == nrows - 1 or i + ncols >= len(panels):
            ax.xaxis.set_tick_params(labelbottom=True)
            ax.set_xlabel("simulated time (s)")
    handles = [Line2D([], [], color=REF[r]["color"], ls=REF[r]["ls"], lw=1.4, label=f"{REF[r]['label']}, reference")
               for r in ("solo", "pair") if ref_bands.get(r) is not None]  # fmt: skip
    handles.append(Patch(color=to_rgba(MUTED, 0.25), lw=0, label="± 1 sd (references and groups)"))
    if excluded:
        handles.append(Line2D([], [], color=MUTED, lw=0.8, ls=(0, (1.5, 1.5)), label="reference seed excluded"))
    handles += [Line2D([], [], color=styles[g["group"]]["color"], ls=styles[g["group"]]["ls"], lw=1.8,
                       label=f"{g['group']} (n = {g['n']})") for g in others]  # fmt: skip
    for j in range(len(panels), nrows * ncols):
        axes[j // ncols][j % ncols].axis("off")
    top = 1.0 - 0.62 / fig_h
    fig.suptitle(f"{title}: progress p(t), runs (thin) and mean ± 1 sd", x=0.01, y=1.0 - 0.1 / fig_h, ha="left",
                 va="top", fontsize=11, color=INK)  # fmt: skip
    fig.text(0.01, 1.0 - 0.38 / fig_h, _subtitle(view), color=INK2, fontsize=8, ha="left", va="top")
    if free_slot:
        fig.tight_layout(rect=(0.0, 0.0, 1.0, top))
        slot = axes[len(panels) // ncols][len(panels) % ncols]
        slot.legend(handles=handles, loc="center left", bbox_to_anchor=(0.04, 0.5), labelspacing=0.9)
    else:
        fig.legend(handles=handles, loc="lower center", ncol=min(4, len(handles)), bbox_to_anchor=(0.5, 0.0))
        fig.tight_layout(rect=(0.0, 0.62 / fig_h, 1.0, top))
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_s_by_group(view, groups, rows, styles, roles, path: Path, title: str) -> Path:
    cats = []
    for role in ("solo", "pair"):
        rv = view.get(role)
        if not rv:
            continue
        st = REF[role]
        cats.append(dict(label=f"{st['label']}\n(reference)", color=st["color"], marker=st["marker"], filled=True,
                         vals=[r["S"] for r in rv["runs"] if r.get("used") and r.get("S") is not None],
                         excluded=[r for r in rv["runs"] if not r.get("used") and r.get("S") is not None],
                         stats=rv.get("S")))  # fmt: skip
    for g in groups:
        if g["group"] in roles:
            continue
        st = styles[g["group"]]
        vals = [(r.get("metrics") or {}).get("S") for r in rows.get(g["group"]) or []]
        cats.append(dict(label=g["group"], color=st["color"], marker=st["marker"], filled=st["filled"],
                         vals=[v for v in vals if v is not None], excluded=[], stats=g["stats"].get("S")))  # fmt: skip
    fig, ax = plt.subplots(figsize=(max(7.2, 1.35 * len(cats) + 2.6), 5.4), dpi=DPI)
    sd0 = ((view.get("solo") or {}).get("S") or {}).get("sd") or 0.0
    sd1 = ((view.get("pair") or {}).get("S") or {}).get("sd") or 0.0
    ax.axhspan(-sd0, sd0, color=REF["solo"]["color"], alpha=0.08, lw=0, zorder=0)
    ax.axhspan(1.0 - sd1, 1.0 + sd1, color=REF["pair"]["color"], alpha=0.12, lw=0, zorder=0)
    ax.axhline(0.0, color=REF["solo"]["color"], lw=0.9, zorder=1)
    ax.axhline(1.0, color=REF["pair"]["color"], lw=0.9, zorder=1)
    rng = np.random.default_rng(0)
    every = [v for c in cats for v in c["vals"]] + [r["S"] for c in cats for r in c["excluded"]] + [-sd0, 1.0 + sd1]
    lo, hi = min(every), max(every)
    pad = 0.08 * (hi - lo or 1.0)
    for i, c in enumerate(cats):
        vals = c["vals"]
        if vals:
            ax.boxplot([vals], positions=[i], widths=0.46, patch_artist=True, showfliers=False, manage_ticks=False,
                       medianprops=dict(color=INK, lw=1.6), boxprops=dict(facecolor=to_rgba(c["color"], 0.12),
                                                                          edgecolor=c["color"], lw=1.0),
                       whiskerprops=dict(color=c["color"], lw=1.0), capprops=dict(color=c["color"], lw=1.0))  # fmt: skip
            jit = rng.uniform(-0.13, 0.13, len(vals))
            ax.scatter(i + jit, vals, s=26, marker=c["marker"], facecolors=c["color"] if c["filled"] else SURFACE,
                       edgecolors=SURFACE if c["filled"] else c["color"], linewidths=0.8 if c["filled"] else 1.2,
                       zorder=4)  # fmt: skip
        for r in c["excluded"]:
            ax.scatter([i + 0.3], [r["S"]], marker="x", s=40, color=c["color"], linewidths=1.5, zorder=4)
            ax.annotate(f"seed {r.get('seed')} excluded\n({r.get('facts_done')}/{r.get('facts_total')})",
                        (i + 0.3, r["S"]), xytext=(0, -9), textcoords="offset points", color=INK2, fontsize=7.5,
                        ha="center", va="top")  # fmt: skip
        st = c["stats"]
        if st and st.get("mean") is not None and vals:
            sd = "" if st.get("sd") is None else f" ± {st['sd']:.2f}"
            ax.text(i, max(vals) + pad, f"{_signed(st['mean'])}{sd}\nn = {st['n']}", ha="center", va="bottom",
                    color=INK2, fontsize=8)  # fmt: skip
    ax.set_xticks(range(len(cats)), [c["label"] for c in cats])
    ax.set_xlim(-0.6, len(cats) - 0.4)
    ax.set_ylim(lo - pad, hi + 4.5 * pad)
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("S (0 = person alone, 1 = two people; higher is better)")
    ax.text(len(cats) - 0.42, 0.0, "S = 0", color=INK2, fontsize=7.5, ha="right", va="bottom")
    ax.text(len(cats) - 0.42, 1.0, "S = 1", color=INK2, fontsize=7.5, ha="right", va="bottom")
    ax.set_title(f"{title}: S per group (box: quartiles and median; shaded: the references' ± 1 sd)", loc="left",
                 fontsize=11, pad=22)  # fmt: skip
    ax.text(0.0, 1.015, _subtitle(view), transform=ax.transAxes, color=INK2, fontsize=8, va="bottom")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_table(table: dict, out: Path, title: str = "Kitchen Cleanup") -> list[Path]:
    """The three PNGs per reference set of a cleanup_score table (all_scores.json); <out>/<ref>/ when it has more
    than one reference set with groups."""
    _style()
    views = {k: v for k, v in (table.get("references") or {}).items() if v}
    with_groups = [k for k in views if any(g.get("ref") == k for g in table.get("groups") or [])]
    paths = []
    for ref_name in with_groups:
        view = views[ref_name]
        groups = [g for g in table.get("groups") or [] if g.get("ref") == ref_name]
        keys = {g["group"]: set(g.get("keys") or []) for g in groups}
        rows: dict[str, list] = {}
        for r in table.get("runs") or []:
            if r.get("ref") == ref_name and r.get("key") in keys.get(r.get("family"), ()):
                rows.setdefault(r["family"], []).append(r)
        roles = reference_roles(view, groups)
        styles = group_styles([g["group"] for g in groups if g["group"] not in roles])
        d = out if len(with_groups) == 1 else out / ref_name
        d.mkdir(parents=True, exist_ok=True)
        paths.append(plot_s_vs_b(view, groups, rows, styles, roles, d / "s_vs_b.png", title))
        paths.append(plot_progress(view, groups, rows, styles, roles, d / "progress.png", title))
        paths.append(plot_s_by_group(view, groups, rows, styles, roles, d / "s_by_group.png", title))
    return paths


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("table", type=Path, help="all_scores.json written by cleanup_score.py (--group or --runs)")
    ap.add_argument("--out", type=Path, default=None, help="where the PNGs go (default: <the table's folder>/plots)")
    ap.add_argument("--title", default="Kitchen Cleanup", help="the plots' title prefix")
    args = ap.parse_args()
    table = json.loads(args.table.read_text())
    for p in plot_table(table, args.out or args.table.parent / "plots", args.title):
        print(p)


if __name__ == "__main__":
    main()
