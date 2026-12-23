"""Report figures (fig1..fig14 PDFs) from figure_data.json.

    python -m analysis --data-dir <harness>/data --steps figures

Reads <out>/figure_data.json (written by the figure_data step from the other steps' outputs)
and writes <out>/figures/*.pdf; a figure whose data is missing is skipped (NEEDS).
Width 6.5 in (A4 text width), text 7 to 9 pt.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no display: render straight to files (must come before pyplot)
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LogNorm  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, LogLocator, NullFormatter, NullLocator  # noqa: E402

from analysis.compare.common import kept  # noqa: E402
from analysis.figure_data import TIE  # noqa: E402

WIDTH = 6.5

# one colour per method, the same in every figure
SPLIT, MONO, RB, RBQ, DIST = "#1B4FA0", "#6FA8DC", "#E2711D", "#009E73", "#8E44AD"
DARK, MID, LIGHT = "#333333", "#808080", "#B5B5B5"
METHOD = {  # name: colour, line style, width
    "Monte Carlo": (LIGHT, "-", 1.2),
    "Sobol": (MID, ":", 1.3),
    "stratified": (DARK, "--", 1.2),
    "importance": (MID, "-.", 1.2),
    "Rao–Blackwell MC": (RB, "-", 1.5),
    "IQAE, one circuit": (MONO, "-", 1.5),
    "IQAE, split by shocks": (SPLIT, "-", 2.2),
    "Rao–Blackwell + IQAE": (RBQ, "-", 2.2),
    "IQAE, distributed": (DIST, "--", 1.6),
}


def style() -> None:
    """Paper look: Times-like serif, boxed axes, light grid."""
    plt.rcParams.update({
        "font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 9,
        "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.titlelocation": "left", "axes.titlepad": 5,
        "axes.spines.top": True, "axes.spines.right": True, "axes.linewidth": 0.7, "xtick.major.width": 0.7, "ytick.major.width": 0.7,
        "xtick.major.size": 3, "ytick.major.size": 3, "xtick.direction": "in", "ytick.direction": "in",
        "xtick.top": True, "ytick.right": True,
        "axes.grid": True, "axes.axisbelow": True, "grid.color": "#E8E8E8", "grid.linewidth": 0.5,
        "legend.frameon": False, "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 400,
        "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
    })


def plain(ax) -> None:
    """Axes that hold a table or a map: no grid, no ticks on the far sides."""
    ax.grid(False)
    ax.tick_params(top=False, right=False, length=0)


def pow10(axis, step: int = 1) -> None:
    """Log axis labelled at powers of ten (every `step`-th), no minor ticks."""
    axis.set_major_locator(LogLocator(10, numticks=99, subs=(1,)) if step == 1 else FixedLocator(10.0 ** np.arange(-12, 16, step)))
    axis.set_minor_locator(NullLocator())
    axis.set_minor_formatter(NullFormatter())


def percent(axis, ticks) -> None:
    """Fixed ticks labelled as percentages."""
    axis.set_major_locator(FixedLocator(ticks))
    axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}%"))
    axis.set_minor_locator(NullLocator())


def fmt(x: float) -> str:
    """Short counts and gains: 590, 17k, 910k, 1.5M, 2B."""
    for d, u in ((1e9, "B"), (1e6, "M"), (1e3, "k")):
        if x >= d:
            return f"{float(f'{x / d:.2g}'):g}{u}"
    return f"{float(f'{x:.2g}'):g}"


def fmt_p(p: float) -> str:
    """A probability as mathtext, from the data (A4): 1.7e-3 -> 1.7 x 10^-3."""
    e = int(np.floor(np.log10(p)))
    m = p / 10**e
    if round(m, 1) >= 10:  # 9.96e-4 -> 1.0 x 10^-3
        m, e = m / 10, e + 1
    return rf"${m:.1f}\times10^{{{e}}}$"


def fmt_p_text(p: float) -> str:
    """The same in plain text, for captions: 1.7e-3."""
    return f"{p:.1e}".replace("e-0", "e-")


def prob_axis(ax, ps) -> None:
    """Rarity as a probability (A2): log x, rarer to the right, labelled at powers of ten
    from 10^-1 to 10^-8 inside limits taken from the data (A3)."""
    lo, hi = min(ps) / 2.5, max(ps) * 2.5
    ax.set_xscale("log")
    ax.set_xlim(hi, lo)
    t = [10.0**-d for d in range(1, 13) if lo <= 10.0**-d <= hi]
    if len(t) < 2:  # inside one decade: 2 and 5 as well
        t = [v * 10.0**-d for d in range(1, 13) for v in (1, 2, 5) if lo <= v * 10.0**-d <= hi]
    ax.xaxis.set_major_locator(FixedLocator(t))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: rf"$10^{{{int(round(np.log10(v)))}}}$" if np.isclose(np.log10(v) % 1, 0)
                                                else fmt_p(v)))
    ax.xaxis.set_minor_locator(NullLocator())


def data_ylim(ax, ys, pad: float = 3.0) -> tuple[float, float]:
    """Log y limits from the data (A3): one factor `pad` beyond the extreme values."""
    ys = np.asarray([y for y in np.ravel(ys) if np.isfinite(y) and y > 0], float)
    lim = (ys.min() / pad, ys.max() * pad)
    ax.set_ylim(*lim)
    return lim


def outside(fig: plt.Figure) -> list[str]:
    """Panels with no data in view, and marker points outside their axes (data from the
    figure's own lines, so a hard-coded limit that hides data is caught)."""
    bad = []
    for ax in fig.axes:
        lines = [ln for ln in ax.get_lines() if len(ln.get_xdata()) and ln.get_transform() == ax.transData]  # not axhline/axvline
        if not lines:
            continue
        (x0, x1), (y0, y1) = sorted(ax.get_xlim()), sorted(ax.get_ylim())
        seen = False
        for ln in lines:
            x, y = (np.asarray(v, float) for v in (ln.get_xdata(), ln.get_ydata()))
            ok = np.isfinite(x) & np.isfinite(y)
            x, y = x[ok], y[ok]
            inside = (x >= x0 * 0.999) & (x <= x1 * 1.001) & (y >= y0 * 0.999) & (y <= y1 * 1.001)
            seen |= bool(inside.any())
            if ln.get_marker() not in ("None", None, "", " ") and len(x) and not inside.all():
                bad.append(f"{ax.get_title(loc="left") or ax.get_title() or "panel"}: {int((~inside).sum())} marker(s) outside")
        for col in ax.collections:  # scatter points
            off = getattr(col, "get_offsets", lambda: np.empty((0, 2)))()
            if len(off) and col.get_transform() is not None and col.get_offset_transform() == ax.transData:
                x, y = np.asarray(off, float).T
                if not ((x >= x0 * 0.999) & (x <= x1 * 1.001) & (y >= y0 * 0.999) & (y <= y1 * 1.001)).all():
                    bad.append(f"{ax.get_title(loc="left") or ax.get_title() or "panel"}: scatter point outside")
        if not seen:
            bad.append(f"{ax.get_title(loc="left") or ax.get_title() or "panel"}: no data in view")
    return bad


# ------------------------------------------------------------ Figure 1: method
def fig_method(D: dict) -> plt.Figure:
    """Fig 1: flow chart of the method (exact, else split by shocks: RB-MC, IQAE, RB+IQAE)."""
    fig = plt.figure(figsize=(WIDTH, 3.15))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, 100), ylim=(-3, 44))
    ax.axis("off")

    def box(x, y, w, h, text, face="white", edge=DARK, color="black"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.2,rounding_size=1.2", fc=face, ec=edge, lw=1))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8, color=color, linespacing=1.25)

    def arrow(x0, y0, x1, y1, text="", tx=0, ty=0):
        ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", lw=1, color=DARK, shrinkA=0, shrinkB=0))
        if text:
            ax.text((x0 + x1) / 2 + tx, (y0 + y1) / 2 + ty, text, fontsize=8, ha="center", va="center")

    box(0.5, 31, 19, 11, "Portfolio\ncountries, shocks,\ncontract terms")
    box(28, 31, 21, 11, "Exact solver: listing\nor story merging\n(60 s harness deadline)")
    box(72, 31, 27, 11, "Exact answer\nADB bonds (2), Central Asia (5),\n40 countries in groups")
    arrow(20.2, 36.5, 27.3, 36.5)
    arrow(49.7, 36.5, 71.3, 36.5, "finishes in time", ty=2.2)
    box(28, 14, 21, 10.5, "Fix the number of\nshared shocks $S$;\n$P(S)$ by formula")
    arrow(38.5, 30.3, 38.5, 25.2, "breaks", tx=5.2)
    box(0.5, 14, 19, 10.5, "Few shocks:\nlist every case\nexactly", face="#EFEFEF")
    arrow(27.3, 19.2, 20.2, 19.2)
    box(56, 22.2, 24, 4.6, "Rao–Blackwell MC", face="#FBE3D3", edge=RB)
    box(56, 15.6, 24, 4.6, "IQAE split (on each $S$)", face="#D6E3F3", edge=SPLIT)
    box(56, 9.0, 24, 4.6, "Rao–Blackwell + IQAE", face="#D3EFE6", edge=RBQ)
    arrow(49.7, 21.0, 55.3, 24.5)
    arrow(49.7, 19.2, 55.3, 17.9)
    arrow(49.7, 17.4, 55.3, 11.3)
    ax.text(68, 27.8, "many shocks", fontsize=8, ha="center", va="bottom")
    box(85, 14, 14, 10.5, "Fewest\nqueries:\nRB-MC, IQAE\nsplit or\nRB+IQAE", )
    arrow(80.7, 24.5, 84.3, 21.5)
    arrow(80.7, 17.9, 84.3, 19.2)
    arrow(80.7, 11.3, 84.3, 16.5)
    box(28, 1, 71, 6.2, "Estimate with error, queries used, method chosen")
    ax.text(63.5, -0.4, "strata run in parallel on separate processors (distributed by shock count)", fontsize=7.5, ha="center",
            va="top", color=DARK, style="italic")
    arrow(92, 13.3, 92, 7.9)
    ax.plot([10, 10], [13.3, 4.1], color=DARK, lw=1)
    arrow(10, 4.1, 27.3, 4.1)
    return fig


# ------------------------------------------------ Figure 2: dependence in the data
def fig_dependence(D: dict) -> plt.Figure:
    """Fig 2: dependence between countries in the World Bank data."""
    q = D["wb"]["seismic"]
    fig = plt.figure(figsize=(WIDTH, 2.35))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 0.85, 1.25], wspace=0.5)
    ax = fig.add_subplot(gs[0])
    C, rho = q["C"], np.array(q["rho"])
    order = [C.index(c) for c in ("UZB", "KGZ", "TJK", "KAZ", "TKM")]
    M = rho[np.ix_(order, order)]
    lower = np.ma.masked_where(~np.tri(5, 5, -1, dtype=bool), M)[1:, :4]
    ax.pcolormesh(np.arange(5) - 0.5, np.arange(5) - 0.5, lower, cmap="Blues", vmin=0, vmax=0.3, edgecolors="none")
    ax.set_aspect("equal")
    ax.invert_yaxis()
    for i in range(4):
        for j in range(i + 1):
            v = lower[i, j]
            ax.text(j, i, f"{v:.2f}" if v >= 0.005 else "0", ha="center", va="center", fontsize=8, color="white" if v > 0.17 else "black")
    names = [C[k] for k in order]
    ax.set_xticks(range(4), names[:4])
    ax.set_yticks(range(4), names[1:])
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    plain(ax)
    ax.set_title("(a) Correlation of hits")

    ax = fig.add_subplot(gs[1])
    n = np.array(q["nhit"])[1:4] / sum(q["nhit"][1:])
    ax.bar([1, 2, 3], 100 * n, color=[MID] * 3, width=0.62)
    for x, v in zip((1, 2, 3), 100 * n):
        ax.text(x, v + 2, f"{v:.0f}%" if v > 1 else f"{v:.1f}%", ha="center", fontsize=8)
    ax.set(xticks=[1, 2, 3], xlim=(0.35, 3.65), ylim=(0, 100), xlabel="Countries hit")
    ax.set_ylabel("Share of events that hit\nat least one country (%)", labelpad=2)
    ax.tick_params(axis="x", length=0)
    ax.grid(axis="x", visible=False)
    ax.set_title("(b) Countries per event")

    ax = fig.add_subplot(gs[2])
    col = {"KGZ–UZB": SPLIT, "TJK–UZB": "#3F7FBF", "KGZ–KAZ": "#009E73", "KGZ–TJK": MID}
    dy = {"KGZ–UZB": 0, "TJK–UZB": 0.004, "KGZ–KAZ": 0.006, "KGZ–TJK": 0.0}
    for k, (y, _) in q["fade"].items():
        ax.plot(np.array(q["th"]) / 1e6, y, "-o", color=col[k], ms=3, lw=1.4)
        ax.text(440, y[-1] + dy[k], k, color=col[k], fontsize=8, va="center")
    ax.set_xscale("log")
    ax.set_xlim(45, 420)
    ax.set_ylim(0, 0.27)
    ax.xaxis.set_major_locator(FixedLocator([50, 100, 200, 400]))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set(xlabel="Loss that counts as a hit (USD m)", ylabel="Correlation $\\rho$")
    ax.set_title("(c) Correlation against loss size")
    return fig


# ------------------------------------------------------- Figure 3: calibration
TARGET_NAME = {"expected_loss_usd": "Expected loss", "two_plus_attached": "Two or more pay", "exceed_30%": "Loss > 30%",
               "exceed_50%": "Loss > 50%", "exceed_80%": "Loss > 80%", "stop_loss_usd_50%": "Stop-loss at 50%",
               "all_exhausted": "All exhausted"}
# relative noise of the catalogue value where few catalogue events make it (16 Dec note); "–" elsewhere
CATALOGUE_NOISE = {"exceed_80%": 0.14, "all_exhausted": 0.21}


def calibration_table(D: dict) -> list[list[str]]:
    """Fig 3 table: per target, catalogue value, pair-model and class-model error (model /
    catalogue - 1), catalogue / independent, catalogue noise."""

    def value(k, v):
        if "usd" in k:
            return f"USD {v / 1e6:.1f}m" if v >= 1e6 else f"USD {float(f'{v:.3g}'):,.0f}"
        return f"{100 * v:.3g}%" if v >= 1e-4 else f"{v:.1e}".replace("e-0", "e-")

    pr, cl = D["model_a_pairs"], D["model_a_classes"]
    def err(d, k):
        e = 100 * (d[k]["model_a"] / d[k]["catalogue"] - 1)
        return "0%" if abs(e) < 0.05 else f"{e:.1f}%".replace("-", "−")

    rows = []
    for k, nm in TARGET_NAME.items():
        ratio = pr[k]["catalogue"] / pr[k]["independent"]
        noise = f"±{100 * CATALOGUE_NOISE[k]:.0f}%" if k in CATALOGUE_NOISE else "–"
        rows.append([nm, value(k, pr[k]["catalogue"]), err(pr, k), err(cl, k), f"{ratio:.2f}", noise])
    return rows


def fig_calibration(D: dict) -> plt.Figure:
    """Fig 3: (a) joint hits against data before/after calibration; (b) the contract targets
    of both models against the catalogue (table)."""
    fig = plt.figure(figsize=(WIDTH, 2.6))
    P = D["pairs"]
    o = np.argsort(P["z0"])
    y = np.arange(len(o))
    ax = fig.add_axes([0.10, 0.17, 0.25, 0.64])
    ax.axvspan(-3, 3, color="#EDEDED", zorder=0)
    z0, z1 = np.array(P["z0"])[o], np.array(P["z1"])[o]
    ax.hlines(y, z0, z1, color=LIGHT, lw=1.2, zorder=1)
    ax.plot(z0, y, "o", mfc="white", mec=DARK, ms=5, label="before")
    ax.plot(z1, y, "o", color=SPLIT, ms=4.5, label="after")
    ax.set_yticks(y, [P["names"][i] for i in o])
    zz = np.r_[z0, z1]
    ax.set(xlabel="Joint hits, (model − data)/$\\sqrt{\\mathrm{model}}$", xlim=(min(-3.6, zz.min() - 0.6), max(4, zz.max() + 0.8)),
           ylim=(-0.6, len(o) - 0.4), xticks=[-3, 0, 3, 6])
    ax.set_title("(a) Joint hits against data", x=-0.36)
    ax.legend(loc="lower right", handletextpad=0.1, borderpad=0.1)

    ax = fig.add_axes([0.43, 0.10, 0.565, 0.78])
    ax.axis("off")
    heads = ["Target", "Catalogue", "Pair\nmodel", "Class\nmodel", "Catalogue ÷\nindependent", "Catalogue\nnoise"]
    t = ax.table(cellText=calibration_table(D), colLabels=heads, loc="upper center", cellLoc="center",
                 colWidths=[0.24, 0.19, 0.12, 0.12, 0.19, 0.14], bbox=[0, 0, 1, 0.97])
    t.auto_set_font_size(False)
    t.set_fontsize(7.5)
    for (i, j), c in t.get_celld().items():
        c.set_edgecolor("#CCCCCC")
        c.set_linewidth(0.4)
        if i == 0:
            c.set_text_props(fontsize=7)
            c.set_facecolor("#F3F3F3")
        if j == 0:
            c.set_text_props(ha="left")
            c.PAD = 0.04
    ax.set_title("(b) Contract targets: model error against the catalogue", x=0.0)
    return fig


# ------------------------------------------------------------ Figure 4: overlap
def fig_overlap(D: dict) -> plt.Figure:
    """Fig 4: large-loss risk and exact-solver work against shock overlap."""
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(WIDTH, 2.5), gridspec_kw=dict(wspace=0.42))
    for s, c, lw in (("0.5", SPLIT, 2), ("0.05", MONO, 1.5)):
        x, y = np.array([p for p in D["overlap_exact"][s] if p[1] is not None], float).T
        ax.plot(x, y, "-o", color=c, ms=3.5, lw=lw)
    ax.set_yscale("log")
    ax.set(xlabel="Countries hit by each shock", ylabel="P(loss > 50%)", ylim=(2e-10, 0.3), xticks=[1, 5, 10, 15, 20])
    pow10(ax.yaxis, 2)
    ax.set_title("(a) Risk of a large loss")
    for s, c, lw in (("0.5", SPLIT, 2), ("0.05", MONO, 1.5)):
        r = [(w, n) for w, _, _, n, _, _ in D["overlap"][s] if w >= 2]
        ax2.plot(*zip(*r), "-o", color=c, ms=3.5, lw=lw)
    ax2.set_yscale("log")
    ax2.set(xlabel="Countries hit by each shock", ylabel="Cases the exact solver lists", ylim=(1.5, 3e6), xticks=[1, 5, 10, 15, 20])
    pow10(ax2.yaxis, 1)
    ax2.yaxis.set_major_locator(FixedLocator([1e1, 1e2, 1e3, 1e4, 1e5, 1e6]))
    ax2.yaxis.set_major_formatter(FuncFormatter(lambda v, _: {1e1: "10", 1e2: "100", 1e3: "1k", 1e4: "10k", 1e5: "100k", 1e6: "1M"}[v]))
    ax2.set_title("(b) Work for the exact solver")
    fig.legend(handles=[Line2D([], [], color=c, lw=lw, marker="o", ms=3.5, label=f"$s$ = {t} of each country's paying quakes are shared")
                        for c, lw, t in ((SPLIT, 2, "50%"), (MONO, 1.5, "5%"))],
               loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=2, columnspacing=1.5, handlelength=2.2)
    return fig


# ------------------------------------------------------- Figure 5: exact limits
def fig_limits(D: dict) -> plt.Figure:
    """Fig 5: exact solver time over (w, frequency, layout); where it breaks (over 60 s).
    Cells are shaded by the cost of a standard exact method, 5^treewidth of the country-shock
    graph (when the data has it; older runs: shaded by measured time)."""
    rows = D["limits"]
    fig, axes = plt.subplots(2, 2, figsize=(WIDTH, 3.6), gridspec_kw=dict(wspace=0.14, hspace=0.42, left=0.1, right=0.86, bottom=0.13, top=0.9))
    ws, fs = sorted({r["w"] for r in rows}), sorted({r["f"] for r in rows})
    rate = D.get("regime", {}).get("rate")
    lab = {f: (f"{100 * (1 - np.exp(-rate * f)):.0f}%" if rate else f"f = {f:g}") for f in fs}
    cell = {(r["layout"], r["n"], r["f"], r["w"]): r for r in rows}
    tw = all("treewidth" in r for r in rows)
    cmap = plt.get_cmap("Blues").copy()
    norm = LogNorm(1, max(r["ve_cost"] for r in rows)) if tw else LogNorm(0.01, 60)
    for i, n in enumerate(sorted({r["n"] for r in rows})):
        for j, lay in enumerate(("neighbours", "mixed")):
            ax = axes[i, j]
            sec = np.array([[np.nan if cell[lay, n, f, w]["exact_seconds"] is None else cell[lay, n, f, w]["exact_seconds"] for w in ws] for f in fs])
            shade = np.array([[cell[lay, n, f, w]["ve_cost"] for w in ws] for f in fs]) if tw else np.where(np.isnan(sec), 60, sec)
            im = ax.imshow(shade, cmap=cmap, norm=norm, aspect="auto")
            for a in range(len(fs)):
                for b in range(len(ws)):
                    v = sec[a, b]
                    t = "breaks" if np.isnan(v) else (f"{v:.0f} s" if v >= 9.5 else f"{v:.1f} s" if v >= 0.95 else f"{v:.2f} s" if v >= 0.005
                                                      else "<0.01 s")
                    if tw:
                        c = cell[lay, n, fs[a], ws[b]]
                        t += ("" if np.isnan(v) else " " + {"listing": "L", "merging": "M"}.get(c.get("solver"), "")) + f"\ntw {c['treewidth']}"
                    dark = norm(shade[a, b]) > 0.55
                    ax.text(b, a, t, ha="center", va="center", fontsize=7, color="white" if dark else "black",
                            fontweight="bold" if np.isnan(v) else "normal", linespacing=1.0)
            ax.set_xticks(range(len(ws)), ws if i else [])
            ax.set_yticks(range(len(fs)), [lab[f] for f in fs] if j == 0 else [])
            plain(ax)
            ax.set_title(f"({'abcd'[2 * i + j]}) {n} countries, " + ("neighbours hit", "irregular groups hit")[j])
            # border: around the cells that break
            for a in range(len(fs)):
                for b in range(len(ws)):
                    if np.isnan(sec[a, b]):
                        for (da, db, xs, ys) in ((0, -1, (b - .5, b - .5), (a - .5, a + .5)), (0, 1, (b + .5, b + .5), (a - .5, a + .5)),
                                                 (-1, 0, (b - .5, b + .5), (a - .5, a - .5)), (1, 0, (b - .5, b + .5), (a + .5, a + .5))):
                            p, q = a + da, b + db
                            if 0 <= p < len(fs) and 0 <= q < len(ws) and not np.isnan(sec[p, q]):
                                ax.plot(xs, ys, color=RB, lw=2, solid_capstyle="projecting")
    fig.supxlabel("Countries hit by each shock, $w$", fontsize=9, x=0.48, y=0.005)
    fig.supylabel("Yearly chance of a payment", fontsize=9, x=0.01)
    cax = fig.add_axes([0.915, 0.2, 0.014, 0.6])
    cb = fig.colorbar(im, cax=cax)
    cb.ax.minorticks_off()
    cb.outline.set_visible(False)
    if tw:
        top = int(np.log10(norm.vmax))
        cb.ax.yaxis.set_major_locator(FixedLocator(10.0 ** np.arange(0, top + 1, 5 if top > 12 else 2)))
        cb.ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: rf"$10^{{{int(round(np.log10(v)))}}}$"))
        cb.set_label("Standard exact method, $5^{\\mathrm{treewidth}}$", fontsize=8)
    else:
        cb.set_ticks([0.01, 0.1, 1, 10, 60], labels=["0.01", "0.1", "1", "10", "60"])
        cb.set_label("Exact solver time (s)", fontsize=8)
    return fig


# ----------------------------------------------------- Figure 6: split by shocks
def shown_S(h: dict) -> np.ndarray:
    """Shock counts shown in figures 6 and 13 (A5): listed exactly, or kept by common.kept
    (P(S) a_S >= 1e-4 P(event)), the same rule the code uses."""
    W, a, L = np.array(h["W"]), np.array(h["a"]) / h.get("scale", 1.0), np.array(h["listed"], bool)
    return L | kept(W, a, L)


def fig_split(D: dict) -> plt.Figure:
    """Fig 6: split by number of shared shocks (T = 50%); longest circuit."""
    h = D["hard"]["0.5|loss > T"]
    S, W, a = np.array(h["S"]), np.array(h["W"]), np.array(h["a"])
    ok = shown_S(h)
    fig = plt.figure(figsize=(WIDTH, 2.45))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.1, 0.8, 1.0], wspace=0.75)
    ax = fig.add_subplot(gs[0])
    ax.plot(S[ok], W[ok], "-s", color=MID, ms=3.5, lw=1.2)
    ax.plot(S[ok], a[ok], "-o", color=SPLIT, ms=4, lw=2)
    ax.axhline(h["p"], color=DARK, lw=0.8, ls=":")
    ax.set_yscale("log")
    low = min(W[ok & (W > 0)].min(), a[ok & (a > 0)].min(), h["p"])
    s0, s1 = S[ok].min(), S[ok].max()
    ax.set(xlim=(s0 - 0.4, s1 + 0.4), ylim=(10 ** np.floor(np.log10(low) - 0.3), 20), xlabel="Shared shocks $S$", ylabel="Probability",
           xticks=np.arange(s0, s1 + 1, 3))
    pow10(ax.yaxis, 4)
    ax.legend(handles=[Line2D([], [], color=MID, marker="s", ms=3, lw=1.2, label="$P(S)$: formula"),
                       Line2D([], [], color=SPLIT, marker="o", ms=3, lw=2, label="$a_S$: quantum"),
                       Line2D([], [], color=DARK, lw=0.8, ls=":", label="$P(L>T)=$" + fmt_p(h["p"]))],
              loc="lower right", fontsize=6.5, handlelength=1.4, borderaxespad=0.2, labelspacing=0.3, handletextpad=0.4)
    ax.set_title("(a) Probability of each case")

    ax = fig.add_subplot(gs[1])
    sh = 100 * W * a / (W @ a)
    k = ok & ~np.array(h["listed"], bool)
    ax.bar(S[k], sh[k], color=SPLIT, width=0.7)
    if (ok & ~k).any():
        ax.bar(S[ok & ~k], sh[ok & ~k], color=LIGHT, width=0.7)
    ax.set(xlabel="Shared shocks $S$", ylabel="Share of $P(L>T)$ (%)", xticks=np.arange(s0, s1 + 1, 3), xlim=(s0 - 0.6, s1 + 0.6),
           ylim=(0, 1.15 * sh[ok].max()))
    ax.set_title("(b) Contribution")

    ax = fig.add_subplot(gs[2])
    rows = sorted([r for r in D["strat_iqae"] if abs(r["rel"] - 0.01) < 1e-9], key=lambda r: -r["p"])  # rarest at the bottom
    y = np.arange(len(rows))[::-1]
    m, sp = [r["iqae_kmax"] for r in rows], [r["strat_kmax"] for r in rows]
    ax.hlines(y, sp, m, color=LIGHT, lw=1.2)
    ax.plot(m, y, "o", color=MONO, ms=5.5)
    ax.plot(sp, y, "o", color=SPLIT, ms=5.5)
    ax.set_xscale("log")
    ax.set(xlim=(min(sp) / 4, max(m) * 15), ylim=(-0.6, len(rows) - 0.6), xlabel="Grover steps")
    ax.set_yticks(y, [fmt_p(r["p"]) for r in rows])
    ax.set_ylabel("$P(L>T)$", labelpad=1)
    pow10(ax.xaxis, 1)
    ax.text(sp[-1], y[-1] + 0.25, "split", color=SPLIT, fontsize=8, ha="center", va="bottom")
    ax.text(m[-1], y[-1] + 0.25, "one circuit", color="#3F86C6", fontsize=8, ha="center", va="bottom")
    ax.set_title("(c) Longest circuit, 1% error")
    return fig


# ----------------------------------------------------- Figure 7: circuit check
def fig_circuit(D: dict) -> plt.Figure:
    """Fig 7: simulated circuits follow sin^2((2k+1) theta)."""
    g = D["grover"]
    fig, axes = plt.subplots(2, 2, figsize=(WIDTH, 3.3), sharex=True, sharey=True, gridspec_kw=dict(wspace=0.16, hspace=0.38))
    items = [("one", "All shocks in one circuit"), ("S1", "Exactly 1 shared shock"), ("S2", "Exactly 2 shared shocks"), ("S3", "Exactly 3 shared shocks")]
    kk = np.linspace(0, 30, 3001)
    for i, (ax, (key, name)) in enumerate(zip(axes.flat, items)):
        th = np.arcsin(np.sqrt(g[key]["a"]))
        ax.plot(kk, np.sin((2 * kk + 1) * th) ** 2, color=LIGHT, lw=1, zorder=1)
        ax.plot(range(31), g[key]["prob"], "o", color=SPLIT if key != "one" else "#3F86C6", ms=3.2, zorder=2)
        ax.set_title(f"({'abcd'[i]}) {name}, {g[key]['qubits']} qubits")
        ax.set(xlim=(-0.8, 30.8), ylim=(-0.06, 1.06), yticks=[0, 0.5, 1])
    fig.supxlabel("Grover steps $k$", fontsize=9, y=-0.01)
    fig.supylabel("P(flag = 1)", fontsize=9, x=0.05)
    fig.legend(handles=[Line2D([], [], marker="o", ls="", color=SPLIT, ms=4, label="simulated circuit"),
                        Line2D([], [], color=LIGHT, lw=1.2, label="theory, $\\sin^2((2k+1)\\theta)$")],
               loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=2, columnspacing=1.2, handletextpad=0.4)
    return fig


# ------------------------------------------------------ Figures 8 and 9: queries
def method_line(ax, name: str, x, y, **kw) -> None:
    """One method's curve in its fixed style, y in percent."""
    c, ls, lw = METHOD[name]
    ax.plot(x, 100 * np.asarray(y), color=c, ls=ls, lw=lw, **kw)


def method_legend(where, names: list[str], **kw):
    """Legend with the fixed style of each method."""
    hs = [Line2D([], [], color=METHOD[n][0], ls=METHOD[n][1], lw=METHOD[n][2], label=n[0].upper() + n[1:]) for n in names]
    return where.legend(handles=hs, handlelength=2.6, **kw)


ALL_METHODS = ["Monte Carlo", "Sobol", "stratified", "importance", "IQAE, one circuit", "IQAE, split by shocks", "Rao–Blackwell MC", "Rao–Blackwell + IQAE"]
WITH_DIST = ALL_METHODS + ["IQAE, distributed"]  # figure 8: distributed IQAE runs on 2 and 5 countries
QUESTIONS = ["Expected loss", "Joint payment", "Loss > T", "Stop-loss", "Joint exhaustion"]


def by_kind(rows: list[dict], level: int = 1) -> list[dict]:
    """The five questions of one portfolio, in ADB's order. Forty countries: rarity level 0, 1 or 2."""
    order = ("loss", "pay", "tail", "stop", "full")
    pick = {k: [r for r in rows if r["kind"] == k] for k in order}
    return [pick[k][min(level, len(pick[k]) - 1)] for k in order]


def single(rows: list[dict], T: float = 0.5, level: int = 1) -> list[dict]:
    """The five questions for a single-level figure (A1): loss > T and stop-loss at T = 50% of
    the total limit, the others at `level`. A portfolio with one threshold has only T = 50%."""
    out = by_kind(rows, level)
    for i, r in enumerate(out):
        at = [x for x in rows if x["kind"] == r["kind"] and np.isclose((x.get("strata") or {}).get("T") or -1, T)]
        if at:
            out[i] = at[0]
    return out


def levels(rows: list[dict], kind: str) -> list[dict]:
    """The three rarity levels of one question at 40 countries (rows added for the
    single-level figures come after them)."""
    return [r for r in rows if r["kind"] == kind][:3]


def prob_of(r: dict, rows: list[dict]) -> float:
    """P(event). Stop-loss: P of passing its own threshold."""
    if r["kind"] != "stop":
        return r["value"]
    return next(t["value"] for t in rows if t["kind"] == "tail" and t["x"] == r["x"] and t.get("seed") == r.get("seed"))


FLOOR_Y = 1e-4  # lowest relative error shown in figures 8 and 9 (0.01%)


def error_panel(ax, r: dict, xlim: tuple[float, float]) -> None:
    """Relative error against queries for one question of one portfolio. A Rao-Blackwell
    curve wholly below FLOOR_Y inside xlim is named in a note instead."""
    N = np.logspace(1, 14, 60)
    ax.axhline(1, color=DARK, lw=0.7, ls=(0, (1, 1.5)))
    hidden = []
    for nm in ("Monte Carlo", "stratified", "importance"):
        method_line(ax, nm, N, np.sqrt(r["base"][nm] / N))
    x, y = map(np.array, r["sobol"])
    if y[-1] < 0.8:
        method_line(ax, "Sobol", x, y)
    if r["sd"] is not None:
        x = np.logspace(np.log10(r["pilot"] * 1.05), 7, 120)
        y = np.maximum(r["sd"], 1e-9) / np.sqrt(x - r["pilot"])
        method_line(ax, "Rao–Blackwell MC", x, y)
        if y[(x >= xlim[0]) & (x <= xlim[1])].max(initial=0) < FLOOR_Y:
            hidden.append("RB-MC")
    for k, nm in (("one", "IQAE, one circuit"), ("split", "IQAE, split by shocks"), ("rb_iqae", "Rao–Blackwell + IQAE"),
                  ("distributed", "IQAE, distributed")):
        if k not in r:  # RB+IQAE: 40 countries only (2 and 5 are exact); distributed: 2 and 5 countries only
            continue
        x, y = map(np.array, r[k])
        first = np.argmax(np.diff(np.r_[x, np.inf]) > 0)
        y = np.maximum.accumulate(y[::-1])[::-1]
        method_line(ax, nm, x[first:], y[first:])
        if k == "rb_iqae" and y[first:][(x[first:] >= xlim[0]) & (x[first:] <= xlim[1])].max(initial=0) < FLOOR_Y:
            hidden.append("RB+IQAE")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set(xlim=xlim, ylim=(100 * FLOOR_Y, 100))
    percent(ax.yaxis, [0.01, 0.1, 1, 10, 100])
    if hidden:
        ax.text(0.97, 0.95, ", ".join(hidden) + ":\nbelow 0.01% at every budget", transform=ax.transAxes, fontsize=6.5,
                ha="right", va="top", color=DARK, linespacing=1.0)


def fig_queries_all(D: dict) -> plt.Figure:
    """Fig 8: relative error against queries, 2, 5 and 40 countries."""
    C = D["cases"]
    fig, axes = plt.subplots(3, 5, figsize=(WIDTH, 4.5), sharex=True, sharey=True,
                             gridspec_kw=dict(wspace=0.07, hspace=0.1, left=0.1, right=0.965, top=0.95, bottom=0.1))
    for i, key in enumerate(("adb", "five", "forty")):
        for j, r in enumerate(single(C[key])):
            ax = axes[i, j]
            error_panel(ax, r, (3e2, 1e11))
            ax.xaxis.set_major_locator(FixedLocator([1e3, 1e6, 1e9]))
            ax.xaxis.set_minor_locator(NullLocator())
            if i == 0:
                ax.set_title(f"({'abcde'[j]}) {QUESTIONS[j]}")
        row = ("2 countries, ADB", "5 countries", "40 countries")[i]
        axes[i, 4].text(1.05, 0.5, row, transform=axes[i, 4].transAxes, rotation=270, va="center", fontsize=9)
    fig.supxlabel("Queries", fontsize=9, y=0.02)
    fig.supylabel("Relative error", fontsize=9, x=0.02)
    method_legend(fig, WITH_DIST, loc="upper center", bbox_to_anchor=(0.53, 0.01), ncol=5, columnspacing=1.2)
    return fig


def fig_queries_hard(D: dict) -> plt.Figure:
    """Fig 9: the same for 40 countries at three rarities; P(event) in each panel, and a note
    where RB-MC (at its pilot) and quantum (at its first budget) both sit at their fixed minimum."""
    from analysis.figure_data import winners

    rows = D["cases"]["forty"]
    fig, axes = plt.subplots(4, 3, figsize=(WIDTH, 5.6), sharex=True, sharey=True,
                             gridspec_kw=dict(wspace=0.09, hspace=0.34, left=0.1, right=0.98, top=0.96, bottom=0.08))
    for i, (kind, name) in enumerate((("pay", "of 40 pay"), ("tail", "Loss > {:.0%}"), ("stop", "Stop-loss {:.0%}"), ("full", "exhausted"))):
        for j, r in enumerate(levels(rows, kind)):
            ax = axes[i, j]
            error_panel(ax, r, (3e2, 1e12))
            ax.xaxis.set_major_locator(FixedLocator([1e3, 1e6, 1e9, 1e12]))
            ax.xaxis.set_minor_locator(NullLocator())
            lab = f"{r['x']}+ {name}" if kind in ("pay", "full") else name.format(r["x"] / 160)
            ax.set_title(f"({'abcdefghijkl'[3 * i + j]}) {lab}")
            ax.set_title("$P=$" + fmt_p(prob_of(r, rows)), loc="right", fontsize=7.5)
            codes = winners(r, np.array([1e-2, 1e-3]))[0]
            if "floor" in codes:
                at = " and ".join(e for e, c in zip(("1%", "0.1%"), codes) if c == "floor")
                ax.text(0.97, 0.53, f"tie at {at}\n(both at fixed minimum)",
                        transform=ax.transAxes, fontsize=6.5, ha="right", va="bottom", color=DARK, linespacing=1.0)
    fig.supxlabel("Queries", fontsize=9, y=0.015)
    fig.supylabel("Relative error", fontsize=9, x=0.01)
    method_legend(fig, ALL_METHODS, loc="upper center", bbox_to_anchor=(0.54, 0.005), ncol=4, columnspacing=1.4)
    return fig


# ------------------------------------------------------------ Figure 10: runtime
KINDS = (("pay", "Joint payment"), ("tail", "Loss > T"), ("stop", "Stop-loss"), ("full", "Joint exhaustion"))


def four_panels(height: float, sharex: bool = True) -> tuple[plt.Figure, np.ndarray]:
    """2x2 log-log panels, one per question kind; sharex=False lets panel (a) have its own x."""
    fig, axes = plt.subplots(2, 2, figsize=(WIDTH, height), sharex=sharex, sharey=True,
                             gridspec_kw=dict(wspace=0.07, hspace=0.3 if not sharex else 0.2, left=0.12, right=0.98, top=0.95, bottom=0.11))
    for i, ax in enumerate(axes.flat):
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(f"({'abcd'[i]}) {KINDS[i][1]}")
    fig.supxlabel("P(event), rarer to the right (stop-loss: P(L > its threshold))", fontsize=9, y=0.02)
    return fig, axes


def fig_runtime(D: dict) -> plt.Figure:
    """Fig 10: time to 5% error against P(event)."""
    rows = D["cases"]["forty"]
    fig, axes = four_panels(4.0, sharex=False)
    ser = [("Monte Carlo", "mc", MID, "-", 1.5), ("IQAE, one circuit", "one", MONO, "-", 1.8), ("IQAE, split by shocks", "split", SPLIT, "-", 2.2),
           ("IQAE split, 100 times faster hardware", "split100", SPLIT, "--", 1.6), ("Rao–Blackwell MC", "rb", RB, "-", 1.8),
           ("Rao–Blackwell + IQAE", "rb_iqae", RBQ, "-", 2.2)]
    ser = [s for s in ser if s[1] in rows[0]["seconds"]]  # older runs have no rb_iqae
    use = {k: sorted(levels(rows, k), key=lambda r: -prob_of(r, rows)) for k, _ in KINDS}
    every = [r["seconds"][k] for rs in use.values() for r in rs for _, k, *_ in ser]
    lo, hi = min(every) / 3, max(every) * 3
    for ax, (kind, _) in zip(axes.flat, KINDS):
        rs = use[kind]
        x = [prob_of(r, rows) for r in rs]
        for nm, k, col, ls, lw in ser:
            ax.plot(x, [r["seconds"][k] for r in rs], ls=ls, marker="o", ms=3.5, color=col, lw=lw)
        ax.set_ylim(lo, hi)
        t = {1e-3: "1 ms", 0.01: "0.01 s", 1: "1 s", 60: "1 min", 3600: "1 hour", 86400: "1 day", 2.63e6: "1 month", 3.16e7: "1 year"}
        ax.yaxis.set_major_locator(FixedLocator([v for v in t if lo <= v <= hi]))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: t.get(v, "")))
        ax.yaxis.set_minor_locator(NullLocator())
        prob_axis(ax, x)
    fig.supylabel("Time to 5% error", fontsize=9, x=0.005)
    fig.legend(handles=[Line2D([], [], color=c, ls=ls, lw=lw, marker="o", ms=3.5, label=nm) for nm, _, c, ls, lw in ser],
               loc="upper center", bbox_to_anchor=(0.53, 0.01), ncol=3, columnspacing=1.4)
    return fig


# ------------------------------------------------- Figure 11: which method where
EXACT_BG, RB_BG, Q_BG, RBQ_BG = "#E9ECEF", "#FBE4D3", "#D7E4F4", "#D3EFE6"


GROUP = {"RB": "RB", "Q": "quantum", "RQ": "quantum", "tie": "tie", "floor": "tie"}  # panel (b) colours
GROUP_BG = {"RB": RB_BG, "quantum": Q_BG, "tie": "#FFFFFF"}


def runs(codes: list[str]) -> list[tuple[int, int, str]]:
    """Stretches [start, end) of equal panel-(b) colour along the error grid."""
    out, start = [], 0
    for k in range(1, len(codes) + 1):
        if k == len(codes) or GROUP[codes[k]] != GROUP[codes[start]]:
            out.append((start, k, GROUP[codes[start]]))
            start = k
    return out


def fig_regime(D: dict) -> plt.Figure:
    """Fig 11: which method where (exact, RB-MC, IQAE split, RB+IQAE)."""
    R = D["regime"]
    fig = plt.figure(figsize=(WIDTH, 5.3))

    # (a) can the exact solver do it?
    ax = fig.add_axes([0.085, 0.655, 0.375, 0.305])
    plain(ax)
    ax.tick_params(length=3)
    ax.set_yscale("log")
    ax.set(xlim=(0, 62), ylim=(0.9, 40))
    chance = lambda f: 100 * (1 - np.exp(-R["rate"] * np.asarray(f, float)))

    def best(w):  # exact is possible if either solver finishes (60 s): story merging or listing
        n, fm = np.array(R[f"border{w}"], float).T
        fl = np.array(R.get(f"list{w}", R[f"border{w}"]), float)[:, 1]
        return n, np.maximum(fm, fl)

    F_TOP = 30.0  # highest frequency the border search tries: exact finished at every f tried
    n5, f5 = best(5)
    n3, f3 = best(3)
    seen = [chance(f) for f in (f5, f3) for f in f if f < F_TOP]
    top = 1.5 * max(40, max(seen))  # y limit from the data (A3); capped points run off the top
    ax.set_ylim(0.9, top)
    ax.set_facecolor(EXACT_BG)
    ax.fill_between(n5, np.minimum(chance(f5), top), top, color="#FFFFFF", zorder=0.5)
    ax.fill_between([60, 62], chance(f5)[-1], top, color="#FFFFFF", zorder=0.5)
    for n, f, ls, lw, mk in ((n5, f5, "-", 2, "o"), (n3, f3, "--", 1.2, "s")):
        ax.plot(n, chance(f), color="black", lw=lw, ls=ls)
        ax.plot(n[f < F_TOP], chance(f[f < F_TOP]), mk, color="black", ms=3 if mk == "o" else 2.6, ls="")
    for w, ls in ((5, "-"), (3, "--")):  # predicted from the case count
        if f"formula{w}" in R:
            n, f = np.array(R[f"formula{w}"], float).T
            ax.plot(n, chance(f), color=RB, lw=1.0, ls=ls, zorder=4)
    hi5 = chance(f5)[-1] >= chance(f3)[-1]
    ax.text(n5[-1] - 0.5, chance(f5)[-1] * (1.15 if hi5 else 1 / 1.15), "groups of 5", fontsize=7.5, ha="right", va="bottom" if hi5 else "top")
    ax.text(n3[-1] - 0.5, chance(f3)[-1] * (1 / 1.15 if hi5 else 1.15), "groups of 3", fontsize=7.5, ha="right", va="top" if hi5 else "bottom")
    if "formula5" in R:
        ax.legend(handles=[Line2D([], [], color="black", marker="o", ms=3, lw=1.5, label="measured, better solver"),
                           Line2D([], [], color=RB, lw=1.0, label=r"listing formula: cases $\leq 2\cdot10^9$")],
                  loc="upper right", bbox_to_anchor=(1.0, 0.86), fontsize=6.5, handlelength=1.8, borderaxespad=0.3)
    for x, y, t, dx, dy, ha in ((2, chance(1), "ADB bonds", 0.2, -0.5, "left"), (5, R["ca"], "Central Asia", 2, 0.2, "left"), (40, chance(1), "40 countries", -1.5, -0.3, "right")):
        ax.plot(x, y, "o", ms=6, color=SPLIT, mec="white", mew=0.8, zorder=5)
        ax.text(x + dx, y + dy, t, fontsize=8, ha=ha, va="top" if dy < 0 else "bottom")
    ax.text(1.5, top / 5, "Exact solver", fontsize=9, ha="left", fontweight="bold", color="#333333")
    ax.text(1.5, top / 6.2, "better of merging\nand listing", fontsize=7, ha="left", va="top", color="#333333", linespacing=1.1)
    ax.text(60.5, top / 1.3, "Exact breaks: use (b)", fontsize=9, ha="right", va="center", fontweight="bold", color="#333333")
    percent(ax.yaxis, [t for t in (1, 2, 4, 10, 30, 60) if t < top])
    ax.set(xlabel="Countries in the portfolio", ylabel="Yearly chance that a contract pays")
    ax.set_title("(a) Is exact possible? (60 s, rain on)")

    # (b) if not: the winner along the wanted error, 40 countries, three rarities per question
    ax = fig.add_axes([0.605, 0.655, 0.385, 0.305])
    plain(ax)
    ax.tick_params(axis="x", length=3)
    ax.set_xscale("log")
    ax.set(xlim=(5, 0.02), ylim=(4, 0))
    e = 100 * np.array(R["errors"])
    edge = np.sqrt(e[1:] * e[:-1])  # stretch boundaries halfway (in log) between grid points
    lo_e, hi_e = np.r_[e[0], edge], np.r_[edge, e[-1]]
    for i, (k, nm) in enumerate(KINDS):
        for j, codes in enumerate(R["bars"][k]):
            y, h = i + 0.12 + 0.26 * j, 0.24
            ax.add_patch(Rectangle((5, y), 0.02 - 5, h, fc="none", ec="#CCCCCC", lw=0.4))
            for a, b, g in runs(codes):
                if g != "tie":
                    ax.barh(y + h / 2, hi_e[b - 1] - lo_e[a], left=lo_e[a], height=h, color=GROUP_BG[g], lw=0)
            for rel, col in ((1e-2, 0), (1e-3, 1)):  # the bar must agree with panel (c)
                at = int(np.argmin(np.abs(np.log(e / (100 * rel)))))
                assert GROUP[codes[at]] == GROUP[R["best"][j][i + 1][col]], (k, j, rel)
        mid = R["bars"][k][1]  # labels from the middle rarity's stretches
        for g, txt, col in (("RB", "RB-MC", "#A34A08"), ("quantum", "quantum", SPLIT)):
            st = [(np.log10(lo_e[a] / hi_e[b - 1]), a, b) for a, b, gg in runs(mid) if gg == g]
            if st and max(st)[0] > 0.45:
                _, a, b = max(st)
                ax.text(np.sqrt(lo_e[a] * hi_e[b - 1]), i + 0.5, txt, fontsize=8, ha="center", va="center", color=col, fontweight="bold")
        ax.axhline(i + 1, color="black", lw=0.5)
    for v in (1, 0.1):
        ax.axvline(v, color=DARK, lw=0.7, ls=(0, (1, 1.5)))
    ax.set_yticks(np.arange(4) + 0.5, [nm.replace(" ", "\n", 1) if nm.startswith("Joint") else nm for _, nm in KINDS])
    ax.xaxis.set_major_locator(FixedLocator([5, 1, 0.1, 0.02]))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}%"))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set(xlabel="Wanted relative error")
    ax.set_title("(b) If exact breaks: fewest queries")
    ax.legend(handles=[Rectangle((0, 0), 1, 1, fc=RB_BG, label="RB-MC"), Rectangle((0, 0), 1, 1, fc=Q_BG, label="quantum*"),
                       Rectangle((0, 0), 1, 1, fc="white", ec="#CCCCCC", lw=0.4, label="tie")],
              loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3, fontsize=7, handlelength=1.2, columnspacing=1.0)

    # (c) table of use cases: best method, gain over the brief, gain over RB-MC
    ax = fig.add_axes([0.175, 0.03, 0.82, 0.38])
    ax.set(xlim=(0, 15.6), ylim=(5, 0))
    ax.axis("off")
    rows = ["ADB, 2 countries", "Central Asia, 5"] + ["40†, P(L>T) = " + fmt_p(x) for x in R["prob"]]
    heads = ("Expected\nloss", "Joint\npayment", "Loss\n> T", "Stop-\nloss", "Joint\nexhaust.")

    def cell(x, i, w, t, code):
        fc, tc = {"RB": (RB_BG, "#8A3D05"), "Q": (SPLIT, "white"), "RQ": (RBQ, "white"), "exact": (EXACT_BG, "#222222"),
                  "eq": ("#FFFFFF", "#222222")}[code]
        ax.add_patch(Rectangle((x, i), w, 1, fc=fc, ec="white", lw=1.0))
        ax.text(x + w / 2, i + 0.5, t, fontsize=7 if w < 1 else 8, ha="center", va="center", color=tc)

    def ratio(v):
        return f"{v:.2f}" if v < 0.995 else f"{v:.2g}"

    for i, nm in enumerate(rows):
        ax.text(-0.12, i + 0.5, nm, fontsize=8, ha="right", va="center")
        for j in range(5):
            if i < 2 or j == 0:  # the expected loss is a sum of averages, exact for any size
                cell(j, i, 1, "exact", "exact")
                cell(10.6 + j, i, 1, "exact", "exact")
            else:
                for h, c in enumerate(R["best"][i - 2][j]):
                    cell(j + h / 2, i, 0.5, {"tie": "=", "floor": "="}.get(c, c), "eq" if c in ("tie", "floor") else c)
                for h, v in enumerate(R["rb_gain"][i - 2][j]):
                    code = "eq" if v is None or 1 / TIE < v < TIE else "Q" if v >= TIE else "RB"
                    cell(10.6 + j + h / 2, i, 0.5, "=" if v is None else ratio(v), code)
            v = R["gain"][i][j]
            code = "Q" if v >= TIE else "eq"
            cell(5.3 + j, i, 1, f"{fmt(v)}×" if v >= TIE else "tie" if v > 1 / TIE else f"{v:.2g}×", code)
    for x0, title in ((0, "Best method\n(left 1%, right 0.1%)"), (5.3, "Quantum* gain over the\nbrief's best sampler, 1%"),
                      (10.6, "Quantum* gain over the best\nclassical method, × (1% | 0.1%)")):
        ax.add_patch(Rectangle((x0, 0), 5, 5, fc="none", ec="black", lw=1, clip_on=False))
        ax.plot([x0, x0 + 5], [2, 2], color="black", lw=2)
        for j, t in enumerate(heads):
            ax.text(x0 + j + 0.5, -0.12, t, fontsize=7.5, ha="center", va="bottom", linespacing=1.0)
        ax.text(x0 + 2.5, -1.2, title, fontsize=8, ha="center", va="bottom", linespacing=1.1)
    ax.text(0, 5.2, "RB: Rao–Blackwell MC   Q: IQAE split   RQ: Rao–Blackwell + IQAE   =: within 1.3×, or both methods at their "
            "fixed minimum cost   *quantum: the better of IQAE split and RB+IQAE\nBest classical: exact for ADB and Central Asia "
            "(instant), RB-MC for 40 countries.   †40 countries, one group layout (seed 0), as in (b): if exact is not used.\n"
            "Exact finishes here (see (a)), but to 1e-5 in probability, not to 1% of a rare value.",
            fontsize=6.5, ha="left", va="top", color=DARK, linespacing=1.3)
    fig.text(0.008, 0.49, "(c) Use cases", fontsize=9, va="bottom")
    return fig


# ---------------------------------------------------- Figure 12: scaling with rarity
def queries_at(r: dict, rel: float, key: str = "split") -> float:
    """Queries of an IQAE method (split or rb_iqae) at a relative error, from its measured error curve."""
    x, y = np.array(r[key][0]), np.maximum.accumulate(np.array(r[key][1])[::-1])[::-1]
    return float(np.exp(np.interp(-np.log(rel), -np.log(y), np.log(x))))


def fig_scaling(D: dict) -> plt.Figure:
    """Fig 12: queries for 1% error against P(event), median of five layouts (band: middle three)."""
    rob, rows = D["robust7"], D["cases"]["forty"]
    xs = {k: [prob_of(r, rob) for r in rob if r["kind"] == k] + [prob_of(r, rows) for r in levels(rows, k)] for k, _ in KINDS}
    own = max(xs["pay"]) / min(xs["pay"]) < 10  # joint payment inside one decade: its own x axis
    fig, axes = four_panels(4.3, sharex=not own)
    mk = {"Monte Carlo": "s", "importance": "v", "stratified": "^", "IQAE, split by shocks": "o", "Rao–Blackwell MC": "D", "IQAE, one circuit": "P",
          "Rao–Blackwell + IQAE": "*"}
    curves = {"Monte Carlo": lambda r: r["base"]["Monte Carlo"] / 1e-4, "importance": lambda r: r["base"]["importance"] / 1e-4,
              "stratified": lambda r: r["base"]["stratified"] / 1e-4, "IQAE, split by shocks": lambda r: queries_at(r, 0.01),
              "Rao–Blackwell MC": lambda r: (r["sd"] / 0.01) ** 2 + r["pilot"]}
    if "rb_iqae" in rob[0]:
        curves["Rao–Blackwell + IQAE"] = lambda r: queries_at(r, 0.01, "rb_iqae")
    ys = []
    for ax, (kind, _) in zip(axes.flat, KINDS):
        seeds = sorted({r["seed"] for r in rob})
        G = [sorted([r for r in rob if r["seed"] == s and r["kind"] == kind], key=lambda r: r["x"]) for s in seeds]
        x = np.median([[prob_of(r, rob) for r in g] for g in G], 0)
        for nm, f in curves.items():
            c, ls, lw = METHOD[nm]
            Y = np.array([[f(r) for r in g] for g in G])
            Y = np.sort(Y, axis=0)
            ax.fill_between(x, Y[1], Y[-2], color=c, alpha=0.25, lw=0)  # middle three layouts
            ax.plot(x, np.median(Y, 0), color=c, ls=ls, lw=lw, marker=mk[nm], ms=6 if mk[nm] == "*" else 3.8, mfc="white" if mk[nm] in "sv^" else c, mew=1)
            ys += [Y[1], Y[-2]]
        rs = levels(rows, kind)
        c, ls, lw = METHOD["IQAE, one circuit"]
        one = [r["queries"]["0.01"]["IQAE one"] for r in rs]
        ax.plot([prob_of(r, rows) for r in rs], one, color=c, ls=ls, lw=lw, marker="P", ms=4.5)
        ys.append(one)
        prob_axis(ax, xs[kind] if own and kind == "pay" else [v for k, v in xs.items() for v in v if not own or k != "pay"])
    lo, hi = data_ylim(axes[0, 0], np.concatenate([np.ravel(y) for y in ys]))
    for ax in axes.flat:
        ax.set_ylim(lo, hi)
        ax.yaxis.set_major_locator(FixedLocator([10.0**e for e in range(0, 20, 2) if lo <= 10.0**e <= hi]))
        ax.yaxis.set_minor_locator(NullLocator())
    fig.supylabel("Queries for 1% error", fontsize=9, x=0.015)
    hs = []
    for nm in ("Monte Carlo", "importance", "stratified", "IQAE, one circuit", "IQAE, split by shocks", "Rao–Blackwell MC", "Rao–Blackwell + IQAE"):
        if nm not in curves and nm != "IQAE, one circuit":
            continue
        c, ls, lw = METHOD[nm]
        hs.append(Line2D([], [], color=c, ls=ls, lw=lw, marker=mk[nm], ms=4, mfc="white" if mk[nm] in "sv^" else c, label=nm[0].upper() + nm[1:]))
    fig.legend(handles=hs, loc="upper center", bbox_to_anchor=(0.54, 0.01), ncol=4, columnspacing=1.6, handlelength=2.6)
    return fig


# ------------------------------------- Figures 13 and 16: how the quantum part runs
def diagram(height: float, ylim: tuple[float, float]):
    """A blank figure in the style of Fig 1, with box and arrow drawers."""
    fig = plt.figure(figsize=(WIDTH, height))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, 100), ylim=ylim)
    ax.axis("off")

    def box(x, y, w, h, text="", face="white", edge=DARK, fs=8):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.2,rounding_size=1.2", fc=face, ec=edge, lw=1))
        if text:
            ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, linespacing=1.25)

    def arrow(x0, y0, x1, y1, text="", tx=0, ty=0):
        ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", lw=1, color=DARK, shrinkA=0, shrinkB=0))
        if text:
            ax.text((x0 + x1) / 2 + tx, (y0 + y1) / 2 + ty, text, fontsize=8, ha="center", va="center")

    return fig, ax, box, arrow


def fig_rb_loader(D: dict) -> plt.Figure:
    """Fig 13: the RB+IQAE circuit for one number of shared shocks S, in plain blocks: where the
    shocks land, hits per country, the hit pattern, a table look-up that sets the answer qubit;
    IQAE repeats this Load and reads the answer qubit."""
    fig, ax, box, arrow = diagram(3.3, (-15, 41))
    q = dict(fc="#D6E3F3", ec=SPLIT)
    W = {"shocks": 31, "hits": 24, "pattern": 17, "answer": 10}
    lab = {"shocks": "where the\n$S$ shocks land", "hits": "hits per\ncountry", "pattern": "hit pattern", "answer": "answer qubit"}
    for k, y in W.items():
        ax.plot([14, 84.5 if k == "answer" else 82], [y, y], color=DARK, lw=0.8, zorder=1)
        ax.text(13, y, lab[k], fontsize=8, ha="right", va="center", linespacing=1.1)

    def step(x, w, top, bot, text, **kw):
        y0, y1 = W[bot] - 2.6, W[top] + 2.6
        ax.add_patch(FancyBboxPatch((x, y0), w, y1 - y0, boxstyle="round,pad=0,rounding_size=0.8", lw=1, zorder=3, **(kw or q)))
        ax.text(x + w / 2, (y0 + y1) / 2, text, fontsize=7.8, ha="center", va="center", zorder=4, linespacing=1.2)

    # Load: four steps inside a dashed frame
    ax.add_patch(FancyBboxPatch((16, 6), 54.5, 31, boxstyle="round,pad=0,rounding_size=1.2", fc="none", ec=MID, lw=0.9, ls=(0, (3, 2)), zorder=2))
    ax.text(17, 38.6, "Load: one random scenario with $S$ shocks", fontsize=8.5, va="center")
    step(17.5, 11, "shocks", "shocks", "1. Shocks\nland")
    step(31, 11, "shocks", "hits", "2. Count hits\nper country")
    step(44.5, 11, "hits", "pattern", "3. Sort into\na pattern")
    step(58, 11, "pattern", "answer", "4. Look up\nthe chance,\nset answer")
    # what each step holds, for a small example
    ex = [(23, "e.g. 3 shocks hit\ngroups A, B, A"), (36.5, "e.g. country 7:\n2 hits"),
          (50, "e.g. 30 countries\n0 hits, 5 one hit,\n5 two hits"), (63.5, "answer = 1 with\nthat chance\n(e.g. 0.012)")]
    for x, t in ex:
        ax.text(x, 1.2, t, fontsize=7, ha="center", va="center", color="#555555", style="italic", linespacing=1.15)
    # the table, worked out beforehand
    box(18, -13.5, 50, 5.5, "Table, on a normal computer, once: the exact chance of the event\nfor every pattern (payouts averaged by formula)", face="#EFEFEF", edge=MID, fs=7.5)
    ax.annotate("", (67.8, 7.3), (67.8, -8.2), arrowprops=dict(arrowstyle="-|>", lw=1, color=DARK, connectionstyle="arc3,rad=0.3", shrinkA=0, shrinkB=0))
    # IQAE repeats Load and reads the answer qubit
    step(74, 6, "shocks", "answer", "IQAE", fc="#E9DDF3", ec="#7A4FA0")
    ax.add_patch(FancyBboxPatch((84.5, W["answer"] - 2.2), 5, 4.4, boxstyle="round,pad=0,rounding_size=0.6", fc="white", ec=DARK, lw=1, zorder=3))
    ax.text(87, W["answer"], "read", fontsize=7.5, ha="center", va="center", zorder=4)
    ax.text(74, 38.6, "IQAE: repeats Load (and undoes it) many times", fontsize=8.5, va="center")
    ax.text(87, 1.2, "how often it\nreads 1 = the\naverage chance\nfor this $S$", fontsize=7.8, ha="center", va="center", linespacing=1.15)
    return fig


def fig_jobs(D: dict) -> plt.Figure:
    """Fig 17: how the work is spread, the same for both quantum methods: a classical step,
    one QPU per number of shared shocks S (Load then IQAE), a classical sum."""
    fig, ax, box, arrow = diagram(3.2, (-2, 47))
    box(14, 38, 72, 7.5, "How likely is each number of shocks $S$?\nFew shocks: worked out exactly.  Each other $S$: its own QPU")
    for x0, name in ((3.0, "QPU 1"), (39.0, "QPU 2")):
        box(x0, 12.5, 30, 20)
        ax.text(x0 + 1, 31.0, name, fontsize=8, va="center")
        for lab, y in (("shocks", 28.5), ("work", 23.0), ("answer", 17.0)):
            ax.plot([x0 + 9, x0 + 29.5], [y, y], color=DARK, lw=0.7, zorder=1)
            ax.text(x0 + 1, y, lab, fontsize=7.5, va="center")
        for bx, bw, txt, rot in ((x0 + 9.5, 13, "Load:\nset up one\nrandom scenario", 0), (x0 + 23.6, 5.2, "IQAE", 90)):
            ax.add_patch(FancyBboxPatch((bx, 15.2), bw, 15.1, boxstyle="round,pad=0,rounding_size=0.8", fc="white", ec=DARK, lw=1, zorder=3))
            ax.text(bx + bw / 2, 22.75, txt, fontsize=7.2, ha="center", va="center", zorder=4, linespacing=1.2, rotation=rot)
        arrow(x0 + 15, 37.6, x0 + 15, 33.2, "one $S$", tx=4)
        arrow(x0 + 15, 12.0, x0 + 15, 6.8, "answer for this $S$", tx=8.5)
    ax.text(84, 22.5, "⋯  one QPU for\neach other $S$,\nall at the same time", fontsize=8, ha="center", va="center", linespacing=1.3)
    box(14, -1.5, 72, 7.5, "Add up the answers, each weighted by how likely its $S$ is")
    return fig


def fig_load(D: dict) -> plt.Figure:
    """Fig 16: the one difference between IQAE split and RB+IQAE, as two pipelines: what the
    quantum computer simulates, and what a normal computer works out beforehand."""
    fig, ax, box, arrow = diagram(2.75, (-10, 33))
    q = dict(face="#D6E3F3", edge=SPLIT)
    c = dict(face="#EFEFEF", edge=MID)
    for x, kw, lab in ((22, q, "on the quantum computer"), (52, c, "on a normal computer, once, beforehand")):
        ax.add_patch(FancyBboxPatch((x, 30.2), 3, 2, boxstyle="round,pad=0,rounding_size=0.4", fc=kw["face"], ec=kw["edge"], lw=1))
        ax.text(x + 4.2, 31.2, lab, fontsize=8, va="center")
    # IQAE split: the quantum computer simulates everything
    y = 16
    ax.text(0.5, y + 4, "IQAE split", fontsize=8.5, va="center", color=SPLIT)
    steps = [(17, 16, "Shocks land\non countries"), (38, 18, "Each hit country's\npayout is drawn"),
             (61, 17, "Did the event\nhappen?"), (83, 16, "IQAE: how often\nit happened")]
    for i, (x, w, t) in enumerate(steps):
        box(x, y, w, 8, t, **q)
        if i:
            px, pw, _ = steps[i - 1]
            arrow(px + pw + 0.7, y + 4, x - 0.7, y + 4)
    # RB+IQAE: payouts are averaged beforehand, the quantum computer only places the shocks
    y = 2
    ax.text(0.5, y + 4, "RB+IQAE", fontsize=8.5, va="center", color=RBQ)
    steps = [(17, 16, "Shocks land\non countries"), (38, 40, "Look up the chance of the event\nfor these hits"),
             (83, 16, "IQAE: average\nof the chances")]
    for i, (x, w, t) in enumerate(steps):
        box(x, y, w, 8, t, **q)
        if i:
            px, pw, _ = steps[i - 1]
            arrow(px + pw + 0.7, y + 4, x - 0.7, y + 4)
    box(38, -9, 40, 5.5, "Table: the exact chance for every way the hits can\nfall, payouts averaged by formula", fs=7.5, **c)
    arrow(58, -2.8, 58, 1.3)
    return fig


# ------------------------------------------- Figure 14: complexity and RB+IQAE
def fig_complexity(D: dict) -> plt.Figure:
    """Fig 14: complexity formulas against simulated queries; RB-MC, split and RB+IQAE."""
    C = D["cases"]
    forty = [r for r in C["forty"] if r["kind"] != "loss"]
    # (a) one circuit: 16 sqrt((1 - p) / p) / delta; split: 16 A / (p delta), A = (sum (w sqrt(a (1 - a)))^(2/3))^(3/2)
    items = [(r, r["value"] / r["scale"]) for key in ("adb", "five", "forty") for r in C[key]]
    one = np.array([(np.sqrt((1 - q) / q) / x, r["queries"][str(x)]["IQAE one"]) for r, q in items if 0 < q < 1 for x in (0.05, 0.01, 0.001)])
    one = one[one[:, 1] <= 4.2e6]  # only runs that reached the error inside the simulated budget
    split = []
    for r in forty:
        st = r["strata"]
        W, a, L = np.array(st["W"]), np.array(st["a"]) / st["scale"], np.array(st["listed"], bool)
        p = W @ a
        k = kept(W, a, L)
        A = ((W[k] * np.sqrt(a[k] * (1 - a[k]))) ** (2 / 3)).sum() ** 1.5
        split += [(A / p / x, r["queries"][str(x)]["IQAE split"]) for x in (0.05, 0.01, 0.001)]
    split = np.array(split)
    fig = plt.figure(figsize=(WIDTH, 2.75))
    ax = fig.add_axes([0.085, 0.17, 0.335, 0.74])
    ax.plot(np.logspace(0, 10, 10), np.logspace(0, 10, 10), color=DARK, lw=0.8)
    for v, c, nm in ((one, MONO, "one circuit"), (split, SPLIT, "split by shocks")):
        if len(v):
            ax.plot(16 * v[:, 0], v[:, 1], "o", ms=3.6, color=c, mec="white", mew=0.3, label=nm)
    ax.set_xscale("log")
    ax.set_yscale("log")
    pts = np.concatenate([v * [16, 1] for v in (one, split) if len(v)])
    lim = (10 ** np.floor(np.log10(pts.min() / 1.5)), 10 ** np.ceil(np.log10(pts.max() * 1.5)))
    ax.set(xlim=lim, ylim=lim, xlabel="Queries, formula", ylabel="Queries, simulated")
    pow10(ax.xaxis, 2)
    pow10(ax.yaxis, 2)
    ax.xaxis.set_major_locator(FixedLocator(10.0 ** np.arange(1, 10, 2)))
    ax.yaxis.set_major_locator(FixedLocator(10.0 ** np.arange(1, 10, 2)))
    ax.legend(loc="lower right", handletextpad=0.1, borderpad=0.2)
    ax.set_title("(a) Formula against simulation")

    # (b, c) 40 countries, the questions at about 1 in 100,000
    names = {"pay": "Joint\npayment", "tail": "Loss > T", "stop": "Stop-loss", "full": "Joint\nexhaustion"}
    for j, rel in enumerate(("0.01", "0.001")):
        ax = fig.add_axes([0.525 + 0.24 * j, 0.17, 0.225, 0.74])
        ax.set_xscale("log")
        for y, kind in enumerate(names):
            q = [x for x in forty if x["kind"] == kind][1]["queries"][rel]
            m = q["RB+IQAE"]
            ax.hlines(y, min(q["RB-MC"], m), max(q["RB-MC"], q["IQAE split"], m), color=LIGHT, lw=1, zorder=1)
            ax.plot(q["RB-MC"], y, "D", color=RB, ms=5)
            ax.plot(q["IQAE split"], y, "o", color=SPLIT, ms=5.5)
            ax.plot(m, y, "*", color=RBQ, ms=9, zorder=5)
        ax.set_yticks(range(4), list(names.values()) if j == 0 else [])
        ax.set_ylim(3.6, -0.6)
        v = [q for kind in names for q in ([x for x in forty if x["kind"] == kind][1]["queries"][rel][m] for m in ("RB-MC", "IQAE split", "RB+IQAE"))]
        ax.set_xlim(min(v) / 2.5, max(v) * 2.5)
        ax.grid(axis="y", visible=False)
        pow10(ax.xaxis, 1)
        ax.set_title(f"({'bc'[j]}) {'1%' if j == 0 else '0.1%'} error")
        ax.set_xlabel("Queries")
    fig.legend(handles=[Line2D([], [], marker="D", ls="", color=RB, ms=5, label="Rao–Blackwell MC"),
                        Line2D([], [], marker="o", ls="", color=SPLIT, ms=5.5, label="IQAE, split by shocks"),
                        Line2D([], [], marker="*", ls="", color=RBQ, ms=9, label="Rao–Blackwell + IQAE")],
               loc="upper center", bbox_to_anchor=(0.72, 0.03), ncol=3, handletextpad=0.1, columnspacing=1)
    return fig


# ------------------------------------------------------ Figure 15: the engine's inputs
GEO = {"KAZ": (0.55, 0.80), "UZB": (0.38, 0.47), "TKM": (0.12, 0.25), "KGZ": (0.80, 0.50), "TJK": (0.62, 0.22)}  # rough map


def usd(x: float) -> str:
    """\\$ amount with B/M/k (escaped: matplotlib reads $ as maths)."""
    return f"\\${x / 1e9:.2f}B" if x >= 1e9 else f"\\${x / 1e6:.0f}M" if x >= 1e6 else f"\\${x / 1e3:.0f}k"


def fig_inputs(D: dict) -> plt.Figure:
    """Fig 15: per engine input, how the countries are linked and what the engine answered."""
    E = D["engine"]
    fig = plt.figure(figsize=(WIDTH, 5.2))
    rows = ["Expected loss", "Joint payment", "Loss > T", "Stop-loss", "Joint exhaustion"]
    link = DARK
    for col, r in enumerate(E.values()):
        P = r["portfolio"]
        n, names = len(P["countries"]), P["countries"]
        synthetic = set(names) == {"average"}
        x0 = 0.03 + col * 0.33

        # top: shared earthquake groups (lines, width by rate) inside the shared rain (dashed)
        ax = fig.add_axes([x0, 0.53, 0.29, 0.36])
        ax.set(xlim=(-0.02, 1.02), ylim=(-0.04, 1.0), aspect="equal")
        ax.axis("off")
        title = P["title"].split(": ")[-1].split(" (")[0].replace(", irregular groups of 5", "")
        ax.text(0.5, 1.20, title, ha="center", va="bottom", fontsize=9, fontweight="bold", transform=ax.transAxes)
        ax.text(0.5, 1.10, "synthetic stress test" if synthetic else "real countries", ha="center", va="bottom",
                fontsize=7.5, color=DARK, transform=ax.transAxes)
        G, rate = P["groups"], P["group_rates"]
        if synthetic:
            ang = np.linspace(0, 2 * np.pi, n, endpoint=False) + np.pi / 2
            xy = np.c_[0.5 + 0.40 * np.cos(ang), 0.48 + 0.40 * np.sin(ang)]
            for k, g in enumerate(G):  # every group: a star from its centre; group 0 drawn bold
                c = xy[g].mean(axis=0)
                for i in g:
                    ax.plot([c[0], xy[i, 0]], [c[1], xy[i, 1]], color=link if k == 0 else MID, lw=1.3 if k == 0 else 0.3,
                            alpha=1 if k == 0 else 0.4, zorder=2 if k == 0 else 1)
            ax.text(0.5, 0.48, f"{len(G)} groups of {len(G[0])}\neach country in {len(G) * len(G[0]) // n}\n{100 * rate[0]:.2f}%/yr each",
                    ha="center", va="center", fontsize=6.5, color=DARK, bbox=dict(fc="white", ec="none", pad=1), zorder=5)
            radius = 0.022
        else:
            xy = np.array([GEO[c] for c in names]) if set(names) <= set(GEO) and n > 2 else np.c_[np.linspace(0.25, 0.75, n), np.full(n, 0.5)]
            for g, rt in zip(G, rate, strict=True):
                (xa, ya), (xb, yb) = xy[g[0]], xy[g[1]]
                ax.plot([xa, xb], [ya, yb], color=link, lw=0.8 + 600 * rt, zorder=1, solid_capstyle="round")
                above = n == 2 or abs(ya - yb) < 0.1
                dx, dy, ha = (0, 0.06, "center") if above else (0.05, 0.03, "left") if ya > 0.6 or yb > 0.6 else (-0.04, -0.05, "right")
                ax.text((xa + xb) / 2 + dx, (ya + yb) / 2 + dy, f"{100 * rt:.2f}%/yr", fontsize=6.5, color=DARK, ha=ha, va="center")
            radius = 0.1 if n == 2 else 0.08
        for i in range(n):
            ax.add_patch(Circle(xy[i], radius, fc="white", ec=DARK, lw=1.0, zorder=3))
            if not synthetic:
                ax.text(*xy[i], names[i], ha="center", va="center", fontsize=7, zorder=4)
        ax.add_patch(FancyBboxPatch((0.02, 0.02), 0.96, 0.92, boxstyle="round,pad=0,rounding_size=0.08", fc="none", ec=MID,
                                    lw=0.9, ls=(0, (3, 2))))
        ax.text(0.5, -0.06, f"shared rain, all countries: {100 * P['shared_rain']:.2f}%/yr", ha="center", va="top", fontsize=6.5, color=DARK)
        ax.text(0.5, -0.22, f"each country: quake {100 * P['quake']:.1f}%/yr, rain {100 * P['rain']:.1f}%/yr\n"
                f"T = {usd(P['threshold'])} of {usd(P['principal'])}, {P['years']}-year term",
                ha="center", va="top", fontsize=7, linespacing=1.3)

        # bottom: the answers and the method behind each
        ax = fig.add_axes([x0, 0.02, 0.29, 0.33])
        ax.set(xlim=(0, 1), ylim=(len(rows) + 0.9, 0))
        ax.axis("off")
        est, res = r["estimates"], r["resources"]
        for i, (label, k) in enumerate(zip(rows, est, strict=True)):
            v, method, q = est[k]["estimate"], res["methods"][k], res["queries"][k]
            y = i + 0.9
            sub = ""
            if i in (1, 4):
                word = "pay" if i == 1 else "exhausted"
                sub = (f"both {word}" if n == 2 else f"all {n} {word}") if n <= 5 else f"{k.split()[0]} of {n} {word}"
            if col == 0:
                ax.text(-0.04, y + 0.5, label, ha="right", va="center", fontsize=8)
            ax.text(0.03, y + 0.5 - (0.13 if sub else 0), usd(v) if i in (0, 3) else f"1 in {fmt(1 / v)}", ha="left", va="center",
                    fontsize=8, fontweight="bold")
            if sub:
                ax.text(0.03, y + 0.8, sub, ha="left", va="center", fontsize=6, color=DARK)
            fc, tc = {"exact": (EXACT_BG, "#222222"), "RB-MC": (RB_BG, "#8A3D05"), "RB+IQAE": (RBQ, "white"),
                      "IQAE split": (SPLIT, "white")}.get(method, (EXACT_BG, "#222222"))
            ax.add_patch(Rectangle((0.55, y + 0.08), 0.43, 0.84, fc=fc, ec="none"))
            ax.text(0.765, y + 0.5, method if not q else f"{method}\n{q:,} queries", ha="center", va="center", fontsize=6.5, color=tc,
                    linespacing=1.1)
            ax.plot([0, 1], [y, y], color="#DDDDDD", lw=0.6)
        ax.text(0.03, 0.45, "answer", fontsize=7, color=DARK, va="center")
        ax.text(0.765, 0.45, "method", fontsize=7, color=DARK, va="center", ha="center")
        sec = res["seconds"]
        ax.text(0.5, len(rows) + 0.95, f"engine time {sec:.2g} s" if sec >= 0.1 else f"engine time {1000 * sec:.0f} ms",
                ha="center", va="top", fontsize=6.5, color=DARK)
    return fig


# ------------------------------------------------------------------ captions and Table C
MODEL = ("Model: earthquakes + rain (ADB rain terms: 2% yearly trigger per country, shared rain at 25% of that rate).")
QUANTUM = "Quantum = the better of IQAE split and RB+IQAE."


def captions(D: dict) -> dict[str, str]:
    """Caption text per figure, numbers from the data (A4). Only for the figures the data allows."""
    C, out = D.get("cases", {}), {}
    out["fig1_method"] = ("The risk engine (Phase 2 prototype). Exact = compiled listing or story merging, whichever "
                          "finishes within the 60 s harness deadline; it handles ADB, Central Asia and 40 countries. Otherwise the shared shocks are split by "
                          "their number S: few shocks listed exactly, the rest by the method with the fewest queries (RB-MC, "
                          "IQAE split or RB+IQAE). The strata run in parallel on separate processors (distributed by shock "
                          f"count). {MODEL}")
    out["fig2_dependence"] = ("Dependence between the five countries in the World Bank earthquake catalogue. A hit is a loss of "
                              "at least USD 50m, the lowest attachment the organisers' holdout contracts can draw "
                              "(qjlb/holdout.py: attachment ~ U(50m, 400m)). (a) ρ = λ_ab/√(λ_a λ_b), the correlation of the "
                              "yearly hit counts (not Spearman). (b) Share of the 37,309 events that hit at least one country. "
                              "(c) ρ against the loss that counts as a hit; the levels span the holdout attachment range.")
    if "pairs" in D:
        P = D["pairs"]
        out["fig3_calibration"] = ("Appendix. (a) Joint hits per pair, (model − data)/√model, before and after calibration: the "
                                   "largest EM class (93% of events) hit each country independently, so it created joint hits "
                                   "the data does not have; it is replaced by one Poisson stream per country with the same hit "
                                   "rates. z uses the model's expected count also where the data has none "
                                   f"(e.g. {P['names'][7]}: data {P['data'][7]:.0f}, before {P['before'][7]:.3g}, after {P['after'][7]:.3g}). "
                                   "(b) Contract targets of the earthquake catalogue; error = model ÷ catalogue − 1 "
                                   "(model_a_pairs / model_a_classes).")
    if "overlap" in D:
        ws = sorted({r[0] for r in D["overlap_exact"]["0.5"]})
        out["fig4_overlap"] = ("20 identical countries on a ring, each with two neighbours; a shock hits w consecutive countries "
                               f"(points at w = {', '.join(map(str, ws))}). Own risk is fixed, so shared shocks per term = "
                               "n·s·0.119/w: wider shocks are rarer, so the solver lists fewer cases. s = share of each "
                               "country's paying quakes that are shared.")
    if "limits" in D:
        L = D["limits"]
        tw = "treewidth" in L[0]
        out["fig5_exact_limits"] = (("Exact = the faster of two solvers, compiled listing (L: fast with few shocks) and story "
                                     "merging (M: fast on narrow country–shock graphs); " if tw else "Exact = story merging (older run); ")
                                    + "breaks = both take more than 60 s (the harness deadline). 4% = ADB's yearly chance of a payment "
                                    "(brief, Table 1: KGZ 3.9%, TJK 3.9%); f = 3, 10 give 11%, 33%. Irregular groups: each shock "
                                    "hits a random set of w countries, every country is in w sets (e.g. w = 2: {1,4}, {2,6}, "
                                    "{3,5}, …); an assumption standing for several perils that group countries differently."
                                    + (" Shade: predicted cost of a standard exact method, 5^treewidth of the country–shock graph "
                                       "(min-fill-in upper bound, networkx); tw in each cell. Merging breaks where the treewidth "
                                       "is large, listing where shocks are many; exact breaks only where both hold. Cross-check "
                                       "of listing against brute force: limits_check.json." if tw else "") + f" {MODEL}")
    if "hard" in D:
        h = D["hard"]["0.5|loss > T"]
        S, W, a, L = (np.array(h[k]) for k in ("S", "W", "a", "listed"))
        ok = shown_S(h)
        share = W * a / (W @ a)
        big = ok & ~L.astype(bool) & (share >= 0.1)  # the strata that carry most of P(L>T)
        out["fig6_shock_split"] = (f"40 countries, T = 50% of the total limit, P(L>T) = {fmt_p_text(h['p'])}. Shock counts shown: "
                                   f"S = {S[ok].min()}…{S[ok].max()}, those listed exactly (S ≤ {S[L.astype(bool)].max()}) and "
                                   "those with P(S)·a_S ≥ 10⁻⁴·P(L>T) (the rule the code uses). (b) is P(S)·a_S / P(L>T), the "
                                   "share each S contributes, not a CDF. (c) Grover steps: after k steps P(flag) = "
                                   "sin²((2k+1)θ), with sin²θ = a. For relative error δ, k_max ≈ 2/(δ√a). One circuit: a = "
                                   f"P(L>T), tiny, so k_max is deep. Split: the strata that carry {100 * share[big].sum():.0f}% of "
                                   f"P(L>T) (S = {S[big].min()}–{S[big].max()}) have a_S = {fmt_p_text(a[big].min())} to "
                                   f"{fmt_p_text(a[big].max())}, {a[big].min() / h['p']:,.0f} to {a[big].max() / h['p']:,.0f} times "
                                   f"P(L>T), so k_max is {np.sqrt(a[big].min() / h['p']):.0f} to {np.sqrt(a[big].max() / h['p']):.0f} "
                                   f"times shorter. {MODEL}")
    out["fig7_circuit_check"] = ("Dots: P(flag = 1) from a state-vector simulation of the circuit after k Grover steps; line: "
                                 "theory sin²((2k+1)θ) with θ from the exact a. T = 75% only so that a is neither tiny nor near 1, "
                                 "so the oscillation is visible; this is a correctness test.")
    if C:
        out["fig8_queries_all"] = ("Relative error against queries, T = 50% of the total limit in every row (loss > T, stop-loss); "
                                   "40 countries: joint payment and exhaustion at the middle rarity. RB-MC and RB+IQAE use the "
                                   "same exact payoff given where shocks land; RB+IQAE gains only below about 0.1–0.5% error "
                                   "(1/ε against 1/ε²). Distributed IQAE (top two rows): one 5-qubit circuit per country and "
                                   "shock state, one QPU per country, combined classically; its queries are the ones spent on that "
                                   "question. ADB: simulated circuits, 10 shock states; 5 countries: each circuit's exact "
                                   "statistics, 420 shock states. Not run on 40 countries (it lists every shock state, 2·5⁴⁰ of them). "
                                   f"{QUANTUM} {MODEL}")
        F = C.get("forty", [])
        if F:
            ps = {k: ", ".join(fmt_p_text(prob_of(r, F)) for r in levels(F, k)) for k, _ in KINDS}
            out["fig9_queries_40countries"] = ("40 countries (one layout, seed 0), three rarities per question: P = "
                                               + "; ".join(f"{nm} {ps[k]}" for k, nm in KINDS)
                                               + ". \"Tie (both at fixed minimum)\": RB-MC at its pilot (≤ 1.1 × pilot) and the "
                                               "quantum method at its first IQAE budget, so the comparison is between two fixed "
                                               f"costs. {QUANTUM} {MODEL}")
            if "seconds" in F[0]:
                rb = max(r["seconds"]["rb"] for r in F)
                out["fig10_runtime"] = (f"Time to 5% error. RB-MC answers in under {rb:.2g} s everywhere: no speed claim. IQAE: "
                                        "queries × T gates per call of its own circuit / 10⁶ T gates per second; RB+IQAE costed "
                                        "with its own loader (quantum.resources.t_count_rb: no payout registers, no adder). "
                                        f"x: P(event), stop-loss at P(L > its threshold). {MODEL}")
    if "regime" in D:
        out["fig11_method_map"] = ("(a) Measured border of exact (the better of story merging and compiled listing, 60 s) and "
                                   "the listing border predicted from the case count: listing is feasible while Σ_{S≤S*} C(G+S−1, S) ≤ 2·10⁹ (about 12 s compiled), S* "
                                   "the smallest S with P(S > S*) < 10⁻¹⁰. (b) Winner along the wanted error (RB-MC queries "
                                   "(sd/ε)² + pilot against the quantum curves); white = within 1.3×. (b) and (c) use the same "
                                   "data: one layout (seed 0). (c) Best classical = exact for ADB and Central Asia (instant), "
                                   f"RB-MC for 40 countries. {QUANTUM} {MODEL}")
    if "robust7" in D:
        out["fig12_scaling"] = ("Queries for 1% error against P(event): median of five layouts (band: middle three); Fig 9 shows "
                                "one layout (seed 0), so values differ by the layout spread. Expected loss is left out: it is "
                                f"not a rare event and is exact by formula. {MODEL}")
    out["fig13_rb_loader"] = ("The RB+IQAE circuit for one number of shared shocks S. Load (dashed) sets up one random "
                              "scenario: 1. the S shocks land on country groups; 2. the hits of each country are counted; "
                              "3. the countries are sorted into a pattern: how many were hit 0, 1, 2, 3 and 4+ times; 4. the "
                              "chance of the event for that pattern is looked up and the answer qubit is set to 1 with that "
                              "chance. The table is worked out once on a normal computer, payouts averaged by formula, so the "
                              "circuit holds no payout or total-loss registers. IQAE repeats Load (and its undo) and reads the "
                              "answer qubit; how often it reads 1 is the average chance for this S. In the code the looked-up "
                              "chance is rescaled to (μ_S − lo_S)/(hi_S − lo_S), [lo_S, hi_S] its proven range, and scaled "
                              "back afterwards. Grey text: a small example.")
    out["fig17_qpu_jobs"] = ("How the quantum work is spread, the same for IQAE split and RB+IQAE. A normal computer works "
                             "out how likely each number of shared shocks S is (Poisson formula); small S are worked out "
                             "exactly, every other kept S (P(S)·μ_S ≥ 1e-4·μ) runs on its own QPU, all at the same time. On "
                             "each QPU, Load sets up one random scenario with S shocks and IQAE estimates the answer for that "
                             "S. The answers are added up, each weighted by P(S). The two methods differ only inside Load "
                             "(Fig 16).")
    out["fig16_load_methods"] = ("Where IQAE split and RB+IQAE differ. IQAE split simulates everything on the quantum computer: "
                                 "where the shocks land, each hit country's payout, and whether the event happened; IQAE then "
                                 "estimates how often it happened. RB+IQAE simulates only where the shocks land. The chance of "
                                 "the event for each way the hits can fall is worked out beforehand on a normal computer, "
                                 "payouts averaged by formula, and the quantum computer looks it up; IQAE then estimates the "
                                 "average of those chances. Less is left random on the quantum computer: no payout or "
                                 "total-loss registers (fewer qubits), and the answer varies less (fewer queries). In the code "
                                 "IQAE works on the rescaled chance (μ_S − lo_S)/(hi_S − lo_S), [lo_S, hi_S] its proven range; "
                                 "the result is scaled back afterwards.")
    out["fig14_complexity"] = ("Split formula: N ≈ c·(Σ_S (W_S √(a_S(1−a_S)))^{2/3})^{3/2} / (δP); RB+IQAE: the same with "
                               "√((a_S−lo_S)(hi_S−a_S)). Derivation: RB deep-dive note. (b), (c): 40 countries, middle rarity, the "
                               f"same run (seed 0) as Fig 9 and Fig 11. {MODEL}")
    return out


def budget_markdown(rows: list[dict]) -> str:
    """Table C as markdown: relative error of every method at a fixed budget."""
    cols = ["Monte Carlo", "Sobol", "stratified", "importance", "RB-MC", "IQAE one", "IQAE split", "RB+IQAE", "IQAE distributed"]

    def cell(v):
        return "–" if v is None else "exact" if v == 0 else f"{100 * v:.2g}%"

    out = ["# Table C: relative error at a fixed budget (the brief's metric)", "",
           "Classical samplers √(base/N), Sobol from its measured curve; RB-MC sd/√(N − pilot); IQAE methods from "
           "their measured curves (log-log, slope −1 past the end). – = budget below the method's first step, or not run. "
           + MODEL, ""]
    for N in sorted({r["budget"] for r in rows}):
        out += [f"## {N:,} queries" + (" (harness default)" if N == 8192 else ""), "",
                "| Portfolio | Question | P or value | " + " | ".join(cols) + " |", "|" + "---|" * (len(cols) + 3)]
        for r in (r for r in rows if r["budget"] == N):
            v = r["value"]
            val = f"{v:.2g}" if r["kind"] not in ("loss", "stop") else f"{v:,.0f}"
            out.append(f"| {r['portfolio']} | {r['target']} | {val} | " + " | ".join(cell(r["error"].get(c)) for c in cols) + " |")
        out.append("")
    return "\n".join(out)


FIGURES = {
    "fig1_method": fig_method, "fig2_dependence": fig_dependence, "fig3_calibration": fig_calibration,
    "fig4_overlap": fig_overlap, "fig5_exact_limits": fig_limits, "fig6_shock_split": fig_split,
    "fig7_circuit_check": fig_circuit, "fig8_queries_all": fig_queries_all,
    "fig9_queries_40countries": fig_queries_hard, "fig10_runtime": fig_runtime,
    "fig11_method_map": fig_regime, "fig12_scaling": fig_scaling, "fig13_rb_loader": fig_rb_loader,
    "fig14_complexity": fig_complexity, "fig15_input_cases": fig_inputs, "fig16_load_methods": fig_load, "fig17_qpu_jobs": fig_jobs,
}

# data each figure reads: "a.b" = key b inside key a; "a.b.0.c" = field c of the first row of a.b
NEEDS = {
    "fig2_dependence": ["wb.seismic"],
    "fig3_calibration": ["pairs", "model_a_pairs", "model_a_classes"],
    "fig4_overlap": ["overlap", "overlap_exact"],
    "fig5_exact_limits": ["limits"],
    "fig6_shock_split": ["hard", "strat_iqae"],
    "fig7_circuit_check": ["grover"],
    "fig8_queries_all": ["cases.adb", "cases.five", "cases.forty"],
    "fig9_queries_40countries": ["cases.forty"],
    "fig10_runtime": ["cases.forty.0.seconds"],
    "fig11_method_map": ["regime"],
    "fig12_scaling": ["robust7", "cases.forty"],
    "fig15_input_cases": ["engine"],
    "fig14_complexity": ["cases.adb.0.scale", "cases.five.0.scale", "cases.forty.1.strata.listed", "cases.forty.1.rb_iqae"],
}


def has(D, path: str) -> bool:
    """Is the data at this NEEDS path present?"""
    for part in path.split("."):
        if isinstance(D, list):
            if not part.isdigit() or int(part) >= len(D):
                return False
            D = D[int(part)]
        elif isinstance(D, dict) and part in D:
            D = D[part]
        else:
            return False
    return True


def missing(D: dict) -> dict[str, list[str]]:
    """Figures that cannot be drawn from D, and the data each lacks."""
    out = {name: [p for p in paths if not has(D, p)] for name, paths in NEEDS.items()}
    return {k: v for k, v in out.items() if v}


def run(data_dir: Path, out: Path) -> None:
    """Draw every figure figure_data.json has the data for into <out>/figures/."""
    path = out / "figure_data.json"
    if not path.exists():
        print(f"  {path} not found: run the figure_data step first")
        return
    style()
    data = json.loads(path.read_text())
    skip = missing(data)
    (out / "figures").mkdir(exist_ok=True)
    problems = []
    for name, draw in FIGURES.items():
        if name in skip:
            print(f"  skipped {name}: needs {', '.join(skip[name])}")
            continue
        fig = draw(data)
        fig.savefig(out / "figures" / f"{name}.pdf")
        problems += [f"{name} {p}" for p in outside(fig)]
        plt.close(fig)
        print("  wrote", name)
    cap = captions(data)
    order = [1, 2, 3, 4, 5, 13, 16, 17, 6, 7, 8, 9, 12, 11, 10, 14, 15]  # report order
    text = ["# Figure captions (from figure_data.json)", ""]
    for k in order:
        for name in (n for n in FIGURES if n.startswith(f"fig{k}_")):
            if name in cap and name not in skip:
                text += [f"**{name}.** {cap[name]}", ""]
    (out / "figures" / "captions.md").write_text("\n".join(text))
    if "budget_table" in data:
        (out / "figures" / "table_fixed_budget.md").write_text(budget_markdown(data["budget_table"]))
    print("  wrote captions.md" + (" and table_fixed_budget.md" if "budget_table" in data else ""))
    assert not problems, "data outside the axes:\n  " + "\n  ".join(problems)
