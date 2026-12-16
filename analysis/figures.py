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

from analysis.figure_data import TIE  # noqa: E402

WIDTH = 6.5

# one colour per method, the same in every figure
SPLIT, MONO, RB, RBQ = "#1B4FA0", "#6FA8DC", "#E2711D", "#009E73"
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
    """1 in ... labels: 590, 17k, 910k, 1.5M, 2B."""
    for d, u in ((1e9, "B"), (1e6, "M"), (1e3, "k")):
        if x >= d:
            return f"{float(f'{x / d:.2g}'):g}{u}"
    return f"{float(f'{x:.2g}'):g}"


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
        if not seen:
            bad.append(f"{ax.get_title(loc="left") or ax.get_title() or "panel"}: no data in view")
    return bad


# ------------------------------------------------------------ Figure 1: method
def fig_method(D: dict) -> plt.Figure:
    """Fig 1: flow chart of the method (exact, else split by shocks: RB-MC, IQAE, RB+IQAE)."""
    fig = plt.figure(figsize=(WIDTH, 3.0))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, 100), ylim=(0, 44))
    ax.axis("off")

    def box(x, y, w, h, text, face="white", edge=DARK, color="black"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.2,rounding_size=1.2", fc=face, ec=edge, lw=1))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8, color=color, linespacing=1.25)

    def arrow(x0, y0, x1, y1, text="", tx=0, ty=0):
        ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", lw=1, color=DARK, shrinkA=0, shrinkB=0))
        if text:
            ax.text((x0 + x1) / 2 + tx, (y0 + y1) / 2 + ty, text, fontsize=8, ha="center", va="center")

    box(0.5, 31, 19, 11, "Portfolio\ncountries, shocks,\ncontract terms")
    box(28, 31, 21, 11, "Exact solver\nmerges equal cases\n(60 s limit)")
    box(72, 31, 27, 11, "Exact answer\nADB bonds (2 countries)\nCentral Asia (5 countries)")
    arrow(20.2, 36.5, 27.3, 36.5)
    arrow(49.7, 36.5, 71.3, 36.5, "finishes in time", ty=2.2)
    box(28, 14, 21, 10.5, "Fix the number of\nshared shocks $S$;\n$P(S)$ by formula")
    arrow(38.5, 30.3, 38.5, 25.2, "breaks", tx=5.2)
    box(0.5, 14, 19, 10.5, "Few shocks:\nlist every case\nexactly", face="#EFEFEF")
    arrow(27.3, 19.2, 20.2, 19.2)
    box(56, 22.2, 24, 4.6, "Rao–Blackwell MC", face="#FBE3D3", edge=RB)
    box(56, 15.6, 24, 4.6, "IQAE on $S$ shocks", face="#D6E3F3", edge=SPLIT)
    box(56, 9.0, 24, 4.6, "Rao–Blackwell + IQAE", face="#D3EFE6", edge=RBQ)
    arrow(49.7, 21.0, 55.3, 24.5)
    arrow(49.7, 19.2, 55.3, 17.9)
    arrow(49.7, 17.4, 55.3, 11.3)
    ax.text(68, 27.8, "many shocks", fontsize=8, ha="center", va="bottom")
    box(85, 14, 14, 10.5, "Fewest\nqueries\nwins")
    arrow(80.7, 24.5, 84.3, 21.5)
    arrow(80.7, 17.9, 84.3, 19.2)
    arrow(80.7, 11.3, 84.3, 16.5)
    box(28, 1, 71, 6.2, "Estimate with error, queries used, method chosen")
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
    ax.set_ylabel("Damaging earthquakes (%)", labelpad=2)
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
    ax.set(xlabel="Loss counted as a hit (USD million)", ylabel="Correlation")
    ax.set_title("(c) Correlation against loss size")
    return fig


# ------------------------------------------------------- Figure 3: calibration
TARGET_NAME = {"two_plus_attached": "Two or more pay", "exceed_30%": "Loss > 30%", "exceed_50%": "Loss > 50%",
               "exceed_80%": "Loss > 80%", "stop_loss_usd_50%": "Stop-loss at 50%", "all_exhausted": "All exhausted"}


def fig_calibration(D: dict) -> plt.Figure:
    """Fig 3: model against data, before/after calibration."""
    fig = plt.figure(figsize=(WIDTH, 2.6))
    P = D["pairs"]
    o = np.argsort(P["z0"])
    y = np.arange(len(o))
    ax = fig.add_axes([0.10, 0.17, 0.27, 0.64])
    ax.axvspan(-3, 3, color="#EDEDED", zorder=0)
    z0, z1 = np.array(P["z0"])[o], np.array(P["z1"])[o]
    ax.hlines(y, z0, z1, color=LIGHT, lw=1.2, zorder=1)
    ax.plot(z0, y, "o", mfc="white", mec=DARK, ms=5, label="before")
    ax.plot(z1, y, "o", color=SPLIT, ms=4.5, label="after")
    ax.set_yticks(y, [P["names"][i] for i in o])
    ax.set(xlabel="Joint hits, model − data (σ)", xlim=(-3.6, 7), ylim=(-0.6, 9.6), xticks=[-3, 0, 3, 6])
    ax.set_title("(a) Joint hits against data", x=-0.36)
    ax.legend(loc="lower right", handletextpad=0.1, borderpad=0.1)

    names = list(TARGET_NAME)[::-1]
    y = np.arange(len(names))
    pr, cl = D["model_a_pairs"], D["model_a_classes"]
    err = lambda d, k: 100 * (d[k]["model_a"] / d[k]["catalogue"] - 1)
    ax2 = fig.add_axes([0.545, 0.17, 0.2, 0.64])
    ax2.axvline(0, color=DARK, lw=0.8)
    c, p = [err(cl, k) for k in names], [err(pr, k) for k in names]
    ax2.hlines(y, c, p, color=LIGHT, lw=1.2, zorder=1)
    ax2.plot(c, y, "o", mfc="white", mec=DARK, ms=5, label="classes")
    ax2.plot(p, y, "o", color=SPLIT, ms=4.5, label="pair shocks")
    ax2.set_yticks(y, [TARGET_NAME[k] for k in names])
    ax2.set(xlabel="Model error (%)", xlim=(-66, 8), ylim=(-0.6, 6.2))
    ax2.set_title("(b) Contract-model error", x=-0.5)
    ax2.legend(loc="upper left", bbox_to_anchor=(0.0, 1.0), handletextpad=0.1, borderpad=0.1)

    ax3 = fig.add_axes([0.805, 0.17, 0.185, 0.64])
    ratio = [pr[k]["catalogue"] / pr[k]["independent"] for k in names]
    ax3.axvline(1, color=DARK, lw=0.8)
    ax3.hlines(y, 1, ratio, color=LIGHT, lw=1.2)
    ax3.plot(ratio, y, "o", color=DARK, ms=4.5)
    ax3.set_yticks(y, [])
    ax3.set(xlabel="Real ÷ independent", xlim=(0.7, 5.4), ylim=(-0.6, 6.2), xticks=[1, 3, 5])
    ax3.set_title("(c) Effect of dependence")
    return fig


# ------------------------------------------------------------ Figure 4: overlap
def fig_overlap(D: dict) -> plt.Figure:
    """Fig 4: large-loss risk and exact-solver work against shock overlap."""
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(WIDTH, 2.5), gridspec_kw=dict(wspace=0.42))
    for s, c, lw in (("0.5", SPLIT, 2), ("0.05", MONO, 1.5)):
        x, y = np.array([p for p in D["overlap_exact"][s] if p[1] is not None], float).T
        ax.plot(x, y, "-o", color=c, ms=3.5, lw=lw)
    ax.text(13.2, 0.016, "50% of shocks shared", color=SPLIT, fontsize=8, ha="right", va="bottom")
    ax.text(12.5, 8e-5, "5% shared", color="#3F86C6", fontsize=8, ha="left", va="top")
    ax.set_yscale("log")
    ax.set(xlabel="Countries hit by each shock", ylabel="P(loss > 50%)", ylim=(2e-10, 0.3), xticks=[1, 5, 10, 15, 20])
    pow10(ax.yaxis, 2)
    ax.set_title("(a) Risk of a large loss")
    for s, c, lw in (("0.5", SPLIT, 2), ("0.05", MONO, 1.5)):
        r = [(w, n) for w, _, _, n, _, _ in D["overlap"][s] if w >= 2]
        ax2.plot(*zip(*r), "-o", color=c, ms=3.5, lw=lw)
    ax2.set_yscale("log")
    ax2.set(xlabel="Countries hit by each shock", ylabel="Cases the exact solver lists", ylim=(1.5, 3e6), xticks=[1, 5, 10, 15, 20])
    ax2.text(9.5, 2.5e4, "50% shared", color=SPLIT, fontsize=8, va="bottom")
    ax2.text(5.2, 3.2e3, "5% shared", color="#3F86C6", fontsize=8, va="bottom")
    pow10(ax2.yaxis, 1)
    ax2.yaxis.set_major_locator(FixedLocator([1e1, 1e2, 1e3, 1e4, 1e5, 1e6]))
    ax2.yaxis.set_major_formatter(FuncFormatter(lambda v, _: {1e1: "10", 1e2: "100", 1e3: "1k", 1e4: "10k", 1e5: "100k", 1e6: "1M"}[v]))
    ax2.set_title("(b) Work for the exact solver")
    return fig


# ------------------------------------------------------- Figure 5: exact limits
def fig_limits(D: dict) -> plt.Figure:
    """Fig 5: exact solver time over (w, frequency, layout); where it breaks."""
    fig, axes = plt.subplots(2, 2, figsize=(WIDTH, 3.4), gridspec_kw=dict(wspace=0.14, hspace=0.34, left=0.1, right=0.86, bottom=0.13, top=0.9))
    ws, fs = [2, 3, 5, 10], [1, 3, 10]
    lab = {1: "4%", 3: "11%", 10: "33%"}
    cell = {(r["layout"], r["n"], r["f"], r["w"]): r["exact_seconds"] for r in D["limits"]}
    cmap = plt.get_cmap("Blues").copy()
    cmap.set_bad("#3A3A3A")
    norm = LogNorm(0.01, 60)
    for i, n in enumerate((20, 40)):
        for j, lay in enumerate(("neighbours", "mixed")):
            ax = axes[i, j]
            M = np.array([[np.nan if cell[lay, n, f, w] is None else cell[lay, n, f, w] for w in ws] for f in fs], float)
            im = ax.imshow(np.ma.masked_invalid(M), cmap=cmap, norm=norm, aspect="auto")
            for a in range(3):
                for b in range(4):
                    v = M[a, b]
                    t = "breaks" if np.isnan(v) else (f"{v:.0f} s" if v >= 9.5 else f"{v:.1f} s" if v >= 0.95 else f"{v:.2f} s")
                    ax.text(b, a, t, ha="center", va="center", fontsize=8, color="white" if np.isnan(v) or v > 2 else "black")
            ax.set_xticks(range(4), ws if i else [])
            ax.set_yticks(range(3), [lab[f] for f in fs] if j == 0 else [])
            plain(ax)
            ax.set_title(f"({'abcd'[2 * i + j]}) {n} countries, " + ("neighbours hit", "irregular groups hit")[j])
            if not np.isnan(M).any():
                continue
            # border: cells that break
            for a in range(3):
                for b in range(4):
                    if np.isnan(M[a, b]):
                        for (da, db, xs, ys) in ((0, -1, (b - .5, b - .5), (a - .5, a + .5)), (0, 1, (b + .5, b + .5), (a - .5, a + .5)),
                                                 (-1, 0, (b - .5, b + .5), (a - .5, a - .5)), (1, 0, (b - .5, b + .5), (a + .5, a + .5))):
                            p, q = a + da, b + db
                            if 0 <= p < 3 and 0 <= q < 4 and not np.isnan(M[p, q]):
                                ax.plot(xs, ys, color=RB, lw=2, solid_capstyle="projecting")
    fig.supxlabel("Countries hit by each shock", fontsize=9, x=0.48, y=0.005)
    fig.supylabel("Yearly chance of a payment", fontsize=9, x=0.01)
    cax = fig.add_axes([0.915, 0.2, 0.014, 0.6])
    cb = fig.colorbar(im, cax=cax)
    cb.set_ticks([0.01, 0.1, 1, 10, 60], labels=["0.01", "0.1", "1", "10", "60"])
    cb.ax.minorticks_off()
    cb.outline.set_visible(False)
    cb.set_label("Exact solver time (s)", fontsize=8)
    return fig


# ----------------------------------------------------- Figure 6: split by shocks
def fig_split(D: dict) -> plt.Figure:
    """Fig 6: split by number of shared shocks; longest circuit."""
    h = D["hard"]["0.5|loss > T"]
    S, W, a = np.array(h["S"]), np.array(h["W"]), np.array(h["a"])
    fig = plt.figure(figsize=(WIDTH, 2.45))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.1, 0.8, 1.0], wspace=0.75)
    ax = fig.add_subplot(gs[0])
    ok = S <= 11
    ax.plot(S[ok], W[ok], "-s", color=MID, ms=3.5, lw=1.2)
    ax.plot(S[ok], a[ok], "-o", color=SPLIT, ms=4, lw=2)
    ax.axhline(h["p"], color=DARK, lw=0.8, ls=":")
    ax.set_yscale("log")
    low = min(W[ok & (W > 0)].min(), a[ok & (a > 0)].min())
    ax.set(xlim=(-0.4, 11.4), ylim=(10 ** np.floor(np.log10(low) - 0.3), 20), xlabel="Shared shocks $S$", ylabel="Probability",
           xticks=[0, 3, 6, 9])
    pow10(ax.yaxis, 4)
    ax.text(7.6, 2e-3, "$P(S)$:\nformula", color="#555555", fontsize=8, ha="left", va="center")
    ax.text(3.9, 2e-11, "$P(L>T\\,|\\,S)$:\nquantum", color=SPLIT, fontsize=8, ha="left", va="center")
    ax.text(4.0, h["p"] / 2, "$P(L>T)$", fontsize=8, ha="left", va="top")  # under the line, between the curves
    ax.set_title("(a) Probability of each case")

    ax = fig.add_subplot(gs[1])
    sh = 100 * W * a / (W @ a)
    k = (S >= 3) & (S <= 10)
    ax.bar(S[k], sh[k], color=SPLIT, width=0.7)
    ax.set(xlabel="Shared shocks $S$", ylabel="Share of $P(L>T)$ (%)", xticks=[3, 5, 7, 9], ylim=(0, 48))
    ax.set_title("(b) Contribution")

    ax = fig.add_subplot(gs[2])
    rows = [r for r in D["strat_iqae"] if abs(r["rel"] - 0.01) < 1e-9]
    y = np.arange(len(rows))[::-1]
    m, sp = [r["iqae_kmax"] for r in rows], [r["strat_kmax"] for r in rows]
    ax.hlines(y, sp, m, color=LIGHT, lw=1.2)
    ax.plot(m, y, "o", color=MONO, ms=5.5)
    ax.plot(sp, y, "o", color=SPLIT, ms=5.5)
    ax.set_xscale("log")
    ax.set(xlim=(60, 1.5e6), ylim=(-0.6, 2.4), xlabel="Grover steps")
    ax.set_yticks(y, [f"1 in {fmt(1 / r['p'])}" for r in rows])
    pow10(ax.xaxis, 1)
    ax.xaxis.set_major_locator(FixedLocator([1e2, 1e3, 1e4, 1e5, 1e6]))
    ax.text(sp[-1] / 1.6, y[-1], "split", color=SPLIT, fontsize=8, ha="right", va="center")
    ax.text(m[-1] * 1.6, y[-1], "one circuit", color="#3F86C6", fontsize=8, ha="left", va="center")
    ax.set_title("(c) Longest circuit")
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
QUESTIONS = ["Expected loss", "Joint payment", "Loss > T", "Stop-loss", "Joint exhaustion"]


def by_kind(rows: list[dict], level: int = 1) -> list[dict]:
    """The five questions of one portfolio, in ADB's order. Forty countries: rarity level 0, 1 or 2."""
    order = ("loss", "pay", "tail", "stop", "full")
    pick = {k: [r for r in rows if r["kind"] == k] for k in order}
    return [pick[k][min(level, len(pick[k]) - 1)] for k in order]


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
    for k, nm in (("one", "IQAE, one circuit"), ("split", "IQAE, split by shocks"), ("rb_iqae", "Rao–Blackwell + IQAE")):
        if k not in r:  # RB+IQAE: 40 countries only (2 and 5 are exact)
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
        ax.text(0.97, 0.95, ", ".join(hidden) + ":\nbelow 0.01% at\nevery budget", transform=ax.transAxes, fontsize=6.5,
                ha="right", va="top", color=DARK, linespacing=1.0)


def fig_queries_all(D: dict) -> plt.Figure:
    """Fig 8: relative error against queries, 2, 5 and 40 countries."""
    C = D["cases"]
    fig, axes = plt.subplots(3, 5, figsize=(WIDTH, 4.5), sharex=True, sharey=True,
                             gridspec_kw=dict(wspace=0.07, hspace=0.1, left=0.1, right=0.965, top=0.95, bottom=0.1))
    for i, key in enumerate(("adb", "five", "forty")):
        for j, r in enumerate(by_kind(C[key])):
            ax = axes[i, j]
            error_panel(ax, r, (3e2, 1e11))
            ax.xaxis.set_major_locator(FixedLocator([1e3, 1e6, 1e9]))
            ax.xaxis.set_minor_locator(NullLocator())
            if i == 0:
                ax.set_title(f"({'abcde'[j]}) {QUESTIONS[j]}")
        axes[i, 4].text(1.05, 0.5, ("2 countries, ADB", "5 countries", "40 countries")[i], transform=axes[i, 4].transAxes, rotation=270, va="center", fontsize=9)
    fig.supxlabel("Queries", fontsize=9, y=0.02)
    fig.supylabel("Relative error", fontsize=9, x=0.02)
    method_legend(fig, ALL_METHODS, loc="upper center", bbox_to_anchor=(0.53, 0.01), ncol=4, columnspacing=1.4)
    return fig


def fig_queries_hard(D: dict) -> plt.Figure:
    """Fig 9: the same for 40 countries at three rarities."""
    rows = D["cases"]["forty"]
    fig, axes = plt.subplots(4, 3, figsize=(WIDTH, 5.6), sharex=True, sharey=True,
                             gridspec_kw=dict(wspace=0.09, hspace=0.34, left=0.1, right=0.98, top=0.96, bottom=0.08))
    for i, (kind, name) in enumerate((("pay", "pay"), ("tail", "Loss > {:.0%}"), ("stop", "Stop-loss {:.0%}"), ("full", "exhausted"))):
        for j, r in enumerate([r for r in rows if r["kind"] == kind]):
            ax = axes[i, j]
            error_panel(ax, r, (3e2, 1e12))
            ax.xaxis.set_major_locator(FixedLocator([1e3, 1e6, 1e9, 1e12]))
            ax.xaxis.set_minor_locator(NullLocator())
            lab = f"{r['x']} or more {name}" if kind in ("pay", "full") else name.format(r["x"] / 160)
            ax.set_title(f"({'abcdefghijkl'[3 * i + j]}) {lab}")
    fig.supxlabel("Queries", fontsize=9, y=0.015)
    fig.supylabel("Relative error", fontsize=9, x=0.01)
    method_legend(fig, ALL_METHODS, loc="upper center", bbox_to_anchor=(0.54, 0.005), ncol=4, columnspacing=1.4)
    return fig


# ------------------------------------------------------------ Figure 10: runtime
def rarity_of(r: dict, rows: list[dict]) -> float:
    """1 / probability of the event. Stop-loss: of passing its own threshold."""
    if r["kind"] != "stop":
        return 1 / r["value"]
    return next(1 / t["value"] for t in rows if t["kind"] == "tail" and t["x"] == r["x"] and t.get("seed") == r.get("seed"))


KINDS = (("pay", "Joint payment"), ("tail", "Loss > T"), ("stop", "Stop-loss"), ("full", "Joint exhaustion"))


def four_panels(height: float, sharex: bool = True) -> tuple[plt.Figure, np.ndarray]:
    """2x2 log-log panels, one per question kind; sharex=False lets panel (a) have its own x."""
    fig, axes = plt.subplots(2, 2, figsize=(WIDTH, height), sharex=sharex, sharey=True,
                             gridspec_kw=dict(wspace=0.07, hspace=0.3 if not sharex else 0.2, left=0.12, right=0.98, top=0.95, bottom=0.11))
    for i, ax in enumerate(axes.flat):
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(f"({'abcd'[i]}) {KINDS[i][1]}")
    fig.supxlabel("How rare the loss is: one in …", fontsize=9, y=0.02)
    return fig, axes


def rare_axis(ax, lo: float, hi: float) -> None:
    """Rarity axis from lo to hi, labelled 100, 1k, ... (or 20, 50, 100 inside one decade)."""
    ax.set_xlim(lo, hi)
    if hi / lo < 30:
        t = [v * 10.0**d for d in range(0, 9) for v in (1, 2, 5) if lo <= v * 10.0**d <= hi]
    else:
        t = [10.0**d for d in range(0, 10) if lo <= 10.0**d <= hi]
    ax.xaxis.set_major_locator(FixedLocator(t))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: fmt(v)))
    ax.xaxis.set_minor_locator(NullLocator())


def rarity_range(x) -> tuple[float, float]:
    """x limits around the data: min / 2 to max x 2."""
    return min(x) / 2, max(x) * 2


def fig_runtime(D: dict) -> plt.Figure:
    """Fig 10: time to 5% error against rarity."""
    rows = D["cases"]["forty"]
    fig, axes = four_panels(4.0)
    ser = [("Monte Carlo", "mc", MID, "-", 1.5), ("IQAE, one circuit", "one", MONO, "-", 1.8), ("IQAE, split by shocks", "split", SPLIT, "-", 2.2),
           ("IQAE split, 100 times faster hardware", "split100", SPLIT, "--", 1.6), ("Rao–Blackwell MC", "rb", RB, "-", 1.8),
           ("Rao–Blackwell + IQAE", "rb_iqae", RBQ, "-", 2.2)]
    ser = [s for s in ser if s[1] in rows[0]["seconds"]]  # older runs have no rb_iqae
    lo, hi = rarity_range([rarity_of(r, rows) for r in rows if r["kind"] in dict(KINDS)])
    for ax, (kind, _) in zip(axes.flat, KINDS):
        rs = [r for r in rows if r["kind"] == kind]
        x = [rarity_of(r, rows) for r in rs]
        for nm, k, col, ls, lw in ser:
            ax.plot(x, [r["seconds"][k] for r in rs], ls=ls, marker="o", ms=3.5, color=col, lw=lw)
        ax.set(ylim=(0.003, 1e7))
        t = {0.01: "0.01 s", 1: "1 s", 60: "1 min", 3600: "1 hour", 86400: "1 day", 2.63e6: "1 month"}
        ax.yaxis.set_major_locator(FixedLocator(list(t)))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: t.get(v, "")))
        ax.yaxis.set_minor_locator(NullLocator())
        rare_axis(ax, lo, hi)
    fig.supylabel("Time to 5% error", fontsize=9, x=0.005)
    fig.legend(handles=[Line2D([], [], color=c, ls=ls, lw=lw, marker="o", ms=3.5, label=nm) for nm, _, c, ls, lw in ser],
               loc="upper center", bbox_to_anchor=(0.53, 0.01), ncol=3, columnspacing=1.4)
    return fig


# ------------------------------------------------- Figure 11: which method where
EXACT_BG, RB_BG, Q_BG = "#E9ECEF", "#FBE4D3", "#D7E4F4"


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

    def best(w):  # exact is possible if either solver finishes: story merging or listing
        n, fm = np.array(R[f"border{w}"]).T
        fl = np.array(R.get(f"list{w}", R[f"border{w}"]))[:, 1]
        return n, np.maximum(fm, fl)

    n5, f5 = best(5)
    n3, f3 = best(3)
    ax.set_facecolor(EXACT_BG)
    ax.fill_between(n5, chance(f5), 40, color="#FFFFFF", zorder=0.5)
    ax.fill_between([60, 62], chance(f5)[-1], 40, color="#FFFFFF", zorder=0.5)
    ax.plot(n5, chance(f5), color="black", lw=2)
    ax.plot(n3, chance(f3), color="black", lw=1.2, ls=(0, (4, 2)))
    ax.text(n5[-1], chance(f5)[-1] / 1.25, "groups of 5", fontsize=8, ha="right", va="top")
    ax.text(n3[-1], chance(f3)[-1] * 1.5, "groups of 3", fontsize=8, ha="right", va="bottom")
    for x, y, t, dx, dy, ha in ((2, chance(1), "ADB bonds", 0.2, -0.5, "left"), (5, R["ca"], "Central Asia", 2, 0.2, "left"), (40, chance(1), "40 countries", -1.5, -0.3, "right")):
        ax.plot(x, y, "o", ms=6, color=SPLIT, mec="white", mew=0.8, zorder=5)
        ax.text(x + dx, y + dy, t, fontsize=8, ha=ha, va="top" if dy < 0 else "bottom")
    ax.text(1.5, 17, "Exact solver", fontsize=9, ha="left", fontweight="bold", color="#333333")
    ax.text(1.5, 13.5, "better of merging\nand listing", fontsize=7, ha="left", va="top", color="#333333", linespacing=1.1)
    ax.text(60.5, 31, "Exact breaks: use (b)", fontsize=9, ha="right", va="center", fontweight="bold", color="#333333")
    percent(ax.yaxis, [1, 2, 4, 10, 30])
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
    rows = ["ADB, 2 countries", "Central Asia, 5"] + [f"40†, about 1 in {fmt(x)}" for x in R["rarity"]]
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
                cell(10.6 + j, i, 1, "–", "exact")
            else:
                for h, c in enumerate(R["best"][i - 2][j]):
                    cell(j + h / 2, i, 0.5, {"tie": "=", "floor": "="}.get(c, c), "eq" if c in ("tie", "floor") else c)
                for h, v in enumerate(R["rb_gain"][i - 2][j]):
                    code = "eq" if v is None or 1 / TIE < v < TIE else "Q" if v >= TIE else "RB"
                    cell(10.6 + j + h / 2, i, 0.5, "=" if v is None else ratio(v), code)
            v = R["gain"][i][j]
            code = "Q" if v >= TIE else "eq"
            cell(5.3 + j, i, 1, f"{fmt(v)}×" if v >= TIE else "tie" if v > 1 / TIE else f"{v:.2g}×", code)
    for x0, title in ((0, "Best method\n(left 1%, right 0.1%)"), (5.3, "Quantum gain over\nthe brief's samplers, 1%"),
                      (10.6, "Quantum gain over RB-MC, ×\n(left 1%, right 0.1%)")):
        ax.add_patch(Rectangle((x0, 0), 5, 5, fc="none", ec="black", lw=1, clip_on=False))
        ax.plot([x0, x0 + 5], [2, 2], color="black", lw=2)
        for j, t in enumerate(heads):
            ax.text(x0 + j + 0.5, -0.12, t, fontsize=7.5, ha="center", va="bottom", linespacing=1.0)
        ax.text(x0 + 2.5, -1.2, title, fontsize=8, ha="center", va="bottom", linespacing=1.1)
    ax.text(0, 5.2, "RB: Rao–Blackwell MC   Q: IQAE split   RQ: Rao–Blackwell + IQAE   =: within 1.3×, or both methods at their "
            "fixed minimum cost   *quantum: the better of IQAE split and RB+IQAE\n†40 countries, one group layout: if exact is "
            "not used. Exact finishes here (see (a)), but to 1e-5 in probability, not to 1% of a rare value.",
            fontsize=6.5, ha="left", va="top", color=DARK, linespacing=1.3)
    fig.text(0.008, 0.49, "(c) Use cases", fontsize=9, va="bottom")
    return fig


# ---------------------------------------------------- Figure 12: scaling with rarity
def queries_at(r: dict, rel: float, key: str = "split") -> float:
    """Queries of an IQAE method (split or rb_iqae) at a relative error, from its measured error curve."""
    x, y = np.array(r[key][0]), np.maximum.accumulate(np.array(r[key][1])[::-1])[::-1]
    return float(np.exp(np.interp(-np.log(rel), -np.log(y), np.log(x))))


def fig_scaling(D: dict) -> plt.Figure:
    """Fig 12: queries for 1% error against rarity, over layouts."""
    rob, rows = D["robust7"], D["cases"]["forty"]
    xs = {k: [rarity_of(r, rob) for r in rob if r["kind"] == k] + [rarity_of(r, rows) for r in rows if r["kind"] == k] for k, _ in KINDS}
    own = max(xs["pay"]) / min(xs["pay"]) < 10  # joint payment inside one decade: its own x axis
    fig, axes = four_panels(4.3, sharex=not own)
    lo, hi = rarity_range([v for k, v in xs.items() for v in v if not own or k != "pay"])
    mk = {"Monte Carlo": "s", "importance": "v", "stratified": "^", "IQAE, split by shocks": "o", "Rao–Blackwell MC": "D", "IQAE, one circuit": "P",
          "Rao–Blackwell + IQAE": "*"}
    curves = {"Monte Carlo": lambda r: r["base"]["Monte Carlo"] / 1e-4, "importance": lambda r: r["base"]["importance"] / 1e-4,
              "stratified": lambda r: r["base"]["stratified"] / 1e-4, "IQAE, split by shocks": lambda r: queries_at(r, 0.01),
              "Rao–Blackwell MC": lambda r: (r["sd"] / 0.01) ** 2 + r["pilot"]}
    if "rb_iqae" in rob[0]:
        curves["Rao–Blackwell + IQAE"] = lambda r: queries_at(r, 0.01, "rb_iqae")
    for ax, (kind, _) in zip(axes.flat, KINDS):
        seeds = sorted({r["seed"] for r in rob})
        G = [sorted([r for r in rob if r["seed"] == s and r["kind"] == kind], key=lambda r: r["x"]) for s in seeds]
        x = np.median([[rarity_of(r, rob) for r in g] for g in G], 0)
        for nm, f in curves.items():
            c, ls, lw = METHOD[nm]
            Y = np.array([[f(r) for r in g] for g in G])
            Y = np.sort(Y, axis=0)
            ax.fill_between(x, Y[1], Y[-2], color=c, alpha=0.25, lw=0)  # middle three layouts
            ax.plot(x, np.median(Y, 0), color=c, ls=ls, lw=lw, marker=mk[nm], ms=6 if mk[nm] == "*" else 3.8, mfc="white" if mk[nm] in "sv^" else c, mew=1)
        rs = [r for r in rows if r["kind"] == kind]
        c, ls, lw = METHOD["IQAE, one circuit"]
        ax.plot([rarity_of(r, rows) for r in rs], [r["queries"]["0.01"]["IQAE one"] for r in rs], color=c, ls=ls, lw=lw, marker="P", ms=4.5)
        ax.set(ylim=(1e2, 1e14))
        ax.yaxis.set_major_locator(FixedLocator([1e2, 1e4, 1e6, 1e8, 1e10, 1e12, 1e14]))
        ax.yaxis.set_minor_locator(NullLocator())
        rare_axis(ax, *(rarity_range(xs["pay"]) if own and kind == "pay" else (lo, hi)))
    fig.supylabel("Queries for 1% error", fontsize=9, x=0.015)
    hs = []
    for nm in ("Monte Carlo", "importance", "stratified", "IQAE, one circuit", "IQAE, split by shocks", "Rao–Blackwell MC", "Rao–Blackwell + IQAE"):
        if nm not in curves and nm != "IQAE, one circuit":
            continue
        c, ls, lw = METHOD[nm]
        hs.append(Line2D([], [], color=c, ls=ls, lw=lw, marker=mk[nm], ms=4, mfc="white" if mk[nm] in "sv^" else c, label=nm[0].upper() + nm[1:]))
    fig.legend(handles=hs, loc="upper center", bbox_to_anchor=(0.54, 0.01), ncol=4, columnspacing=1.6, handlelength=2.6)
    return fig


# ----------------------------------------------------------- Figure 13: the circuit
def fig_loader(D: dict) -> plt.Figure:
    """Fig 13: circuit A_S and how the shock cases combine."""
    fig = plt.figure(figsize=(WIDTH, 3.35))
    ax = fig.add_axes([0, 0, 0.69, 1])
    ax.set(xlim=(0, 69.5), ylim=(-0.5, 52))
    ax.axis("off")
    W = {"p1": 43, "pS": 35, "c": 28, "x1": 21, "xn": 13.5, "t": 7, "f": 1.5}
    lab = {"p1": "shock 1", "pS": "shock $S$", "c": "hit counter", "x1": "payout 1", "xn": "payout $n$", "t": "total loss", "f": "flag"}
    for k, y in W.items():
        ax.plot([11.5, 69], [y, y], color=DARK, lw=0.8, zorder=1)
        ax.text(11, y, lab[k] + "  $|0\\rangle$", fontsize=8, ha="right", va="center")
    for a, b in (("p1", "pS"), ("x1", "xn")):
        ax.text(7.5, (W[a] + W[b]) / 2, "⋮", fontsize=9, ha="center", va="center")

    def gate(x, keys, text, w=5.2, fc="white", h=4.4):
        ys = [W[k] for k in keys]
        ax.add_patch(Rectangle((x - w / 2, min(ys) - h / 2), w, max(ys) - min(ys) + h, fc=fc, ec=DARK, lw=0.9, zorder=3))
        ax.text(x, np.mean(ys), text, fontsize=8, ha="center", va="center", zorder=4, linespacing=1.05)

    def ctrl(x, frm, to, h=4.4):
        """control dots on frm, line to the gate on to"""
        ys = [W[k] for k in frm]
        end = W[to] + (h / 2 if W[to] < min(ys) else -h / 2)
        ax.plot([x, x], [max(ys) if W[to] < min(ys) else min(ys), end], color=DARK, lw=0.9, zorder=2)
        for y in ys:
            ax.add_patch(Circle((x, y), 0.55, fc=DARK, ec=DARK, zorder=5))

    for k in ("p1", "pS"):
        gate(15.5, [k], "land", fc=Q_BG)
    for i, (x0, tgt) in enumerate(((23.2, "x1"), (44.2, "xn"))):
        gate(x0, ["c"], "count", fc="#F3F3F3")
        ctrl(x0, ["p1", "pS"], "c")
        gate(x0 + 5.8, [tgt], "pay", fc=RB_BG)
        ctrl(x0 + 5.8, ["c"], tgt)
        gate(x0 + 11.6, ["c"], "undo", fc="#F3F3F3")
        ctrl(x0 + 11.6, ["p1", "pS"], "c")
        ax.add_patch(Rectangle((x0 - 3.6, 10.2), 18.8, 35.8, fc="none", ec="#999999", lw=0.8, ls=(0, (3, 2)), zorder=2))
        ax.text(x0 + 5.8, 46.6, ("country 1", "country $n$")[i], fontsize=8, ha="center", va="bottom", color="#555555")
    ax.text(40.1, 46.6, "…", fontsize=9, ha="center", va="center", color="#555555")
    gate(62.3, ["t"], "add", w=4.2, fc="#F3F3F3")
    ctrl(62.3, ["x1", "xn"], "t")
    gate(67, ["f"], "$>T$", w=3.8, fc=Q_BG, h=3)
    ctrl(67, ["t"], "f", h=3)
    ax.text(0.3, 50.3, "(a) Circuit $A_S$: exactly $S$ shared shocks", fontsize=9, va="center")

    # (b) how the cases are put together
    ax = fig.add_axes([0.715, 0, 0.285, 1])
    ax.set(xlim=(0, 28.5), ylim=(0, 52))
    ax.axis("off")
    ax.text(0.3, 50.3, "(b) All numbers of shocks", fontsize=9, va="center")
    rows = [(42, "$S=0,1,2$", "listed exactly", "#EFEFEF"), (33, "$S=3$", "IQAE on $A_3$", Q_BG), (24, "$S=4$", "IQAE on $A_4$", Q_BG), (11, "$S=13$", "IQAE on $A_{13}$", Q_BG)]
    for y, t, m, c in rows:
        ax.text(7.2, y, t, fontsize=8, ha="right", va="center")
        ax.add_patch(Rectangle((8, y - 2.6), 13, 5.2, fc=c, ec=DARK, lw=0.9))
        ax.text(14.5, y, m, fontsize=8, ha="center", va="center")
        ax.plot([21, 24], [y, y], color=DARK, lw=0.9)
    ax.text(14.5, 17.5, "⋮", fontsize=9, ha="center", va="center")
    ax.annotate("", (24, 5.6), (24, 42.15), arrowprops=dict(arrowstyle="-|>", lw=0.9, color=DARK, shrinkA=0, shrinkB=0))
    ax.text(14.5, 3, "$P(L>T)=\\sum_S P(S)\\,a_S$", fontsize=9, ha="center", va="center")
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
        k = ~L & (W > 1e-4 * p) & (a > 0)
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


FIGURES = {
    "fig1_method": fig_method, "fig2_dependence": fig_dependence, "fig3_calibration": fig_calibration,
    "fig4_overlap": fig_overlap, "fig5_exact_limits": fig_limits, "fig6_shock_split": fig_split,
    "fig7_circuit_check": fig_circuit, "fig8_queries_all": fig_queries_all,
    "fig9_queries_40countries": fig_queries_hard, "fig10_runtime": fig_runtime,
    "fig11_method_map": fig_regime, "fig12_scaling": fig_scaling, "fig13_loader_circuit": fig_loader,
    "fig14_complexity": fig_complexity, "fig15_input_cases": fig_inputs,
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
    assert not problems, "data outside the axes:\n  " + "\n  ".join(problems)
