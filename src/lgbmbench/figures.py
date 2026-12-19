"""Figures from results/, into results/<machine>/<campaign>/figures/:

    uv run --extra figures lgbmbench figures tabarena-core ccr-intel-6-207-4cpu

pareto.png: prediction speed-up vs lightgbm (y) against setup time vs lightgbm (x), one dot per engine, in two
  panels: cold start (compile + load + first call) and warm start (load + first call). Import is left out, since
  a process pays it once however many models it loads. Speed-up at --threads and --batch. The line is the Pareto
  frontier, dots on it are blue; an arrow marks the better direction (top left).
speedup_by_batch.png: prediction speed-up vs lightgbm (y, linear) against batch size (x, log), one panel per
  thread count, one line per engine. The --highlight engines are in color (default: the two fastest at the
  largest batch), the others gray.

All values are geometric means over the scenarios on which every plotted engine has results (for the batch figure:
in every cell), so engines that reject a model do not get a flattering subset. Numbers come from report.collect():
per engine its newest run, all ratios against lightgbm of that same run.
"""
import argparse
import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from lgbmbench import report

TEXT, TEXT2, GRID, SURF, BLUE, GRAY, LIGHT = "#191919", "#666666", "#e6e6e6", "#ffffff", "#257de0", "#9a9a9a", "#c4c4c4"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
STARTS = {"cold": ("Cold start: compile + load", 0), "warm": ("Warm start: load a compiled model", 1)}


def geomean(xs):
    return math.exp(sum(map(math.log, xs)) / len(xs))


def aggregate(views, engines, cell):
    """-> (scenario names used, {engine: {"speedup", "cold", "warm"}: (geomean, min, max)})."""
    def ok(v):
        return all(e in v["engines"] and v["engines"][e]["setup"] and v["engines"][e]["ref_setup"]
                   and report.speedup(v["engines"][e], cell) for e in engines)
    used = [v for v in views if ok(v)]
    if not used:
        raise SystemExit(f"no scenario has results for all of {engines} at {cell}")
    out = {}
    for e in engines:
        per = {"speedup": [], "cold": [], "warm": []}
        for v in used:
            E = v["engines"][e]
            L = dict(setup=E["ref_setup"], has_compile=False)  # lightgbm of the same run, as for speed-ups
            per["speedup"].append(report.speedup(E, cell))
            for start, (_, i) in STARTS.items():
                per[start].append(report.start_up(E, report.PHASES[1:])[i] / report.start_up(L, report.PHASES[1:])[i])
        out[e] = {k: (geomean(xs), min(xs), max(xs)) for k, xs in per.items()}
    return [v["scenario"]["name"] for v in used], out


def frontier(points, xhi, ylo):
    """Staircase through the non-dominated points (lower x, higher y), from the bottom edge to the right edge."""
    nd = sorted(p for p in points if not any(q != p and q[0] <= p[0] and q[1] >= p[1] for q in points))
    xs, ys = [nd[0][0]], [ylo]
    for i, (x, y) in enumerate(nd):
        xs += [x, nd[i + 1][0] if i + 1 < len(nd) else xhi]
        ys += [y, y]
    return xs, ys, set(nd)


def place_labels(ax, fig, texts, pts, lines):
    """Put each label at the first of 8 positions around its dot that is clear, else at the one with the fewest overlaps."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    to_px = ax.transData.transform
    dots = [to_px(p) for p in pts.values()]
    segs = []
    for xs, ys in lines:
        px = to_px(list(zip(xs, ys)))
        segs += [(px[i], px[i + 1]) for i in range(len(px) - 1)]
    axbox = ax.get_window_extent(r)

    def cost(bb, placed):
        """0 if the label is clear; otherwise worse for leaving the axes, then labels/dots, then lines."""
        c = 0
        if bb.x0 < axbox.x0 or bb.x1 > axbox.x1 or bb.y0 < axbox.y0 or bb.y1 > axbox.y1:
            c += 1000
        c += 100 * sum(bb.overlaps(o) for o in placed)
        c += 100 * sum(bb.x0 - 7 < x < bb.x1 + 7 and bb.y0 - 7 < y < bb.y1 + 7 for x, y in dots)
        for (x0, y0), (x1, y1) in segs:  # axis-parallel staircase segments
            if abs(y0 - y1) < 1 and bb.y0 - 2 < y0 < bb.y1 + 2 and min(x0, x1) < bb.x1 and max(x0, x1) > bb.x0:
                c += 1
            if abs(x0 - x1) < 1 and bb.x0 - 2 < x0 < bb.x1 + 2 and min(y0, y1) < bb.y1 and max(y0, y1) > bb.y0:
                c += 1
        return c

    tries = [(9, 6, "left", "bottom"), (9, -6, "left", "top"), (-9, 6, "right", "bottom"), (-9, -6, "right", "top"),
             (0, 12, "center", "bottom"), (0, -12, "center", "top"), (14, 0, "left", "center"), (-14, 0, "right", "center")]
    placed = []
    for t in texts:
        best = None
        for k, (dx, dy, ha, va) in enumerate(tries):
            t.set_position((dx, dy)); t.set_ha(ha); t.set_va(va)
            bb = t.get_window_extent(r)
            c = cost(bb, placed)
            if best is None or c < best[0]:
                best = (c, k, bb)
            if c == 0:
                break
        dx, dy, ha, va = tries[best[1]]
        t.set_position((dx, dy)); t.set_ha(ha); t.set_va(va)
        placed.append(best[2])


def style(ax):
    ax.set_facecolor(SURF)
    ax.grid(True, which="major", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(length=0, which="both")
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())


def setup_rcparams():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": TEXT,
                         "axes.labelcolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT2})


def save(fig, out):
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, facecolor=SURF)
    plt.close(fig)
    print("wrote", out.relative_to(report.ROOT))


def better_arrow(ax, fig, texts, pts, lines):
    """An arrow pointing top left (shorter setup, faster prediction) labeled "better", in the top left corner."""
    r = fig.canvas.get_renderer()
    box = ax.get_window_extent(r)
    to_px = ax.transData.transform
    taken = [t.get_window_extent(r) for t in texts]
    dots = [to_px(p) for p in pts.values()]
    segs = []
    for xs, ys in lines:
        px = to_px(list(zip(xs, ys)))
        segs += [(px[i], px[i + 1]) for i in range(len(px) - 1)]
    w, h = 0.13 * box.width, 0.16 * box.height  # the arrow's extent, tip at top left

    def clear(x0, y0):  # (x0, y0): bottom-right corner of the arrow, in pixels
        bb = matplotlib.transforms.Bbox([[x0 - w - 10, y0 - 22], [x0 + 10, y0 + h + 10]])
        if any(bb.overlaps(t) for t in taken) or any(bb.contains(x, y) for x, y in dots):
            return False
        for (xa, ya), (xb, yb) in segs:
            if bb.overlaps(matplotlib.transforms.Bbox([[min(xa, xb), min(ya, yb)], [max(xa, xb) + 1, max(ya, yb) + 1]])):
                return False
        return True

    spots = [(fx, fy) for fy in (0.8, 0.74, 0.68) for fx in (0.17, 0.22, 0.27, 0.32, 0.37)]  # top left first
    fx, fy = next((s for s in spots if clear(box.x0 + s[0] * box.width, box.y0 + s[1] * box.height)), spots[0])
    tr = ax.transAxes
    dx, dy = w / box.width, h / box.height
    ax.annotate("", xy=(fx - dx, fy + dy), xytext=(fx, fy), xycoords=tr, textcoords=tr,
                arrowprops=dict(arrowstyle="-|>", color=TEXT2, lw=1.4, mutation_scale=14), zorder=4)
    ax.text(fx - dx / 2 + 0.012, fy + dy / 2 + 0.012, "better", transform=tr, ha="left", va="bottom", fontsize=9,
            color=TEXT2,
            style="italic", zorder=4)


def plot_pareto(agg, used, args, out):
    """Cold and warm start side by side, sharing the speed-up axis."""
    engines = list(agg)
    setup_rcparams()
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), dpi=200, sharey=True)
    fig.patch.set_facecolor(SURF)
    ys = [agg[e]["speedup"][0] for e in engines]
    ylo, yhi = min(0.7, min(ys) / 1.4), max(ys) * 3  # headroom for the arrow
    for ax, (start, (title, _)) in zip(axes, STARTS.items()):
        pts = {e: (agg[e][start][0], agg[e]["speedup"][0]) for e in engines}
        xs = [x for x, _ in pts.values()]
        xlo, xhi = min(xs) / 3, max(xs) * 4
        style(ax)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(xlo, xhi)
        ax.set_ylim(ylo, yhi)
        fx, fy, on = frontier(list(pts.values()), xhi, ylo)
        ax.fill_between(fx, fy, ylo, color=BLUE, alpha=0.06, lw=0, zorder=0)
        ax.plot(fx, fy, color=BLUE, lw=2, zorder=2)
        for x, y in pts.values():
            ax.scatter([x], [y], s=72, color=BLUE if (x, y) in on else GRAY, edgecolor=SURF, linewidth=2, zorder=3)
        texts = [ax.annotate(e, (x, y), xytext=(9, 6), textcoords="offset points", fontsize=9.5, zorder=4)
                 for e, (x, y) in sorted(pts.items(), key=lambda kv: -kv[1][1])]
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}×" if v >= 1 else f"{v:g}×"))
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}×"))
        ax.set_yticks([t for t in (0.5, 1, 2, 5, 10, 20, 50, 100) if ylo <= t <= yhi])
        ax.set_title(title, loc="left", fontsize=10.5, color=TEXT)
        ax.set_xlabel("Setup time vs lightgbm")
        place_labels(ax, fig, texts, pts, [(fx, fy)])
        better_arrow(ax, fig, texts, pts, [(fx, fy)])
    axes[0].set_ylabel("Prediction speed-up vs lightgbm")
    fig.text(0.015, 0.975, "Prediction speed-up vs setup time", fontsize=13, weight="bold", va="top")
    fig.text(0.015, 0.925, f"{args.threads} threads, batch of {args.batch:,} rows. Geometric mean over the "
             f"{len(used)} models all engines ran on. Line: Pareto frontier.",
             fontsize=8.5, color=TEXT2, va="top")
    fig.subplots_adjust(left=0.07, right=0.98, top=0.8, bottom=0.12, wspace=0.08)
    save(fig, out)


def plot_by_batch(views, engines, args, out):
    """Speed-up vs batch size, one panel per thread count; the --highlight engines in color, the rest gray."""
    cells = sorted({c for v in views for e in v["engines"].values() for c in e["timings"]})
    threads = sorted({t for t, _ in cells})
    used = [v for v in views if all(e in v["engines"] and report.speedup(v["engines"][e], c)
                                    for e in engines for c in cells)]
    if not used:
        print("speedup_by_batch: no scenario has results for every engine in every cell; skipped")
        return
    others = [e for e in engines if e != "lightgbm"]
    data = {}
    for nt in threads:
        bs = [b for t, b in cells if t == nt]
        data[nt] = bs, {e: [geomean([report.speedup(v["engines"][e], (nt, b)) for v in used]) for b in bs]
                        for e in others}
    if args.highlight is None:  # the two fastest at the largest batch of the most threads
        bs, d = data[threads[-1]]
        args.highlight = sorted(others, key=lambda e: -d[e][-1])[:2]
    color = {e: SERIES[i] for i, e in enumerate(args.highlight)}
    setup_rcparams()
    fig, axes = plt.subplots(1, len(threads), figsize=(11, 5), dpi=200, sharey=True, squeeze=False)
    fig.patch.set_facecolor(SURF)
    yhi = max(y for _, d in data.values() for line in d.values() for y in line) * 1.1
    for ax, nt in zip(axes[0], threads):
        bs, d = data[nt]
        style(ax)
        ax.set_xscale("log")
        ax.set_ylim(0, yhi)
        ax.set_xlim(bs[0] / 2, bs[-1] * 2)
        ax.axhline(1, color=TEXT2, lw=1, ls=(0, (4, 3)), zorder=1)
        ax.annotate("lightgbm", (bs[-1] * 2, 1), xytext=(0, -4), textcoords="offset points", va="top", ha="right",
                    fontsize=8.5, color=TEXT2)
        last, gap = -1e9, yhi * 0.045
        for e in sorted(others, key=lambda e: d[e][-1]):  # direct labels at the line ends, nudged apart
            hi = e in color
            c = color.get(e, LIGHT)
            ax.plot(bs, d[e], color=c, lw=2.4 if hi else 1.4, zorder=3 if hi else 2)
            y = max(d[e][-1], last + gap)
            last = y
            ax.annotate(e, (bs[-1], d[e][-1]), xytext=(bs[-1] * 2.6, y), va="center", annotation_clip=False,
                        fontsize=9.5 if hi else 8.5, color=TEXT if hi else TEXT2, weight="bold" if hi else "normal",
                        arrowprops=dict(arrowstyle="-", color=c, lw=1, shrinkA=0, shrinkB=3))
        ax.set_title(f"{nt} thread{'s' if nt > 1 else ''}", loc="left", fontsize=10.5, color=TEXT)
        ax.set_xticks(bs)
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
            lambda v, _: f"{v / 1e6:g}M" if v >= 1e6 else f"{v / 1e3:g}k" if v >= 1e3 else f"{v:g}"))
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}×"))
        ax.set_xlabel("Batch size (rows per predict call)")
    axes[0][0].set_ylabel("Prediction speed-up vs lightgbm")
    fig.text(0.015, 0.975, "Prediction speed-up vs batch size", fontsize=13, weight="bold", va="top")
    fig.text(0.015, 0.925, f"Geometric mean over the {len(used)} models all engines ran on.", fontsize=8.5,
             color=TEXT2, va="top")
    fig.subplots_adjust(left=0.07, right=0.88, top=0.8, bottom=0.12, wspace=0.3)
    save(fig, out)


def main(argv=None, prog=None):
    ap = argparse.ArgumentParser(prog=prog, description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("campaign")
    ap.add_argument("machine")
    ap.add_argument("--engines", type=lambda s: s.split(","), help="default: every engine with results here")
    ap.add_argument("--threads", type=int, default=None, help="default: the largest thread count measured")
    ap.add_argument("--batch", type=int, default=1_000_000)
    ap.add_argument("--highlight", type=lambda s: s.split(","), default=None,
                    help="engines in color in speedup_by_batch.png; default: the two fastest at the largest batch")
    args = ap.parse_args(argv)
    views = [v for (m, c, _), v in sorted(report.collect().items()) if (m, c) == (args.machine, args.campaign)]
    if not views:
        ap.error(f"no results for {args.campaign} on {args.machine}")
    engines = args.engines or list(dict.fromkeys(e for v in views for e in v["engines"]))
    engines = ["lightgbm"] + [e for e in engines if e != "lightgbm"]
    args.threads = args.threads or max(nt for v in views for e in v["engines"].values() for nt, _ in e["timings"])
    used, agg = aggregate(views, engines, (args.threads, args.batch))
    out = report.RESULTS / args.machine / args.campaign / "figures"
    plot_pareto(agg, used, args, out / "pareto.png")
    plot_by_batch(views, engines, args, out / "speedup_by_batch.png")
