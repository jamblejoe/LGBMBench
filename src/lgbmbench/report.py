"""Render results/ as Markdown:  lgbmbench report

Reads every results/<machine>/<campaign>/<scenario>/<date>.json and writes
  results/README.md                          index: machine x campaign, and speed-ups across machines
  results/<machine>/<campaign>/README.md     per scenario: setup, break-even, run time, failures

A hand-written results/<machine>/<campaign>/NOTES.md, if there is one, goes at the top of that page.

Which numbers are shown: for every (machine, campaign, scenario, engine), the newest run that included the
engine. Speed-ups are always against lightgbm from that same run, so a rerun of a single engine (lgbmbench
run --engines lightgbm,x) replaces only that engine's numbers.
"""
import argparse
import json
import math
import statistics
from collections import defaultdict

from lgbmbench import paths, scenarios

ROOT, RESULTS = paths.ROOT, paths.RESULTS
PHASES = ["import", "compile", "load", "first_predict"]  # summed: time until the first prediction
NOISY = 1.10  # a run-time cell whose median is this much above its fastest call is marked
ENVIRONMENTS = {"claude-code-cloud": "Claude Code cloud session"}


# ---------------------------------------------------------------- collect: files -> one view per scenario

def collect():
    """-> {(machine id, campaign, scenario): view}. A view holds the scenario info and, per engine,
    the rows of the newest run that included it plus lightgbm's timings from that run."""
    runs = sorted((json.loads(p.read_text(encoding="utf-8")) for p in RESULTS.glob("*/*/*/*.json")),
                  key=lambda r: r["software"]["date"])
    views = {}
    for r in runs:  # oldest first: a newer run overwrites the engines it includes
        key = (r["machine"]["id"], r["campaign"]["name"], r["scenario"]["name"])
        v = views.setdefault(key, dict(engines={}))
        v |= dict(machine=r["machine"], scenario=r["scenario"], campaign=r["campaign"])
        ref_timings = {(t["threads"], t["batch"]): t for t in r["timings"] if t["engine"] == "lightgbm"}
        ref_setup = [x for x in r["setup"] if x["engine"] == "lightgbm"]
        for eng, info in r["engines"].items():
            of = lambda rows: [x for x in rows if x["engine"] == eng]
            v["engines"][eng] = info | dict(
                date=r["software"]["date"], setup=of(r["setup"]), correctness=(of(r["correctness"]) or [None])[0],
                failures=of(r["failures"]), timings={(t["threads"], t["batch"]): t for t in of(r["timings"])},
                ref_timings=ref_timings, ref_setup=ref_setup)
    return views


# ---------------------------------------------------------------- formatting helpers

def fmt(s):
    return "" if s is None else f"{s * 1e6:.1f} µs" if s < 1e-3 else f"{s * 1e3:.1f} ms" if s < 1 else f"{s:.2f} s"


def rows(n):
    return next(f"{n / d:.3g}{u}" for d, u in [(1e9, "G"), (1e6, "M"), (1e3, "k"), (1, "")] if n >= d or d == 1)


def table(header, body, align=None):
    align = align or ["---"] + ["---:"] * (len(header) - 1)
    return "\n".join("| " + " | ".join(map(str, r)) + " |" for r in [header, align, *body]) + "\n"


def med(starts, phases):
    """Median over starts of the summed phases (None if there are no starts)."""
    return statistics.median(sum(s.get(p, 0.0) for p in phases) for s in starts) if starts else None


def start_up(e, phases=PHASES):
    """(cold start, warm start) in seconds; engines without a compile step have cold = warm."""
    cold = [s for s in e["setup"] if s["start"] == "cold"]
    warm = med([s for s in e["setup"] if s["start"] == "warm"], phases)
    return (med(cold, phases) if e["has_compile"] else warm), warm


def speedup(e, cell):
    t, ref = e["timings"].get(cell), e["ref_timings"].get(cell)
    return ref["median_s"] / t["median_s"] if t and ref else None


# ---------------------------------------------------------------- per-scenario sections

def setup_table(engines):
    if all(s["start"] == "unsplit" for e in engines.values() for s in e["setup"]):  # migrated schema-1 results
        return ("**Setup** (measured as one number in this run, not split by phase)\n\n" + table(
            ["engine", "version", "setup", "bit-exact", "max rel. error"],
            [[n, e["version"], fmt(e["setup"][0]["total"]) + (" (cached)" if e["setup"][0]["cached"] else ""),
              *accuracy(e)] for n, e in engines.items() if e["setup"]], ["---", "---", "---:", "---", "---:"]))
    body = []
    for n, e in engines.items():
        if not e["setup"]:
            continue
        cold, warm = start_up(e)
        colds = [s for s in e["setup"] if s["start"] == "cold"]
        starts = colds or e["setup"]  # import/load/first call from cold starts when there are any
        compile_ = "—" if not e["has_compile"] else fmt(med(colds, ["compile"])) if colds else "cached"
        first = f"{fmt(med(starts, ['first_predict']))} ({fmt(med(starts, ['second_predict']))})"
        body.append([n, e["version"], fmt(med(starts, ["import"])), compile_, fmt(med(starts, ["load"])), first,
                     fmt(cold), fmt(warm), *accuracy(e)])
    return ("**Setup**: median over fresh processes. Cold start = import + compile + load + first predict call; "
            "warm start skips compile (model already compiled). Second call is shown for comparison with the "
            "first: a large gap means setup work happens lazily inside predict.\n\n" + table(
                ["engine", "version", "import", "compile", "load", "first call (second)", "cold start", "warm start",
                 "bit-exact", "max rel. error"], body, ["---"] * 2 + ["---:"] * 6 + ["---", "---:"]))


def accuracy(e):
    c = e["correctness"]
    return ["yes" if c["exact"] else "no", f"{c['max_rel_err']:.2g}"] if c else ["", ""]


def break_even(setup_e, setup_ref, row_e, row_ref):
    """Rows after which engine e (setup_e s, row_e s/row) is ahead of the reference in total time."""
    if setup_e is None or setup_ref is None:
        return ""
    if setup_e <= setup_ref:
        return "always" if row_e <= row_ref else f"only below {rows((setup_ref - setup_e) / (row_e - row_ref))} rows"
    if row_e >= row_ref:
        return "never"
    return f"{rows((setup_e - setup_ref) / (row_ref - row_e))} rows"


def break_even_table(engines, threads, big):
    if "lightgbm" not in engines or not engines["lightgbm"]["setup"] or engines["lightgbm"]["setup"][0]["start"] == "unsplit":
        return ""
    ref = engines["lightgbm"]
    ref_cold, ref_warm = start_up(ref, PHASES[1:])  # import is per process, not per model
    body = []
    for n, e in engines.items():
        if n == "lightgbm" or not e["timings"]:
            continue
        cold, warm = start_up(e, PHASES[1:])
        cells = []
        for nt in threads:
            t, r = e["timings"].get((nt, big)), e["ref_timings"].get((nt, big))
            if not t or not r:
                cells.append("")
                continue
            re_, rr = t["median_s"] / big, r["median_s"] / big
            cells.append(f"{break_even(cold, ref_cold, re_, rr)} / {break_even(warm, ref_warm, re_, rr)}")
        body.append([n, *cells])
    return (f"\n**Break-even vs lightgbm**: rows to predict before the engine's longer setup has paid off, "
            f"with run time per row from batch {big:,}. Setup here excludes import (paid once per process, not per "
            f"model). Cold start / warm start.\n\n" + table(["engine", *(f"{nt} thread(s)" for nt in threads)], body,
                                                           ["---"] * (len(threads) + 1)))


def runtime_tables(engines, threads, batches):
    out = ""
    for nt in threads:
        body = []
        for n, e in engines.items():
            if not any(c[0] == nt for c in e["timings"]):
                continue
            cells = []
            for b in batches:
                t, s = e["timings"].get((nt, b)), speedup(e, (nt, b))
                noisy = t and t["min_s"] > 0 and t["median_s"] / t["min_s"] > NOISY
                cells.append("" if not t else fmt(t["median_s"]) + ("†" if noisy else "") + (f" ({s:.1f}×)" if s else "")
                             + (f" [{fmt(t['p99_s'])}]" if b <= 100 else ""))
            body.append([n, *cells])
        out += (f"\n**{nt} thread(s)**: median time per call (speed-up vs lightgbm); p99 in brackets for batches ≤ 100; "
                f"† median more than {NOISY - 1:.0%} above the fastest call (noisy)\n\n"
                + table(["engine", *(f"batch {b:,}" for b in batches)], body))
    return out


def error_text(e):
    """A failure's error; runs before setup_timing named signals said only 'exit code -9' for a killed child."""
    return e.replace("RuntimeError: exit code -9", "RuntimeError: killed by SIGKILL (exit code -9; likely out of memory)")


def failures_table(engines):
    body = [[n, f["stage"], f.get("threads", ""), f.get("batch", ""), error_text(f["error"]).replace("|", "\\|").replace("\n", " ")]
            for n, e in engines.items() for f in e["failures"]]
    return "\n**Failures**\n\n" + table(["engine", "stage", "threads", "batch", "error"], body, ["---"] * 5) if body else ""


def scenario_section(v):
    s, engines = v["scenario"], v["engines"]
    threads = sorted({c[0] for e in engines.values() for c in e["timings"]})
    batches = sorted({c[1] for e in engines.values() for c in e["timings"]})
    dates = sorted({e["date"][:10] for e in engines.values()})
    return (f"## {s['name']}\n\n{s['n_trees']} trees, {s['n_features']} features, model sha256 "
            f"{s['model_sha256'][:12]}, {s['input']} input; measured {', '.join(dates)}\n\n"
            + setup_table(engines) + (break_even_table(engines, threads, max(batches)) if batches else "")
            + runtime_tables(engines, threads, batches) + failures_table(engines) + "\n")


# ---------------------------------------------------------------- pages

def environment_note(m):
    env = m.get("environment")
    return (f"**Shared cloud host ({ENVIRONMENTS.get(env, env)})**: cores not pinned, other tenants on the host; "
            f"treat differences below about 30% as noise.\n\n" if env else "")


def missing_scenarios(views):
    """Scenarios of the newest campaign settings that have no results here (run stopped, not reached)."""
    campaign = max(views, key=lambda v: max(e["date"] for e in v["engines"].values()))["campaign"]
    have = {v["scenario"]["name"] for v in views}
    try:
        names = [scenarios.load_name(s) for spec in campaign["scenarios"] for s in scenarios.expand(spec)]
    except Exception:  # a model since removed from the catalog
        return ""
    missing = [n for n in names if n not in have]
    return (f"**Not measured** ({len(missing)} of {len(names)} scenarios of the campaign): "
            + ", ".join(f"`{n}`" for n in missing) + "\n\n" if missing else "")


def figures(d):
    """Links to the figures figures.py wrote for this machine and campaign."""
    pngs = sorted((d / "figures").glob("*.png"))
    return ("**Figures** (`lgbmbench figures`): " + ", ".join(f"[{p.stem}](figures/{p.name})" for p in pngs) + "\n\n"
            if pngs else "")


def campaign_page(machine, campaign, views):
    m = machine
    notes = RESULTS / m["id"] / campaign / "NOTES.md"
    return (f"# {campaign} on {m['id']}\n\n{m['cpu']} ({m['n_cpus']} CPUs, {' '.join(m['isa'])}), "
            f"governor {m['governor']}. Campaign file: [`campaigns/{campaign}.toml`](../../../campaigns/{campaign}.toml)."
            f" Full records, with software versions and commit: the JSON files next to this page.\n\n"
            + environment_note(m) + (f"[Notes](NOTES.md) on this run:\n\n{notes.read_text(encoding='utf-8').strip()}\n\n"
                                     if notes.exists() else "")
            + figures(RESULTS / m["id"] / campaign) + missing_scenarios(views) + "".join(scenario_section(v) for v in views))


def geomean(xs):
    return math.exp(sum(map(math.log, xs)) / len(xs)) if xs else None


def index_page(views):
    by_mc = defaultdict(list)
    for (mid, camp, _), v in sorted(views.items()):
        by_mc[(mid, camp)].append(v)
    machines = {mid: vs[0]["machine"] for (mid, _), vs in by_mc.items()}
    out = ("# Results\n\nOne directory per machine and campaign; generated by `lgbmbench report`. "
           "Each page shows, per engine, its newest run.\n\n"
           + table(["machine", "CPU", "CPUs", "ISA", "host", "campaigns"],
                   [[mid, m["cpu"], m["n_cpus"], " ".join(m["isa"]),
                     ENVIRONMENTS.get(m.get("environment"), m.get("environment")) or "dedicated",
                     ", ".join(f"[{c}]({mid}/{c}/README.md) ({len(by_mc[(mid, c)])} scenarios)"
                               for (m2, c) in by_mc if m2 == mid)] for mid, m in machines.items()], ["---"] * 6))
    for camp in sorted({c for _, c in by_mc}):
        cols = []  # (machine, threads, batch): every thread count, at the largest batch measured with it
        for (mid, c), vs in by_mc.items():
            if c != camp:
                continue
            cells = {cell for v in vs for e in v["engines"].values() for cell in e["timings"]}
            cols += [(mid, nt, max(b for t, b in cells if t == nt)) for nt in sorted({nt for nt, _ in cells})]
        engines = list(dict.fromkeys(e for (_, c), vs in by_mc.items() if c == camp for v in vs for e in v["engines"]))
        body = [[eng, *(fmt_x(geomean([s for v in by_mc[(mid, camp)] if eng in v["engines"]
                                       if (s := speedup(v["engines"][eng], (nt, b)))]))
                        for mid, nt, b in cols)] for eng in engines]
        out += (f"\n## {camp}: speed-up vs lightgbm across machines\n\nGeometric mean over the campaign's scenarios "
                f"of lightgbm's time / the engine's time, at the largest batch measured with each thread count.\n\n"
                + table(["engine", *(f"{mid}, {nt} thr., batch {b:,}" for mid, nt, b in cols)], body))
    return out


def fmt_x(s):
    return "" if s is None else f"{s:.1f}×"


def main(argv=None, prog=None):
    argparse.ArgumentParser(prog=prog, description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
                            ).parse_args(argv)
    views = collect()
    by_mc = defaultdict(list)
    for (mid, camp, _), v in sorted(views.items()):
        by_mc[(mid, camp)].append(v)
    for (mid, camp), vs in by_mc.items():
        (RESULTS / mid / camp / "README.md").write_text(campaign_page(vs[0]["machine"], camp, vs),
                                                        encoding="utf-8", newline="\n")
    (RESULTS / "README.md").write_text(index_page(views), encoding="utf-8", newline="\n")
    print(f"wrote results/README.md and {len(by_mc)} campaign page(s)")
