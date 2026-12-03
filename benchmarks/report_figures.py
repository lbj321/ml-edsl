#!/usr/bin/env python3
"""Draw the report's figures and table from one report session.

Usage:
    python3 benchmarks/report_figures.py benchmarks/results/<session dir>
        [--out DIR] [--paper]

Needs matplotlib (the system python3 has it; the project venv does not).
Reads the session's overhead, scaling, large and ml files and writes, into
DIR (default: benchmarks/results/plots/<session dir>/report/, or .../paper/
with --paper):
  fig1a_matmul_square    matmul GFLOPS against size at 1 and 8 threads
                         (scaling + large): where EDSL stands
  fig1b_dense_square     the same for the dense layer
  fig2_threads           matmul GFLOPS against threads at 1024^3 and 256^3:
                         whether it scales with cores
  fig3a_epilogue_square  dense / matmul time per backend at the square
                         sizes, 1 and 8 threads: what adding bias + ReLU
                         costs over plain matmul, however each backend
                         builds it (a compiler may emit a different matmul
                         for dense)
  fig3b_epilogue_batch   the same over batch (ml)
  fig4a_matmul_batch     matmul GFLOPS against batch at 1 and 8 threads
                         (ml): whether it handles real ML layer shapes
  fig4b_dense_batch      the same for the dense layer
  fig5_overhead          time per call at 8-128^3, 1 thread: fixed cost
  table.md               the numbers behind them, plus dense / matmul time
                         and, per thread count, matmul speedup over 1
                         thread with the cores each backend kept busy
Figures are PNG with title and subtitle by default. --paper writes vector
PDF without them, for a document that captions each figure itself, plus
captions.txt holding the title and subtitle text to caption them with,
and tables.tex: table.md's tables as booktabs LaTeX tables.
Everything else stays in plot_results.py's per-preset output.
"""

import argparse
import re
import sys
from pathlib import Path
from typing import NamedTuple

from aggregate import (Results, cpu_spread, epilogue_ratios, load,
                       ratio_spread, secs_spread)
from plot_results import (RESULTS_DIR, epilogue_panel, figure, finish,
                          gflops_row, run_description, scaling_panel,
                          shape_label, size_axis, size_panel, summary_caption)

PRESETS = ("overhead", "scaling", "large", "ml")
OP_NAMES = {"matmul": "Matmul", "dense": "Dense layer"}
# Fields that must agree for two files' numbers to share one figure.
SHARED_META = ("rounds", "backends", "peak", "edsl")


class Output(NamedTuple):
    """Where figures go and in which form; `captions` collects the text a
    paper figure leaves out."""
    dir: Path
    paper: bool
    captions: list


def start(out: Output, stem: str, panels: int, title: str, meta: dict,
          kind: str) -> tuple:
    """A figure for `out`: with its header, or without it and the header's
    text saved as a caption."""
    if out.paper:
        out.captions.append(f"{stem}: {title}. "
                            + "; ".join(run_description(meta, kind)) + ".")
    return figure(panels, title, meta, kind, header=not out.paper)


def save(out: Output, fig, axes: list, stem: str) -> None:
    """Save as PDF for a paper, PNG otherwise."""
    finish(fig, axes, out.dir / f"{stem}.{'pdf' if out.paper else 'png'}")


def load_session(session: Path) -> dict:
    """preset -> Results for every report preset, refusing a session that
    lacks one or mixes builds or settings across them."""
    runs = {}
    for preset in PRESETS:
        path = session / f"{preset}.jsonl"
        if not path.exists():
            raise FileNotFoundError(f"{path} missing: not a full report "
                                    "session")
        runs[preset] = load(path)
    first = runs[PRESETS[0]].meta
    for preset, res in runs.items():
        for field in SHARED_META:
            if res.meta.get(field) != first.get(field):
                raise ValueError(f"{preset} differs from {PRESETS[0]} in "
                                 f"{field!r}; figures would mix runs")
    return runs


def merge(runs: list, label: str) -> Results:
    """One Results over several files of the same session, e.g. the square
    sizes of scaling and large; `label` names them in subtitles."""
    meta = dict(runs[0].meta, preset=label)
    meta["threads"] = sorted({t for r in runs for t in r.meta["threads"]})
    meta["ops"] = [op for op in runs[0].meta["ops"]
                   if all(op in r.meta["ops"] for r in runs)]
    points, failed = {}, []
    for r in runs:
        points.update(r.points)
        failed += r.failed
    shapes = sorted({s for r in runs for s in r.shapes})
    return Results(meta, shapes, points, failed)


def shapes_run(res: Results, op: str, threads: int) -> list:
    """The shapes some backend ran for `op` at `threads`, in order."""
    return [s for s in res.shapes
            if any((op, s, b, threads) in res.points
                   for b in res.meta["backends"])]


def fig_gflops(res: Results, op: str, family: str, stem: str,
               out: Output) -> None:
    """Figures 1 and 4: GFLOPS of `op` against size or batch, 1 thread and
    all threads."""
    threads = (1, res.meta["threads"][-1])
    fig, axes = start(out, stem, len(threads),
                      f"{OP_NAMES[op]} GFLOPS vs {family}", res.meta, "bars")
    for ax, t in zip(axes, threads):
        shapes = shapes_run(res, op, t)
        size_panel(ax, res, op, t, shapes, "gflops", size_axis(shapes))
    save(out, fig, axes, stem)


def fig_threads(scaling: Results, out: Output) -> None:
    """Figure 2: matmul GFLOPS against threads at a typical size and the
    smallest, where threading stalls."""
    stem = "fig2_threads"
    shapes = [(1024, 1024, 1024), (256, 256, 256)]
    fig, axes = start(out, stem, len(shapes), "Matmul GFLOPS vs threads",
                      scaling.meta, "lines")
    for ax, s in zip(axes, shapes):
        scaling_panel(ax, scaling, "matmul", s, "gflops")
    save(out, fig, axes, stem)


def fig_epilogue(res: Results, family: str, stem: str, out: Output) -> None:
    """Figure 3: dense / matmul time per backend over size or batch, 1 and
    all threads."""
    threads = (1, res.meta["threads"][-1])
    fig, axes = start(out, stem, len(threads), "Dense layer time / matmul "
                      f"time vs {family}  (dashed line = same time as "
                      "matmul)", res.meta, "bars")
    for ax, t in zip(axes, threads):
        epilogue_panel(ax, res, t, shapes_run(res, "dense", t))
    save(out, fig, axes, stem)


def fig_overhead(overhead: Results, out: Output) -> None:
    """Figure 5: time per call at small sizes, 1 thread; at 8 threads
    thread start-up, not the call, dominates for some libraries."""
    stem = "fig5_overhead"
    shapes = sorted(overhead.shapes)
    fig, axes = start(out, stem, 1, "Time per call, small sizes",
                      overhead.meta, "bars")
    size_panel(axes[0], overhead, "matmul", 1, shapes, "time",
               size_axis(shapes))
    save(out, fig, axes, stem)


def gflops_table(res: Results, op: str, title: str) -> list:
    """Markdown lines: GFLOPS with % of peak per shape at 1 and all
    threads."""
    backends = res.meta["backends"]
    lines = [f"### {title}", "",
             "| shape | max threads | " + " | ".join(backends) + " |",
             "|---|---:|" + "---:|" * len(backends)]
    for t in (1, res.meta["threads"][-1]):
        for s in shapes_run(res, op, t):
            lines.append(gflops_row(res, op, s, t))
    return lines + [""]


def epilogue_table(res: Results, title: str) -> list:
    """Markdown lines: dense / matmul time per backend, paired per round;
    1.00 means dense takes as long as plain matmul."""
    backends = res.meta["backends"]
    lines = [f"### Dense / matmul time, {title} (1.00 = same time as "
             "matmul)", "",
             "| shape | max threads | " + " | ".join(backends) + " |",
             "|---|---:|" + "---:|" * len(backends)]
    for t in (1, res.meta["threads"][-1]):
        for s in shapes_run(res, "dense", t):
            cells = []
            for b in backends:
                ratios = epilogue_ratios(res, s, b, t)
                cells.append(f"{ratio_spread(ratios).mean:.2f}"
                             if ratios else "-")
            lines.append(f"| {shape_label('dense', s)} | {t} | "
                         + " | ".join(cells) + " |")
    return lines + [""]


def threads_cell(res: Results, op: str, shape: tuple, backend: str,
                 threads: int) -> str:
    """'speedup× (cores)': time at 1 thread over time at `threads`, and
    CPU seconds per wall second at `threads`."""
    one = res.points.get((op, shape, backend, 1))
    point = res.points.get((op, shape, backend, threads))
    if one is None or point is None:
        return "-"
    speedup = secs_spread(one.secs).mean / secs_spread(point.secs).mean
    cores = f"{cpu_spread(point.cpu).mean:.2f}" if point.cpu else "?"
    return f"{speedup:.2f}× ({cores})"


def threads_table(res: Results, op: str) -> list:
    """Markdown lines: speedup over 1 thread and cores kept busy, per
    shape, backend and thread count. Cores count spinning too, so cores
    far above the speedup mean threads waiting rather than working."""
    threads = res.meta["threads"]
    lines = [f"### {OP_NAMES[op]} thread scaling: speedup over 1 thread "
             "(cores busy = CPU s / wall s)", "",
             "| shape | backend | " + " | ".join(f"{t}T" for t in threads)
             + " |",
             "|---|---|" + "---:|" * len(threads)]
    for s in shapes_run(res, op, 1):
        for b in res.meta["backends"]:
            lines.append(f"| {shape_label(op, s)} | {b} | "
                         + " | ".join(threads_cell(res, op, s, b, t)
                                      for t in threads) + " |")
    return lines + ["", "Cores undercount libraries that start threads per "
                    "call and let them exit (BLIS's pthreads backend): "
                    "their CPU time is mostly missed when calls are short. "
                    "Cores below the speedup mark such rows.", ""]


def table_lines(square: Results, ml: Results, scaling: Results) -> list:
    """table.md's tables: matmul and dense layer, square and over batch,
    then epilogue cost for each, then thread scaling."""
    return (gflops_table(square, "matmul", "Matmul, square")
             + gflops_table(square, "dense", "Dense layer, square")
             + gflops_table(ml, "matmul", "Matmul over batch")
             + gflops_table(ml, "dense", "Dense layer over batch")
             + epilogue_table(square, "square")
             + epilogue_table(ml, "over batch")
             + threads_table(scaling, "matmul"))


# Markdown and Unicode in table cells -> LaTeX, applied in order.
LATEX_SUBS = (
    (r"([%&#_])", r"\\\1"),
    (r"\^", r"\\^{}"),
    (r"\*\*(.+?)\*\*", r"\\textbf{\1}"),
    (r"\*(.+?)\*", r"\\emph{\1}"),
    ("×", r"$\\times$"), ("³", r"$^3$"), ("→", r"$\\to$"),
)


def latex(text: str) -> str:
    """One markdown cell or line as LaTeX text."""
    for pattern, repl in LATEX_SUBS:
        text = re.sub(pattern, repl, text)
    return text


def cells(row: str) -> list:
    """The cells of a markdown table row."""
    return [c.strip() for c in row.strip().strip("|").split("|")]


def group_column(rows: list) -> int:
    """The column, of the first two, whose value repeats on consecutive
    rows: a rule goes where it changes. -1 if neither does."""
    for col in (0, 1):
        if any(a[col] == b[col] for a, b in zip(rows, rows[1:])):
            return col
    return -1


def latex_table(title: str, table: list, notes: list) -> list:
    """A booktabs table from markdown table lines, with `title` and any
    note lines as its caption."""
    header, align, *rows = [cells(line) for line in table]
    spec = "".join("r" if a.endswith(":") else "l" for a in align)
    short = re.split(r"[:(]", title)[0]
    label = re.sub(r"[^a-z0-9]+", "-", short.lower()).strip("-")
    caption = " ".join([latex(title) + "."] + [latex(n) for n in notes])
    lines = [r"\begin{table}[t]", r"\centering", r"\small",
             rf"\caption{{{caption}}}", rf"\label{{tab:{label}}}",
             rf"\begin{{tabular}}{{{spec}}}", r"\toprule",
             " & ".join(latex(c) for c in header) + r" \\", r"\midrule"]
    group = group_column(rows)
    for i, row in enumerate(rows):
        if i and group >= 0 and row[group] != rows[i - 1][group]:
            lines.append(r"\midrule")
        lines.append(" & ".join(latex(c) for c in row) + r" \\")
    return lines + [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]


def tables_tex(lines: list, summary: str) -> str:
    """table.md's tables as LaTeX, one per '### ' section with its notes
    in the caption; `summary`, which every table shares, as a comment to
    caption them with."""
    out = ["% Needs \\usepackage{booktabs}.", f"% {summary.strip('*')}", ""]
    title, table, notes = None, [], []
    for line in lines + ["### "]:
        if line.startswith("### "):
            if title is not None:
                out += latex_table(title, table, notes)
            title, table, notes = line[4:], [], []
        elif line.startswith("|"):
            table.append(line)
        elif line.strip():
            notes.append(line)
    return "\n".join(out) + "\n"


def write_text(path: Path, text: str) -> None:
    """Write `text` to `path` and print the path, as figures do."""
    path.write_text(text)
    print(path)


def main() -> int:
    """Draw every report figure and the table for one session."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("session", type=Path)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--paper", action="store_true",
                        help="PDF without title or subtitle, plus "
                             "captions.txt")
    args = parser.parse_args()

    runs = load_session(args.session)
    for preset, res in runs.items():
        if res.failed:
            print(f"note: {preset}: {len(res.failed)} failed point(s) left "
                  "out", file=sys.stderr)
    folder = "paper" if args.paper else "report"
    out = Output(args.out or RESULTS_DIR / "plots" / args.session.name
                 / folder, args.paper, [])
    out.dir.mkdir(parents=True, exist_ok=True)

    square = merge([runs["scaling"], runs["large"]], "scaling + large")
    fig_gflops(square, "matmul", "size", "fig1a_matmul_square", out)
    fig_gflops(square, "dense", "size", "fig1b_dense_square", out)
    fig_threads(runs["scaling"], out)
    fig_epilogue(square, "size", "fig3a_epilogue_square", out)
    fig_epilogue(runs["ml"], "batch", "fig3b_epilogue_batch", out)
    fig_gflops(runs["ml"], "matmul", "batch", "fig4a_matmul_batch", out)
    fig_gflops(runs["ml"], "dense", "batch", "fig4b_dense_batch", out)
    fig_overhead(runs["overhead"], out)
    lines = table_lines(square, runs["ml"], runs["scaling"])
    summary = summary_caption(square.meta)
    write_text(out.dir / "table.md", "\n".join(lines + [summary]) + "\n")
    if out.paper:
        write_text(out.dir / "tables.tex", tables_tex(lines, summary))
        captions = out.dir / "captions.txt"
        captions.write_text("\n\n".join(out.captions) + "\n")
        print(captions)
    return 0


if __name__ == "__main__":
    sys.exit(main())
