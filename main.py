"""Interactive shell for the multimodal database.

    python main.py                         # db> prompt
    python main.py -c "FIND IMAGE WHERE camera = 'drone' LIMIT 5"
    python main.py --catalog data/synthetic/catalog.json --embeddings data/synthetic/embeddings

Each query prints its rows, the plan the planner picked, the latency, and how
much work it did (records examined, vector candidates examined, index probes).
Prefix a query with EXPLAIN to see the plan without running it, or with
EXPLAIN ANALYZE to run it and see estimated versus actual rows per operator.
Type \\help for shell commands. A query ends at a semicolon or end of line.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from query.engine import Database             # noqa: E402
from query.executor import ExecutionError, Executor, Result  # noqa: E402
from query.lexer import QuerySyntaxError      # noqa: E402
from query.planner import PlanError           # noqa: E402

HELP = """\
Queries (see query/GRAMMAR.md):
  GET 42
  FIND IMAGE WHERE category = 'dog' AND camera = 'drone' LIMIT 5
  FIND AUDIO WHERE timestamp BETWEEN '2025-03-01' AND '2025-06-01'
  FIND IMAGE SIMILAR TO 'a red sports car' LIMIT 5
  FIND AUDIO WHERE device = 'phone' SIMILAR TO 'dog barking' LIMIT 10
  FIND SEGMENT SIMILAR TO 'siren' LIMIT 5
  FIND OBJECT SIMILAR TO ID 7 LIMIT 5
  ... USING SCAN | INDEX | EXACT | ANN | FILTER_FIRST | VECTOR_FIRST
  EXPLAIN <query>          plan only
  EXPLAIN ANALYZE <query>  run, then show estimated vs actual rows
Shell commands:
  \\help        this text
  \\info        what was loaded (indexes, vector spaces, embedder)
  \\stats ATTR  value counts the planner uses for ATTR
  \\rows N      show at most N result rows (default 20)
  \\plan on|off print the plan after every query (default on)
  \\q           quit"""


def format_rows(rows: list[dict], max_rows: int) -> str:
    if not rows:
        return "(no rows)"
    cols = ["object_id", "media_type", "category"]
    for c in ("score", "start_sec", "camera", "device", "timestamp", "path"):
        if any(c in r for r in rows):
            cols.append(c)
    shown = rows[:max_rows]

    def cell(r, c):
        v = r.get(c, "")
        if isinstance(v, float):
            return f"{v:.4f}" if c == "score" else f"{v:g}"
        return "" if v is None else str(v)

    widths = {c: max(len(c), *(len(cell(r, c)) for r in shown)) for c in cols}
    lines = ["  ".join(c.ljust(widths[c]) for c in cols),
             "  ".join("-" * widths[c] for c in cols)]
    lines += ["  ".join(cell(r, c).ljust(widths[c]) for c in cols) for r in shown]
    if len(rows) > max_rows:
        lines.append(f"... {len(rows) - max_rows:,} more rows")
    return "\n".join(lines)


def print_result(res: Result, max_rows: int, show_plan: bool) -> None:
    q = res.plan.query
    if not res.executed:
        print(res.plan.explain())
        return
    print(format_rows(res.rows, max_rows))
    if show_plan or getattr(q, "analyze", False):
        print()
        print(res.plan.explain())
    s = res.stats
    embed = f", embed {s['embed_ms']:.1f} ms" if s.get("embed_ms") else ""
    print(f"\n{s['rows']:,} row(s) in {s['latency_ms']:.2f} ms{embed} | "
          f"records examined {s['records_examined']:,} | "
          f"vector candidates {s['candidates_examined']:,} | "
          f"index probes {s['index_probes']:,}")


def run_one(ex: Executor, text: str, max_rows: int, show_plan: bool) -> bool:
    try:
        print_result(ex.run(text), max_rows, show_plan)
        return True
    except QuerySyntaxError as e:
        print(e.pretty())
    except (PlanError, ExecutionError) as e:
        print(f"error: {e}")
    return False


def shell_command(ex: Executor, line: str, state: dict) -> bool:
    """Handle a backslash command. Returns False to quit."""
    parts = line[1:].split()
    cmd = parts[0].lower() if parts else ""
    db = ex.db
    if cmd in ("q", "quit", "exit"):
        return False
    if cmd in ("h", "help", "?"):
        print(HELP)
    elif cmd == "info":
        print("\n".join(db.log))
    elif cmd == "stats" and len(parts) > 1:
        for scope in ("image", "audio"):
            a = db.stats.attrs.get(scope, {}).get(parts[1].lower())
            if a is None:
                continue
            n = db.stats.count(scope)
            print(f"[{scope}] n={n:,} non-null={a.n_non_null:,} distinct={a.n_distinct:,}")
            if a.counts is not None:
                for v, c in a.counts.most_common(15):
                    print(f"   {v!r:30} {c:6,}  ({c / n:.1%})")
    elif cmd == "rows" and len(parts) > 1 and parts[1].isdigit():
        state["max_rows"] = int(parts[1])
    elif cmd == "plan" and len(parts) > 1:
        state["show_plan"] = parts[1].lower() == "on"
    else:
        print("unknown command; try \\help")
    return True


def repl(ex: Executor, state: dict) -> None:
    print("multimodal db shell. \\help for help, \\q to quit.")
    buf = ""
    while True:
        try:
            line = input("db> " if not buf else "... ")
        except (EOFError, KeyboardInterrupt):
            print()
            return
        stripped = line.strip()
        if not buf and stripped.startswith("\\"):
            if not shell_command(ex, stripped, state):
                return
            continue
        if not stripped and not buf:
            continue
        buf = (buf + " " + line).strip()
        # A query ends at ';' or at a line that does not end with a trailing AND/WHERE etc.
        if buf.endswith(";") or not stripped.upper().endswith(("AND", "WHERE", "TO", ",", "[")):
            run_one(ex, buf, state["max_rows"], state["show_plan"])
            buf = ""


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=str(ROOT), help="repo root (default: this folder)")
    ap.add_argument("--catalog", help="catalog JSON (default: data/catalog.json)")
    ap.add_argument("--embeddings", help="embeddings folder (default: data/embeddings)")
    ap.add_argument("--no-ann", action="store_true", help="do not build or load HNSW indexes")
    ap.add_argument("--save-ann", action="store_true",
                    help="save the HNSW graphs to indexes/hnsw_<space>/ so the next start loads them")
    ap.add_argument("-c", "--command", action="append", help="run this query and exit (repeatable)")
    ap.add_argument("--rows", type=int, default=20, help="max result rows to print")
    ap.add_argument("--no-plan", action="store_true", help="do not print the plan after each query")
    args = ap.parse_args(argv)

    t = time.perf_counter()
    db = Database.open(args.root, catalog_path=args.catalog, embeddings_dir=args.embeddings,
                       use_ann=not args.no_ann)
    print(f"loaded in {time.perf_counter() - t:.2f} s")
    for line in db.log:
        print("  " + line)
    if args.save_ann:
        for name, sp in db.spaces.items():
            if sp.ann is not None and hasattr(sp.ann, "save"):
                out = Path(args.root) / "indexes" / f"hnsw_{name}"
                sp.ann.save(out)
                print(f"  saved HNSW for {name} to {out}")
    ex = Executor(db)
    state = {"max_rows": args.rows, "show_plan": not args.no_plan}
    if args.command:
        ok = True
        for c in args.command:
            print(f"\ndb> {c}")
            ok = run_one(ex, c, state["max_rows"], state["show_plan"]) and ok
        return 0 if ok else 1
    repl(ex, state)
    return 0


if __name__ == "__main__":
    sys.exit(main())
