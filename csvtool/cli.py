"""CLI for csv-toolkit."""
import argparse
import json
import os
import sys

from .clean import load, drop_null_rows, coerce_numbers, dedupe, sample, filter_rows, merge_frames, sort_rows, concat_frames, rename_columns, fill_nulls, to_records, diff_frames, sample_rows, head_tail, transpose, melt, flatten_columns, upsert
from .stats import summary, profile, flag_sparse_columns, drop_const_columns, spread, outlier, categories, top, correlate, hist, render_hist, describe, pivot, group_summary, validate_schema, count_rows, pivot_json, running_total, group_apply, lag_lead, group_rank, cumprod, group_filter, quantiles, group_topn, pivot_long

_GROUP_APPLY_FNS = {
    "range": lambda vs: max(vs) - min(vs),
    "max-min": lambda vs: max(vs) - min(vs),
    "spread": lambda vs: max(vs) - min(vs),
    "first": lambda vs: vs[0],
    "last": lambda vs: vs[-1],
    "sum-diff": lambda vs: sum(vs[1:]) - sum(vs[:-1]) if len(vs) > 1 else float("nan"),
}


def _emit(payload: str, out: str | None) -> None:
    """Write ``payload`` to a file when ``--out`` was given, else stdout.

    The format follows the extension: ``.json`` gets pretty-printed JSON,
    anything else (including ``.csv``) gets the payload as-is.  Parent
    directories are created on demand; a failed write reports the path and
    exits 1 instead of raising a traceback at the user.
    """
    if not out:
        sys.stdout.write(payload)
        return
    try:
        d = os.path.dirname(os.path.abspath(out))
        os.makedirs(d, exist_ok=True)
        with open(out, "w") as f:
            f.write(payload)
    except OSError as exc:
        print(f"error: writing {out}: {exc}", file=sys.stderr)
        sys.exit(1)


def _json_payload(obj) -> str:
    return json.dumps(obj, indent=2) + "\n"


def main(argv=None):
    p = argparse.ArgumentParser(prog="csvtool", description="Clean and summarise CSV files.")
    sub = p.add_subparsers(dest="cmd")

    s = sub.add_parser("summary", help="print a compact column summary as JSON")
    s.add_argument("file")
    s.add_argument("--max-null-frac", type=float, default=0.5)
    s.add_argument("--sample", type=int, default=None, metavar="N",
                   help="summarize an i.i.d. sample of N rows instead of the full file (for large files)")
    s.add_argument("--drop-const", action="store_true",
                   help="suppress columns with zero variance (cardinality <= 1) from the report")
    s.add_argument("--out", metavar="PATH", default=None,
                   help="write the report to PATH (.json pretty-prints; other extensions pass through) "
                        "instead of printing it")

    pr = sub.add_parser("profile", help="per-column type inference + null rate + cardinality")
    pr.add_argument("file")
    pr.add_argument("--coerce", action="store_true", help="try to coerce numeric strings before inferring types")
    pr.add_argument("--drop-const", action="store_true",
                    help="suppress columns with zero variance (cardinality <= 1) from the report")
    pr.add_argument("--out", metavar="PATH", default=None,
                    help="write the profile to PATH (.json pretty-prints; other extensions pass through) "
                         "instead of printing it")

    fl = sub.add_parser("flag-nulls", help="flag columns above a null-rate threshold with drop/impute suggestions")
    fl.add_argument("file")
    fl.add_argument("--null-frac", type=float, default=0.5, metavar="FRAC",
                    help="flag columns whose null rate exceeds this fraction (default 0.5)")

    dd = sub.add_parser("dedupe", help="remove duplicate rows and print the deduplicated table")
    dd.add_argument("file")
    dd.add_argument("--subset", nargs="+", metavar="COL",
                    help="treat rows as duplicates when these columns match (default: all columns)")
    dd.add_argument("--count", action="store_true",
                    help="print how many duplicate rows were removed instead of the table")
    dd.add_argument("--out", metavar="PATH", default=None,
                    help="write the deduplicated table to PATH (CSV) instead of "
                         "printing it; --count still prints the removal count "
                         "to stdout")

    sp = sub.add_parser("spread", help="per-numeric-column min/median/max/q25/q75 report as JSON")
    sp.add_argument("file")
    sp.add_argument("--columns", nargs="+", metavar="COL",
                    help="restrict the report to these columns (default: all numeric columns)")
    sp.add_argument("--out", metavar="PATH", default=None,
                    help="write the report to PATH (.json pretty-prints; other extensions pass through) "
                         "instead of printing it")

    ol = sub.add_parser("outlier", help="per-numeric-column Tukey IQR outlier report as JSON")
    ol.add_argument("file")
    ol.add_argument("--columns", nargs="+", metavar="COL",
                    help="restrict the report to these columns (default: all numeric columns)")
    ol.add_argument("--k", type=float, default=1.5, metavar="K",
                    help="IQR multiplier for the fences, k*iqr beyond q1/q3 (default 1.5)")
    ol.add_argument("--out", metavar="PATH", default=None,
                    help="write the report to PATH (.json pretty-prints; other extensions pass through) "
                         "instead of printing it")

    cr = sub.add_parser("correlate", help="pairwise Pearson correlations for the numeric columns as JSON")
    cr.add_argument("file")
    cr.add_argument("--columns", nargs="+", metavar="COL",
                    help="restrict the matrix to these columns (default: all numeric columns)")
    cr.add_argument("--out", metavar="PATH", default=None,
                    help="write the report to PATH (.json pretty-prints; other extensions pass through) "
                         "instead of printing it")

    ct = sub.add_parser("categories", help="sorted unique values of a column as JSON")
    ct.add_argument("file")
    ct.add_argument("--column", required=True, metavar="COL",
                    help="the column to enumerate")
    ct.add_argument("--max", type=int, default=None, metavar="N",
                    help="cap the list at N values (a trailing … marks truncation)")
    ct.add_argument("--out", metavar="PATH", default=None,
                    help="write the report to PATH (.json pretty-prints; other extensions pass through) "
                         "instead of printing it")

    tp = sub.add_parser("top", help="top-N most frequent values of a column as JSON")
    tp.add_argument("file")
    tp.add_argument("--column", required=True, metavar="COL",
                    help="the column to rank by frequency")
    tp.add_argument("-n", "--n", type=int, default=5, metavar="N",
                    help="how many values to report (default 5)")
    tp.add_argument("--out", metavar="PATH", default=None,
                    help="write the report to PATH (.json pretty-prints; other extensions pass through) "
                         "instead of printing it")

    ht = sub.add_parser("hist", help="per-numeric-column ASCII histogram (fixed-width bins)")
    ht.add_argument("file")
    ht.add_argument("--columns", nargs="+", metavar="COL",
                    help="restrict the report to these columns (default: all numeric columns)")
    ht.add_argument("--bins", type=int, default=10, metavar="N",
                    help="number of fixed-width bins per column (default 10)")
    ht.add_argument("--width", type=int, default=40, metavar="N",
                    help="bar length in # characters for the busiest bin (default 40)")
    ht.add_argument("--json", action="store_true",
                    help="emit bin edges and counts as JSON instead of the ASCII bars")
    ht.add_argument("--out", metavar="PATH", default=None,
                    help="write the report to PATH (.json pretty-prints; other extensions pass through) "
                         "instead of printing it")

    fl = sub.add_parser("filter", help="keep rows where a column compares against a value")
    fl.add_argument("file")
    fl.add_argument("--column", required=True, metavar="COL",
                    help="the column the predicate tests")
    fl.add_argument("--op", default="==", choices=["==", "!=", ">", ">=", "<", "<="],
                    help="comparison operator (default: ==)")
    fl.add_argument("value", nargs="?", default=None,
                    help="right-hand side of the comparison (coerced to the column's dtype)")
    fl.add_argument("--out", metavar="PATH", default=None,
                    help="write the filtered table to PATH (CSV) instead of printing it")

    gs = sub.add_parser("groupby", help="per-group aggregates as JSON")
    gs.add_argument("file")
    gs.add_argument("--by", required=True, nargs="+", metavar="COL",
                    help="grouping column(s) (composite keys join with | in the output)")
    gs.add_argument("--values", nargs="+", default=None, metavar="COL",
                    help="numeric column(s) to aggregate (default: every numeric column)")
    gs.add_argument("--agg", default="mean",
                    choices=["mean", "sum", "count", "min", "max", "first", "last"],
                    help="aggregation per group (default: mean)")
    gs.add_argument("--out", metavar="PATH", default=None,
                    help="write the report to PATH (.json pretty-prints; other extensions pass through) "
                         "instead of printing it")

    rn = sub.add_parser("rename", help="rename columns with OLD=NEW pairs")
    rn.add_argument("file")
    rn.add_argument("--rename", nargs="+", required=True, metavar="OLD=NEW",
                    help="one or more OLD=NEW rename pairs (column order preserved)")
    rn.add_argument("--out", metavar="PATH", default=None,
                    help="write the renamed table to PATH (CSV) instead of printing it")

    fn = sub.add_parser("fill-nulls", help="impute null cells (mean/median/mode/value)")
    fn.add_argument("file")
    fn.add_argument("--strategy", default="mean",
                    choices=["mean", "median", "mode", "value"],
                    help="imputation strategy (default: mean; 'value' needs --value)")
    fn.add_argument("--value", default=None,
                    help="the literal to fill with when --strategy value")
    fn.add_argument("--columns", nargs="+", default=None, metavar="COL",
                    help="restrict the fill to these columns (default: every column with nulls)")
    fn.add_argument("--out", metavar="PATH", default=None,
                    help="write the filled table to PATH (CSV) instead of printing it")

    va = sub.add_parser("validate", help="check a frame against a schema spec (JSON)")
    va.add_argument("file")
    va.add_argument("--spec", required=True, metavar="JSON",
                    help='schema spec as JSON: {"col": {"type": "int", "min": 0, '
                         '"max": 100, "allowed": [...], "nullable": false}}')
    va.add_argument("--out", metavar="PATH", default=None,
                    help="write the violation report to PATH (.json pretty-prints; "
                         "other extensions pass through) instead of printing it")

    ej = sub.add_parser("export-json", help="whole table as JSON records (one dict per row)")
    ej.add_argument("file")
    ej.add_argument("--out", metavar="PATH", default=None,
                    help="write the records to PATH (.json pretty-prints; other "
                         "extensions pass through) instead of printing it")

    df = sub.add_parser("diff", help="row-level changes between two versions of a table")
    df.add_argument("before")
    df.add_argument("after")
    df.add_argument("--on", required=True, nargs="+", metavar="COL",
                    help="key column(s) identifying a row in both frames")
    df.add_argument("--out", metavar="PATH", default=None,
                    help="write the diff report to PATH (.json pretty-prints; "
                         "other extensions pass through) instead of printing it")

    sm = sub.add_parser("sample", help="random row subset (reproducible with --seed)")
    sm.add_argument("file")
    sm.add_argument("-n", "--n", type=int, required=True, metavar="N",
                    help="how many rows to draw (the whole file when smaller)")
    sm.add_argument("--seed", type=int, default=0,
                    help="RNG seed for reproducibility (same seed + same file = same sample)")
    sm.add_argument("--out", metavar="PATH", default=None,
                    help="write the sampled table to PATH (CSV) instead of printing it")

    hd = sub.add_parser("head-tail", help="first/last N rows of a table")
    hd.add_argument("file")
    hd.add_argument("-n", "--n", type=int, default=5, metavar="N",
                    help="how many rows to show (default 5)")
    hd.add_argument("--tail", action="store_true",
                    help="show the LAST n rows instead of the first")
    hd.add_argument("--out", metavar="PATH", default=None,
                    help="write the slice to PATH (CSV) instead of printing it")

    ct = sub.add_parser("count", help="row count + per-column non-null counts as JSON")
    ct.add_argument("file")
    ct.add_argument("--out", metavar="PATH", default=None,
                    help="write the report to PATH (.json pretty-prints; other "
                         "extensions pass through) instead of printing it")

    tr = sub.add_parser("transpose", help="swap rows and columns")
    tr.add_argument("file")
    tr.add_argument("--out", metavar="PATH", default=None,
                    help="write the transposed table to PATH (CSV) instead of printing it")

    ml = sub.add_parser("melt", help="wide -> long format (stack columns into rows)")
    ml.add_argument("file")
    ml.add_argument("--id-vars", required=True, nargs="+", metavar="COL",
                    help="identifier column(s) kept on every output row")
    ml.add_argument("--value-vars", required=True, nargs="+", metavar="COL",
                    help="column(s) to stack into rows")
    ml.add_argument("--var-name", default="variable",
                    help="name for the column holding the stacked column names (default: variable)")
    ml.add_argument("--value-name", default="value",
                    help="name for the column holding the stacked values (default: value)")
    ml.add_argument("--out", metavar="PATH", default=None,
                    help="write the melted table to PATH (CSV) instead of printing it")

    fp = sub.add_parser("flatten", help="pin a flat schema (dotted names stay dotted)")
    fp.add_argument("file")
    fp.add_argument("--sep", default=".", metavar="SEP",
                    help="the separator marking nested names (default: '.')")
    fp.add_argument("--out", metavar="PATH", default=None,
                    help="write the flattened table to PATH (CSV) instead of printing it")

    up = sub.add_parser("upsert", help="update existing keys, insert new ones")
    up.add_argument("target")
    up.add_argument("updates")
    up.add_argument("--on", required=True, nargs="+", metavar="COL",
                    help="key column(s) identifying a row in both frames")
    up.add_argument("--out", metavar="PATH", default=None,
                    help="write the upserted table to PATH (CSV) instead of printing it")

    pj = sub.add_parser("pivot-json", help="pivot as JSON with explicit row/col headers")
    pj.add_argument("file")
    pj.add_argument("--index", required=True, metavar="COL",
                    help="the row-key column")
    pj.add_argument("--columns", required=True, metavar="COL",
                    help="the column whose distinct values become the JSON 'columns' list")
    pj.add_argument("--values", required=True, metavar="COL",
                    help="the numeric column aggregated into each cell")
    pj.add_argument("--agg", default="mean",
                    choices=["mean", "sum", "count", "min", "max", "first", "last"],
                    help="aggregation for each cell (default: mean)")
    pj.add_argument("--out", metavar="PATH", default=None,
                    help="write the JSON to PATH (.json pretty-prints; other extensions pass through) instead of printing it")

    rt = sub.add_parser("running-total", help="cumulative sum of a column within groups")
    rt.add_argument("file")
    rt.add_argument("--by", required=True, nargs="+", metavar="COL",
                    help="group column(s) defining the running window (composite allowed)")
    rt.add_argument("--value", required=True, metavar="COL",
                    help="the numeric column to accumulate (nulls count as 0 in the chain, stay null in the output)")
    rt.add_argument("--out", metavar="PATH", default=None,
                    help="write the table with the added <value>_running column to PATH (CSV) instead of printing it")

    ga = sub.add_parser("group-apply", help="apply a named function to each group's values")
    ga.add_argument("file")
    ga.add_argument("--by", required=True, nargs="+", metavar="COL",
                    help="group column(s) (composite allowed)")
    ga.add_argument("--value", required=True, metavar="COL",
                    help="the numeric column fed to the function")
    ga.add_argument("--fn", required=True, metavar="NAME",
                    choices=["range", "max-min", "spread", "first", "last", "sum-diff"],
                    help="which function to apply (see README for definitions)")
    ga.add_argument("--out", metavar="PATH", default=None,
                    help="write the table with the added <value>_applied column to PATH (CSV) instead of printing it")

    ll = sub.add_parser("lag-lead", help="shift a column within groups (look back)")
    ll.add_argument("file")
    ll.add_argument("--by", required=True, nargs="+", metavar="COL",
                    help="group column(s) defining the window (composite allowed)")
    ll.add_argument("--value", required=True, metavar="COL",
                    help="the column to shift")
    ll.add_argument("--periods", type=int, default=1, metavar="N",
                    help="how many rows back within the group (default: 1; must be >= 1)")
    ll.add_argument("--out", metavar="PATH", default=None,
                    help="write the table with the added <value>_lagged column to PATH (CSV) instead of printing it")

    gr = sub.add_parser("group-rank", help="rank rows within groups by a value")
    gr.add_argument("file")
    gr.add_argument("--by", required=True, nargs="+", metavar="COL",
                    help="group column(s) defining the ranking window (composite allowed)")
    gr.add_argument("--value", required=True, metavar="COL",
                    help="the numeric column ranked within each group")
    gr.add_argument("--descending", action="store_true",
                    help="rank low-to-high instead of high-to-low (1 = smallest in group)")
    gr.add_argument("--out", metavar="PATH", default=None,
                    help="write the table with the added <value>_rank column to PATH (CSV) instead of printing it")

    cp = sub.add_parser("cumprod", help="cumulative product within groups")
    cp.add_argument("file")
    cp.add_argument("--by", required=True, nargs="+", metavar="COL",
                    help="group column(s) defining the window (composite allowed)")
    cp.add_argument("--value", required=True, metavar="COL",
                    help="the numeric column to multiply cumulatively (nulls count as 1 in the chain, stay null in the output)")
    cp.add_argument("--out", metavar="PATH", default=None,
                    help="write the table with the added <value>_cumprod column to PATH (CSV) instead of printing it")

    gf = sub.add_parser("group-filter", help="keep/drop whole groups by an aggregate")
    gf.add_argument("file")
    gf.add_argument("--by", required=True, nargs="+", metavar="COL",
                    help="group column(s) (composite allowed)")
    gf.add_argument("--value", required=True, metavar="COL",
                    help="the numeric column aggregated per group")
    gf.add_argument("--agg", required=True,
                    choices=["mean", "sum", "count", "min", "max", "first", "last"],
                    help="which aggregate decides a group's fate")
    gf.add_argument("--threshold", required=True, type=float, metavar="N",
                    help="the threshold the aggregate is compared against (keep: agg >= N)")
    gf.add_argument("--drop", action="store_true",
                    help="invert: drop groups whose aggregate >= threshold instead of keeping them")
    gf.add_argument("--out", metavar="PATH", default=None,
                    help="write the filtered table to PATH (CSV) instead of printing it")

    qt = sub.add_parser("quantiles", help="per-numeric-column percentiles as JSON")
    qt.add_argument("file")
    qt.add_argument("--qs", nargs="+", type=float, default=[0.25, 0.5, 0.75], metavar="Q",
                    help="quantiles to report, each in [0, 1] (default: 0.25 0.5 0.75)")
    qt.add_argument("--out", metavar="PATH", default=None,
                    help="write the JSON to PATH (.json pretty-prints; other extensions pass through) instead of printing it")

    tn = sub.add_parser("group-topn", help="keep the top-N rows per group by a value")
    tn.add_argument("file")
    tn.add_argument("--by", required=True, nargs="+", metavar="COL",
                    help="group column(s) (composite allowed)")
    tn.add_argument("--value", required=True, metavar="COL",
                    help="the numeric column ranked within each group")
    tn.add_argument("-n", type=int, default=1, metavar="N",
                    help="how many rows per group to keep (default: 1; must be >= 1)")
    tn.add_argument("--out", metavar="PATH", default=None,
                    help="write the ranked table to PATH (CSV) instead of printing it")

    pl = sub.add_parser("pivot-long", help="wide -> long reshape with explicit names")
    pl.add_argument("file")
    pl.add_argument("--index", required=True, metavar="COL",
                    help="the row-key column to keep on every long row")
    pl.add_argument("--columns", required=True, metavar="COL",
                    help="the header column whose values become the 'variable' names")
    pl.add_argument("--values", required=True, metavar="COL",
                    help="prefix of the wide value columns to stack into 'value' rows")
    pl.add_argument("--out", metavar="PATH", default=None,
                    help="write the long table to PATH (CSV) instead of printing it")

    pv = sub.add_parser("pivot", help="wide-format summary: index x columns -> aggregated values")
    pv.add_argument("file")
    pv.add_argument("--index", required=True, metavar="COL",
                    help="the row-key column")
    pv.add_argument("--columns", required=True, metavar="COL",
                    help="the column whose distinct values become the new headers")
    pv.add_argument("--values", required=True, metavar="COL",
                    help="the numeric column aggregated into each cell")
    pv.add_argument("--agg", default="mean",
                    choices=["mean", "sum", "count", "min", "max", "first", "last"],
                    help="aggregation per cell (default: mean)")
    pv.add_argument("--out", metavar="PATH", default=None,
                    help="write the pivoted table to PATH (CSV) instead of printing it")

    so = sub.add_parser("sort", help="order rows by one or more columns")
    so.add_argument("file")
    so.add_argument("--by", required=True, nargs="+", metavar="COL",
                    help="column(s) to order by (later keys break ties between equal earlier ones)")
    so.add_argument("--desc", nargs="+", default=[], metavar="COL",
                    help="sort these key columns descending instead of ascending")
    so.add_argument("--out", metavar="PATH", default=None,
                    help="write the sorted table to PATH (CSV) instead of printing it")

    mj = sub.add_parser("merge", help="combine two CSVs on a key column (SQL-style join)")
    mj.add_argument("left")
    mj.add_argument("right")
    mj.add_argument("--on", required=True, nargs="+", metavar="COL",
                    help="key column(s) shared by both frames (repeat for composite keys)")
    mj.add_argument("--how", default="inner", choices=["inner", "left", "right", "outer"],
                    help="join type (default: inner — keep only matched keys)")
    mj.add_argument("--suffixes", nargs=2, default=["_x", "_y"], metavar=("S1", "S2"),
                    help="suffixes for overlapping non-key columns (default: _x _y)")
    mj.add_argument("--out", metavar="PATH", default=None,
                    help="write the merged table to PATH (CSV) instead of printing it")

    ac = sub.add_parser("concat", help="stack CSVs row-wise (UNION ALL shape)")
    ac.add_argument("files", nargs="+", metavar="FILE",
                    help="two or more CSV paths to stack (columns matched by name)")
    ac.add_argument("--ignore-missing", action="store_true",
                    help="drop columns missing from any input instead of filling NaN")
    ac.add_argument("--out", metavar="PATH", default=None,
                    help="write the stacked table to PATH (CSV) instead of printing it")

    ds = sub.add_parser("describe", help="per-numeric-column count/mean/std/min/quartiles/max as JSON")
    ds.add_argument("file")
    ds.add_argument("--columns", nargs="+", metavar="COL",
                    help="restrict the report to these columns (default: all numeric columns)")
    ds.add_argument("--out", metavar="PATH", default=None,
                    help="write the report to PATH (.json pretty-prints; other extensions pass through) "
                         "instead of printing it")

    # filter takes a positional VALUE after optionals; argparse misroutes bare
    # tokens that follow --op in some argv orders, so parse with known-args and
    # treat any leftover as the value.
    if argv is not None and argv[:1] == ["filter"]:
        args, rest = fl.parse_known_args(argv[1:])
        if rest and args.value is None:
            args.value = rest[0]
        args.cmd = "filter"
    else:
        args = p.parse_args(argv)
    if args.cmd == "summary":
        df = load(args.file)
        if args.sample is not None:
            df = sample(df, args.sample)
        df = drop_null_rows(df, args.max_null_frac)
        if args.drop_const:
            df, _ = drop_const_columns(df)
        _emit(_json_payload(summary(df)), args.out)
    elif args.cmd == "profile":
        df = load(args.file)
        if args.coerce:
            df = coerce_numbers(df)
        if args.drop_const:
            df, _ = drop_const_columns(df)
        _emit(_json_payload(profile(df)), args.out)
    elif args.cmd == "flag-nulls":
        df = load(args.file)
        print(json.dumps(flag_sparse_columns(df, args.null_frac), indent=2))
    elif args.cmd == "dedupe":
        df = load(args.file)
        out = dedupe(df, args.subset or None)
        if args.count:
            # the removal count is the headline number; it always goes to
            # stdout so callers can capture it even when the table is filed
            print(len(df) - len(out))
        if args.out:
            _emit(out.to_csv(index=False), args.out)
        elif not args.count:
            out.to_csv(sys.stdout, index=False)
    elif args.cmd == "spread":
        df = load(args.file)
        _emit(_json_payload(spread(df, args.columns)), args.out)
    elif args.cmd == "describe":
        df = load(args.file)
        _emit(_json_payload(describe(df, args.columns)), args.out)
    elif args.cmd == "outlier":
        df = load(args.file)
        _emit(_json_payload(outlier(df, args.columns, args.k)), args.out)
    elif args.cmd == "correlate":
        df = load(args.file)
        _emit(_json_payload(correlate(df, args.columns)), args.out)
    elif args.cmd == "categories":
        df = load(args.file)
        _emit(_json_payload(categories(df, args.column, args.max)), args.out)
    elif args.cmd == "top":
        df = load(args.file)
        _emit(_json_payload(top(df, args.column, args.n)), args.out)
    elif args.cmd == "hist":
        df = load(args.file)
        if args.json:
            _emit(_json_payload(hist(df, args.columns, args.bins)), args.out)
        else:
            _emit(render_hist(df, args.columns, args.bins, args.width), args.out)
    elif args.cmd == "filter":
        df = load(args.file)
        if args.value is None:
            print("error: filter needs a VALUE to compare against", file=sys.stderr)
            sys.exit(3)
        try:
            out = filter_rows(df, args.column, args.op, args.value)
        except KeyError as exc:
            print(f"error: {exc.args[0]}", file=sys.stderr)
            sys.exit(1)
        _emit(out.to_csv(index=False), args.out)
    elif args.cmd == "flatten":
        df = load(args.file)
        _emit(flatten_columns(df, sep=args.sep).to_csv(index=False), args.out)
    elif args.cmd == "group-topn":
        df = load(args.file)
        try:
            out = group_topn(df, args.by, args.value, n=args.n)
        except KeyError as exc:
            print(f"error: {exc.args[0]}", file=sys.stderr)
            sys.exit(1)
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            sys.exit(2)
        _emit(out.to_csv(index=False), args.out)
    elif args.cmd == "pivot-long":
        df = load(args.file)
        try:
            out = pivot_long(df, args.index, args.columns, args.values)
        except KeyError as exc:
            print(f"error: {exc.args[0]}", file=sys.stderr)
            sys.exit(1)
        _emit(out.to_csv(index=False), args.out)
    elif args.cmd == "group-filter":
        df = load(args.file)
        try:
            out = group_filter(df, args.by, args.value, args.agg, args.threshold,
                               keep=not args.drop)
        except KeyError as exc:
            print(f"error: {exc.args[0]}", file=sys.stderr)
            sys.exit(1)
        _emit(out.to_csv(index=False), args.out)
    elif args.cmd == "quantiles":
        df = load(args.file)
        try:
            payload = quantiles(df, qs=args.qs)
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            sys.exit(2)
        _emit(_json_payload(payload), args.out)
    elif args.cmd == "group-rank":
        df = load(args.file)
        try:
            out = group_rank(df, args.by, args.value, descending=args.descending)
        except KeyError as exc:
            print(f"error: {exc.args[0]}", file=sys.stderr)
            sys.exit(1)
        _emit(out.to_csv(index=False), args.out)
    elif args.cmd == "cumprod":
        df = load(args.file)
        try:
            out = cumprod(df, args.by, args.value)
        except KeyError as exc:
            print(f"error: {exc.args[0]}", file=sys.stderr)
            sys.exit(1)
        _emit(out.to_csv(index=False), args.out)
    elif args.cmd == "group-apply":
        df = load(args.file)
        try:
            out = group_apply(df, args.by, args.value, _GROUP_APPLY_FNS[args.fn])
        except KeyError as exc:
            print(f"error: {exc.args[0]}", file=sys.stderr)
            sys.exit(1)
        _emit(out.to_csv(index=False), args.out)
    elif args.cmd == "lag-lead":
        df = load(args.file)
        try:
            out = lag_lead(df, args.by, args.value, periods=args.periods)
        except KeyError as exc:
            print(f"error: {exc.args[0]}", file=sys.stderr)
            sys.exit(1)
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            sys.exit(2)
        _emit(out.to_csv(index=False), args.out)
    elif args.cmd == "pivot-json":
        df = load(args.file)
        try:
            payload = pivot_json(df, args.index, args.columns, args.values, agg=args.agg)
        except KeyError as exc:
            print(f"error: {exc.args[0]}", file=sys.stderr)
            sys.exit(1)
        _emit(_json_payload(payload), args.out)
    elif args.cmd == "running-total":
        df = load(args.file)
        try:
            out = running_total(df, args.by, args.value)
        except KeyError as exc:
            print(f"error: {exc.args[0]}", file=sys.stderr)
            sys.exit(1)
        _emit(out.to_csv(index=False), args.out)
    elif args.cmd == "upsert":
        target = load(args.target)
        updates = load(args.updates)
        try:
            out = upsert(target, updates, args.on)
        except KeyError as exc:
            print(f"error: {exc.args[0]}", file=sys.stderr)
            sys.exit(1)
        _emit(out.to_csv(index=False), args.out)
    elif args.cmd == "transpose":
        df = load(args.file)
        _emit(transpose(df).to_csv(index=False), args.out)
    elif args.cmd == "melt":
        df = load(args.file)
        try:
            out = melt(df, args.id_vars, args.value_vars,
                       var_name=args.var_name, value_name=args.value_name)
        except KeyError as exc:
            print(f"error: {exc.args[0]}", file=sys.stderr)
            sys.exit(1)
        _emit(out.to_csv(index=False), args.out)
    elif args.cmd == "count":
        df = load(args.file)
        _emit(_json_payload(count_rows(df)), args.out)
    elif args.cmd == "head-tail":
        df = load(args.file)
        out = head_tail(df, args.n, tail=args.tail)
        _emit(out.to_csv(index=False), args.out)
    elif args.cmd == "sample":
        df = load(args.file)
        out = sample_rows(df, args.n, seed=args.seed)
        _emit(out.to_csv(index=False), args.out)
    elif args.cmd == "diff":
        before = load(args.before)
        after = load(args.after)
        try:
            report = diff_frames(before, after, args.on)
        except KeyError as exc:
            print(f"error: {exc.args[0]}", file=sys.stderr)
            sys.exit(1)
        _emit(_json_payload(report), args.out)
    elif args.cmd == "export-json":
        df = load(args.file)
        _emit(_json_payload(to_records(df)), args.out)
    elif args.cmd == "validate":
        df = load(args.file)
        try:
            spec = json.loads(args.spec)
        except json.JSONDecodeError as exc:
            print(f"error: --spec is not valid JSON: {exc}", file=sys.stderr)
            sys.exit(2)
        if not isinstance(spec, dict):
            print("error: --spec must be a JSON object mapping column -> rules",
                  file=sys.stderr)
            sys.exit(2)
        reports = validate_schema(df, spec)
        _emit(_json_payload(reports), args.out)
    elif args.cmd == "fill-nulls":
        df = load(args.file)
        if args.strategy == "value" and args.value is None:
            print("error: --strategy value needs a --value literal", file=sys.stderr)
            sys.exit(3)
        out = fill_nulls(df, strategy=args.strategy, value=args.value,
                         columns=args.columns)
        _emit(out.to_csv(index=False), args.out)
    elif args.cmd == "rename":
        df = load(args.file)
        try:
            out = rename_columns(df, args.rename)
        except KeyError as exc:
            print(f"error: {exc.args[0]}", file=sys.stderr)
            sys.exit(1)
        except ValueError as exc:
            print(f"error: {exc.args[0]}", file=sys.stderr)
            sys.exit(1)
        _emit(out.to_csv(index=False), args.out)
    elif args.cmd == "groupby":
        df = load(args.file)
        try:
            out = group_summary(df, args.by, args.values, agg=args.agg)
        except KeyError as exc:
            print(f"error: {exc.args[0]}", file=sys.stderr)
            sys.exit(1)
        _emit(_json_payload(out), args.out)
    elif args.cmd == "pivot":
        df = load(args.file)
        try:
            out = pivot(df, args.index, args.columns, args.values, agg=args.agg)
        except KeyError as exc:
            print(f"error: {exc.args[0]}", file=sys.stderr)
            sys.exit(1)
        _emit(out.to_csv(), args.out)
    elif args.cmd == "sort":
        df = load(args.file)
        orders = [col not in args.desc for col in args.by]
        try:
            out = sort_rows(df, args.by, ascending=orders)
        except KeyError as exc:
            print(f"error: {exc.args[0]}", file=sys.stderr)
            sys.exit(1)
        _emit(out.to_csv(index=False), args.out)
    elif args.cmd == "concat":
        frames = [load(f) for f in args.files]
        out = concat_frames(frames, ignore_missing=args.ignore_missing)
        _emit(out.to_csv(index=False), args.out)
    elif args.cmd == "merge":
        left = load(args.left)
        right = load(args.right)
        try:
            out = merge_frames(left, right, args.on, how=args.how,
                               suffixes=tuple(args.suffixes))
        except KeyError as exc:
            print(f"error: {exc.args[0]}", file=sys.stderr)
            sys.exit(1)
        _emit(out.to_csv(index=False), args.out)
    else:
        p.print_help()


if __name__ == "__main__":
    main()
