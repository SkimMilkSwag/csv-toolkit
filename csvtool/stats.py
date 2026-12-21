"""Quick descriptive stats for a DataFrame."""
import math
import re

import pandas as pd


def summary(df: pd.DataFrame) -> dict:
    """Return a compact per-column summary (count, nulls, mean/min/max for numeric).

    Every column gets ``nulls`` and its pandas ``dtype``; numeric columns
    additionally get rounded ``mean``/``min``/``max`` (``None`` for an empty
    frame). Output is JSON-serialisable — the CLI prints it with
    ``json.dumps(..., indent=2)``.
    """
    out = {}
    for col in df.columns:
        s = df[col]
        entry = {"nulls": int(s.isnull().sum()), "dtype": str(s.dtype)}
        if pd.api.types.is_numeric_dtype(s):
            entry["mean"] = round(float(s.mean()), 4) if len(s) else None
            entry["min"] = float(s.min()) if len(s) else None
            entry["max"] = float(s.max()) if len(s) else None
        out[col] = entry
    return out


def top_categories(df: pd.DataFrame, col: str, n: int = 5) -> list:
    """Return the top-n most frequent categories in a column as (value, count).

    Ties are broken by pandas' ``value_counts`` ordering (first-seen among
    equal counts). Useful for a quick look at a categorical column without
    pulling up a notebook.
    """
    return df[col].value_counts().head(n).reset_index().values.tolist()


def top(df: pd.DataFrame, col: str, n: int = 5) -> list:
    """Top-n most frequent non-null values of ``col`` as ``{"value", "count"}`` dicts.

    Same ranking as :func:`top_categories` (pandas ``value_counts`` ordering,
    first-seen among equal counts), but nulls are dropped explicitly and the
    output is JSON-serialisable — numpy scalars are converted to their Python
    equivalents, so the CLI can pretty-print it directly. ``n`` caps the
    list; a column with fewer distinct non-null values than that simply
    reports them all, and an all-null (or empty) column reports nothing.
    """
    vc = df[col].dropna().value_counts().head(n)
    out = []
    for value, count in vc.items():
        v = value.item() if hasattr(value, "item") else value
        out.append({"value": v, "count": int(count)})
    return out


def _is_iso8601(value: str) -> bool:
    """Return True when ``value`` parses as an ISO 8601 date or datetime.

    Accepts the common profiles: ``YYYY-MM-DD``, optional time with 'T' or a
    space separator, an optional fractional second, and a trailing zone
    (``Z`` or ``+HH:MM``/``-HH:MM``). Full validation is done with a regex so
    we don't pay for datetime parsing on every value of a large column.
    """
    return bool(
        re.fullmatch(
            r"\d{4}-\d{2}-\d{2}"                      # date
            r"(?:[T ]\d{2}:\d{2}:\d{2}"                # time, T or space separator
            r"(?:\.\d+)?"                              # optional fractional seconds
            r"(?:Z|[+-]\d{2}:?\d{2})?)?",              # optional zone
            value.strip(),
        )
    )


def infer_type(s: pd.Series) -> str:
    """Best-effort type label for a column: int, float, bool, date, or string.

    Native dtypes are used directly; object columns are sniffed (first 20
    non-null values) for numeric, boolean, or ISO 8601 date content. All-
    numeric columns with missing values arrive as float dtype — reported as
    int if every present value is whole, since that's usually the intended
    type.
    """
    if s.dtype == bool:
        return "bool"
    if pd.api.types.is_integer_dtype(s):
        return "int"
    if pd.api.types.is_float_dtype(s):
        v = s.dropna()
        return "int" if len(v) and (v % 1).abs().max() == 0 else "float"
    # object columns: sniff a sample of the values for numeric/bool/date content
    vals = s.dropna().astype(str).head(20)
    if len(vals):
        numeric = vals.str.replace(r"[\$,]", "", regex=True).str.strip()
        parsed = pd.to_numeric(numeric, errors="coerce")
        if parsed.notna().mean() >= 0.9:
            return "float" if (parsed.dropna() % 1).abs().max() > 0 else "int"
        lowered = vals.str.lower()
        if lowered.isin(["true", "false"]).mean() >= 0.9:
            return "bool"
        if vals.map(_is_iso8601).mean() >= 0.9:
            return "date"
    return "string"


def profile(df: pd.DataFrame) -> dict:
    """Per-column profile: inferred type, null count/rate, and cardinality."""
    n = len(df)
    out = {}
    for col in df.columns:
        s = df[col]
        nulls = int(s.isnull().sum())
        out[col] = {
            "type": infer_type(s),
            "nulls": nulls,
            "null_rate": round(nulls / n, 4) if n else None,
            "cardinality": int(s.nunique(dropna=True)),
        }
    return out


def drop_const_columns(df: pd.DataFrame) -> tuple[pd.DataFrame, list]:
    """Return ``(df minus constant columns, dropped column names)``.

    A constant column is one with zero variance: at most one distinct value
    counting non-null entries (``nunique(dropna=True) <= 1``). An all-null
    column counts too — it carries no signal either — and an empty frame
    drops every column, so callers should check ``len(df)`` first if that
    would surprise them. Column order of the kept frame is unchanged and the
    input is not mutated (``drop`` returns a copy).
    """
    const = [col for col in df.columns if df[col].nunique(dropna=True) <= 1]
    return df.drop(columns=const), list(const)


def spread(df: pd.DataFrame, columns: list | None = None) -> dict:
    """Per-numeric-column spread report: min, median, max, q25 and q75.

    Only numeric columns appear (pass ``columns`` to restrict which ones are
    reported). Quartiles are linear-interpolated via ``Series.quantile``; an
    empty frame reports ``None`` for every stat so the JSON stays stable.
    Output is JSON-serialisable, in the shape of :func:`summary`.
    """
    if columns is None:
        columns = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    out = {}
    for col in columns:
        s = df[col]
        if not pd.api.types.is_numeric_dtype(s):
            continue
        entry = {
            "min": float(s.min()) if len(s) else None,
            "q25": float(s.quantile(0.25)) if len(s) else None,
            "median": float(s.median()) if len(s) else None,
            "q75": float(s.quantile(0.75)) if len(s) else None,
            "max": float(s.max()) if len(s) else None,
        }
        out[col] = entry
    return out


def describe(df: pd.DataFrame, columns: list | None = None) -> dict:
    """Per-numeric-column descriptive stats: count/mean/std/min/quartiles/max.

    The one-stop summary a recruiter or data engineer reaches for first:
    ``count`` (non-null values), ``mean``, ``std`` (sample standard
    deviation, ddof=1 — undefined for fewer than two values, reported as
    ``None``),
    ``min``, ``q25``, ``median``, ``q75`` and ``max``. Only numeric columns
    appear — pass ``columns`` to restrict which ones are reported, matching
    :func:`spread` and :func:`outlier`. Nulls are skipped by every stat.
    An all-null column reports ``count: 0`` with ``None`` for the rest; an
    empty frame likewise reports zeros/nones rather than raising. Output is
    JSON-serialisable (numpy scalars converted to Python floats/ints).
    """
    if columns is None:
        columns = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    else:
        # restrict to named numeric columns; unknown names are skipped
        # silently (same contract as spread/outlier/correlate)
        columns = [c for c in columns if c in df.columns and pd.api.types.is_numeric_dtype(df[c])]
    out = {}
    for col in columns:
        s = df[col]
        if not pd.api.types.is_numeric_dtype(s):
            continue
        v = s.dropna()
        n = len(v)
        entry = {
            "count": n,
            "mean": round(float(v.mean()), 4) if n else None,
            "std": round(float(v.std()), 4) if n > 1 else None,
            "min": float(v.min()) if n else None,
            "q25": float(v.quantile(0.25)) if n else None,
            "median": float(v.median()) if n else None,
            "q75": float(v.quantile(0.75)) if n else None,
            "max": float(v.max()) if n else None,
        }
        out[col] = entry
    return out


def outlier(df: pd.DataFrame, columns: list | None = None, k: float = 1.5) -> dict:
    """Per-numeric-column Tukey outlier report: IQR fences and flagged counts.

    Fences are ``q1 - k * iqr`` / ``q3 + k * iqr`` (Tukey's rule with
    ``k=1.5`` by default); a value outside the fences counts as flagged.
    Only numeric columns appear — pass ``columns`` to restrict which ones
    are reported, matching :func:`spread`. Nulls are skipped when computing
    fences and flags alike, so they inflate neither count nor rate (the
    rate is over non-null values). An empty frame reports ``None`` for the
    fences and zeros for the counts. Output is JSON-serialisable.
    """
    if columns is None:
        columns = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    out = {}
    for col in columns:
        s = df[col]
        if not pd.api.types.is_numeric_dtype(s):
            continue
        v = s.dropna()
        if len(v):
            q1 = float(v.quantile(0.25))
            q3 = float(v.quantile(0.75))
            iqr = q3 - q1
            lower, upper = q1 - k * iqr, q3 + k * iqr
            flagged = int(((v < lower) | (v > upper)).sum())
        else:
            lower, upper, flagged = None, None, 0
        out[col] = {
            "lower_fence": round(lower, 4) if lower is not None else None,
            "upper_fence": round(upper, 4) if upper is not None else None,
            "flagged": flagged,
            "flag_rate": round(flagged / len(v), 4) if len(v) else 0.0,
        }
    return out


def correlate(df: pd.DataFrame, columns: list | None = None) -> dict:
    """Pairwise Pearson correlations for the numeric columns of ``df``.

    Returns a symmetric matrix as nested dicts — ``{a: {b: r}}`` for every
    ordered pair of distinct columns — rounded to 4 decimals so the JSON is
    stable. Pairs are compared in column order with each column once, so the
    upper triangle drives the values; the lower triangle mirrors it and each
    column's own diagonal entry is ``1.0``. Nulls are handled pairwise (each
    pair uses the rows where both columns have a value), so a sparse column
    doesn't drag its correlations to null. A constant or all-null column has
    an undefined correlation and reports ``None`` in its row.

    Only numeric columns appear: by default that is every column pandas sees
    as numeric (booleans included, since they carry a 0/1 signal); pass
    ``columns`` to restrict the matrix to named columns, matching the
    ``--columns`` behaviour of :func:`spread` and :func:`outlier`. Non-numeric
    names in that list are silently skipped.
    """
    if columns is None:
        columns = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    else:
        columns = [c for c in columns if c in df.columns and pd.api.types.is_numeric_dtype(df[c])]

    # constant (or all-null) columns have an undefined correlation: pearson
    # divides by zero and reports NaN, so mark them up front
    const = {col for col in columns if df[col].dropna().nunique(dropna=True) <= 1}

    out = {col: {other: (1.0 if other == col else None) for other in columns} for col in columns}
    for i, a in enumerate(columns):
        for b in columns[i + 1 :]:
            if a in const or b in const:
                r = None
            else:
                v = df[[a, b]].dropna()
                r = float(v[a].corr(v[b])) if len(v) > 1 else float("nan")
                if r is not None and not math.isnan(r):
                    r = round(r, 4)
                else:
                    r = None
            out[a][b] = r
            out[b][a] = r
    return out


def categories(df: pd.DataFrame, col: str, max_values: int | None = None) -> list:
    """Sorted unique non-null values of a column.

    Values are sorted by (type name, value) so mixed-type columns order
    deterministically instead of raising on cross-type comparison; numpy
    scalars are converted to their Python equivalents for stable JSON output.
    ``max_values`` caps the list; when it does, a trailing ``"…"`` marker
    makes the truncation visible in JSON output.
    """
    vals = df[col].dropna().unique()
    vals = sorted(vals, key=lambda v: (str(type(v)), str(v)))
    if max_values is not None and len(vals) > max_values:
        vals = list(vals[:max_values]) + ["…"]
    return [v.item() if hasattr(v, "item") else v for v in vals]


def flag_sparse_columns(df: pd.DataFrame, null_frac_threshold: float = 0.5) -> list:
    """Flag columns whose null rate exceeds ``null_frac_threshold``.

    Returns a list of dicts (sorted by null rate, highest first) with the
    column name, its null count/rate, and a suggested action: ``drop`` when
    more than half the rows are null (the column carries little signal),
    otherwise ``impute`` — worth filling rather than dropping.
    """
    n = len(df)
    flags = []
    for col in df.columns:
        s = df[col]
        nulls = int(s.isnull().sum())
        rate = nulls / n if n else 0.0
        if rate > null_frac_threshold:
            action = "drop" if rate > 0.5 else "impute"
            flags.append(
                {
                    "column": col,
                    "nulls": nulls,
                    "null_rate": round(rate, 4),
                    "suggestion": action,
                }
            )
    flags.sort(key=lambda f: f["null_rate"], reverse=True)
    return flags


def _numeric_columns(df: pd.DataFrame, columns: list | None) -> list:
    """Resolve ``columns`` (or the numeric default) to reportable column names.

    By default only numeric-dtype columns are reported, matching
    :func:`spread`. When columns are named explicitly, an all-null column
    is still included — it has no bars to draw, but a caller that asked for
    it by name gets the ``all null`` note rather than silence. Named
    non-numeric columns with values (or unknown names) are skipped.
    """
    if columns is None:
        return [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    out = []
    for c in columns:
        if c not in df.columns:
            continue
        if pd.api.types.is_numeric_dtype(df[c]) or len(df[c].dropna()) == 0:
            out.append(c)
    return out


def _histogram_bins(s: pd.Series, bins: int) -> tuple[float, float, list]:
    """Return ``(min, width, edges)`` for fixed-width ``bins`` covering ``s``.

    Edges run from the column's minimum in steps of a single fixed width;
    the last edge is the maximum exactly, so every non-null value falls in
    some bin and the final bin absorbs any rounding residue when
    ``(max - min) / bins`` isn't exact. A constant column (min == max) is
    special-cased by the caller before this runs.
    """
    lo, hi = float(s.min()), float(s.max())
    width = (hi - lo) / bins
    return lo, width, [lo + i * width for i in range(bins)] + [hi]


def _histogram_counts(values: list, edges: list) -> list:
    """Count values into half-open ``[edge_i, edge_{i+1})`` bins.

    Values land by index arithmetic (offset from the first edge divided by
    the width), clamped to the last bin — which is treated as closed so the
    maximum value isn't dropped by floating-point residue at the final edge.
    """
    n = len(edges) - 1
    counts = [0] * n
    for x in values:
        idx = min(int((x - edges[0]) / (edges[1] - edges[0])), n - 1)
        counts[idx] += 1
    return counts


def _fmt_edge(edge: float) -> str:
    """Render a bin edge with just enough precision to stay stable.

    Edges are formatted to four decimals (the same rounding the rest of the
    toolkit uses for floats), which keeps a column's edges aligned even when
    the raw width has a long binary expansion — 0.1-ish widths included.
    """
    text = f"{edge:.4f}".rstrip("0").rstrip(".")
    return text if text else "0"


def _bin_rows(edges: list, counts: list, scale: float) -> list:
    """One text row per bin: fixed-width range label, count, and a ``#`` bar.

    The label is the half-open bin range (the last bin is closed so the
    maximum value visibly belongs to it), left-aligned in a fixed column so
    every row lines up regardless of how wide the numbers are. The bar has
    one ``#`` per ``scale`` observations, rounded; empty bins print an empty
    bar after the ``|``. A zero-width (constant) bin prints a single value
    instead of a range.
    """
    n = len(counts)
    lines = []
    for i, count in enumerate(counts):
        lo, hi = edges[i], edges[i + 1]
        if lo == hi:
            rng = f"[{_fmt_edge(lo)}]"
        else:
            bracket = "]" if i == n - 1 else ")"
            rng = f"[{_fmt_edge(lo)} .. {_fmt_edge(hi)}{bracket}"
        bar = "#" * int(round(count / scale)) if scale else ""
        lines.append(f"{rng:<26} {count:>6} | {bar}")
    return lines


def hist(
    df: pd.DataFrame,
    columns: list | None = None,
    bins: int = 10,
) -> dict:
    """Per-numeric-column fixed-width-bin histogram summary.

    For each numeric column (pass ``columns`` to restrict which ones are
    reported, matching :func:`spread` and :func:`outlier`) this returns the
    bin edges plus per-bin counts as a JSON-serialisable dict — one entry per
    column with ``min``, ``max``, ``width``, ``edges``, and ``counts``.
    Bins are half-open except the last, which is closed so the maximum value
    always lands somewhere. Nulls are skipped; an all-null column reports
    ``None`` stats and empty edge/count lists instead of dividing by zero.
    A constant column (all non-null values equal) reports a single bin
    spanning exactly that value, with every observation in it. The CLI
    renders these counts as ASCII bars with :func:`render_hist`.
    """
    if bins < 1:
        raise ValueError("bins must be >= 1")
    columns = _numeric_columns(df, columns)

    out = {}
    for col in columns:
        s = df[col].dropna()
        if not len(s):
            out[col] = {"min": None, "max": None, "width": None, "edges": [], "counts": []}
            continue
        if float(s.min()) == float(s.max()):
            v = round(float(s.min()), 4)
            out[col] = {
                "min": v,
                "max": v,
                "width": 0.0,
                "edges": [v, v],
                "counts": [len(s)],
            }
            continue
        lo, width, edges = _histogram_bins(s, bins)
        out[col] = {
            "min": round(lo, 4),
            "max": round(float(s.max()), 4),
            "width": round(width, 4),
            "edges": [round(e, 4) for e in edges],
            "counts": _histogram_counts([float(x) for x in s.tolist()], edges),
        }
    return out


def render_hist(
    df: pd.DataFrame,
    columns: list | None = None,
    bins: int = 10,
    width: int = 40,
) -> str:
    """Render :func:`hist` as an ASCII histogram (fixed-width text output).

    One section per numeric column: a header line with the column name and
    its min/max, then one row per bin (range, count, and a ``#`` bar scaled
    so the busiest bin fills ``width`` columns). A constant or all-null
    column gets a short note instead of bars. The output is plain text —
    the CLI prints it as-is, no JSON round-trip.
    """
    summary = hist(df, columns, bins)
    lines = []
    for col in _numeric_columns(df, columns):
        if col not in summary:
            continue
        info = summary[col]
        if not info["counts"]:
            lines.append(f"{col}: (all null)")
            lines.append("")
            continue
        max_count = max(info["counts"])
        scale = max_count / width if width and max_count else 0
        lines.append(f"{col}  [{info['min']} .. {info['max']}]")
        lines.extend(_bin_rows([float(e) for e in info["edges"]], info["counts"], scale))
        lines.append("")
    return "\n".join(lines).rstrip("\n") + "\n"


def pivot(df: pd.DataFrame, index: str, columns: str, values: str,
          agg: str = "mean") -> pd.DataFrame:
    """Reshape long-format rows into a wide summary table.

    ``index`` is the row key, ``columns`` the column whose distinct values
    become the new column headers, ``values`` the numeric column to aggregate
    into each cell. ``agg`` is one of pandas' aggregation names — ``mean``
    (default), ``sum``, ``count``, ``min``, ``max``, ``first``, ``last``.

    Cells with no matching row stay NaN (the pivot keeps the full cross of
    index x column values, like SQL's FULL OUTER JOIN on the two keys). An
    unknown column raises ``KeyError``; an unknown ``agg`` raises
    ``ValueError``. The result's columns are sorted for a stable schema and
    its index is named after ``index``.
    """
    for col in (index, columns, values):
        if col not in df.columns:
            raise KeyError(f"unknown column {col!r}")
    valid = {"mean", "sum", "count", "min", "max", "first", "last"}
    if agg not in valid:
        raise ValueError(f"unknown agg {agg!r} (expected one of {', '.join(sorted(valid))})")
    out = df.pivot_table(index=index, columns=columns, values=values, aggfunc=agg)
    # pivot_table sorts both axes by default; pin it explicitly so the schema
    # is stable regardless of pandas version behaviour.
    out = out.sort_index()
    out.columns = sorted(out.columns, key=str)
    out.index.name = index
    return out


def group_summary(df: pd.DataFrame, by, values=None, agg: str = "mean") -> dict:
    """Per-group aggregates as a JSON-friendly dict.

    ``by`` names the grouping column(s) (string or list); ``values`` names
    the numeric column(s) to aggregate (default: every numeric column).
    ``agg`` is one of pandas' aggregation names — ``mean`` (default),
    ``sum``, ``count``, ``min``, ``max``, ``first``, ``last``.

    The result maps each group key (a string for one grouping column, a
    tuple-joined string for composite keys) to ``{column: value}`` — the same
    shape :func:`summary` produces per column, so the CLI can pretty-print it
    directly. Groups with no rows for an aggregated column are omitted from
    that group's entry rather than reported as NaN (JSON has no NaN).

    An unknown grouping or values column raises ``KeyError``; an unknown
    ``agg`` raises ``ValueError``.
    """
    keys = [by] if isinstance(by, str) else list(by)
    for col in keys:
        if col not in df.columns:
            raise KeyError(f"unknown grouping column {col!r}")
    valid = {"mean", "sum", "count", "min", "max", "first", "last"}
    if agg not in valid:
        raise ValueError(f"unknown agg {agg!r} (expected one of {', '.join(sorted(valid))})")
    if values is None:
        values = [c for c in df.columns
                  if pd.api.types.is_numeric_dtype(df[c]) and c not in keys]
    else:
        values = [values] if isinstance(values, str) else list(values)
        for col in values:
            if col not in df.columns:
                raise KeyError(f"unknown values column {col!r}")
    grouped = df.groupby(keys, sort=True)
    out = {}
    for key, sub in grouped:
        label = key if isinstance(key, str) else "|".join(str(k) for k in key)
        entry = {}
        for col in values:
            # first/last are positional on a plain Series (NDFrame.first only
            # supports DatetimeIndex), so take them by position instead.
            if agg == "first":
                val = sub[col].iloc[0]
            elif agg == "last":
                val = sub[col].iloc[-1]
            else:
                val = getattr(sub[col], agg)()
            v = val.item() if hasattr(val, "item") else val
            if v is not None and not (isinstance(v, float) and math.isnan(v)):
                entry[col] = round(float(v), 4) if isinstance(v, float) else v
        out[label] = entry
    return out


def validate_schema(df: pd.DataFrame, spec: dict) -> list:
    """Check a frame against a column schema spec; return violation reports.

    ``spec`` maps column names to dicts with optional keys:

    * ``type`` — one of ``int``, ``float``, ``bool``, ``string``, ``date``
      (the same labels :func:`infer_type` produces). A column whose inferred
      type differs is reported once (row None) with what it actually is;
    * ``min`` / ``max`` — numeric bounds (inclusive); values outside are
      reported with the bound they broke;
    * ``allowed`` — a list of acceptable values for categorical columns;
      anything else is reported;
    * ``nullable`` — when False, null cells are violations.

    Each violation is ``{"column", "row", "value", "reason"}`` — row is the
    DataFrame's positional index, so the report points straight at the bad
    cell. A spec column missing from the frame is reported once (row None).
    An empty spec returns an empty list: nothing to check. Unknown spec keys
    are ignored (forward compatibility).
    """
    reports = []
    for col, rules in spec.items():
        if col not in df.columns:
            reports.append({"column": col, "row": None, "value": None,
                            "reason": "missing column"})
            continue
        s = df[col]
        want_type = rules.get("type")
        if want_type is not None:
            got = infer_type(s)
            if got != want_type:
                reports.append({"column": col, "row": None, "value": got,
                                "reason": f"type is {got!r}, expected {want_type!r}"})
        if not rules.get("nullable", True):
            for pos in s[s.isnull()].index:
                reports.append({"column": col, "row": int(pos), "value": None,
                                "reason": "null in non-nullable column"})
        if pd.api.types.is_numeric_dtype(s):
            lo, hi = rules.get("min"), rules.get("max")
            if lo is not None:
                for pos, v in s[s < lo].items():
                    reports.append({"column": col, "row": int(pos), "value": v,
                                    "reason": f"below min {lo}"})
            if hi is not None:
                for pos, v in s[s > hi].items():
                    reports.append({"column": col, "row": int(pos), "value": v,
                                    "reason": f"above max {hi}"})
        allowed = rules.get("allowed")
        if allowed is not None:
            bad = s[~s.isin(allowed) & s.notna()]
            for pos, v in bad.items():
                reports.append({"column": col, "row": int(pos), "value": v,
                                "reason": f"not in allowed {allowed}"})
    return reports


def count_rows(df: pd.DataFrame) -> dict:
    """Row count plus per-column non-null counts, as a JSON-friendly dict.

    The shape is ``{"rows": N, "columns": {col: non_null_count}}`` — the
    quick "how much data is actually here" report. Non-null counts skip NaN
    cells (pandas' ``count`` semantics), so a column that is half null
    reports half its rows. An empty frame reports ``rows: 0`` with every
    column at 0.
    """
    return {
        "rows": int(len(df)),
        "columns": {col: int(df[col].count()) for col in df.columns},
    }


def _jsonable(v):
    """Convert numpy scalars to Python natives so json.dumps accepts them."""
    if hasattr(v, "item"):
        return v.item()
    return v


def pivot_json(df: pd.DataFrame, index: str, columns: str, values: str,
               agg: str = "mean") -> dict:
    """Pivot as a JSON-ready dict with explicit row/col headers.

    Same aggregation contract as :func:`pivot`, but the result is a dict:

        {"index": <name>, "columns": [...], "rows": [{"<index>": v, ...}]}

    so a consumer gets the schema (which column is the index, which are the
    pivoted values) alongside the data — the shape a JSON API wants. Column
    order is sorted for a stable schema; each row dict carries the index
    value under its own key plus one key per pivoted column (NaN cells become
    ``None`` so the JSON stays serialisable).

    Raises ``KeyError`` for unknown columns, ``ValueError`` for an unknown
    agg name (same guards as :func:`pivot`).
    """
    wide = pivot(df, index, columns, values, agg=agg)
    cols = [str(c) for c in wide.columns]
    rows = []
    for idx_val, r in wide.iterrows():
        row = {index: idx_val}
        for c in cols:
            v = r[c] if c in r.index else None
            row[c] = None if (v is None or pd.isna(v)) else _jsonable(v)
        rows.append(row)
    return {"index": index, "columns": cols, "rows": rows}


def running_total(df: pd.DataFrame, by: str, value: str) -> pd.DataFrame:
    """Running (cumulative) total of ``value`` within groups defined by ``by``.

    Returns a copy of ``df`` with an added column ``<value>_running`` holding
    the cumulative sum of ``value`` over rows in ``by``-group order, sorted by
    the group key then by original row order (stable — ties keep file order).
    Null values count as 0 for the running sum (a missing observation doesn't
    break the chain) but stay null in the output column so the caller can see
    what was missing.

    ``by`` may name one or more columns (composite groups, joined with ``|``
    internally). Unknown columns raise ``KeyError``. The index is reset on
    the result.
    """
    keys = [by] if isinstance(by, str) else list(by)
    for col in keys + [value]:
        if col not in df.columns:
            raise KeyError(f"column {col!r} missing")
    out = df.copy().reset_index(drop=True)
    grp = out[keys].astype(str).agg("|".join, axis=1) if len(keys) > 1 else out[keys[0]].astype(str)
    vals = pd.to_numeric(out[value], errors="coerce").fillna(0.0)
    result = []
    for g in grp.unique():                       # group order = first appearance
        mask = grp == g
        cum = vals[mask].cumsum()
        result.append(cum)
    out["_run"] = pd.concat(result).sort_index() if len(keys) else vals.cumsum()
    # null-aware: where the original value was null, keep it null
    out[value + "_running"] = out["_run"].where(out[value].notna())
    return out.drop(columns=["_run"]).reset_index(drop=True)


def group_apply(df: pd.DataFrame, by, value: str, fn) -> pd.DataFrame:
    """Apply an arbitrary function to each group's values.

    ``by`` names one or more group columns; ``value`` the numeric column fed
    to ``fn``. Each group's values are passed to ``fn`` as a list (in original
    row order) and the result is written back to every row of that group in
    the added column ``<value>_applied`` — so the output table keeps its shape
    and you can chain further commands on it.

    ``fn`` may return a scalar (broadcast to the group) or a list/tuple whose
    length matches the group size (element-wise write-back). Any other shape
    raises ``ValueError`` with the offending type — fail loudly rather than
    guess. Unknown columns raise ``KeyError``. The index is reset on the
    result; group order in the output follows first appearance (stable).

    Example::

        group_apply(df, "region", "sales", lambda vs: max(vs) - min(vs))
        # -> a 'sales_applied' column holding each region's sales range
    """
    keys = [by] if isinstance(by, str) else list(by)
    for col in keys + [value]:
        if col not in df.columns:
            raise KeyError(f"column {col!r} missing")
    out = df.copy().reset_index(drop=True)
    grp = out[keys].astype(str).agg("|".join, axis=1) if len(keys) > 1 else out[keys[0]].astype(str)
    applied = pd.Series(index=out.index, dtype="object")
    for g in grp.unique():                        # first-appearance order
        mask = grp == g
        idx = out.index[mask]
        vals = [out.at[i, value] for i in idx]
        res = fn(vals)
        if isinstance(res, (list, tuple)):
            if len(res) != len(idx):
                raise ValueError(
                    f"fn returned {len(res)} values for a group of {len(idx)} rows "
                    "(return a scalar or one value per row)")
            for i, v in zip(idx, res):
                applied.at[i] = v
        else:
            for i in idx:
                applied.at[i] = res
    out[value + "_applied"] = applied
    return out.reset_index(drop=True)


def lag_lead(df: pd.DataFrame, by, value: str, periods: int = 1) -> pd.DataFrame:
    """Shift a column within groups: ``lag`` looks back, ``lead`` forward.

    Returns a copy of ``df`` with an added column ``<value>_lagged`` holding
    ``value`` shifted ``periods`` rows *back* within each ``by``-group (the
    previous observation), in original row order. Rows whose shift falls off
    the start/end of their group get NaN — there is no previous/next value to
    report, and inventing one would hide the edge.

    ``periods`` must be >= 1 (a ``ValueError`` otherwise); negative periods
    are a caller error, not a silent flip. Composite groups join with ``|``.
    Unknown columns raise ``KeyError``. The index is reset on the result.
    """
    if periods < 1:
        raise ValueError(f"periods must be >= 1 (got {periods})")
    keys = [by] if isinstance(by, str) else list(by)
    for col in keys + [value]:
        if col not in df.columns:
            raise KeyError(f"column {col!r} missing")
    out = df.copy().reset_index(drop=True)
    grp = out[keys].astype(str).agg("|".join, axis=1) if len(keys) > 1 else out[keys[0]].astype(str)
    lagged = pd.Series(index=out.index, dtype="object")
    for g in grp.unique():                        # first-appearance order
        mask = grp == g
        idx = list(out.index[mask])
        for pos, i in enumerate(idx):
            src = pos - periods                   # look back within the group
            lagged.at[i] = out.at[idx[src], value] if src >= 0 else float("nan")
    out[value + "_lagged"] = lagged
    return out.reset_index(drop=True)


def group_rank(df: pd.DataFrame, by, value: str, descending: bool = False) -> pd.DataFrame:
    """Rank rows within groups by a value column.

    Returns a copy of ``df`` with an added column ``<value>_rank`` holding
    each row's 1-based rank of ``value`` *within its ``by``-group* — the
    highest value in a group ranks 1 (or the lowest, with ``descending=True``).

    Ties get the same rank (competition ranking: 1, 1, 3 — no gaps skipped,
    matching SQL's ``RANK()`` window function). Group order in the output
    follows first appearance; within a group, rows keep their original order
    and ties are broken by position (stable). Unknown columns raise
    ``KeyError``. The index is reset on the result.

    Example::

        group_rank(df, "region", "sales")   # 1 = top seller per region
    """
    keys = [by] if isinstance(by, str) else list(by)
    for col in keys + [value]:
        if col not in df.columns:
            raise KeyError(f"column {col!r} missing")
    out = df.copy().reset_index(drop=True)
    grp = out[keys].astype(str).agg("|".join, axis=1) if len(keys) > 1 else out[keys[0]].astype(str)
    ranks = pd.Series(index=out.index, dtype="int64")
    for g in grp.unique():                        # first-appearance order
        mask = grp == g
        idx = list(out.index[mask])
        vals = [out.at[i, value] for i in idx]
        # competition ranking: sort by value (desc or asc), tie -> same rank
        order = sorted(range(len(vals)), key=lambda j: (-vals[j] if not descending else vals[j], j))
        rank_of = {}
        prev_val = None
        prev_rank = 0
        for pos, j in enumerate(order):
            v = vals[j]
            if prev_val is not None and v == prev_val:
                rank_of[j] = prev_rank            # tie -> same rank as before
            else:
                prev_rank = pos + 1
                rank_of[j] = prev_rank
            prev_val = v
        for j, i in enumerate(idx):
            ranks.at[i] = rank_of[j]
    out[value + "_rank"] = ranks
    return out.reset_index(drop=True)


def cumprod(df: pd.DataFrame, by, value: str) -> pd.DataFrame:
    """Cumulative product of a column within groups (the multiplicative twin
    of :func:`running_total`).

    Returns a copy of ``df`` with an added column ``<value>_cumprod`` holding
    the running product of ``value`` over rows in ``by``-group order, sorted
    by group key then original row order (stable). Null values count as 1 for
    the chain (multiplicative identity — a missing observation doesn't break
    the product) but stay null in the output column so the caller can see what
    was missing.

    ``by`` may name one or more columns (composite groups join with ``|``).
    Unknown columns raise ``KeyError``. The index is reset on the result.
    """
    keys = [by] if isinstance(by, str) else list(by)
    for col in keys + [value]:
        if col not in df.columns:
            raise KeyError(f"column {col!r} missing")
    out = df.copy().reset_index(drop=True)
    grp = out[keys].astype(str).agg("|".join, axis=1) if len(keys) > 1 else out[keys[0]].astype(str)
    vals = pd.to_numeric(out[value], errors="coerce").fillna(1.0)
    result = []
    for g in grp.unique():                        # group order = first appearance
        mask = grp == g
        cum = vals[mask].cumprod()
        result.append(cum)
    out["_cp"] = pd.concat(result).sort_index() if len(keys) else vals.cumprod()
    out[value + "_cumprod"] = out["_cp"].where(out[value].notna())
    return out.drop(columns=["_cp"]).reset_index(drop=True)


def group_filter(df: pd.DataFrame, by, value: str, agg: str, threshold: float,
                 keep: bool = True) -> pd.DataFrame:
    """Keep or drop whole groups whose aggregate crosses a threshold.

    ``by`` names one or more group columns; ``value`` the numeric column
    aggregated per group with ``agg`` (mean/sum/count/min/max/first/last —
    same names as :func:`group_summary`). Groups whose aggregate satisfies
    ``agg(value) >= threshold`` are KEPT when ``keep=True`` (dropped when
    ``keep=False``); the comparison is ``>=`` so a threshold equal to the
    aggregate keeps the group.

    The result is the original table with non-matching groups' rows removed —
    row order within kept groups is preserved. Unknown columns raise
    ``KeyError``; an unknown ``agg`` raises ``ValueError``. The index is reset
    on the result.

    Example::

        group_filter(df, "region", "sales", "sum", 1000)   # regions selling >= 1000
    """
    keys = [by] if isinstance(by, str) else list(by)
    for col in keys + [value]:
        if col not in df.columns:
            raise KeyError(f"column {col!r} missing")
    valid = {"mean", "sum", "count", "min", "max", "first", "last"}
    if agg not in valid:
        raise ValueError(f"unknown agg {agg!r} (expected one of {', '.join(sorted(valid))})")
    out = df.copy().reset_index(drop=True)
    grp = out[keys].astype(str).agg("|".join, axis=1) if len(keys) > 1 else out[keys[0]].astype(str)
    keep_mask = pd.Series(True, index=out.index)
    for g in grp.unique():                        # first-appearance order
        mask = grp == g
        sub = out[mask]
        col = pd.to_numeric(sub[value], errors="coerce")
        if agg == "count":
            stat = float(col.count())
        elif agg == "first":
            stat = float(col.iloc[0]) if len(col) else float("nan")
        elif agg == "last":
            stat = float(col.iloc[-1]) if len(col) else float("nan")
        else:
            stat = float(getattr(col, agg)())
        ok = (stat >= threshold) if keep else (stat < threshold)
        if not ok:
            keep_mask &= ~mask
    return out[keep_mask].reset_index(drop=True)


def quantiles(df: pd.DataFrame, qs=(0.25, 0.5, 0.75)) -> dict:
    """Per-numeric-column percentiles as a JSON-ready dict.

    Returns ``{"columns": {col: {"q25": v, "q50": v, "q75": v, ...}}}`` for
    every numeric column — one entry per requested quantile, keyed ``qNN``
    (e.g. ``q25``, ``q50``, ``q90``). Nulls are skipped (pandas quantile
    semantics); a column with no non-null values gets ``None`` for every
    quantile rather than crashing. Non-numeric columns are omitted entirely —
    this is the numeric twin of :func:`profile`.

    ``qs`` may be any iterable of floats in [0, 1]; out-of-range values raise
    ``ValueError``. Column order follows the frame's schema (stable).
    """
    for q in qs:
        if not (0.0 <= q <= 1.0):
            raise ValueError(f"quantile {q} out of range [0, 1]")
    result = {}
    for col in df.columns:
        series = pd.to_numeric(df[col], errors="coerce")
        if not pd.api.types.is_numeric_dtype(df[col]) and series.notna().sum() == 0:
            continue                              # non-numeric column: omit
        entry = {}
        for q in qs:
            key = f"q{int(round(q * 100)):02d}"
            if series.notna().sum() == 0:
                entry[key] = None
            else:
                entry[key] = _jsonable(float(series.quantile(q)))
        result[col] = entry
    return {"columns": result}


def group_topn(df: pd.DataFrame, by, value: str, n: int = 1) -> pd.DataFrame:
    """Keep the top-N rows per group by a value column.

    Returns the original table restricted to each ``by``-group's N highest
    ``value`` rows (ties broken by original row order — stable). Rows are
    emitted in group-first-appearance order, and within a group in descending
    value order, so the output reads like a ranked report.

    ``n`` must be >= 1 (``ValueError`` otherwise); ``n`` larger than a group's
    size simply keeps all its rows. Unknown columns raise ``KeyError``. The
    index is reset on the result.

    Example::

        group_topn(df, "region", "sales", n=3)   # each region's top 3 sellers
    """
    if n < 1:
        raise ValueError(f"n must be >= 1 (got {n})")
    keys = [by] if isinstance(by, str) else list(by)
    for col in keys + [value]:
        if col not in df.columns:
            raise KeyError(f"column {col!r} missing")
    out = df.copy().reset_index(drop=True)
    grp = out[keys].astype(str).agg("|".join, axis=1) if len(keys) > 1 else out[keys[0]].astype(str)
    keep_idx = []
    for g in grp.unique():                        # first-appearance order
        mask = grp == g
        idx = list(out.index[mask])
        # sort by value desc, tie -> original position (stable)
        ranked = sorted(idx, key=lambda i: (-out.at[i, value], i))
        keep_idx.extend(ranked[:n])
    return out.loc[sorted(keep_idx)].reset_index(drop=True)


def pivot_long(df: pd.DataFrame, index: str, columns: str, values: str) -> pd.DataFrame:
    """Wide -> long reshape with explicit output column names.

    The inverse of :func:`pivot`: takes a wide table whose columns are the
    distinct values of ``columns`` and stacks them into long format. The
    result has three columns — ``index``, ``<columns>_name`` (the former
    column header, renamed to ``variable`` by default) and ``value`` — with
    one row per (index x value) cell. NaN cells are DROPPED (a missing cell
    carries no observation), so the long table contains exactly the observed
    pairs.

    ``index``/``columns``/``values`` name the wide table's columns: ``index``
    is the row-key column, ``columns`` the column whose *values* became headers
    (passed through as the variable names), ``values`` the prefix of the wide
    column headers to stack. Column order in the result follows the wide
    schema (stable). Unknown columns raise ``KeyError``. The index is reset on
    the result.

    Example::

        # wide: region | Q1 | Q2  ->  long: region | variable | value
        pivot_long(wide, "region", "Q1 Q2".split(), "value")
    """
    for col in (index, columns):
        if col not in df.columns:
            raise KeyError(f"unknown column {col!r}")
    # 'columns' here names the *header* column whose values become variables;
    # the wide value columns are everything else.
    var_cols = [c for c in df.columns if c != index]
    rows = []
    for _, r in df.iterrows():
        for c in var_cols:
            v = r[c]
            if pd.isna(v):
                continue                          # missing cell: no observation
            rows.append({index: r[index], "variable": str(c), "value": _jsonable(v)})
    out = pd.DataFrame(rows, columns=[index, "variable", "value"])
    return out.reset_index(drop=True)
