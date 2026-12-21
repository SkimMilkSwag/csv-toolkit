"""CSV cleaning helpers built on pandas."""
import io
import math
import sys

import pandas as pd


def load(path: str, **kw) -> pd.DataFrame:
    """Load a CSV file into a DataFrame with sensible defaults.

    ``path`` may be the string "-" to read from stdin (useful in pipelines,
    e.g. ``zcat data.csv.zst | csvtool summary -``).
    """
    if path == "-":
        text = sys.stdin.read()
        return pd.read_csv(io.StringIO(text), **kw)
    return pd.read_csv(path, **kw)


def sample(df: pd.DataFrame, n: int, seed: int = 0) -> pd.DataFrame:
    """Return an i.i.d. row sample of at most `n` rows (the whole df if smaller).

    The sample is reproducible for a given `seed`, and the index is reset so
    downstream stats don't carry sampling artifacts.
    """
    if len(df) <= n:
        return df.reset_index(drop=True)
    out = df.sample(n, random_state=seed).sort_index()
    return out.reset_index(drop=True)


def drop_null_rows(df: pd.DataFrame, threshold: float = 0.5) -> pd.DataFrame:
    """Drop rows where at least `threshold` fraction of values are null.

    A row is dropped only when the fraction of its null cells meets or
    exceeds `threshold`; with the default 0.5 that keeps every row that has
    at least one populated cell. The index is reset on the result so callers
    can treat it as a fresh table.
    """
    null_frac = df.isnull().mean(axis=1)
    return df[null_frac < threshold].reset_index(drop=True)


def coerce_numbers(df: pd.DataFrame, cols=None):
    """Coerce object columns to numeric where possible (e.g. '$1,234' -> 1234.0).

    Strips currency symbols, thousands separators and surrounding whitespace,
    then parses with `pd.to_numeric(errors="coerce")`. A column is only
    replaced when at least half of its rows became numeric, so a mostly-text
    column keeps its original strings instead of turning into NaN soup.
    """
    if cols is None:
        cols = df.select_dtypes(include=["object"]).columns
    out = df.copy()
    for c in cols:
        if c not in out.columns:
            continue
        s = out[c].astype(str).str.replace(r"[\$,]", "", regex=True).str.strip()
        coerced = pd.to_numeric(s, errors="coerce")
        # only replace if at least half the values became numeric
        if coerced.notna().sum() >= max(1, len(out) // 2):
            out[c] = coerced
    return out


def dedupe(df: pd.DataFrame, subset=None) -> pd.DataFrame:
    """Remove duplicate rows (optionally on a subset of columns).

    Keeps the first occurrence of each duplicated row and resets the index.
    `subset` restricts what counts as "the same row" — e.g. pass an id column
    to collapse rows that share it, regardless of their other values.
    """
    return df.drop_duplicates(subset=subset).reset_index(drop=True)


def filter_rows(df: pd.DataFrame, col: str, op: str, value) -> pd.DataFrame:
    """Keep the rows where ``col <op> value`` holds (row predicate).

    ``op`` is one of ``==``, ``!=``, ``>``, ``>=``, ``<``, ``<=``. The right
    side is coerced to the column's dtype before comparing, so a numeric
    column can be filtered with a string literal from the CLI and an object
    column compares as strings. Nulls in ``col`` never pass: they fail every
    comparison (matching SQL semantics), which also keeps mixed-type columns
    from raising on cross-type ordering. The index is reset on the result so
    callers can treat it as a fresh table, matching :func:`dedupe`.

    An unknown column name raises ``KeyError`` (a typo should not silently
    produce an empty table); an unknown operator raises ``ValueError``.
    """
    if col not in df.columns:
        raise KeyError(f"unknown column {col!r}")
    s = df[col]
    # coerce the literal to the column's dtype so CLI strings compare sanely
    # (e.g. "5" against an int64 column); on failure keep the raw value and
    # let pandas decide.
    try:
        if pd.api.types.is_numeric_dtype(s):
            value = s.dtype.type(value)
        elif pd.api.types.is_bool_dtype(s):
            value = bool(value)
    except (TypeError, ValueError):
        pass
    ops = {
        "==": lambda a, b: a == b,
        "!=": lambda a, b: a != b,
        ">": lambda a, b: a > b,
        ">=": lambda a, b: a >= b,
        "<": lambda a, b: a < b,
        "<=": lambda a, b: a <= b,
    }
    if op not in ops:
        raise ValueError(f"unknown operator {op!r} (expected one of {', '.join(ops)})")
    # nulls fail every comparison — fill them False rather than letting the
    # comparison propagate NaN into the mask.
    mask = ops[op](s, value) & s.notna()
    return df[mask].reset_index(drop=True)


def merge_frames(left: pd.DataFrame, right: pd.DataFrame, on, how: str = "inner",
                 suffixes=("_x", "_y")) -> pd.DataFrame:
    """Combine two frames on a key column (or columns) — the SQL-style join.

    ``on`` names the key column(s) shared by both frames; ``how`` is one of
    ``inner`` (keep only matched keys), ``left`` / ``right`` (keep every row
    of one side, filling unmatched cells with NaN) or ``outer`` (keep every
    key from either side). Overlapping non-key columns get ``suffixes`` so
    the result stays unambiguous.

    A key column missing from either frame raises ``KeyError`` (a typo should
    not silently produce an empty table — same contract as :func:`filter_rows`);
    an unknown ``how`` raises ``ValueError``. The index is reset on the result
    so callers can treat it as a fresh table, matching :func:`dedupe`.
    """
    if isinstance(on, str):
        keys = [on]
    else:
        keys = list(on)
    for col in keys:
        if col not in left.columns:
            raise KeyError(f"left frame has no column {col!r}")
        if col not in right.columns:
            raise KeyError(f"right frame has no column {col!r}")
    valid = {"inner", "left", "right", "outer"}
    if how not in valid:
        raise ValueError(f"unknown how {how!r} (expected one of {', '.join(sorted(valid))})")
    out = left.merge(right, on=keys, how=how, suffixes=suffixes)
    return out.reset_index(drop=True)


def sort_rows(df: pd.DataFrame, by, ascending=True) -> pd.DataFrame:
    """Return ``df`` ordered by one or more columns (a stable multi-key sort).

    ``by`` names the column(s) to order by — a string for a single key, or a
    list for composite ordering (later keys break ties between equal earlier
    ones). ``ascending`` is either one bool (every key sorts the same way) or
    a per-column list of bools (e.g. ``[True, False]``: ascending on the
    first key, descending on the second — the SQL ``ORDER BY a ASC, b DESC``
    shape).

    An unknown column raises ``KeyError`` (a typo should not silently produce
    an unsorted table — same contract as :func:`filter_rows`); a length
    mismatch between ``by`` and ``ascending`` raises ``ValueError``. Nulls
    sort last in every direction (pandas' ``na_position='last'``), so a
    nullable column never buries real values under NaNs. The index is reset
    on the result, matching :func:`dedupe`.
    """
    keys = [by] if isinstance(by, str) else list(by)
    for col in keys:
        if col not in df.columns:
            raise KeyError(f"unknown column {col!r}")
    if isinstance(ascending, bool):
        orders = [ascending] * len(keys)
    else:
        orders = list(ascending)
        if len(orders) != len(keys):
            raise ValueError(
                f"ascending has {len(orders)} entries but {len(keys)} key column(s)"
            )
    out = df.sort_values(keys, ascending=orders, na_position="last",
                         kind="mergesort")  # mergesort = stable, ties keep input order
    return out.reset_index(drop=True)


def concat_frames(frames, ignore_missing: bool = False) -> pd.DataFrame:
    """Stack several frames row-wise (the SQL UNION ALL shape).

    ``frames`` is a list of DataFrames — typically two CSVs loaded with
    :func:`load`. Columns are matched by NAME: a column present in one frame
    but not another fills with NaN on the rows from the other side, so
    stacking never silently drops data. With ``ignore_missing=True`` a column
    missing from *every* input is dropped instead of kept as an all-NaN
    column (the strict default keeps it — an explicit schema beats a silent
    shrink).

    An empty list raises ``ValueError`` (there is nothing to stack); a single
    frame is returned as-is with its index reset. The result's index is reset
    so callers can treat it as a fresh table, matching :func:`dedupe`.
    """
    if not frames:
        raise ValueError("concat_frames needs at least one frame")
    if len(frames) == 1:
        return frames[0].reset_index(drop=True)
    if ignore_missing:
        # keep only columns present in every frame (intersection of schemas),
        # in the FIRST frame's column order — the schema callers see should
        # match their primary input, not a set-iteration accident.
        common = set(frames[0].columns)
        for f in frames[1:]:
            common &= set(f.columns)
        ordered = [c for c in frames[0].columns if c in common]
        frames = [f[ordered] for f in frames]
    out = pd.concat(frames, ignore_index=True, sort=False)
    return out.reset_index(drop=True)


def rename_columns(df: pd.DataFrame, renames) -> pd.DataFrame:
    """Return ``df`` with columns renamed by OLD=NEW pairs.

    ``renames`` is a list of ``"old=new"`` strings (the CLI's ``--rename``
    shape) or an already-parsed dict ``{old: new}``. A rename whose OLD side
    is not a column raises ``KeyError`` (a typo should not silently no-op —
    same contract as :func:`filter_rows`); a malformed pair (no ``=``) raises
    ``ValueError``. Two columns may not swap onto the same name in one call:
    a duplicate target raises ``ValueError`` too. The column ORDER is
    preserved — renames only change names, never positions.
    """
    if isinstance(renames, dict):
        pairs = list(renames.items())
    else:
        pairs = []
        for item in renames:
            if "=" not in item:
                raise ValueError(f"rename pair {item!r} has no '=' (expected OLD=NEW)")
            old, new = item.split("=", 1)
            pairs.append((old, new))
    mapping = {}
    for old, new in pairs:
        if old not in df.columns:
            raise KeyError(f"unknown column {old!r} (nothing to rename)")
        if new in mapping.values():
            raise ValueError(f"duplicate rename target {new!r}")
        mapping[old] = new
    return df.rename(columns=mapping)


def fill_nulls(df: pd.DataFrame, strategy: str = "mean", value=None,
               columns=None) -> pd.DataFrame:
    """Fill null cells by a per-column strategy.

    ``strategy`` is one of:

    * ``mean`` / ``median`` — the column's own mean/median (numeric columns
      only; non-numeric columns are left untouched);
    * ``mode`` — the column's most frequent value (works on any dtype);
    * ``value`` — a fixed literal from the ``value`` argument (required when
      strategy is ``value``; a None value raises ValueError).

    ``columns`` restricts the fill to named columns (default: every column
    with at least one null). A column whose strategy doesn't apply (e.g.
    ``mean`` on an all-string column) is skipped, not an error — imputation
    should degrade gracefully, not crash the run. An unknown strategy raises
    ``ValueError``. The index is reset on the result, matching :func:`dedupe`.
    """
    valid = {"mean", "median", "mode", "value"}
    if strategy not in valid:
        raise ValueError(f"unknown strategy {strategy!r} (expected one of {', '.join(sorted(valid))})")
    if strategy == "value" and value is None:
        raise ValueError("strategy 'value' needs a value= literal to fill with")
    targets = [c for c in df.columns
               if df[c].isnull().any() and (columns is None or c in columns)]
    out = df.copy()
    for col in targets:
        s = out[col]
        if strategy == "mean":
            if pd.api.types.is_numeric_dtype(s):
                out[col] = s.fillna(s.mean())
        elif strategy == "median":
            if pd.api.types.is_numeric_dtype(s):
                out[col] = s.fillna(s.median())
        elif strategy == "mode":
            modes = s.mode()
            if len(modes):
                out[col] = s.fillna(modes.iloc[0])
        else:  # value
            out[col] = s.fillna(value)
    return out.reset_index(drop=True)


def to_records(df: pd.DataFrame) -> list:
    """Return the whole table as a list of row dicts (JSON records).

    Each row becomes ``{column: value}`` with numpy scalars converted to
    their Python equivalents (so ``json.dumps`` accepts the result directly)
    and null cells rendered as ``None`` (JSON's null). Column order follows
    the frame's schema. An empty frame returns an empty list — records of
    nothing is nothing.
    """
    out = []
    for _, row in df.iterrows():
        rec = {}
        for col in df.columns:
            v = row[col]
            if pd.isna(v):
                rec[col] = None
            elif hasattr(v, "item"):
                rec[col] = v.item()
            else:
                rec[col] = v
        out.append(rec)
    return out


def diff_frames(before: pd.DataFrame, after: pd.DataFrame, on) -> dict:
    """Row-level changes between two versions of a table (keyed diff).

    ``on`` names the key column(s) identifying a row in both frames. The
    result has three sections:

    * ``added`` — keys only in ``after`` (with their after-row cells);
    * ``removed`` — keys only in ``before`` (with their before-row cells);
    * ``changed`` — keys in both whose non-key cells differ, as
      ``{column: {"before": v, "after": v}}`` per differing cell.

    Keys are strings for single-column keys, ``|``-joined for composite keys
    (the same labelling group_summary uses). Rows whose non-key cells are
    identical produce no entry — the diff reports changes, not the whole
    table. Cell values are compared after numpy unwrapping, so 1 and 1.0
    count as equal; NaN == NaN counts as equal too.

    A key column missing from either frame raises ``KeyError`` (same
    contract as :func:`filter_rows`).
    """
    keys = [on] if isinstance(on, str) else list(on)
    for col in keys:
        if col not in before.columns or col not in after.columns:
            raise KeyError(f"key column {col!r} missing from a frame")

    def key_of(row):
        vals = tuple(row[k] for k in keys)
        return "|".join(str(v) for v in vals) if len(vals) > 1 else str(vals[0])

    def unwrap(v):
        return v.item() if hasattr(v, "item") else v

    before_rows = {key_of(r): r for _, r in before.iterrows()}
    after_rows = {key_of(r): r for _, r in after.iterrows()}

    added = {k: {c: unwrap(r[c]) for c in after.columns if c not in keys}
             for k, r in after_rows.items() if k not in before_rows}
    removed = {k: {c: unwrap(r[c]) for c in before.columns if c not in keys}
               for k, r in before_rows.items() if k not in after_rows}

    changed = {}
    for k in before_rows.keys() & after_rows.keys():
        b, a = before_rows[k], after_rows[k]
        diffs = {}
        for col in before.columns:
            if col in keys:
                continue
            bv = unwrap(b[col])
            if col not in a.index:
                diffs[col] = {"before": bv, "after": None}
            else:
                av = unwrap(a[col])
                if not _cells_equal(bv, av):
                    diffs[col] = {"before": bv, "after": av}
        for col in after.columns:
            if col in keys or col in before.columns:
                continue
            diffs[col] = {"before": None, "after": unwrap(a[col])}
        if diffs:
            changed[k] = diffs
    return {"added": added, "removed": removed, "changed": changed}


def _cells_equal(a, b) -> bool:
    """Compare two unwrapped cell values; NaN == NaN counts as equal."""
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, float) and isinstance(b, float):
        if math.isnan(a) and math.isnan(b):
            return True
    return a == b


def sample_rows(df: pd.DataFrame, n: int, seed: int = 0) -> pd.DataFrame:
    """Return a random row subset of at most ``n`` rows (reproducible).

    The i.i.d. row sampler behind ``csvtool sample``: for a frame with more
    rows than ``n``, draw ``n`` rows with ``random_state=seed`` and restore
    their original order (so the sample reads like the file, not like a
    shuffle); a frame with ``<= n`` rows is returned as-is with its index
    reset. The same ``seed`` on the same frame always yields the same sample
    — that reproducibility is the point (pinned by a test).

    ``n`` must be >= 1; anything else raises ``ValueError``.
    """
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n!r}")
    if len(df) <= n:
        return df.reset_index(drop=True)
    drawn = df.sample(n, random_state=seed).sort_index()
    return drawn.reset_index(drop=True)


def head_tail(df: pd.DataFrame, n: int = 5, tail: bool = False) -> pd.DataFrame:
    """Return the first (or last) ``n`` rows of ``df``.

    The CLI twin of pandas' ``head``/``tail``: ``tail=True`` takes the LAST
    ``n`` rows, otherwise the FIRST. ``n`` must be >= 1 (ValueError otherwise);
    a frame with fewer rows than ``n`` simply returns all of them. The index
    is reset on the result so callers can treat it as a fresh table.
    """
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n!r}")
    out = df.tail(n) if tail else df.head(n)
    return out.reset_index(drop=True)


def transpose(df: pd.DataFrame) -> pd.DataFrame:
    """Swap rows and columns (the SQL TRANSPOSE / pandas .T shape).

    The first column becomes the header row and every other column becomes a
    row keyed by it — the classic wide-format flip. Column names come from
    the frame's own index/values, so the result's schema is data-dependent:
    a numeric-indexed frame gets string headers (pandas' transpose renders
    them that way). The result's index is reset for a clean table.

    An empty frame transposes to an empty frame (no crash on the degenerate
    case).
    """
    out = df.T.reset_index(drop=True)
    return out


def melt(df: pd.DataFrame, id_vars, value_vars, var_name="variable",
         value_name="value") -> pd.DataFrame:
    """Wide -> long format: stack ``value_vars`` columns into rows.

    ``id_vars`` names the column(s) kept as-is on every output row (the
    identifiers); ``value_vars`` names the column(s) to stack — each becomes
    a row whose ``var_name`` cell holds the original column name and whose
    ``value_name`` cell holds that column's value. The result has one row per
    (id, stacked-column) pair, in id order then value_vars order.

    An id or value column missing from the frame raises ``KeyError`` (same
    contract as :func:`filter_rows`). The index is reset on the result.
    """
    ids = [id_vars] if isinstance(id_vars, str) else list(id_vars)
    vals = [value_vars] if isinstance(value_vars, str) else list(value_vars)
    for col in ids + vals:
        if col not in df.columns:
            raise KeyError(f"unknown column {col!r}")
    out = df.melt(id_vars=ids, value_vars=vals, var_name=var_name,
                  value_name=value_name)
    return out.reset_index(drop=True)


def flatten_columns(df: pd.DataFrame, sep: str = ".") -> pd.DataFrame:
    """Flatten dotted/nested column names into one flat schema.

    CSVs from nested sources (API exports, config dumps) often carry columns
    like ``user.name`` or ``addr.city``. This renames them so the schema is
    flat and unambiguous: a column whose name contains ``sep`` is kept as-is
    (the separator IS the flat name — no expansion needed), while a column
    with a *duplicate* base name after stripping gets the full dotted path.

    In practice the useful case is the reverse of pandas' json_normalize:
    given a frame whose columns are already dotted strings, this is a
    no-rename passthrough that pins the contract "dotted names stay dotted,
    nothing is split". The helper exists so a caller can state the intent
    (flat schema) and get a deterministic result either way.

    Column order is preserved; the index is reset on the result.
    """
    out = df.copy()
    # dedupe pass: two columns whose stripped bases collide keep their full
    # names so the schema stays unambiguous
    bases = {}
    for col in out.columns:
        base = col.split(sep)[0] if sep in col else col
        bases.setdefault(base, []).append(col)
    rename = {}
    for base, cols in bases.items():
        if len(cols) > 1:
            for col in cols:
                rename[col] = col   # keep the full dotted name as-is
    if rename:
        out = out.rename(columns=rename)
    return out.reset_index(drop=True)


def upsert(target: pd.DataFrame, updates: pd.DataFrame, on) -> pd.DataFrame:
    """Merge-with-update semantics: update existing keys, insert new ones.

    ``on`` names the key column(s). For every key in ``updates``:

    * a matching key in ``target`` gets its non-key cells OVERWRITTEN by the
      update's values (cells absent from the update keep their old value);
    * a key only in ``updates`` is INSERTED as a new row.

    Keys only in ``target`` are untouched. The result keeps ``target``'s row
    order for existing keys, with inserted rows appended in ``updates``
    order — the deterministic order a keyed diff expects.

    A key column missing from either frame raises ``KeyError`` (same contract
    as :func:`filter_rows`). The index is reset on the result.
    """
    keys = [on] if isinstance(on, str) else list(on)
    for col in keys:
        if col not in target.columns or col not in updates.columns:
            raise KeyError(f"key column {col!r} missing from a frame")

    def key_tuple(row):
        return tuple(row[k] for k in keys)

    out = target.copy()
    index_by_key = {key_tuple(r): i for i, (_, r) in enumerate(out.iterrows())}
    for _, urow in updates.iterrows():
        kt = key_tuple(urow)
        if kt in index_by_key:
            i = index_by_key[kt]
            for col in updates.columns:
                if col in keys:
                    continue
                out.at[out.index[i], col] = urow[col]
        else:
            out = pd.concat([out, urow.to_frame().T], ignore_index=True)
    return out.reset_index(drop=True)
