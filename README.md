# csv-toolkit

A small toolkit for cleaning, reshaping and summarising CSV files with pandas.
Handles the annoying real-world cases: dropping mostly-null rows, coercing
strings like `$1,234` into numbers, deduping, per-column type profiling, and
printing a compact summary, spread (min/q25/median/q75/max), Tukey IQR outlier
report, or per-column ASCII histogram. On top of the cleaning commands it does
the table work you'd otherwise reach for a notebook in: SQL-style joins
(`merge`), multi-key ordering (`sort`), row-wise stacking (`concat`), long →
wide reshaping (`pivot`), per-group aggregates (`groupby`), schema validation
(`validate`), keyed diffs between table versions (`diff`), imputation
(`fill-nulls`), renaming (`rename`), reproducible sampling (`sample`), and
JSON export (`export-json`).

## Why

Three rules shape the toolkit:

1. **Every command is a library function.** The CLI is a thin wrapper — each
   subcommand parses arguments, loads the CSV, calls one helper from
   `csvtool.clean` or `csvtool.stats`, and prints the result. If you can do it
   from the CLI, you can do it from a notebook with the same call; nothing is
   locked behind argparse.
2. **Deterministic output.** Row order after `sort`/`upsert`/`sample`, column
   order after `pivot`/`concat`, and JSON key order in every report are pinned
   by tests, so a diff of two runs means something changed — not that the
   output shuffled.
3. **Fail loudly, exit honestly.** Unknown columns raise `KeyError` (exit 1),
   missing predicate values exit 3, bad specs exit 2. No silent coercion of
   what you didn't ask to coerce; `coerce_numbers` is opt-in because real CSVs
   carry `$1,234`-style strings that pandas would otherwise read as text.

The pandas dependency is deliberate: the helpers are thin *contracts* over
pandas operations (join semantics, group aggregates, type inference), not a
reimplementation of them. The tests pin the contract, not the engine.

## Exit codes

| code | meaning |
|---|---|
| 0 | success — the result went to stdout or `--out` |
| 1 | bad input: unknown column (`KeyError`), unreadable file, unwritable `--out`, or a malformed spec |
| 2 | bad argument: unparseable `--spec` JSON (or non-dict), negative `-n`/`--sample` |
| 3 | missing value: `filter` called without its right-hand side |

Scripts can rely on this: pipe the exit code, don't parse stderr. Every error
message goes to stderr with an `error:` prefix, so stdout stays clean for the
data itself.

## Install

```bash
pip install -e .
```

## Usage (CLI)

### Command index

| command | what it does |
|---|---|
| `summary` | compact per-column summary as JSON (count, nulls, dtype, mean/min/max) |
| `profile` | per-column type inference + null rate + cardinality |
| `flag-nulls` | flag columns above a null-rate threshold with drop/impute suggestions |
| `dedupe` | remove duplicate rows (whole-row or by `--subset` columns) |
| `spread` | per-numeric-column min/q25/median/q75/max as JSON |
| `outlier` | per-numeric-column Tukey IQR outlier report as JSON |
| `correlate` | pairwise Pearson correlations for numeric columns as JSON |
| `categories` | sorted unique values of a column as JSON |
| `top` | top-N most frequent values of a column with counts |
| `hist` | per-numeric-column ASCII histogram (fixed-width bins) |
| `filter` | keep rows where a column compares against a value |
| `merge` | combine two CSVs on a key column (SQL-style join) |
| `sort` | order rows by one or more columns (`--desc` per key) |
| `concat` | stack CSVs row-wise (UNION ALL shape) |
| `pivot` | wide-format summary: index x columns -> aggregated values |
| `groupby` | per-group aggregates as JSON |
| `rename` | rename columns with OLD=NEW pairs |
| `fill-nulls` | impute null cells (mean/median/mode/value) |
| `validate` | check a frame against a JSON schema spec |
| `export-json` | whole table as JSON records (one dict per row) |
| `diff` | row-level changes between two versions of a table |
| `sample` | random row subset (reproducible with `--seed`) |
| `head-tail` | first/last N rows of a table |
| `count` | row count + per-column non-null counts as JSON |
| `transpose` | swap rows and columns |
| `melt` | wide -> long format (stack columns into rows) |
| `describe` | per-numeric-column count/mean/std/min/quartiles/max as JSON |

Most commands accept `--out PATH` to file the result instead of printing it
(`.json` pretty-prints; other extensions pass through), and every file
argument accepts `-` to read from stdin.

### Examples

```bash
csvtool summary data.csv
csvtool summary data.csv --max-null-frac 0.3

# Per-column type inference, null rate, and cardinality
# (infers int/float/bool/date/string; ISO 8601 date & datetime columns -> "date")
csvtool profile data.csv
csvtool profile data.csv --coerce   # coerce numeric strings before inferring

# Suppress zero-variance columns (cardinality <= 1, all-null included) from
# the report — handy for dropping env/build-tag style constants at a glance
csvtool summary data.csv --drop-const
csvtool profile data.csv --drop-const

# Write the report to a file instead of printing it (.json pretty-prints;
# other extensions pass the JSON through verbatim)
csvtool summary data.csv --out reports/summary.json
csvtool profile data.csv --coerce --out profile.json

# Per-numeric-column min / q25 / median / q75 / max as JSON (non-numeric
# columns are omitted; --columns restricts the report to named columns)
csvtool spread data.csv
csvtool spread data.csv --columns price qty --out reports/spread.json

# Per-numeric-column descriptive stats as JSON: count, mean, std (sample,
# ddof=1), min, q25, median, q75, max — nulls skipped, non-numeric columns
# omitted; --columns restricts the report to named columns
csvtool describe data.csv
csvtool describe data.csv --columns price qty --out reports/describe.json

# Sorted unique values of a column as JSON (nulls dropped, deduplicated;
# --max caps the list and appends an … marker when it truncates)
csvtool categories data.csv --column region
csvtool categories data.csv --column region --max 10

# Top-N most frequent values of a column with their counts (nulls ignored;
# -n controls how many to report, default 5)
csvtool top data.csv --column status
csvtool top data.csv --column status -n 3 --out reports/top.json

# Per-numeric-column ASCII histogram (fixed-width bins): one section per
# column with range/count/# bars, scaled so the busiest bin fills --width
# columns; --json emits bin edges and counts instead of the bars
csvtool hist data.csv
csvtool hist data.csv --columns price qty --bins 20 --width 60
csvtool hist data.csv --json --out reports/hist.json

# Per-numeric-column Tukey IQR outlier report: q1 - k*iqr / q3 + k*iqr fences,
# count and rate of values outside the fences (nulls skipped; --columns
# restricts the report, --k loosens/tightens the fences)
csvtool outlier data.csv
csvtool outlier data.csv --columns price qty --k 3

# Flag columns above a null-rate threshold (default 0.5) with drop/impute suggestions
csvtool flag-nulls data.csv
csvtool flag-nulls data.csv --null-frac 0.3

# Remove duplicate rows (whole-row, or by the columns named with --subset)
csvtool dedupe data.csv
csvtool dedupe data.csv --subset id
csvtool dedupe data.csv --count    # print how many duplicate rows were removed
csvtool dedupe data.csv --out clean.csv   # file the result; --count still prints to stdout

# Keep rows where a column compares against a value (row predicate). Operators:
# ==, !=, >, >=, <, <= (--op, default ==); the value is coerced to the column's
# dtype, and nulls never pass any comparison.
csvtool filter data.csv --column price --op '>' 10
csvtool filter data.csv --column status active        # --op defaults to ==
csvtool filter data.csv --column qty --op '<' 5 --out small.csv

# Combine two CSVs on a key column (SQL-style join). --on names the shared key
# column(s) (repeat for composite keys); --how picks inner (default: matched
# keys only), left, right, or outer; overlapping non-key columns get _x/_y
# suffixes (override with --suffixes S1 S2).
csvtool merge left.csv right.csv --on id
csvtool merge left.csv right.csv --on id --how left --out merged.csv
csvtool merge a.csv b.csv --on region date    # composite key

# Order rows by one or more columns. --by names the key column(s) (later keys
# break ties between equal earlier ones); --desc lists keys to sort descending
# instead. Ties between equal keys keep input order (stable mergesort); nulls
# sort last in every direction.
csvtool sort data.csv --by price
csvtool sort data.csv --by region price --desc price

# Stack CSVs row-wise (UNION ALL shape). Columns are matched by name; a column
# missing from one input fills NaN on the other's rows, or --ignore-missing
# drops it from the schema entirely.
csvtool concat part1.csv part2.csv
csvtool concat part1.csv part2.csv --ignore-missing --out stacked.csv

# Wide-format summary: pivot index x columns -> aggregated values. --index is
# the row key, --columns the column whose distinct values become headers,
# --values the numeric column aggregated into each cell; --agg picks mean
# (default), sum, count, min, max, first or last. Missing pairs stay NaN.
csvtool pivot sales.csv --index region --columns quarter --values amount
csvtool pivot sales.csv --index region --columns quarter --values amount --agg sum

# Per-group aggregates as JSON. --by names the grouping column(s) (composite
# keys join with | in the output); --values restricts to named numeric columns
# (default: every numeric column); --agg picks the aggregation.
csvtool groupby sales.csv --by region
csvtool groupby sales.csv --by region --agg sum --out reports/groups.json

# Rename columns with OLD=NEW pairs (column order preserved; a typo'd old name
# is an error, not a silent no-op).
csvtool rename data.csv --rename old_id=id old_name=name

# Impute null cells: --strategy mean (default) / median / mode / value. The
# first three use the column's own statistic (mean/median skip non-numeric
# columns); 'value' fills a fixed literal via --value. --columns restricts the
# fill to named columns.
csvtool fill-nulls data.csv
csvtool fill-nulls data.csv --strategy mode
csvtool fill-nulls data.csv --strategy value --value 0 --columns qty price

# Check a frame against a schema spec: --spec is JSON mapping column -> rules
# ({"type": "int"|"float"|"bool"|"string"|"date", "min": N, "max": N,
# "allowed": [...], "nullable": false}). Prints the violation report as JSON —
# one {column, row, value, reason} per bad cell; an empty list means clean.
csvtool validate data.csv --spec '{"id": {"type": "int"}, "price": {"min": 0}}'

# Whole table as JSON records (one dict per row; nulls become null, numpy
# scalars unwrap to Python types) — the export shape for APIs and notebooks.
csvtool export-json data.csv
csvtool export-json data.csv --out reports/records.json

# Row-level changes between two versions of a table (keyed diff): added /
# removed / changed sections, composite keys allowed.
csvtool diff before.csv after.csv --on id

# Random row subset, reproducible: the same --seed on the same file always
# yields the same sample (drawn rows keep their original file order).
csvtool sample data.csv -n 100 --seed 42

# First/last N rows (--tail shows the last n instead of the first; default n=5)
csvtool head-tail data.csv -n 5
csvtool head-tail data.csv -n 3 --tail

# Row count + per-column non-null counts as JSON (nulls skipped)
csvtool count data.csv

# Swap rows and columns (the wide-format flip)
csvtool transpose data.csv

# Wide -> long: stack the named value columns into rows, keeping the id
# columns on every row (--var-name/--value-name rename the output columns)
csvtool melt data.csv --id-vars name --value-vars q1 q2
```

## Usage (library)

Every CLI command is a thin wrapper over a library function — the same
helpers work from a notebook or script:

```python
from csvtool.clean import (load, drop_null_rows, coerce_numbers, dedupe,
                           sample, filter_rows, merge_frames, sort_rows,
                           concat_frames, rename_columns, fill_nulls,
                           to_records, diff_frames, sample_rows, head_tail,
                           transpose, melt)
from csvtool.stats import (summary, top_categories, profile, spread, outlier,
                           correlate, categories, top, hist, render_hist,
                           describe, pivot, group_summary, validate_schema,
                           count_rows, infer_type)

df = load("data.csv")
df = coerce_numbers(drop_null_rows(df))
big = filter_rows(df, "price", ">", 10)   # row predicate by column comparison
joined = merge_frames(df, other, "id")    # SQL-style join on a key column
ordered = sort_rows(joined, "price")      # multi-key ordering
wide = pivot(ordered, "region", "quarter", "amount")   # long -> wide summary
long = melt(wide, "region", ["Q1", "Q2"])              # wide -> long again
print(summary(big))
print(top_categories(df, "category"))
```

The cleaning helpers (`clean.py`) all reset the index on their result, so a
helper's output is always a fresh table you can chain into the next one. The
report helpers (`stats.py`) return JSON-serialisable dicts/lists — the CLI
just pretty-prints them.

## Performance notes

The toolkit is built for tables up to a few hundred thousand rows — the size
where pandas is fast and the CLI stays honest. A few notes for when it matters:

- **`load()` reads the whole file.** There is no chunking; a 10k-row CSV loads
  in milliseconds, a 10M-row one will make you wait. For big files, use
  `summary --sample N` (i.i.d. sample) or filter first with `filter`.
- **Group commands iterate groups in Python** (`group_rank`, `group_topn`,
  `running_total`, `cumprod`, `lag_lead`, `group_apply`, `group_filter`). That
  is O(groups × rows-in-group) with pandas overhead per group — fine for tens
  of groups, slow for thousands. The vectorised twins (`pivot`, `groupby`) use
  pandas' C paths and stay fast at any group count.
- **`diff` and `merge` build key-index dicts** — O(rows) memory, no surprise
  there, but composite keys stringify every row, so a wide composite key on a
  huge table is the first thing to profile.
- **Every helper resets the index.** Chaining ten commands means ten index
  resets; each is cheap (a `range` index), but it's why no helper preserves an
  exotic index — the contract is "fresh table in, fresh table out".

If a command ever feels slow on your data, the fix is usually an earlier
`filter` or a `--sample`, not a faster implementation.

## Recipes

End-to-end pipelines showing commands chaining (each is a one-liner on the CLI):

**1. Clean → profile → export.** Drop mostly-null rows, coerce `$1,234`-style
strings to numbers, dedupe, then write a JSON records file for an API:

```bash
csvtool summary data.csv --max-null-frac 0.5      # see what you're dealing with
csvtool filter data.csv --column price --op ">" 10 --out cheap.csv
csvtool export-json cheap.csv --out reports/records.json
```

**2. Per-region sales review.** Rank sellers within each region, keep only
regions whose total crosses a threshold, then pivot the survivors wide:

```bash
csvtool group-rank sales.csv --by region --value amount          # 1 = top seller
csvtool group-filter sales.csv --by region --value amount \
    --agg sum --threshold 1000 --out big-regions.csv             # regions >= 1000
csvtool pivot big-regions.csv --index region --columns quarter \
    --values amount --agg sum                                     # wide summary
```

**3. Version diff → repair.** Diff two table versions, fill the nulls that
appeared, and validate the result against a schema spec:

```bash
csvtool diff v1.csv v2.csv --on id                # added/removed/changed rows
csvtool fill-nulls v2.csv --strategy median --out repaired.csv
csvtool validate repaired.csv --spec '{"price": {"type": "float", "min": 0}}'
```

## Changelog

Command milestones, newest first:

- **Window functions** — `group-rank` (SQL RANK() tie semantics), `cumprod`,
  `running-total`, `lag-lead`, `group-apply` (arbitrary per-group function)
- **JSON-first reports** — `pivot-json` (explicit index/columns/rows headers),
  `count`, `describe`, `summary`, `profile`
- **Schema & versioning** — `validate` (JSON spec: type/min/max/allowed/nullable),
  `diff` (added/removed/changed between table versions), `flatten`
- **Reshaping** — `transpose`, `melt`, `pivot`, `upsert` (merge-with-update)
- **Table ops** — `merge` (SQL-style joins), `sort`, `concat`, `head-tail`,
  `sample` (reproducible with `--seed`)
- **Cleaning** — `drop-null-rows`, `coerce-numbers`, `dedupe`, `fill-nulls`,
  `rename`, `filter`
- **Summaries** — `spread`, `outlier` (Tukey IQR), `correlate`, `categories`,
  `top`, `hist` (ASCII), `groupby`

## Adding a command

The pattern every subcommand follows — keep it and the toolkit stays coherent:

1. **Write the helper** in `csvtool/clean.py` (table shape changes) or
   `csvtool/stats.py` (reports/JSON). Pure pandas, no argparse, no printing.
   Guard the inputs: unknown columns raise `KeyError`, bad arguments raise
   `ValueError`, and reset the index on the result so callers can chain.
2. **Pin the contract with tests** — one test per guard plus the happy path,
   and a CLI test per output route (stdout, `--out`, stdin). The tests are the
   spec; if behaviour changes, the test says so first.
3. **Wire the CLI**: add an `add_parser` block next to its siblings, import
   the helper at the top of `cli.py`, and add an `elif args.cmd == ...` branch
   that loads, calls, and `_emit`s. Map `KeyError` → exit 1, bad arguments →
   exit 2, missing values → exit 3 (see [Exit codes](#exit-codes)).
4. **Document it**: one row in the command-index table, one example in the
   usage block. If the helper has non-obvious semantics (null handling,
   ordering), say so in the docstring — the README points at the code.

## Tests

```bash
python -m pytest tests/ -v
```

## Docs

Module docstrings are Sphinx-ready; build the API reference with:

```bash
pip install -e .[docs]
sphinx-build docs docs/_build/html
```

## License

MIT — see [LICENSE](LICENSE).
