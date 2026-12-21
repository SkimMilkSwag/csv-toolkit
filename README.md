# csv-toolkit

A small toolkit for cleaning and summarising CSV files with pandas. Handles the
annoying real-world cases: dropping mostly-null rows, coercing strings like
`$1,234` into numbers, deduping, per-column type profiling, and printing a
compact summary, spread (min/q25/median/q75/max), Tukey IQR outlier report,
or per-column ASCII histogram.

## Install

```bash
pip install -e .
```

## Usage (CLI)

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
```

## Usage (library)

```python
from csvtool.clean import load, drop_null_rows, coerce_numbers, filter_rows, merge_frames
from csvtool.stats import summary, top_categories, profile

df = load("data.csv")
df = coerce_numbers(drop_null_rows(df))
big = filter_rows(df, "price", ">", 10)   # row predicate by column comparison
joined = merge_frames(df, other, "id")    # SQL-style join on a key column
print(summary(big))
print(top_categories(df, "category"))
```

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
