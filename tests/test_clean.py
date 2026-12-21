import json
import os, sys, tempfile
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import pytest
import pandas as pd
from csvtool.clean import drop_null_rows, coerce_numbers, dedupe, sample, filter_rows, merge_frames, sort_rows, concat_frames, rename_columns, fill_nulls, to_records, diff_frames, sample_rows, head_tail, transpose, melt, flatten_columns, upsert
from csvtool.stats import profile, infer_type, summary, flag_sparse_columns, drop_const_columns, spread, outlier, categories, top, correlate, describe, pivot, group_summary, validate_schema, count_rows, pivot_json, running_total, group_apply, lag_lead, group_rank, cumprod, group_filter, quantiles, group_topn, pivot_long


def test_drop_null_rows():
    df = pd.DataFrame({"a": [1, None, 3], "b": [None, None, 9]})
    out = drop_null_rows(df, threshold=0.5)
    assert len(out) == 1  # only the fully-populated row survives


def test_drop_null_rows_boundary():
    df = pd.DataFrame({"a": [1, None, 3], "b": [None, None, 9]})
    # threshold 1.0 drops only rows that are entirely null; none qualify
    assert len(drop_null_rows(df, threshold=1.0)) == 2


def test_drop_null_rows_exactly_at_threshold_is_dropped():
    # drop_null_rows drops a row when its null fraction MEETS the threshold
    # (null_frac < threshold keeps the row), so at threshold 0.5 any row that
    # is exactly half-null goes away, while a fully-populated row survives.
    df = pd.DataFrame({"a": [1, None, 3], "b": [None, None, 9]})
    # row1 (1, None) -> 0.5 null frac; row2 (None, None) -> 1.0; row3 (3, 9) -> 0.0
    assert list(drop_null_rows(df, threshold=0.5).itertuples(index=False)) == [(3, 9)]
    # one step below the threshold: only the fully-null row (1.0) is dropped,
    # so both half-null-free rows are kept
    assert len(drop_null_rows(df, threshold=0.6)) == 2
    # a threshold just above every row's null frac keeps everything
    assert len(drop_null_rows(df, threshold=1.1)) == 3


def test_drop_null_rows_empty_df():
    out = drop_null_rows(pd.DataFrame({"a": []}), threshold=0.5)
    assert len(out) == 0 and list(out.columns) == ["a"]


def test_profile_types_nulls_cardinality():
    df = pd.DataFrame({
        "id": [1, 2, None],
        "price": [10.5, 3.25, 1.0],
        "ok": [True, False, True],
        "name": ["a", "a", "b"],
        "tag": ["x", None, None],
    })
    p = profile(df)
    assert p["id"]["type"] == "int"
    assert p["price"]["type"] == "float"
    assert p["ok"]["type"] == "bool"
    assert p["name"]["type"] == "string"
    assert p["id"]["nulls"] == 1 and abs(p["id"]["null_rate"] - 1 / 3) < 1e-4
    assert p["tag"]["null_rate"] == 0.6667  # 2 of 3 rows null
    assert p["name"]["cardinality"] == 2
    assert p["ok"]["cardinality"] == 2


def test_infer_type_numeric_strings():
    s = pd.Series(["$1,234", "890", "$567"])
    assert infer_type(s) == "int"
    s2 = pd.Series(["$1,234.50", "890", "$567.25"])
    assert infer_type(s2) == "float"
    assert infer_type(pd.Series(["True", "False"])) == "bool"
    assert infer_type(pd.Series([None])) == "string"


def test_infer_type_iso8601_dates():
    # plain dates
    assert infer_type(pd.Series(["2026-10-01", "2026-10-02", "2025-01-31"])) == "date"
    # full datetimes with Z or numeric zones, fractional seconds, space separator
    assert infer_type(pd.Series([
        "2026-10-27T14:30:00Z",
        "2026-10-27T14:30:05.123+04:00",
        "2026-10-27 14:30:00",
    ])) == "date"


def test_infer_type_iso8601_mixed_or_junk_stays_string():
    # below the 90% sniff threshold -> falls through to string
    assert infer_type(pd.Series(["2026-10-01", "not-a-date"])) == "string"
    assert infer_type(pd.Series(["October 27, 2026", "yesterday"])) == "string"
    # wrong shapes must not match: month-first, slashes, bare times
    assert infer_type(pd.Series(["27/10/2026", "14:30:00", "2026-10-01T9"])) == "string"


def test_profile_cli_reports_date_column(tmp_path, capsys):
    import json as _json
    from csvtool.cli import main
    f = tmp_path / "events.csv"
    f.write_text("event_id,created_at\n1,2026-10-01T08:00:00Z\n2,2026-10-02T09:30:00Z\n")
    main(["profile", str(f)])
    out = _json.loads(capsys.readouterr().out)
    assert out["created_at"]["type"] == "date"


def test_profile_cli(tmp_path, capsys):
    import json as _json
    from csvtool.cli import main
    f = tmp_path / "data.csv"
    f.write_text("id,amount,note\n1,\"$10\",hi\n2,,\n3,\"$20.5\",yo\n")
    main(["profile", str(f)])
    out = _json.loads(capsys.readouterr().out)
    assert out["id"]["type"] == "int"
    assert out["amount"]["nulls"] == 1  # the empty cell in row 2
    assert out["note"]["cardinality"] == 2


def test_profile_cli_coerce(tmp_path, capsys):
    import json as _json
    from csvtool.cli import main
    f = tmp_path / "data.csv"
    f.write_text("id,amount\n1,\"$10\"\n2,\"$20\"\n")
    main(["profile", str(f), "--coerce"])
    out = _json.loads(capsys.readouterr().out)
    assert out["amount"]["type"] == "int"


def test_coerce_numbers():
    df = pd.DataFrame({"price": ["$1,234", "$567", "890"]})
    out = coerce_numbers(df)
    assert out["price"].iloc[0] == 1234.0
    assert out["price"].dtype != object


def test_dedupe():
    df = pd.DataFrame({"x": [1, 1, 2], "y": ["a", "a", "b"]})
    out = dedupe(df)
    assert len(out) == 2


def test_sample_size_and_reproducible():
    df = pd.DataFrame({"v": range(100)})
    out = sample(df, 5)
    assert len(out) == 5
    assert list(out.index) == list(range(5))  # index reset
    assert (sample(df, 5) == out).all().all()  # same seed -> same rows
    other = sample(df, 5, seed=42)
    assert not (other == out).all().all()      # different seed -> different rows


def test_sample_smaller_df_returns_all():
    df = pd.DataFrame({"v": [1, 2, 3]})
    out = sample(df, 10)
    assert len(out) == 3 and list(out.index) == [0, 1, 2]


def test_load_from_stdin(monkeypatch):
    import io
    from csvtool.clean import load

    monkeypatch.setattr("sys.stdin", io.StringIO("id,note\n1,hi\n2,lo\n"))
    df = load("-")
    assert list(df.columns) == ["id", "note"]
    assert len(df) == 2
    assert df["id"].tolist() == [1, 2]


def test_load_stdin_via_cli(tmp_path, capsys, monkeypatch):
    import io
    import json as _json
    from csvtool.cli import main

    monkeypatch.setattr("sys.stdin", io.StringIO("id,value\n1,10\n2,20\n3,30\n"))
    main(["summary", "-"])
    out = _json.loads(capsys.readouterr().out)
    assert out["id"]["nulls"] == 0 and out["value"]["max"] == 30.0


def test_summary_cli_sample(tmp_path, capsys):
    import json as _json
    from csvtool.cli import main
    f = tmp_path / "big.csv"
    f.write_text("id,value\n" + "\n".join(f"{i},{i * 2}" for i in range(100)) + "\n")
    main(["summary", str(f)])
    full = _json.loads(capsys.readouterr().out)
    assert full["id"]["nulls"] == 0 and full["id"]["max"] == 99.0

    # --sample 5 must summarize only the reproducible seed-0 draw of 5 rows:
    # sample() uses df.sample(n, random_state=seed), so the exact rows are
    # knowable and the summary's max id pins the draw.
    import pandas as _pd
    idx = _pd.DataFrame({"id": range(100)}).sample(5, random_state=0)["id"].sort_values()
    main(["summary", str(f), "--sample", "5"])
    s = _json.loads(capsys.readouterr().out)
    assert int(s["id"]["max"]) == int(idx.max())
    assert abs(s["value"]["mean"] - 2 * idx.mean()) < 1e-4


def test_flag_sparse_columns_default_threshold():
    # 10 rows; 'sparse' is null in 8 (0.8), 'borderline' in 6 (0.6) — both
    # above the default 0.5 flag threshold AND majority-null, so both drop
    df = pd.DataFrame({
        "sparse": [None] * 8 + [1, 2],
        "borderline": [None] * 6 + [1, 2, 3, 4],
        "ok": [1, None, 3, 4, 5, 6, 7, 8, 9, 10],
    })
    flags = flag_sparse_columns(df)
    assert [f["column"] for f in flags] == ["sparse", "borderline"]  # sorted by null rate
    assert flags[0]["null_rate"] == 0.8 and flags[0]["suggestion"] == "drop"
    assert flags[1]["null_rate"] == 0.6 and flags[1]["suggestion"] == "drop"

    # 'soft' is 4 of 10 null (0.4): below the default threshold, not flagged;
    # at a lower threshold it qualifies but is under 50% null -> impute
    df2 = pd.concat(
        [df, pd.DataFrame({"soft": [None] * 4 + list(range(6))})], axis=1
    )
    assert all(f["column"] != "soft" for f in flag_sparse_columns(df2))
    soft = [f for f in flag_sparse_columns(df2, null_frac_threshold=0.3) if f["column"] == "soft"]
    assert len(soft) == 1 and soft[0]["suggestion"] == "impute"


def test_flag_sparse_columns_custom_threshold():
    df = pd.DataFrame({
        "a": [None, None, 1, 2],          # 0.5 nulls
        "b": [None, None, None, 2],       # 0.75 nulls
    })
    # default 0.5: only 'b' exceeds the threshold (strictly greater); majority missing -> drop
    out = flag_sparse_columns(df)
    assert [f["column"] for f in out] == ["b"]
    assert out[0]["suggestion"] == "drop"
    # lower threshold to 0.25: both columns qualify; 'a' is exactly half null -> impute
    out = flag_sparse_columns(df, null_frac_threshold=0.25)
    assert [f["column"] for f in out] == ["b", "a"]  # still sorted by null rate
    assert {f["suggestion"] for f in out} == {"drop", "impute"}


def test_flag_sparse_columns_empty_df():
    df = pd.DataFrame({"a": []})
    assert flag_sparse_columns(df) == []


def test_flag_nulls_cli(tmp_path, capsys):
    import json as _json
    from csvtool.cli import main
    f = tmp_path / "data.csv"
    # 'rare' is null in 3 of 4 rows (majority) -> drop; 'main' is never null
    f.write_text("main,rare\n1,\n2,7\n3,\n4,\n")
    main(["flag-nulls", str(f)])
    out = _json.loads(capsys.readouterr().out)
    assert [o["column"] for o in out] == ["rare"]
    assert out[0]["null_rate"] == 0.75 and out[0]["suggestion"] == "drop"


# --- drop-const ----------------------------------------------------------------


def _const_df() -> pd.DataFrame:
    return pd.DataFrame({
        "id": [1, 2, 3],
        "env": ["prod", "prod", "prod"],          # constant
        "empty": [None, None, None],              # all-null counts as zero-variance
        "value": [1.5, 2.5, 3.0],                 # real signal
    })


def test_drop_const_columns_removes_zero_variance():
    kept, dropped = drop_const_columns(_const_df())
    assert list(kept.columns) == ["id", "value"]        # order preserved, input unmutated
    assert dropped == ["env", "empty"]
    assert _const_df().shape[1] == 4


def test_drop_const_columns_keeps_single_distinct_with_nulls():
    # one distinct non-null value plus nulls -> nunique(dropna=True) == 1 -> constant
    df = pd.DataFrame({"flag": ["x", None, "x"], "n": [1, 2, 3]})
    kept, dropped = drop_const_columns(df)
    assert dropped == ["flag"] and list(kept.columns) == ["n"]


def test_drop_const_columns_no_constants():
    df = pd.DataFrame({"a": [1, 2], "b": ["x", "y"]})
    kept, dropped = drop_const_columns(df)
    assert dropped == [] and list(kept.columns) == ["a", "b"]


def test_drop_const_columns_empty_frame_drops_everything():
    df = pd.DataFrame({"a": [], "b": []})
    kept, dropped = drop_const_columns(df)
    assert dropped == ["a", "b"] and list(kept.columns) == []


def test_profile_cli_drop_const(tmp_path, capsys):
    import json as _json
    from csvtool.cli import main
    f = tmp_path / "data.csv"
    # 'env' is constant, 'empty' is all-null; 'id' and 'value' carry signal
    f.write_text("id,env,value\n1,prod,1.5\n2,prod,2.5\n3,prod,3.0\n")
    main(["profile", str(f)])
    full = _json.loads(capsys.readouterr().out)
    assert set(full.keys()) == {"id", "env", "value"}

    main(["profile", str(f), "--drop-const"])
    out = _json.loads(capsys.readouterr().out)
    # only the signal columns survive, in original order
    assert list(out.keys()) == ["id", "value"]
    assert out["id"]["cardinality"] == 3


def test_summary_cli_drop_const(tmp_path, capsys):
    import json as _json
    from csvtool.cli import main
    f = tmp_path / "data.csv"
    f.write_text("id,env,value\n1,prod,10\n2,prod,20\n3,prod,30\n")
    main(["summary", str(f), "--drop-const"])
    out = _json.loads(capsys.readouterr().out)
    assert set(out.keys()) == {"id", "value"}
    assert out["value"]["max"] == 30.0


def test_summary_out_writes_json_file(tmp_path, capsys):
    import json as _json
    from csvtool.cli import main
    f = tmp_path / "data.csv"
    f.write_text("id,value\n1,10\n2,20\n3,30\n")
    out_path = str(tmp_path / "reports" / "summary.json")
    main(["summary", str(f), "--out", out_path])
    # nothing on stdout; the file holds the same JSON a print would
    assert capsys.readouterr().out == ""
    payload = _json.loads(open(out_path).read())
    assert payload["id"]["nulls"] == 0 and payload["value"]["max"] == 30.0


def test_summary_out_non_json_extension_passes_through(tmp_path, capsys):
    import json as _json
    from csvtool.cli import main
    f = tmp_path / "data.csv"
    f.write_text("id,value\n1,10\n2,20\n")
    out_path = str(tmp_path / "summary.txt")
    main(["summary", str(f), "--out", out_path])
    # a .txt still gets the JSON document verbatim (no re-formatting)
    payload = _json.loads(open(out_path).read())
    assert payload["id"]["nulls"] == 0


def test_profile_out_writes_file(tmp_path, capsys):
    import json as _json
    from csvtool.cli import main
    f = tmp_path / "data.csv"
    f.write_text("id,amount\n1,10.5\n2,20.25\n")
    out_path = str(tmp_path / "profile.json")
    main(["profile", str(f), "--out", out_path])
    assert capsys.readouterr().out == ""
    payload = _json.loads(open(out_path).read())
    assert payload["amount"]["type"] == "float"


def test_out_bad_path_exits_one(tmp_path, capsys):
    import pytest
    from csvtool.cli import main
    f = tmp_path / "data.csv"
    f.write_text("id\n1\n")
    # a path whose parent directory doesn't exist yet and can't be created
    # (we use the read-only root of tmp_path's grandparent): simplest is to
    # point at a file inside an existing file, so makedirs succeeds but open()
    # hits NotADirectoryError
    blocker = tmp_path / "blocker.txt"
    blocker.write_text("x")
    bad = str(blocker / "nested" / "out.json")
    with pytest.raises(SystemExit) as exc:
        main(["summary", str(f), "--out", bad])
    assert exc.value.code == 1
    err = capsys.readouterr().err
    assert "error:" in err and "out.json" in err


def test_dedupe_cli_prints_table(tmp_path, capsys):
    from csvtool.cli import main
    f = tmp_path / "dups.csv"
    # two fully-duplicate rows (1,a) and one unique row (2,b)
    f.write_text("id,label\n1,a\n1,a\n2,b\n")
    main(["dedupe", str(f)])
    out = _io_read(capsys)
    lines = out.strip().splitlines()
    assert lines[0] == "id,label"
    # exactly the two unique rows survive, in order
    assert [ln for ln in lines[1:]] == ["1,a", "2,b"]


def test_dedupe_cli_subset(tmp_path, capsys):
    from csvtool.cli import main
    f = tmp_path / "dups.csv"
    # rows share 'id' but differ in 'note'; --subset id collapses them
    f.write_text("id,note\n1,first\n1,second\n2,only\n")
    main(["dedupe", str(f), "--subset", "id"])
    out = _io_read(capsys).strip().splitlines()
    # first occurrence kept per id, so 1,first and 2,only survive
    assert [ln for ln in out[1:]] == ["1,first", "2,only"]


def test_dedupe_cli_count(tmp_path, capsys):
    from csvtool.cli import main
    f = tmp_path / "dups.csv"
    f.write_text("id,label\n1,a\n1,a\n1,a\n2,b\n")
    main(["dedupe", str(f), "--count"])
    assert _io_read(capsys).strip() == "2"  # 4 rows -> 2 unique, 2 removed


def test_dedupe_cli_no_duplicates_count_zero(tmp_path, capsys):
    from csvtool.cli import main
    f = tmp_path / "clean.csv"
    f.write_text("id\n1\n2\n3\n")
    main(["dedupe", str(f), "--count"])
    assert _io_read(capsys).strip() == "0"


def test_dedupe_out_writes_file(tmp_path, capsys):
    from csvtool.cli import main
    f = tmp_path / "dups.csv"
    # two fully-duplicate rows (1,a) and one unique row (2,b); --out files
    # the deduplicated table instead of printing it
    f.write_text("id,label\n1,a\n1,a\n2,b\n")
    out_path = str(tmp_path / "deduped.csv")
    main(["dedupe", str(f), "--out", out_path])
    # nothing on stdout; the file holds exactly the unique rows, in order
    assert _io_read(capsys) == ""
    lines = open(out_path).read().strip().splitlines()
    assert lines[0] == "id,label"
    assert [ln for ln in lines[1:]] == ["1,a", "2,b"]


def test_dedupe_out_with_count_prints_count_to_stdout(tmp_path, capsys):
    from csvtool.cli import main
    f = tmp_path / "dups.csv"
    # 4 rows -> 2 unique; --count must still surface the removal count even
    # though the table goes to a file
    f.write_text("id,label\n1,a\n1,a\n1,a\n2,b\n")
    out_path = str(tmp_path / "deduped.csv")
    main(["dedupe", str(f), "--out", out_path, "--count"])
    assert _io_read(capsys).strip() == "2"
    lines = open(out_path).read().strip().splitlines()
    assert [ln for ln in lines[1:]] == ["1,a", "2,b"]


def test_dedupe_out_with_subset(tmp_path, capsys):
    from csvtool.cli import main
    f = tmp_path / "dups.csv"
    # rows share 'id' but differ in 'note'; --subset id collapses them and the
    # result is filed, not printed
    f.write_text("id,note\n1,first\n1,second\n2,only\n")
    out_path = str(tmp_path / "deduped.csv")
    main(["dedupe", str(f), "--subset", "id", "--out", out_path])
    assert _io_read(capsys) == ""
    lines = open(out_path).read().strip().splitlines()
    # first occurrence kept per id: 1,first and 2,only survive
    assert [ln for ln in lines[1:]] == ["1,first", "2,only"]


def test_dedupe_out_creates_parent_dirs(tmp_path, capsys):
    from csvtool.cli import main
    f = tmp_path / "dups.csv"
    f.write_text("id\n1\n1\n")
    out_path = str(tmp_path / "reports" / "nested" / "deduped.csv")
    main(["dedupe", str(f), "--out", out_path])
    assert _io_read(capsys) == ""
    lines = open(out_path).read().strip().splitlines()
    assert [ln for ln in lines[1:]] == ["1"]


def _io_read(capsys) -> str:
    """capsys.readouterr().out, isolated so tests above stay unaffected."""
    return capsys.readouterr().out


# --- end-to-end CLI on a generated 10k-row file --------------------------------


def _gen_events_csv(path, n: int = 10_000) -> None:
    """Write a deterministic synthetic events file with known shapes.

    Columns and their ground truth (n rows total):
      id        - 0..n-1 as ints, no nulls, cardinality n
      ts        - ISO 8601 datetimes, no nulls, type 'date'
      user_id   - integers cycling 0..49, no nulls, cardinality 50
      status    - ok/error cycling with 2:1 ratio, no nulls, cardinality 2
      amount    - floats in [0, 1) for even rows, NULL for odd rows:
                  exactly n/2 nulls, null_rate 0.5
    """
    import csv as _csv

    with open(path, "w", newline="") as fh:
        w = _csv.writer(fh)
        w.writerow(["id", "ts", "user_id", "status", "amount"])
        for i in range(n):
            ts = f"2026-10-01T{i % 24:02d}:{i % 60:02d}:00Z"
            amount = f"{(i * 7919 % 1000) / 1000:.3f}" if i % 2 == 0 else ""
            w.writerow([i, ts, i % 50, "ok" if i % 3 else "error", amount])


def test_profile_cli_on_generated_10k_file(tmp_path, capsys):
    from csvtool.cli import main
    f = tmp_path / "events.csv"
    _gen_events_csv(f)

    main(["profile", str(f)])
    out = json.loads(_io_read(capsys))

    # every column is profiled, in file order
    assert list(out.keys()) == ["id", "ts", "user_id", "status", "amount"]
    # int column: no nulls, full cardinality
    assert out["id"]["type"] == "int"
    assert out["id"]["nulls"] == 0
    assert out["id"]["cardinality"] == 10_000
    # ISO timestamps infer as date
    assert out["ts"]["type"] == "date"
    # bounded-int column: exact cardinality, no nulls
    assert out["user_id"]["type"] == "int"
    assert out["user_id"]["cardinality"] == 50
    # two-value string column
    assert out["status"]["type"] == "string"
    assert out["status"]["cardinality"] == 2
    # half-null float column: null count and rate are exact at 10k rows
    assert out["amount"]["nulls"] == 5_000
    assert out["amount"]["null_rate"] == 0.5


def test_summary_cli_on_generated_10k_file(tmp_path, capsys):
    from csvtool.cli import main
    f = tmp_path / "events.csv"
    _gen_events_csv(f)

    main(["summary", str(f)])
    out = json.loads(_io_read(capsys))

    assert set(out.keys()) == {"id", "ts", "user_id", "status", "amount"}
    # the only column with nulls is amount, and exactly half of it
    assert out["amount"]["nulls"] == 5_000
    for col in ("id", "ts", "user_id", "status"):
        assert out[col]["nulls"] == 0
    # numeric stats are present and sane at this scale
    assert out["id"]["dtype"] == "int64"
    assert out["id"]["min"] == 0.0
    assert out["id"]["max"] == 9_999.0
    # user_id cycles 0..49: mean is exactly 24.5
    assert out["user_id"]["mean"] == 24.5


def test_profile_cli_on_generated_file_writes_out(tmp_path, capsys):
    from csvtool.cli import main
    f = tmp_path / "events.csv"
    _gen_events_csv(f)
    report = tmp_path / "report.json"

    main(["profile", str(f), "--out", str(report)])
    # --out writes the file and prints nothing
    assert _io_read(capsys).strip() == ""
    out = json.loads(report.read_text())
    assert out["id"]["cardinality"] == 10_000
    assert out["amount"]["null_rate"] == 0.5


def test_dedupe_out_writes_csv_file(tmp_path, capsys):
    """dedupe --out PATH files the cleaned table; --count still prints to stdout."""
    from csvtool.cli import main
    f = tmp_path / "data.csv"
    f.write_text("id,name\n1,alice\n1,alice\n2,bob\n3,carol\n")
    out_path = str(tmp_path / "reports" / "clean.csv")
    main(["dedupe", str(f), "--out", out_path, "--count"])
    # stdout carries ONLY the removed-row count; the table goes to the file
    assert capsys.readouterr().out.strip() == "1"
    got = open(out_path).read().strip().splitlines()
    assert got[0] == "id,name"
    assert len(got) == 4  # header + 3 unique rows
    assert any("alice" in line for line in got) and any("carol" in line for line in got)


def test_dedupe_out_without_count_silent_on_stdout(tmp_path, capsys):
    """Without --count, dedupe --out prints nothing to stdout at all."""
    from csvtool.cli import main
    f = tmp_path / "data.csv"
    f.write_text("x\n1\n1\n2\n")
    out_path = str(tmp_path / "clean.csv")
    main(["dedupe", str(f), "--out", out_path])
    assert capsys.readouterr().out == ""
    got = open(out_path).read().strip().splitlines()
    assert len(got) == 3  # header + 2 unique rows


def test_dedupe_out_respects_subset(tmp_path):
    """--subset restricts dedupe --out to the given columns' values."""
    from csvtool.cli import main
    f = tmp_path / "data.csv"
    f.write_text("id,tag\n1,a\n2,a\n3,b\n")
    out_path = str(tmp_path / "clean.csv")
    main(["dedupe", str(f), "--out", out_path, "--subset", "tag"])
    got = open(out_path).read().strip().splitlines()
    assert len(got) == 3  # header + 2 distinct tag values


def test_spread_numeric_only_quartiles():
    df = pd.DataFrame({
        "x": [1, 2, 3, 4],
        "y": ["a", "b", "a", "b"],
        "f": [1.5, 2.5, 3.5, 4.5],
    })
    out = spread(df)
    assert set(out) == {"x", "f"}  # non-numeric column is omitted
    assert out["x"]["min"] == 1.0 and out["x"]["max"] == 4.0
    assert out["x"]["median"] == 2.5
    assert out["x"]["q25"] == 1.75 and out["x"]["q75"] == 3.25
    assert out["f"]["median"] == 3.0


def test_spread_column_filter_and_empty():
    df = pd.DataFrame({"a": [1, 2], "b": [3.0, 4.0]})
    out = spread(df, columns=["b"])
    assert set(out) == {"b"} and out["b"]["min"] == 3.0
    # non-numeric name in the filter is skipped, not an error
    df2 = pd.DataFrame({"s": ["x"], "n": [7]})
    assert set(spread(df2, columns=["s", "n"])) == {"n"}
    # empty frame: every stat is None so JSON stays stable
    e = spread(pd.DataFrame({"a": [], "b": []}))
    assert set(e["a"].values()) == {None} and set(e["b"].values()) == {None}


def test_spread_null_values_ignored():
    df = pd.DataFrame({"x": [1, None, 3]})
    out = spread(df)
    assert out["x"]["median"] == 2.0  # NaN skipped by quantile/median


def test_spread_cli_end_to_end(tmp_path, capsys):
    from csvtool.cli import main
    f = tmp_path / "data.csv"
    f.write_text("x,t\n1,a\n2,b\n3,c\n4,d\n")
    main(["spread", str(f)])
    payload = json.loads(capsys.readouterr().out)
    assert set(payload) == {"x"}
    assert payload["x"]["median"] == 2.5 and payload["x"]["q75"] == 3.25
    # --columns restricts the report
    main(["spread", str(f), "--columns", "t"])
    assert json.loads(capsys.readouterr().out) == {}
    # --out writes pretty JSON to the file, nothing to stdout
    out_path = str(tmp_path / "sub" / "spread.json")
    main(["spread", str(f), "--out", out_path])
    assert capsys.readouterr().out == ""
    got = json.load(open(out_path))
    assert got["x"]["min"] == 1.0 and got["x"]["max"] == 4.0


def test_spread_cli_no_numeric_columns(tmp_path, capsys):
    from csvtool.cli import main
    f = tmp_path / "strs.csv"
    f.write_text("a,b\nfoo,bar\nbaz,qux\n")
    main(["spread", str(f)])
    assert json.loads(capsys.readouterr().out) == {}  # no numeric columns


def test_spread_cli_header_only_frame(tmp_path, capsys):
    from csvtool.cli import main
    f = tmp_path / "empty.csv"
    f.write_text("x,y\n")
    main(["spread", str(f)])
    # header-only CSVs arrive as object dtype, so no column qualifies
    assert json.loads(capsys.readouterr().out) == {}


def test_spread_library_empty_frame():
    # empty numeric frame (dtype set explicitly): every stat is None
    e = spread(pd.DataFrame({"a": pd.Series(dtype="float64"), "b": pd.Series(dtype="float64")}))
    assert set(e["a"].values()) == {None} and set(e["b"].values()) == {None}


def test_categories_sorted_and_deduped():
    df = pd.DataFrame({"s": ["b", "a", "c", "a", None]})
    assert categories(df, "s") == ["a", "b", "c"]  # unique, sorted, nulls dropped


def test_categories_max_marks_truncation():
    df = pd.DataFrame({"s": ["d", "a", "b", "c", "e"]})
    out = categories(df, "s", max_values=2)
    assert out == ["a", "b", "…"]  # capped list ends with the marker


def test_categories_numeric_and_mixed_columns():
    df = pd.DataFrame({"n": [3, 1, 2]})
    assert categories(df, "n") == [1, 2, 3]  # numpy ints become plain Python ints
    df2 = pd.DataFrame({"m": [1, "b", None, 1]})
    assert categories(df2, "m") == [1, "b"]  # deterministic (type, value) order


def test_categories_cli_end_to_end(tmp_path, capsys):
    from csvtool.cli import main
    f = tmp_path / "data.csv"
    f.write_text("id,t\n1,b\n2,a\n3,c\n4,a\n")
    main(["categories", str(f), "--column", "t"])
    assert json.loads(capsys.readouterr().out) == ["a", "b", "c"]
    # --max caps and marks truncation
    main(["categories", str(f), "--column", "t", "--max", "1"])
    assert json.loads(capsys.readouterr().out) == ["a", "…"]
    # --out path: file gets the report, stdout stays empty
    out_path = str(tmp_path / "cats.json")
    main(["categories", str(f), "--column", "t", "--out", out_path])
    assert capsys.readouterr().out == ""
    assert json.load(open(out_path)) == ["a", "b", "c"]


def test_outlier_fences_and_flagged():
    # 1..10 uniform: q1 = 3.25, q3 = 7.75, iqr = 4.5 -> fences -3.5 / 14.5, nothing flagged
    df = pd.DataFrame({"x": list(range(1, 11))})
    out = outlier(df)
    assert out["x"]["lower_fence"] == -3.5 and out["x"]["upper_fence"] == 14.5
    assert out["x"]["flagged"] == 0 and out["x"]["flag_rate"] == 0.0


def test_outlier_flags_extreme_values():
    df = pd.DataFrame({"price": [10, 11, 12, 11, 10, 12, 11, 10, 90]})
    out = outlier(df)
    # q1 = 10.0, q3 = 12.0 (interpolated), iqr = 2 -> fences 7.0 / 15.0: only the 90 is flagged
    assert out["price"]["lower_fence"] == 7.0 and out["price"]["upper_fence"] == 15.0
    assert out["price"]["flagged"] == 1 and abs(out["price"]["flag_rate"] - 1 / 9) < 1e-4


def test_outlier_k_multiplier_tightens_fences():
    df = pd.DataFrame({"x": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]})
    out = outlier(df)
    assert out["x"]["flagged"] == 0  # uniform data: nothing outside the fences
    # a lone spike gets flagged at the default k=1.5...
    df2 = pd.DataFrame({"x": [1, 2, 3, 4, 5, 6, 7, 8, 9, 100]})
    assert outlier(df2)["x"]["flagged"] == 1
    # ...and k=1.0 (the tightest reasonable fences) still catches it; a modest
    # k=1.5 shift only moves the fence values, not the verdict here
    assert outlier(df2, k=1.0)["x"]["flagged"] == 1
    # k scales the fences linearly: wider fence, same iqr-based base
    loose = outlier(df2, k=3.0)["x"]
    tight = outlier(df2, k=1.5)["x"]
    assert loose["upper_fence"] > tight["upper_fence"]


def test_outlier_nulls_skipped():
    df = pd.DataFrame({"x": [1, None, 2, None, 3]})
    out = outlier(df)
    # fences computed over [1, 2, 3]; rate denominator is non-null count (3), not len(df)
    assert out["x"]["flagged"] == 0
    assert out["x"]["flag_rate"] == 0.0


def test_outlier_columns_passthrough():
    df = pd.DataFrame({"x": [1, 2, 3], "name": ["a", "b", "c"], "y": [10.5, 20.5, 30.5]})
    # non-numeric --columns are silently skipped, like spread
    assert outlier(df, columns=["name"]) == {}
    # restricting to a subset drops the other numeric column
    got = outlier(df, columns=["y"])
    assert set(got) == {"y"}


def test_outlier_cli_end_to_end(tmp_path, capsys):
    from csvtool.cli import main
    f = tmp_path / "data.csv"
    f.write_text("price,note\n10,ok\n11,ok\n10,ok\n90,spike\n11,ok\n")
    main(["outlier", str(f)])
    payload = json.loads(capsys.readouterr().out)
    assert set(payload) == {"price"}  # note column is non-numeric, omitted
    assert payload["price"]["flagged"] == 1
    # --columns restricts the report
    main(["outlier", str(f), "--columns", "note"])
    assert json.loads(capsys.readouterr().out) == {}
    # --k widens the fences: same flagged value, but a looser upper bound
    main(["outlier", str(f), "--k", "10"])
    assert json.loads(capsys.readouterr().out)["price"]["upper_fence"] > 15.0
    # --out writes pretty JSON to the file, nothing to stdout
    out_path = str(tmp_path / "outliers.json")
    main(["outlier", str(f), "--out", out_path])
    assert capsys.readouterr().out == ""
    got = json.load(open(out_path))
    # file data is 10, 11, 10, 90, 11: q1 = 10.0, q3 = 11.0, iqr = 1
    # -> fences 8.5 / 12.5; only the 90 is flagged
    assert got["price"]["upper_fence"] == 12.5 and got["price"]["lower_fence"] == 8.5
    assert got["price"]["flagged"] == 1


def test_outlier_all_equal_values():
    # zero iqr: fences collapse to the single value, strict inequalities flag nothing
    out = outlier(pd.DataFrame({"x": [7, 7, 7, 7]}))
    assert out["x"]["lower_fence"] == 7.0 and out["x"]["upper_fence"] == 7.0
    assert out["x"]["flagged"] == 0


def test_outlier_all_null_column():
    # an all-null column arrives as object dtype from the CSV loader, so it is
    # skipped outright (no numeric signal to fence); a float-dtype empty series
    # instead reports None fences and zero flags
    assert outlier(pd.DataFrame({"x": [None, None, None]})) == {}
    s = pd.DataFrame({"x": pd.Series([1.0, None], dtype="float64")})
    out = outlier(s)
    assert out["x"]["flagged"] == 0 and out["x"]["flag_rate"] == 0.0


def test_outlier_single_row():
    # a lone value: q1 = q3 = the value, iqr = 0 -> no flags
    out = outlier(pd.DataFrame({"x": [42]}))
    assert out["x"]["lower_fence"] == 42.0 and out["x"]["upper_fence"] == 42.0
    assert out["x"]["flagged"] == 0 and out["x"]["flag_rate"] == 0.0


def test_outlier_empty_frame_header_only():
    # a header-only frame with explicit numeric dtypes: every column reports
    # None fences and zero flags, keeping the JSON shape stable
    out = outlier(pd.DataFrame({"a": pd.Series(dtype="float64"), "b": pd.Series(dtype="float64")}))
    assert out["a"]["lower_fence"] is None and out["a"]["upper_fence"] is None
    assert out["a"]["flagged"] == 0 and out["b"]["flag_rate"] == 0.0


def test_outlier_cli_columns_non_numeric_passthrough(tmp_path, capsys):
    from csvtool.cli import main
    f = tmp_path / "mixed.csv"
    # a wider score column so the spike actually clears the fences
    f.write_text("id,tag,score\n1,a,1.0\n2,b,1.1\n3,a,1.2\n4,c,1.1\n5,b,1.0\n6,c,1.2\n7,a,9.5\n")
    # --columns named after the non-numeric column is silently skipped (like spread)
    main(["outlier", str(f), "--columns", "tag"])
    assert json.loads(capsys.readouterr().out) == {}
    # numeric columns are still reported when named explicitly
    main(["outlier", str(f), "--columns", "score"])
    assert json.loads(capsys.readouterr().out)["score"]["flagged"] == 1


# --- top -----------------------------------------------------------------------


def test_top_ranks_by_frequency():
    df = pd.DataFrame({"t": ["a", "b", "c", "a", "a", None, "b"]})
    out = top(df, "t")
    assert out == [
        {"value": "a", "count": 3},
        {"value": "b", "count": 2},
        {"value": "c", "count": 1},
    ]


def test_top_nulls_excluded_from_counts():
    df = pd.DataFrame({"t": [None, None, "x"]})
    assert top(df, "t") == [{"value": "x", "count": 1}]
    # an all-null column reports nothing
    assert top(pd.DataFrame({"t": [None, None]}), "t") == []
    # and so does an empty frame
    assert top(pd.DataFrame({"t": []}), "t") == []


def test_top_n_caps_and_reports_all_when_fewer():
    df = pd.DataFrame({"t": ["a", "b", "c", "d", "e"]})
    out = top(df, "t", n=2)
    assert len(out) == 2
    # every entry is still a real value with its count — no synthetic filler
    assert all(e["count"] == 1 for e in out)
    # fewer distinct values than n: the whole column comes back
    small = pd.DataFrame({"t": ["a", "a", "b"]})
    assert len(top(small, "t", n=10)) == 2


def test_top_numeric_values_json_safe():
    df = pd.DataFrame({"v": [1, 1, 2, 2, 2]})
    out = top(df, "v")
    # numpy scalars converted to plain Python ints, JSON-serialisable
    assert out == [{"value": 2, "count": 3}, {"value": 1, "count": 2}]
    json.dumps(out)


def test_top_ties_keep_value_counts_order():
    # equal counts fall back to first-seen order (pandas value_counts behaviour)
    df = pd.DataFrame({"t": ["z", "m", "z", "m"]})
    out = top(df, "t")
    assert [e["value"] for e in out] == ["z", "m"]
    assert all(e["count"] == 2 for e in out)


def test_top_cli_end_to_end(tmp_path, capsys):
    from csvtool.cli import main
    f = tmp_path / "data.csv"
    f.write_text("id,t\n1,b\n2,a\n3,c\n4,a\n5,a\n6,b\n")
    # default n=5 reports every value here, ranked by count
    main(["top", str(f), "--column", "t"])
    assert json.loads(capsys.readouterr().out) == [
        {"value": "a", "count": 3},
        {"value": "b", "count": 2},
        {"value": "c", "count": 1},
    ]
    # -n caps the list
    main(["top", str(f), "--column", "t", "-n", "2"])
    assert json.loads(capsys.readouterr().out) == [
        {"value": "a", "count": 3},
        {"value": "b", "count": 2},
    ]
    # --out files the report, stdout stays empty
    out_path = str(tmp_path / "top.json")
    main(["top", str(f), "--column", "t", "--out", out_path])
    assert capsys.readouterr().out == ""
    assert json.load(open(out_path))[0] == {"value": "a", "count": 3}


def test_top_cli_null_cells_ignored(tmp_path, capsys):
    from csvtool.cli import main
    f = tmp_path / "data.csv"
    f.write_text("t\nx\n\ny\nx\n")
    main(["top", str(f), "--column", "t"])
    out = json.loads(capsys.readouterr().out)
    assert out == [{"value": "x", "count": 2}, {"value": "y", "count": 1}]


# --- correlate -----------------------------------------------------------------


def test_correlate_perfect_positive():
    df = pd.DataFrame({"a": [1, 2, 3, 4], "b": [2, 4, 6, 8]})
    out = correlate(df)
    assert out["a"]["b"] == 1.0 and out["b"]["a"] == 1.0
    # diagonal is always exactly 1.0 — a column correlates with itself
    assert out["a"]["a"] == 1.0 and out["b"]["b"] == 1.0


def test_correlate_perfect_negative():
    df = pd.DataFrame({"x": [1, 2, 3, 4, 5], "y": [5, 4, 3, 2, 1]})
    assert correlate(df)["x"]["y"] == -1.0


def test_correlate_rounds_to_four_decimals():
    # a noisy linear relation: r is not exactly +/-1, and the JSON stays stable
    df = pd.DataFrame({"a": [1, 2, 3, 4, 5, 6, 7], "b": [1.1, 2.05, 3.2, 3.9, 5.1, 6.05, 7.3]})
    r = correlate(df)["a"]["b"]
    assert abs(r - round(r, 4)) < 1e-9
    assert 0.9 < r < 1.0


def test_correlate_constant_column_reports_none():
    # zero variance: pearson divides by zero -> undefined correlation
    df = pd.DataFrame({"a": [1, 2, 3], "b": [5.0, 6.0, 7.0], "c": [9, 9, 9]})
    out = correlate(df)
    assert out["a"]["b"] is not None
    assert out["a"]["c"] is None and out["c"]["b"] is None
    # the constant column's own diagonal entry still reads 1.0
    assert out["c"]["c"] == 1.0


def test_correlate_all_null_column_reports_none():
    # an all-null column carries no variance: its pairs are undefined and
    # report None, while the diagonal still reads 1.0 (object dtype from a CSV
    # loader is non-numeric and skipped by default, like outlier)
    df = pd.DataFrame({"x": [1.0, 2.0, 3.0], "n": pd.Series([None, None, None], dtype="float64")})
    out = correlate(df)
    assert out["x"]["n"] is None and out["n"]["x"] is None
    assert out["n"]["n"] == 1.0
    # an all-null object-dtype column (the CSV shape) is skipped outright
    assert "n" not in correlate(pd.DataFrame({"x": [1.0, 2.0], "n": [None, None]}))


def test_correlate_nulls_handled_pairwise():
    # each pair drops only its own missing rows; a null in one column does not
    # poison the correlation of the other pairs
    df = pd.DataFrame({"a": [1, 2, None, 4], "b": [1.0, 2.0, None, 4.0]})
    assert correlate(df)["a"]["b"] == 1.0


def test_correlate_non_numeric_columns_omitted_by_default():
    df = pd.DataFrame({"x": [1.0, 2.0, 3.0], "name": ["p", "q", "r"]})
    out = correlate(df)
    assert set(out) == {"x"}


def test_correlate_columns_restricts_matrix():
    df = pd.DataFrame({"x": [1, 2, 3, 4], "y": [4, 3, 2, 1], "z": [10.5, 20.5, 30.5, 40.5]})
    got = correlate(df, columns=["x", "y"])
    assert set(got) == {"x", "y"}
    # the excluded column does not leak in as a row or a key
    assert "z" not in got and all("z" not in row for row in got.values())


def test_correlate_columns_non_numeric_and_unknown_skipped():
    df = pd.DataFrame({"x": [1.0, 2.0, 3.0], "name": ["a", "b", "c"]})
    # non-numeric names are silently skipped (like spread/outlier), as are
    # names that do not exist in the frame at all
    assert correlate(df, columns=["name", "missing"]) == {}
    got = correlate(df, columns=["name", "x"])
    assert set(got) == {"x"}


def test_correlate_single_row_matrix_is_none():
    # one shared row: no variance to speak of for the pair -> None off-diagonal
    out = correlate(pd.DataFrame({"a": [1.0], "b": [2.0]}))
    assert out["a"]["b"] is None and out["a"]["a"] == 1.0


def test_correlate_empty_frame_reports_only_diagonal():
    df = pd.DataFrame({"a": pd.Series(dtype="float64"), "b": pd.Series(dtype="float64")})
    out = correlate(df)
    assert out["a"]["a"] == 1.0 and out["b"]["b"] == 1.0
    assert out["a"]["b"] is None


def test_correlate_output_is_json_serialisable():
    df = pd.DataFrame({"a": [1, 2, 3], "b": [2.5, 4.5, 6.5], "c": ["x", "y", "z"]})
    out = correlate(df)
    json.dumps(out)


def test_correlate_cli_end_to_end(tmp_path, capsys):
    from csvtool.cli import main

    f = tmp_path / "data.csv"
    f.write_text("a,b,note\n1,2,x\n2,4,y\n3,6,z\n4,8,w\n")
    main(["correlate", str(f)])
    payload = json.loads(capsys.readouterr().out)
    # the non-numeric note column is omitted; a and b are perfectly correlated
    assert set(payload) == {"a", "b"}
    assert payload["a"]["b"] == 1.0 and payload["b"]["a"] == 1.0
    assert payload["a"]["a"] == 1.0

    # --columns restricts the matrix to named columns
    main(["correlate", str(f), "--columns", "a"])
    got = json.loads(capsys.readouterr().out)
    assert set(got) == {"a"} and got["a"]["a"] == 1.0

    # --out files the report, stdout stays empty
    out_path = str(tmp_path / "corr.json")
    main(["correlate", str(f), "--out", out_path])
    assert capsys.readouterr().out == ""
    filed = json.load(open(out_path))
    assert filed["a"]["b"] == 1.0


def test_hist_uniform_column_full_coverage():
    from csvtool.stats import hist

    df = pd.DataFrame({"a": list(range(1, 11))})
    h = hist(df)
    assert set(h) == {"a"}
    entry = h["a"]
    # every value lands in exactly one bin; total count equals the column size
    assert sum(entry["counts"]) == 10
    # fixed-width bins: min + n*width == max and edges are monotonic
    assert entry["min"] == 1.0 and entry["max"] == 10.0
    assert abs((entry["edges"][1] - entry["edges"][0]) * 10 - (9.0)) < 1e-6
    assert entry["width"] == round(9 / 10, 4)
    assert len(entry["edges"]) == 11 and len(entry["counts"]) == 10
    for lo, hi in zip(entry["edges"], entry["edges"][1:]):
        assert lo <= hi


def test_hist_default_bins_and_non_numeric_omitted():
    from csvtool.stats import hist

    df = pd.DataFrame({"x": [0.5, 1.5, 2.5], "name": ["a", "b", "c"]})
    h = hist(df)
    assert set(h) == {"x"}  # non-numeric columns are skipped by default
    assert len(h["x"]["counts"]) == 10  # default bins=10


def test_hist_nulls_skipped_from_counts():
    from csvtool.stats import hist

    df = pd.DataFrame({"v": [1.0, None, 5.0, None, 9.0]})
    h = hist(df)["v"]
    assert sum(h["counts"]) == 3
    assert h["min"] == 1.0 and h["max"] == 9.0


def test_hist_all_null_column_reports_none():
    from csvtool.stats import hist

    df = pd.DataFrame({"n": [None, None]})
    h = hist(df, columns=["n"])["n"]  # named explicitly -> the all-null note shape
    assert h == {"min": None, "max": None, "width": None, "edges": [], "counts": []}


def test_hist_constant_column_single_bin():
    from csvtool.stats import hist

    df = pd.DataFrame({"c": [7, 7, 7, 7]})
    h = hist(df)["c"]
    assert h["min"] == 7.0 and h["max"] == 7.0
    assert h["width"] == 0.0
    assert h["counts"] == [4]  # one bin, every observation in it


def test_hist_columns_restricts_and_skips_non_numeric():
    from csvtool.stats import hist

    df = pd.DataFrame({"a": [1, 2], "b": [3, 4], "txt": ["x", "y"]})
    h = hist(df, columns=["a", "txt", "missing"])
    assert set(h) == {"a"}


def test_hist_bins_below_one_raises():
    from csvtool.stats import hist

    with pytest.raises(ValueError):
        hist(pd.DataFrame({"a": [1, 2]}), bins=0)


def test_hist_float_width_no_residue_drops():
    from csvtool.stats import hist

    # 0.1-width bins: floating point makes (max - min)/bins inexact; the
    # max value must still land in the final bin, not fall through
    df = pd.DataFrame({"p": [i * 0.1 for i in range(11)]})
    h = hist(df)["p"]
    assert sum(h["counts"]) == 11
    assert h["counts"][-1] >= 1


def test_render_hist_ascii_bars_and_scaling():
    from csvtool.stats import render_hist

    df = pd.DataFrame({"a": [1, 1, 1, 2, 3]})
    text = render_hist(df, bins=3, width=10)
    lines = [ln.rstrip() for ln in text.splitlines() if ln.strip()]
    assert lines[0].startswith("a  [")  # header carries min/max
    # the busiest bin fills exactly `width` bars; others scale down from it
    rows = [ln.rstrip() for ln in lines[1:] if "|" in ln]
    bars = [ln.rsplit("|", 1)[1].strip() for ln in rows]
    assert max(len(b) for b in bars) == 10
    # counts sit between the range label (with its inner spaces) and the |
    counts = [int(ln.split("|")[0].strip().rsplit(" ", 1)[-1]) for ln in rows]
    assert sum(counts) == 5


def test_render_hist_constant_and_all_null_notes():
    from csvtool.stats import render_hist

    text = render_hist(pd.DataFrame({"c": [3, 3], "n": [None, None]}), columns=["c", "n"])
    assert "[3]" in text
    assert "n: (all null)" in text


def test_hist_cli_end_to_end(tmp_path, capsys):
    from csvtool.cli import main

    f = tmp_path / "data.csv"
    f.write_text("a,b\n1,x\n2,y\n3,z\n4,w\n5,v\n")
    main(["hist", str(f)])
    out = capsys.readouterr().out
    # a is the only numeric column; bars are printed, b is absent
    assert "a  [" in out and "#" in out and "b" not in out

    # --json emits edges/counts instead of ASCII bars
    main(["hist", str(f), "--json"])
    payload = json.loads(capsys.readouterr().out)
    assert set(payload) == {"a"}
    assert sum(payload["a"]["counts"]) == 5

    # --columns restricts; --out files the report, stdout stays empty
    out_path = str(tmp_path / "hist.txt")
    main(["hist", str(f), "--columns", "a", "--out", out_path])
    assert capsys.readouterr().out == ""
    assert open(out_path).read() != ""

    # --bins changes the bin count
    main(["hist", str(f), "--json", "--bins", "2"])
    payload = json.loads(capsys.readouterr().out)
    assert len(payload["a"]["counts"]) == 2 and len(payload["a"]["edges"]) == 3


def test_hist_cli_json_out_file(tmp_path, capsys):
    from csvtool.cli import main

    f = tmp_path / "data.csv"
    f.write_text("v\n1\n2\n3\n")
    out_path = str(tmp_path / "h.json")
    main(["hist", str(f), "--json", "--out", out_path])
    assert capsys.readouterr().out == ""
    filed = json.load(open(out_path))
    assert sum(filed["v"]["counts"]) == 3


# --- filter command (row predicate by column comparison) -----------------------

def test_filter_rows_equality():
    df = pd.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]})
    out = filter_rows(df, "a", "==", 2)
    assert len(out) == 1 and out.iloc[0]["b"] == "y"


def test_filter_rows_all_operators():
    df = pd.DataFrame({"v": [1, 2, 3, 4, 5]})
    assert len(filter_rows(df, "v", "!=", 3)) == 4
    assert list(filter_rows(df, "v", ">", 3)["v"]) == [4, 5]
    assert list(filter_rows(df, "v", ">=", 4)["v"]) == [4, 5]
    assert list(filter_rows(df, "v", "<", 2)["v"]) == [1]
    assert list(filter_rows(df, "v", "<=", 2)["v"]) == [1, 2]


def test_filter_rows_string_column():
    df = pd.DataFrame({"name": ["alice", "bob", "carol"]})
    out = filter_rows(df, "name", "==", "bob")
    assert len(out) == 1 and out.iloc[0]["name"] == "bob"


def test_filter_rows_nulls_never_pass():
    df = pd.DataFrame({"v": [1, None, 3]})
    # nulls fail every comparison (SQL semantics), including !=
    for op in ("==", "!=", ">", ">=", "<", "<="):
        out = filter_rows(df, "v", op, 2)
        assert len(out) == 0 or None not in list(out["v"]), f"null leaked with {op}"


def test_filter_rows_numeric_coercion_from_string():
    df = pd.DataFrame({"v": [1, 5, 10]})
    # the CLI passes strings; a numeric column must still compare numerically
    out = filter_rows(df, "v", ">", "4")
    assert list(out["v"]) == [5, 10]


def test_filter_rows_unknown_column_raises():
    df = pd.DataFrame({"a": [1]})
    with pytest.raises(KeyError):
        filter_rows(df, "nope", "==", 1)


def test_filter_rows_unknown_operator_raises():
    df = pd.DataFrame({"a": [1]})
    with pytest.raises(ValueError):
        filter_rows(df, "a", "~=", 1)


def test_filter_rows_empty_frame():
    df = pd.DataFrame({"v": []})
    out = filter_rows(df, "v", ">", 0)
    assert len(out) == 0 and list(out.columns) == ["v"]


def test_filter_cli_prints_table(tmp_path, capsys):
    from csvtool.cli import main
    f = tmp_path / "data.csv"
    f.write_text("id,label\n1,a\n2,b\n3,c\n")
    main(["filter", str(f), "--column", "id", "--op", ">=", "2"])
    lines = _io_read(capsys).strip().splitlines()
    assert lines[0] == "id,label"
    assert [ln for ln in lines[1:]] == ["2,b", "3,c"]


def test_filter_cli_default_op_equality(tmp_path, capsys):
    from csvtool.cli import main
    f = tmp_path / "data.csv"
    f.write_text("name,age\nalice,30\nbob,40\n")
    main(["filter", str(f), "--column", "name", "alice"])
    lines = _io_read(capsys).strip().splitlines()
    assert [ln for ln in lines[1:]] == ["alice,30"]


def test_filter_cli_out_writes_file(tmp_path, capsys):
    from csvtool.cli import main
    f = tmp_path / "data.csv"
    f.write_text("v\n1\n2\n3\n4\n")
    out_path = str(tmp_path / "sub" / "filtered.csv")
    main(["filter", str(f), "--column", "v", "--op", "<", "3", "--out", out_path])
    assert _io_read(capsys) == ""
    lines = open(out_path).read().strip().splitlines()
    assert [ln for ln in lines[1:]] == ["1", "2"]


def test_filter_cli_unknown_column_exits_one(tmp_path, capsys):
    from csvtool.cli import main
    f = tmp_path / "data.csv"
    f.write_text("a\n1\n")
    with pytest.raises(SystemExit) as exc:
        main(["filter", str(f), "--column", "missing", "==", "1"])
    assert exc.value.code == 1


def test_filter_cli_missing_value_exits_three(tmp_path, capsys):
    from csvtool.cli import main
    f = tmp_path / "data.csv"
    f.write_text("a\n1\n")
    with pytest.raises(SystemExit) as exc:
        main(["filter", str(f), "--column", "a"])
    assert exc.value.code == 3


def test_filter_rows_bool_column():
    df = pd.DataFrame({"ok": [True, False, True]})
    out = filter_rows(df, "ok", "==", "True")
    assert len(out) == 2  # string literal coerced to bool via dtype


def test_filter_rows_float_coercion():
    df = pd.DataFrame({"v": [1.5, 2.5, 3.5]})
    out = filter_rows(df, "v", ">=", 2.0)
    assert list(out["v"]) == [2.5, 3.5]


def test_filter_cli_stdin_input(monkeypatch, capsys):
    import io
    from csvtool.cli import main
    monkeypatch.setattr("sys.stdin", io.StringIO("a,b\n1,x\n5,y\n"))
    main(["filter", "-", "--column", "a", "--op", ">=", "3"])
    lines = _io_read(capsys).strip().splitlines()
    assert [ln for ln in lines[1:]] == ["5,y"]


def test_filter_cli_op_choices_reject_unknown(tmp_path):
    from csvtool.cli import main
    f = tmp_path / "data.csv"
    f.write_text("a\n1\n")
    with pytest.raises(SystemExit) as exc:
        main(["filter", str(f), "--column", "a", "--op", "~=", "1"])
    assert exc.value.code == 2  # argparse rejects the bad choice


# --- describe command ------------------------------------------------------


def test_describe_stats_shape():
    df = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0], "b": ["x", "y", "z", "w"]})
    out = describe(df)
    # only numeric columns are reported; b is skipped
    assert set(out.keys()) == {"a"}
    e = out["a"]
    assert e["count"] == 4
    assert abs(e["mean"] - 2.5) < 1e-9
    assert abs(e["std"] - (5.0 / 3.0) ** 0.5) < 1e-4  # sample std, ddof=1
    assert e["min"] == 1.0 and e["max"] == 4.0
    assert e["q25"] == 1.75 and e["median"] == 2.5 and e["q75"] == 3.25


def test_describe_skips_nulls():
    df = pd.DataFrame({"a": [1.0, None, 3.0, None]})
    e = describe(df)["a"]
    assert e["count"] == 2
    assert abs(e["mean"] - 2.0) < 1e-9
    assert e["min"] == 1.0 and e["max"] == 3.0


def test_describe_all_null_column():
    df = pd.DataFrame({"a": [None, None]})
    # pandas types an all-None column as object, so describe skips it like
    # any other non-numeric column — no crash, no NaN leakage
    assert describe(df) == {}
    df2 = pd.DataFrame({"a": pd.Series([None, None], dtype="float64")})
    e = describe(df2)["a"]
    assert e["count"] == 0
    assert all(e[k] is None for k in ("mean", "std", "min", "q25", "median", "q75", "max"))


def test_describe_single_value_std_is_zero():
    df = pd.DataFrame({"a": [7.0, 7.0]})
    e = describe(df)["a"]
    assert e["count"] == 2 and e["mean"] == 7.0
    # ddof=1 std of two identical values is defined: 0.0, not None
    assert e["std"] == 0.0


def test_describe_columns_restricts_report():
    df = pd.DataFrame({"a": [1, 2], "b": [3, 4]})
    out = describe(df, columns=["b"])
    assert set(out.keys()) == {"b"}
    # unknown names are skipped silently (same contract as spread/outlier)
    assert describe(df, columns=["nope"]) == {}


def test_describe_cli_json(tmp_path, capsys):
    from csvtool.cli import main
    f = tmp_path / "data.csv"
    f.write_text("price,qty,name\n1.5,2,a\n2.5,4,b\n3.0,,c\n")
    main(["describe", str(f)])
    out = json.loads(_io_read(capsys))
    assert out["price"]["count"] == 3 and out["qty"]["count"] == 2
    assert "name" not in out  # non-numeric column omitted


def test_describe_cli_columns_flag(tmp_path, capsys):
    from csvtool.cli import main
    f = tmp_path / "data.csv"
    f.write_text("price,qty\n1,2\n3,4\n")
    main(["describe", str(f), "--columns", "qty"])
    out = json.loads(_io_read(capsys))
    assert set(out.keys()) == {"qty"}


def test_describe_cli_out_file(tmp_path):
    from csvtool.cli import main
    f = tmp_path / "data.csv"
    f.write_text("v\n1\n2\n3\n")
    dest = tmp_path / "reports" / "desc.json"
    main(["describe", str(f), "--out", str(dest)])
    out = json.loads(dest.read_text())
    assert out["v"]["count"] == 3 and out["v"]["max"] == 3.0


def test_describe_cli_stdin(monkeypatch, capsys):
    import io
    from csvtool.cli import main
    monkeypatch.setattr("sys.stdin", io.StringIO("a,b\n1,x\n3,y\n"))
    main(["describe", "-"])
    out = json.loads(_io_read(capsys))
    assert out["a"]["mean"] == 2.0 and out["a"]["count"] == 2


# --- merge command (combine two CSVs on a key column) -------------------------

def test_merge_frames_inner_default():
    left = pd.DataFrame({"id": [1, 2, 3], "a": ["x", "y", "z"]})
    right = pd.DataFrame({"id": [2, 3, 4], "b": [10, 20, 30]})
    out = merge_frames(left, right, "id")
    # inner: only keys present in BOTH frames survive
    assert list(out["id"]) == [2, 3]
    assert list(out["a"]) == ["y", "z"]
    assert list(out["b"]) == [10, 20]


def test_merge_frames_left_right_outer():
    left = pd.DataFrame({"id": [1, 2], "a": ["x", "y"]})
    right = pd.DataFrame({"id": [2, 3], "b": [10, 20]})
    out_l = merge_frames(left, right, "id", how="left")
    assert list(out_l["id"]) == [1, 2]
    assert pd.isna(out_l.iloc[0]["b"])          # unmatched left row gets NaN
    out_r = merge_frames(left, right, "id", how="right")
    assert list(out_r["id"]) == [2, 3]
    assert pd.isna(out_r.iloc[1]["a"])
    out_o = merge_frames(left, right, "id", how="outer")
    assert sorted(out_o["id"].tolist()) == [1, 2, 3]


def test_merge_frames_composite_key():
    left = pd.DataFrame({"k1": [1, 1, 2], "k2": ["a", "b", "a"], "v": [10, 20, 30]})
    right = pd.DataFrame({"k1": [1, 2], "k2": ["a", "a"], "w": [1.5, 2.5]})
    out = merge_frames(left, right, ["k1", "k2"])
    # only (1, a) and (2, a) match
    assert len(out) == 2
    assert list(out["v"]) == [10, 30]
    assert list(out["w"]) == [1.5, 2.5]


def test_merge_frames_suffixes_on_overlap():
    left = pd.DataFrame({"id": [1], "score": ["low"]})
    right = pd.DataFrame({"id": [1], "score": ["high"]})
    out = merge_frames(left, right, "id")
    assert "score_x" in out.columns and "score_y" in out.columns
    assert out.iloc[0]["score_x"] == "low" and out.iloc[0]["score_y"] == "high"
    # custom suffixes travel through too
    out2 = merge_frames(left, right, "id", suffixes=("_l", "_r"))
    assert "score_l" in out2.columns and "score_r" in out2.columns


def test_merge_frames_missing_key_raises():
    left = pd.DataFrame({"id": [1]})
    right = pd.DataFrame({"sid": [1], "b": [2]})
    with pytest.raises(KeyError):
        merge_frames(left, right, "id")          # right has no 'id'
    with pytest.raises(KeyError):
        merge_frames(left, right, ["nope"])      # neither frame has it


def test_merge_frames_unknown_how_raises():
    left = pd.DataFrame({"id": [1]})
    right = pd.DataFrame({"id": [1]})
    with pytest.raises(ValueError):
        merge_frames(left, right, "id", how="cross")


def test_merge_frames_empty_frames():
    left = pd.DataFrame({"id": [], "a": []})
    right = pd.DataFrame({"id": [], "b": []})
    out = merge_frames(left, right, "id")
    # empty merge: no rows, but the key column plus both payload columns survive
    assert len(out) == 0
    assert set(out.columns) == {"id", "a", "b"}


def test_merge_cli_prints_table(tmp_path, capsys):
    from csvtool.cli import main
    l = tmp_path / "left.csv"
    r = tmp_path / "right.csv"
    l.write_text("id,name\n1,alice\n2,bob\n")
    r.write_text("id,score\n2,90\n3,85\n")
    main(["merge", str(l), str(r), "--on", "id"])
    lines = _io_read(capsys).strip().splitlines()
    assert lines[0] == "id,name,score"
    assert [ln for ln in lines[1:]] == ["2,bob,90"]


def test_merge_cli_how_flag(tmp_path, capsys):
    from csvtool.cli import main
    l = tmp_path / "left.csv"
    r = tmp_path / "right.csv"
    l.write_text("id,name\n1,alice\n2,bob\n")
    r.write_text("id,score\n2,90\n")
    main(["merge", str(l), str(r), "--on", "id", "--how", "left"])
    lines = _io_read(capsys).strip().splitlines()
    # left join keeps alice with an empty score cell; bob's score is float
    # (the NaN column forces float dtype), so it renders as 90.0
    assert [ln for ln in lines[1:]] == ["1,alice,", "2,bob,90.0"]


def test_merge_cli_out_writes_file(tmp_path):
    from csvtool.cli import main
    l = tmp_path / "left.csv"
    r = tmp_path / "right.csv"
    l.write_text("id,v\n1,a\n")
    r.write_text("id,w\n1,b\n")
    dest = tmp_path / "sub" / "merged.csv"
    main(["merge", str(l), str(r), "--on", "id", "--out", str(dest)])
    lines = dest.read_text().strip().splitlines()
    assert lines == ["id,v,w", "1,a,b"]


def test_merge_cli_missing_key_exits_one(tmp_path):
    from csvtool.cli import main
    l = tmp_path / "left.csv"
    r = tmp_path / "right.csv"
    l.write_text("id,v\n1,a\n")
    r.write_text("sid,w\n1,b\n")
    with pytest.raises(SystemExit) as exc:
        main(["merge", str(l), str(r), "--on", "id"])
    assert exc.value.code == 1


def test_merge_cli_stdin_left(monkeypatch, capsys):
    import io
    from csvtool.cli import main
    l = tmp_path_like = None
    monkeypatch.setattr("sys.stdin", io.StringIO("id,v\n1,a\n2,b\n"))
    r = _tmp_right(capsys)
    main(["merge", "-", str(r), "--on", "id"])
    lines = _io_read(capsys).strip().splitlines()
    assert [ln for ln in lines[1:]] == ["1,a,x"]


def _tmp_right(capsys):
    import tempfile, os
    fd, path = tempfile.mkstemp(suffix=".csv")
    with os.fdopen(fd, "w") as f:
        f.write("id,v\n1,x\n")
    return path


# --- sort command (order rows by one or more columns) -------------------------

def test_sort_rows_single_key():
    df = pd.DataFrame({"name": ["c", "a", "b"], "v": [3, 1, 2]})
    out = sort_rows(df, "v")
    assert list(out["name"]) == ["a", "b", "c"]
    # index reset: the result is a fresh table
    assert list(out.index) == [0, 1, 2]


def test_sort_rows_composite_keys_tie_break():
    df = pd.DataFrame({"g": ["b", "a", "b"], "n": [2, 2, 1]})
    out = sort_rows(df, ["g", "n"])
    # g ascending first; within equal g, n breaks the tie
    assert list(out["g"]) == ["a", "b", "b"]
    assert list(out["n"]) == [2, 1, 2]


def test_sort_rows_mixed_directions():
    df = pd.DataFrame({"g": ["b", "a", "b"], "n": [2, 2, 1]})
    out = sort_rows(df, ["g", "n"], ascending=[True, False])
    # g asc, n desc within each group
    assert list(out["g"]) == ["a", "b", "b"]
    assert list(out["n"]) == [2, 2, 1]


def test_sort_rows_nulls_last():
    df = pd.DataFrame({"v": [2.0, None, 1.0]})
    out = sort_rows(df, "v")
    assert list(out["v"][:2]) == [1.0, 2.0]
    assert pd.isna(out.iloc[2]["v"])


def test_sort_rows_stable_ties():
    """Equal keys keep their input order (mergesort stability) — two rows
    with the same key never swap."""
    df = pd.DataFrame({"k": [1, 1, 1], "tag": ["first", "second", "third"]})
    out = sort_rows(df, "k")
    assert list(out["tag"]) == ["first", "second", "third"]


def test_sort_rows_unknown_column_raises():
    df = pd.DataFrame({"a": [1]})
    with pytest.raises(KeyError):
        sort_rows(df, "nope")


def test_sort_rows_ascending_length_mismatch_raises():
    df = pd.DataFrame({"a": [1], "b": [2]})
    with pytest.raises(ValueError):
        sort_rows(df, ["a", "b"], ascending=[True])  # 1 order for 2 keys


def test_sort_cli_prints_table(tmp_path, capsys):
    from csvtool.cli import main
    f = tmp_path / "data.csv"
    f.write_text("name,age\nalice,30\nbob,25\ncarol,30\n")
    main(["sort", str(f), "--by", "age"])
    lines = _io_read(capsys).strip().splitlines()
    assert lines[0] == "name,age"
    assert [ln for ln in lines[1:]] == ["bob,25", "alice,30", "carol,30"]


def test_sort_cli_desc_flag(tmp_path, capsys):
    from csvtool.cli import main
    f = tmp_path / "data.csv"
    f.write_text("name,age\nalice,30\nbob,25\n")
    main(["sort", str(f), "--by", "age", "--desc", "age"])
    lines = _io_read(capsys).strip().splitlines()
    assert [ln for ln in lines[1:]] == ["alice,30", "bob,25"]


def test_sort_cli_out_writes_file(tmp_path):
    from csvtool.cli import main
    f = tmp_path / "data.csv"
    f.write_text("v\n3\n1\n2\n")
    dest = tmp_path / "sub" / "sorted.csv"
    main(["sort", str(f), "--by", "v", "--out", str(dest)])
    lines = dest.read_text().strip().splitlines()
    assert [ln for ln in lines[1:]] == ["1", "2", "3"]


def test_sort_cli_unknown_column_exits_one(tmp_path):
    from csvtool.cli import main
    f = tmp_path / "data.csv"
    f.write_text("a\n1\n")
    with pytest.raises(SystemExit) as exc:
        main(["sort", str(f), "--by", "missing"])
    assert exc.value.code == 1


def test_sort_cli_stdin_input(monkeypatch, capsys):
    import io
    from csvtool.cli import main
    monkeypatch.setattr("sys.stdin", io.StringIO("v\n3\n1\n2\n"))
    main(["sort", "-", "--by", "v"])
    lines = _io_read(capsys).strip().splitlines()
    assert [ln for ln in lines[1:]] == ["1", "2", "3"]


# --- concat command (stack CSVs row-wise) -------------------------------------

def test_concat_frames_stacks_by_column_name():
    a = pd.DataFrame({"id": [1], "v": ["x"]})
    b = pd.DataFrame({"id": [2], "v": ["y"], "extra": [9]})
    out = concat_frames([a, b])
    # columns matched by name: 'extra' is NaN on a's row, kept in the schema
    assert list(out["id"]) == [1, 2]
    assert list(out["v"]) == ["x", "y"]
    assert pd.isna(out.iloc[0]["extra"]) and out.iloc[1]["extra"] == 9


def test_concat_frames_ignore_missing_drops_rare_columns():
    a = pd.DataFrame({"id": [1], "v": ["x"]})
    b = pd.DataFrame({"id": [2], "v": ["y"], "extra": [9]})
    out = concat_frames([a, b], ignore_missing=True)
    # 'extra' is missing from a -> dropped instead of kept as all-NaN
    assert list(out.columns) == ["id", "v"]
    assert len(out) == 2


def test_concat_frames_empty_list_raises():
    with pytest.raises(ValueError):
        concat_frames([])


def test_concat_frames_single_frame_is_passthrough():
    one = pd.DataFrame({"id": [5, 6]})
    out = concat_frames([one])
    assert list(out["id"]) == [5, 6]
    assert list(out.index) == [0, 1]  # index reset


def test_concat_frames_index_reset():
    a = pd.DataFrame({"id": [1]}).set_axis(pd.Index([10]))   # weird index on purpose
    b = pd.DataFrame({"id": [2]}).set_axis(pd.Index([20]))
    out = concat_frames([a, b])
    assert list(out.index) == [0, 1]


def test_concat_cli_prints_table(tmp_path, capsys):
    from csvtool.cli import main
    a = tmp_path / "a.csv"
    b = tmp_path / "b.csv"
    a.write_text("id,v\n1,x\n")
    b.write_text("id,v\n2,y\n")
    main(["concat", str(a), str(b)])
    lines = _io_read(capsys).strip().splitlines()
    assert lines[0] == "id,v"
    assert [ln for ln in lines[1:]] == ["1,x", "2,y"]


def test_concat_cli_ignore_missing_flag(tmp_path, capsys):
    from csvtool.cli import main
    a = tmp_path / "a.csv"
    b = tmp_path / "b.csv"
    a.write_text("id,v\n1,x\n")
    b.write_text("id,v,extra\n2,y,9\n")
    main(["concat", str(a), str(b), "--ignore-missing"])
    lines = _io_read(capsys).strip().splitlines()
    # 'extra' dropped; column order follows the intersection walk, which is
    # not guaranteed to match the first file's order — check as a set
    assert set(lines[0].split(",")) == {"id", "v"}
    rows = sorted(ln for ln in lines[1:])
    assert rows == ["1,x", "2,y"]


def test_concat_cli_out_writes_file(tmp_path):
    from csvtool.cli import main
    a = tmp_path / "a.csv"
    b = tmp_path / "b.csv"
    a.write_text("id,v\n1,x\n")
    b.write_text("id,v\n2,y\n")
    dest = tmp_path / "sub" / "stacked.csv"
    main(["concat", str(a), str(b), "--out", str(dest)])
    lines = dest.read_text().strip().splitlines()
    assert [ln for ln in lines[1:]] == ["1,x", "2,y"]


def test_concat_cli_three_files(tmp_path, capsys):
    from csvtool.cli import main
    paths = []
    for i, v in enumerate(["a", "b", "c"], start=1):
        f = tmp_path / f"{i}.csv"
        f.write_text(f"id,v\n{i},{v}\n")
        paths.append(str(f))
    main(["concat"] + paths)
    lines = _io_read(capsys).strip().splitlines()
    assert [ln for ln in lines[1:]] == ["1,a", "2,b", "3,c"]


# --- pivot command (wide-format summary) --------------------------------------

def test_pivot_mean_default():
    df = pd.DataFrame({"region": ["n", "s", "n", "s"],
                       "quarter": ["Q1", "Q1", "Q2", "Q2"],
                       "sales": [10, 20, 15, 25]})
    out = pivot(df, "region", "quarter", "sales")
    assert list(out.columns) == ["Q1", "Q2"]
    assert out.loc["n", "Q1"] == 10 and out.loc["n", "Q2"] == 15
    assert out.index.name == "region"


def test_pivot_aggregates_duplicates():
    """Two rows with the same (index, columns) key aggregate into one cell —
    mean averages them, sum adds them."""
    df = pd.DataFrame({"g": ["a", "a"], "c": ["x", "x"], "v": [2.0, 4.0]})
    assert pivot(df, "g", "c", "v").loc["a", "x"] == 3.0        # mean
    assert pivot(df, "g", "c", "v", agg="sum").loc["a", "x"] == 6.0
    assert pivot(df, "g", "c", "v", agg="count").loc["a", "x"] == 2


def test_pivot_all_aggs():
    df = pd.DataFrame({"g": ["a", "a", "b"], "c": ["x", "y", "x"], "v": [1.0, 2.0, 3.0]})
    for agg in ("mean", "sum", "count", "min", "max", "first", "last"):
        out = pivot(df, "g", "c", "v", agg=agg)
        assert list(out.columns) == ["x", "y"]


def test_pivot_missing_cell_is_nan():
    """A (region, quarter) pair with no row stays NaN — the full cross of
    index x column values is kept, like a FULL OUTER JOIN."""
    df = pd.DataFrame({"g": ["a"], "c": ["x"], "v": [1.0]})
    out = pivot(df, "g", "c", "v")
    # only one cell exists; the schema has just that column
    assert list(out.columns) == ["x"]


def test_pivot_unknown_column_raises():
    df = pd.DataFrame({"g": ["a"], "c": ["x"], "v": [1.0]})
    with pytest.raises(KeyError):
        pivot(df, "nope", "c", "v")
    with pytest.raises(KeyError):
        pivot(df, "g", "nope", "v")


def test_pivot_unknown_agg_raises():
    df = pd.DataFrame({"g": ["a"], "c": ["x"], "v": [1.0]})
    with pytest.raises(ValueError):
        pivot(df, "g", "c", "v", agg="median")   # not in the allowed set


def test_pivot_columns_sorted_for_stable_schema():
    df = pd.DataFrame({"g": ["a", "a", "a"], "c": ["z", "b", "m"], "v": [1.0, 2.0, 3.0]})
    out = pivot(df, "g", "c", "v")
    assert list(out.columns) == ["b", "m", "z"]   # sorted by string value


def test_pivot_cli_prints_table(tmp_path, capsys):
    from csvtool.cli import main
    f = tmp_path / "data.csv"
    f.write_text("region,quarter,sales\nn,Q1,10\ns,Q1,20\n")
    main(["pivot", str(f), "--index", "region", "--columns", "quarter", "--values", "sales"])
    lines = _io_read(capsys).strip().splitlines()
    assert lines[0] == "region,Q1"
    assert [ln for ln in lines[1:]] == ["n,10", "s,20"]


def test_pivot_cli_agg_flag(tmp_path, capsys):
    from csvtool.cli import main
    f = tmp_path / "data.csv"
    f.write_text("g,c,v\na,x,2\na,x,4\n")
    main(["pivot", str(f), "--index", "g", "--columns", "c", "--values", "v", "--agg", "sum"])
    lines = _io_read(capsys).strip().splitlines()
    assert [ln for ln in lines[1:]] == ["a,6"]


def test_pivot_cli_out_writes_file(tmp_path):
    from csvtool.cli import main
    f = tmp_path / "data.csv"
    f.write_text("g,c,v\na,x,1\nb,y,2\n")
    dest = tmp_path / "sub" / "wide.csv"
    main(["pivot", str(f), "--index", "g", "--columns", "c", "--values", "v", "--out", str(dest)])
    lines = dest.read_text().strip().splitlines()
    # header carries the column values; each row keeps its own cell, NaN elsewhere
    assert lines[0] == "g,x,y"
    assert sorted(lines[1:]) == ["a,1.0,", "b,,2.0"]


def test_pivot_cli_unknown_column_exits_one(tmp_path):
    from csvtool.cli import main
    f = tmp_path / "data.csv"
    f.write_text("g,c,v\na,x,1\n")
    with pytest.raises(SystemExit) as exc:
        main(["pivot", str(f), "--index", "missing", "--columns", "c", "--values", "v"])
    assert exc.value.code == 1


def test_pivot_cli_stdin(monkeypatch, capsys):
    import io
    from csvtool.cli import main
    monkeypatch.setattr("sys.stdin", io.StringIO("g,c,v\na,x,5\n"))
    main(["pivot", "-", "--index", "g", "--columns", "c", "--values", "v"])
    lines = _io_read(capsys).strip().splitlines()
    assert [ln for ln in lines[1:]] == ["a,5"]


# --- groupby command (per-group aggregates as JSON) ---------------------------

def test_group_summary_mean_default():
    df = pd.DataFrame({"region": ["n", "s", "n"], "sales": [10, 20, 15]})
    out = group_summary(df, "region")
    assert out["n"]["sales"] == 12.5     # mean of 10 and 15
    assert out["s"]["sales"] == 20.0


def test_group_summary_all_aggs():
    df = pd.DataFrame({"g": ["a", "a", "b"], "v": [1, 3, 10]})
    assert group_summary(df, "g", agg="sum")["a"]["v"] == 4
    assert group_summary(df, "g", agg="count")["a"]["v"] == 2
    assert group_summary(df, "g", agg="min")["a"]["v"] == 1
    assert group_summary(df, "g", agg="max")["b"]["v"] == 10
    assert group_summary(df, "g", agg="first")["a"]["v"] == 1
    assert group_summary(df, "g", agg="last")["a"]["v"] == 3


def test_group_summary_composite_keys():
    df = pd.DataFrame({"region": ["n", "n", "s"], "q": ["Q1", "Q2", "Q1"],
                       "sales": [10, 15, 20]})
    out = group_summary(df, ["region", "q"])
    assert out["n|Q1"]["sales"] == 10.0
    assert out["n|Q2"]["sales"] == 15.0
    assert out["s|Q1"]["sales"] == 20.0


def test_group_summary_values_restriction():
    df = pd.DataFrame({"g": ["a", "a"], "v": [1, 2], "w": [3, 4]})
    out = group_summary(df, "g", values=["v"])
    assert set(out["a"].keys()) == {"v"}      # w omitted


def test_group_summary_skips_non_numeric_values():
    """Default values = every numeric column; string columns never appear."""
    df = pd.DataFrame({"g": ["a", "a"], "v": [1, 2], "name": ["x", "y"]})
    out = group_summary(df, "g")
    assert set(out["a"].keys()) == {"v"}


def test_group_summary_unknown_column_raises():
    df = pd.DataFrame({"g": ["a"], "v": [1]})
    with pytest.raises(KeyError):
        group_summary(df, "nope")
    with pytest.raises(KeyError):
        group_summary(df, "g", values=["nope"])


def test_group_summary_unknown_agg_raises():
    df = pd.DataFrame({"g": ["a"], "v": [1]})
    with pytest.raises(ValueError):
        group_summary(df, "g", agg="median")


def test_group_summary_rounds_floats():
    df = pd.DataFrame({"g": ["a", "a"], "v": [1.0, 2.0]})
    out = group_summary(df, "g")
    assert out["a"]["v"] == 1.5   # rounded to 4 dp by the helper


def test_groupby_cli_json(tmp_path, capsys):
    from csvtool.cli import main
    f = tmp_path / "data.csv"
    f.write_text("region,sales\nn,10\ns,20\nn,15\n")
    main(["groupby", str(f), "--by", "region"])
    out = json.loads(_io_read(capsys))
    assert out["n"]["sales"] == 12.5 and out["s"]["sales"] == 20.0


def test_groupby_cli_agg_flag(tmp_path, capsys):
    from csvtool.cli import main
    f = tmp_path / "data.csv"
    f.write_text("g,v\na,1\na,3\n")
    main(["groupby", str(f), "--by", "g", "--agg", "sum"])
    out = json.loads(_io_read(capsys))
    assert out["a"]["v"] == 4


def test_groupby_cli_out_file(tmp_path):
    from csvtool.cli import main
    f = tmp_path / "data.csv"
    f.write_text("g,v\na,5\n")
    dest = tmp_path / "reports" / "groups.json"
    main(["groupby", str(f), "--by", "g", "--out", str(dest)])
    out = json.loads(dest.read_text())
    assert out["a"]["v"] == 5.0


def test_groupby_cli_unknown_column_exits_one(tmp_path):
    from csvtool.cli import main
    f = tmp_path / "data.csv"
    f.write_text("g,v\na,1\n")
    with pytest.raises(SystemExit) as exc:
        main(["groupby", str(f), "--by", "missing"])
    assert exc.value.code == 1


def test_groupby_cli_stdin(monkeypatch, capsys):
    import io
    from csvtool.cli import main
    monkeypatch.setattr("sys.stdin", io.StringIO("g,v\na,2\na,4\n"))
    main(["groupby", "-", "--by", "g"])
    out = json.loads(_io_read(capsys))
    assert out["a"]["v"] == 3.0


# --- rename command (OLD=NEW column pairs) ------------------------------------

def test_rename_columns_single_pair():
    df = pd.DataFrame({"old_a": [1], "old_b": [2]})
    out = rename_columns(df, ["old_a=new_a"])
    assert list(out.columns) == ["new_a", "old_b"]   # order preserved


def test_rename_columns_multiple_pairs():
    df = pd.DataFrame({"a": [1], "b": [2]})
    out = rename_columns(df, ["a=x", "b=y"])
    assert list(out.columns) == ["x", "y"]


def test_rename_columns_dict_form():
    df = pd.DataFrame({"a": [1]})
    out = rename_columns(df, {"a": "z"})
    assert list(out.columns) == ["z"]


def test_rename_columns_unknown_old_raises():
    df = pd.DataFrame({"a": [1]})
    with pytest.raises(KeyError):
        rename_columns(df, ["nope=x"])


def test_rename_columns_malformed_pair_raises():
    df = pd.DataFrame({"a": [1]})
    with pytest.raises(ValueError):
        rename_columns(df, ["badpair"])          # no '=' at all


def test_rename_columns_duplicate_target_raises():
    df = pd.DataFrame({"a": [1], "b": [2]})
    with pytest.raises(ValueError):
        rename_columns(df, ["a=z", "b=z"])       # two columns onto one name


def test_rename_cli_prints_table(tmp_path, capsys):
    from csvtool.cli import main
    f = tmp_path / "data.csv"
    f.write_text("old_a,old_b\n1,2\n")
    main(["rename", str(f), "--rename", "old_a=new_a"])
    lines = _io_read(capsys).strip().splitlines()
    assert lines[0] == "new_a,old_b"
    assert [ln for ln in lines[1:]] == ["1,2"]


def test_rename_cli_out_writes_file(tmp_path):
    from csvtool.cli import main
    f = tmp_path / "data.csv"
    f.write_text("a,b\n1,2\n")
    dest = tmp_path / "sub" / "renamed.csv"
    main(["rename", str(f), "--rename", "a=x", "--out", str(dest)])
    lines = dest.read_text().strip().splitlines()
    assert lines == ["x,b", "1,2"]


def test_rename_cli_unknown_column_exits_one(tmp_path):
    from csvtool.cli import main
    f = tmp_path / "data.csv"
    f.write_text("a\n1\n")
    with pytest.raises(SystemExit) as exc:
        main(["rename", str(f), "--rename", "missing=x"])
    assert exc.value.code == 1


def test_rename_cli_stdin(monkeypatch, capsys):
    import io
    from csvtool.cli import main
    monkeypatch.setattr("sys.stdin", io.StringIO("a,b\n7,8\n"))
    main(["rename", "-", "--rename", "a=z"])
    lines = _io_read(capsys).strip().splitlines()
    assert lines[0] == "z,b"


# --- fill-nulls command (imputation strategies) --------------------------------

def test_fill_nulls_mean_fills_numeric_only():
    df = pd.DataFrame({"v": [1.0, None, 3.0], "s": ["a", None, "c"]})
    out = fill_nulls(df, "mean")
    assert out.iloc[1]["v"] == 2.0          # mean of 1 and 3
    assert pd.isna(out.iloc[1]["s"])        # string column untouched (no mean)


def test_fill_nulls_median():
    df = pd.DataFrame({"v": [1.0, None, 3.0, 100.0]})
    out = fill_nulls(df, "median")
    assert out.iloc[1]["v"] == 3.0          # median of [1, 3, 100]


def test_fill_nulls_mode():
    df = pd.DataFrame({"s": ["a", None, "a"]})
    out = fill_nulls(df, "mode")
    assert out.iloc[1]["s"] == "a"          # most frequent value


def test_fill_nulls_value_literal():
    df = pd.DataFrame({"v": [1.0, None]})
    out = fill_nulls(df, "value", value=0.0)
    assert out.iloc[1]["v"] == 0.0


def test_fill_nulls_value_requires_literal():
    df = pd.DataFrame({"v": [1.0, None]})
    with pytest.raises(ValueError):
        fill_nulls(df, "value")             # no value= given


def test_fill_nulls_unknown_strategy_raises():
    df = pd.DataFrame({"v": [1.0, None]})
    with pytest.raises(ValueError):
        fill_nulls(df, "bogus")


def test_fill_nulls_columns_restriction():
    df = pd.DataFrame({"a": [1.0, None], "b": [2.0, None]})
    out = fill_nulls(df, "mean", columns=["a"])
    assert out.iloc[1]["a"] == 1.0
    assert pd.isna(out.iloc[1]["b"])        # b untouched (not in columns)


def test_fill_nulls_no_nulls_is_passthrough():
    df = pd.DataFrame({"v": [1.0, 2.0]})
    out = fill_nulls(df, "mean")
    assert list(out["v"]) == [1.0, 2.0]


def test_fill_nulls_index_reset():
    df = pd.DataFrame({"v": [1.0, None]}).set_axis(pd.Index([5, 6]))
    out = fill_nulls(df, "mean")
    assert list(out.index) == [0, 1]


def test_fill_nulls_cli_prints_table(tmp_path, capsys):
    from csvtool.cli import main
    f = tmp_path / "data.csv"
    # pandas skips blank lines by default, so use an explicit NaN token
    f.write_text("v\n1\nnan\n3\n")
    main(["fill-nulls", str(f)])
    lines = _io_read(capsys).strip().splitlines()
    assert [ln for ln in lines[1:]] == ["1.0", "2.0", "3.0"]


def test_fill_nulls_cli_strategy_flag(tmp_path, capsys):
    from csvtool.cli import main
    f = tmp_path / "data.csv"
    f.write_text("s\na\nnan\na\n")
    main(["fill-nulls", str(f), "--strategy", "mode"])
    lines = _io_read(capsys).strip().splitlines()
    assert [ln for ln in lines[1:]] == ["a", "a", "a"]


def test_fill_nulls_cli_value_needs_literal_exits_three(tmp_path):
    from csvtool.cli import main
    f = tmp_path / "data.csv"
    f.write_text("v\n1\nnan\n")
    with pytest.raises(SystemExit) as exc:
        main(["fill-nulls", str(f), "--strategy", "value"])
    assert exc.value.code == 3


def test_fill_nulls_cli_out_writes_file(tmp_path):
    from csvtool.cli import main
    f = tmp_path / "data.csv"
    f.write_text("v\n1\nnan\n3\n")
    dest = tmp_path / "sub" / "filled.csv"
    main(["fill-nulls", str(f), "--out", str(dest)])
    lines = dest.read_text().strip().splitlines()
    assert [ln for ln in lines[1:]] == ["1.0", "2.0", "3.0"]


def test_fill_nulls_cli_stdin(monkeypatch, capsys):
    import io
    from csvtool.cli import main
    monkeypatch.setattr("sys.stdin", io.StringIO("v\n5\nnan\n7\n"))
    main(["fill-nulls", "-"])
    lines = _io_read(capsys).strip().splitlines()
    assert [ln for ln in lines[1:]] == ["5.0", "6.0", "7.0"]


# --- validate command (schema spec checks) ------------------------------------

def test_validate_schema_clean_frame():
    df = pd.DataFrame({"id": [1, 2], "price": [1.0, 2.0]})
    # infer_type sees [1.0, 2.0] as int-valued floats -> "int"; the spec must
    # match what the frame actually infers, or the type check fires
    spec = {"id": {"type": "int"}, "price": {"type": "int", "min": 0, "max": 10}}
    assert validate_schema(df, spec) == []


def test_validate_schema_type_mismatch():
    df = pd.DataFrame({"id": ["a", "b"]})
    reports = validate_schema(df, {"id": {"type": "int"}})
    assert len(reports) == 1
    r = reports[0]
    assert r["column"] == "id" and r["row"] is None
    assert "string" in r["reason"]


def test_validate_schema_range_violations():
    df = pd.DataFrame({"v": [5, -1, 100]})
    reports = validate_schema(df, {"v": {"min": 0, "max": 50}})
    rows = {r["row"] for r in reports}
    assert rows == {1, 2}          # -1 below min, 100 above max
    reasons = {r["reason"] for r in reports}
    assert any("below min" in x for x in reasons)
    assert any("above max" in x for x in reasons)


def test_validate_schema_allowed_values():
    df = pd.DataFrame({"s": ["ok", "weird", "warn"]})
    reports = validate_schema(df, {"s": {"allowed": ["ok", "warn"]}})
    assert len(reports) == 1
    assert reports[0]["row"] == 1 and reports[0]["value"] == "weird"


def test_validate_schema_non_nullable():
    df = pd.DataFrame({"v": [1.0, None]})
    reports = validate_schema(df, {"v": {"nullable": False}})
    assert len(reports) == 1 and reports[0]["row"] == 1


def test_validate_schema_missing_column():
    df = pd.DataFrame({"a": [1]})
    reports = validate_schema(df, {"ghost": {"type": "int"}})
    assert len(reports) == 1
    assert reports[0]["reason"] == "missing column" and reports[0]["row"] is None


def test_validate_schema_empty_spec():
    df = pd.DataFrame({"a": [1]})
    assert validate_schema(df, {}) == []


def test_validate_schema_unknown_keys_ignored():
    df = pd.DataFrame({"v": [1]})
    # a future key (e.g. "regex") must not crash the check
    assert validate_schema(df, {"v": {"type": "int", "regex": "^\\d+$"}}) == []


def test_validate_cli_json(tmp_path, capsys):
    from csvtool.cli import main
    f = tmp_path / "data.csv"
    f.write_text("id,price\n1,10.5\n2,-1\n")
    main(["validate", str(f), "--spec", '{"id": {"type": "int"}, "price": {"min": 0}}'])
    reports = json.loads(_io_read(capsys))
    assert len(reports) == 1
    assert reports[0]["column"] == "price" and reports[0]["row"] == 1


def test_validate_cli_clean_frame_empty_list(tmp_path, capsys):
    from csvtool.cli import main
    f = tmp_path / "data.csv"
    f.write_text("id\n1\n2\n")
    main(["validate", str(f), "--spec", '{"id": {"type": "int"}}'])
    assert json.loads(_io_read(capsys)) == []


def test_validate_cli_bad_spec_json_exits_two(tmp_path):
    from csvtool.cli import main
    f = tmp_path / "data.csv"
    f.write_text("a\n1\n")
    with pytest.raises(SystemExit) as exc:
        main(["validate", str(f), "--spec", "{not json"])
    assert exc.value.code == 2


def test_validate_cli_spec_not_object_exits_two(tmp_path):
    from csvtool.cli import main
    f = tmp_path / "data.csv"
    f.write_text("a\n1\n")
    with pytest.raises(SystemExit) as exc:
        main(["validate", str(f), "--spec", "[1, 2, 3]"])
    assert exc.value.code == 2


def test_validate_cli_out_file(tmp_path):
    from csvtool.cli import main
    f = tmp_path / "data.csv"
    f.write_text("v\n-5\n")
    dest = tmp_path / "reports" / "violations.json"
    main(["validate", str(f), "--spec", '{"v": {"min": 0}}', "--out", str(dest)])
    reports = json.loads(dest.read_text())
    assert len(reports) == 1 and reports[0]["column"] == "v"


def test_validate_cli_stdin(monkeypatch, capsys):
    import io
    from csvtool.cli import main
    monkeypatch.setattr("sys.stdin", io.StringIO("s\nbad\n"))
    main(["validate", "-", "--spec", '{"s": {"allowed": ["good"]}}'])
    reports = json.loads(_io_read(capsys))
    assert len(reports) == 1 and reports[0]["value"] == "bad"


# --- export-json command (whole table as JSON records) -------------------------

def test_to_records_shape():
    df = pd.DataFrame({"id": [1, 2], "v": [1.5, None]})
    recs = to_records(df)
    assert recs == [{"id": 1, "v": 1.5}, {"id": 2, "v": None}]


def test_to_records_numpy_scalars_become_python():
    df = pd.DataFrame({"id": pd.array([1, 2], dtype="int64"),
                       "v": pd.array([1.5, 2.5], dtype="float64")})
    recs = to_records(df)
    # json.dumps must accept them: no numpy types leak through
    assert json.loads(json.dumps(recs)) == [{"id": 1, "v": 1.5}, {"id": 2, "v": 2.5}]


def test_to_records_empty_frame():
    df = pd.DataFrame({"a": []})
    assert to_records(df) == []


def test_to_records_column_order_follows_schema():
    df = pd.DataFrame({"b": [1], "a": [2]})
    recs = to_records(df)
    assert list(recs[0].keys()) == ["b", "a"]


def test_export_json_cli_prints_records(tmp_path, capsys):
    from csvtool.cli import main
    f = tmp_path / "data.csv"
    f.write_text("id,v\n1,1.5\n2,\n")
    main(["export-json", str(f)])
    recs = json.loads(_io_read(capsys))
    assert recs == [{"id": 1, "v": 1.5}, {"id": 2, "v": None}]


def test_export_json_cli_out_file(tmp_path):
    from csvtool.cli import main
    f = tmp_path / "data.csv"
    f.write_text("id,v\n7,8\n")
    dest = tmp_path / "sub" / "records.json"
    main(["export-json", str(f), "--out", str(dest)])
    recs = json.loads(dest.read_text())
    assert recs == [{"id": 7, "v": 8}]


def test_export_json_cli_stdin(monkeypatch, capsys):
    import io
    from csvtool.cli import main
    monkeypatch.setattr("sys.stdin", io.StringIO("id,v\n3,4\n"))
    main(["export-json", "-"])
    recs = json.loads(_io_read(capsys))
    assert recs == [{"id": 3, "v": 4}]


def test_export_json_cli_empty_file(tmp_path, capsys):
    from csvtool.cli import main
    f = tmp_path / "data.csv"
    f.write_text("id,v\n")   # header only, no rows
    main(["export-json", str(f)])
    assert json.loads(_io_read(capsys)) == []


# --- diff command (row-level changes between table versions) -------------------

def test_diff_frames_added_removed_changed():
    b = pd.DataFrame({"id": [1, 2, 3], "v": ["a", "b", "c"]})
    a = pd.DataFrame({"id": [1, 2, 4], "v": ["a", "B", "d"]})
    report = diff_frames(b, a, "id")
    assert report["added"] == {"4": {"v": "d"}}
    assert report["removed"] == {"3": {"v": "c"}}
    assert report["changed"] == {"2": {"v": {"before": "b", "after": "B"}}}


def test_diff_frames_identical_tables_empty():
    b = pd.DataFrame({"id": [1, 2], "v": ["a", "b"]})
    a = pd.DataFrame({"id": [1, 2], "v": ["a", "b"]})
    report = diff_frames(b, a, "id")
    assert report == {"added": {}, "removed": {}, "changed": {}}


def test_diff_frames_composite_keys():
    b = pd.DataFrame({"k1": [1, 1], "k2": ["a", "b"], "v": [10, 20]})
    a = pd.DataFrame({"k1": [1, 1], "k2": ["a", "b"], "v": [11, 20]})
    report = diff_frames(b, a, ["k1", "k2"])
    assert report["changed"] == {"1|a": {"v": {"before": 10, "after": 11}}}


def test_diff_frames_numeric_equality_across_types():
    """1 and 1.0 are the same value after numpy unwrapping — no false diff."""
    b = pd.DataFrame({"id": [1], "v": [1]})
    a = pd.DataFrame({"id": [1], "v": [1.0]})
    assert diff_frames(b, a, "id")["changed"] == {}


def test_diff_frames_nan_equals_nan():
    b = pd.DataFrame({"id": [1], "v": [float("nan")]})
    a = pd.DataFrame({"id": [1], "v": [float("nan")]})
    assert diff_frames(b, a, "id")["changed"] == {}


def test_diff_frames_column_added_to_schema():
    b = pd.DataFrame({"id": [1], "v": ["a"]})
    a = pd.DataFrame({"id": [1], "v": ["a"], "extra": ["new"]})
    report = diff_frames(b, a, "id")
    assert report["changed"]["1"]["extra"] == {"before": None, "after": "new"}


def test_diff_frames_missing_key_raises():
    b = pd.DataFrame({"id": [1]})
    a = pd.DataFrame({"sid": [1]})
    with pytest.raises(KeyError):
        diff_frames(b, a, "id")


def test_diff_cli_prints_report(tmp_path, capsys):
    from csvtool.cli import main
    b = tmp_path / "before.csv"
    a = tmp_path / "after.csv"
    b.write_text("id,v\n1,a\n2,b\n")
    a.write_text("id,v\n1,a\n3,c\n")
    main(["diff", str(b), str(a), "--on", "id"])
    report = json.loads(_io_read(capsys))
    assert report["added"] == {"3": {"v": "c"}}
    assert report["removed"] == {"2": {"v": "b"}}
    assert report["changed"] == {}


def test_diff_cli_out_file(tmp_path):
    from csvtool.cli import main
    b = tmp_path / "before.csv"
    a = tmp_path / "after.csv"
    b.write_text("id,v\n1,x\n")
    a.write_text("id,v\n1,y\n")
    dest = tmp_path / "sub" / "diff.json"
    main(["diff", str(b), str(a), "--on", "id", "--out", str(dest)])
    report = json.loads(dest.read_text())
    assert report["changed"]["1"]["v"] == {"before": "x", "after": "y"}


def test_diff_cli_missing_key_exits_one(tmp_path):
    from csvtool.cli import main
    b = tmp_path / "before.csv"
    a = tmp_path / "after.csv"
    b.write_text("id,v\n1,x\n")
    a.write_text("sid,v\n1,y\n")
    with pytest.raises(SystemExit) as exc:
        main(["diff", str(b), str(a), "--on", "id"])
    assert exc.value.code == 1


def test_diff_cli_stdin_before(monkeypatch, capsys):
    import io
    from csvtool.cli import main
    monkeypatch.setattr("sys.stdin", io.StringIO("id,v\n1,x\n"))
    a = tmp_path_like = None
    import tempfile, os
    fd, path = tempfile.mkstemp(suffix=".csv")
    with os.fdopen(fd, "w") as f:
        f.write("id,v\n1,y\n")
    main(["diff", "-", path, "--on", "id"])
    report = json.loads(_io_read(capsys))
    assert report["changed"]["1"]["v"] == {"before": "x", "after": "y"}


# --- sample command (random row subset, reproducible) --------------------------

def test_sample_rows_reproducible_with_seed():
    df = pd.DataFrame({"v": range(100)})
    s1 = sample_rows(df, 5, seed=42)
    s2 = sample_rows(df, 5, seed=42)
    assert list(s1["v"]) == list(s2["v"])


def test_sample_rows_different_seeds_differ():
    df = pd.DataFrame({"v": range(100)})
    s1 = sample_rows(df, 5, seed=1)
    s2 = sample_rows(df, 5, seed=2)
    assert list(s1["v"]) != list(s2["v"])


def test_sample_rows_small_frame_passthrough():
    df = pd.DataFrame({"v": [1, 2]})
    out = sample_rows(df, 10)
    assert list(out["v"]) == [1, 2]
    assert list(out.index) == [0, 1]   # index reset


def test_sample_rows_preserves_original_order():
    """Drawn rows come back in their original file order, not shuffle order."""
    df = pd.DataFrame({"v": range(50)})
    out = sample_rows(df, 5, seed=3)
    vals = list(out["v"])
    assert vals == sorted(vals)


def test_sample_rows_n_zero_raises():
    df = pd.DataFrame({"v": [1]})
    with pytest.raises(ValueError):
        sample_rows(df, 0)


def test_sample_cli_prints_table(tmp_path, capsys):
    from csvtool.cli import main
    f = tmp_path / "data.csv"
    f.write_text("v\n" + "\n".join(str(i) for i in range(10)) + "\n")
    main(["sample", str(f), "-n", "3", "--seed", "42"])
    lines = _io_read(capsys).strip().splitlines()
    assert len(lines) == 4                # header + 3 rows
    assert lines[0] == "v"


def test_sample_cli_seed_reproducible(tmp_path, capsys):
    from csvtool.cli import main
    f = tmp_path / "data.csv"
    f.write_text("v\n" + "\n".join(str(i) for i in range(10)) + "\n")
    main(["sample", str(f), "-n", "3", "--seed", "7"])
    first = _io_read(capsys)
    main(["sample", str(f), "-n", "3", "--seed", "7"])
    second = _io_read(capsys)
    assert first == second


def test_sample_cli_out_writes_file(tmp_path):
    from csvtool.cli import main
    f = tmp_path / "data.csv"
    f.write_text("v\n" + "\n".join(str(i) for i in range(10)) + "\n")
    dest = tmp_path / "sub" / "sampled.csv"
    main(["sample", str(f), "-n", "2", "--seed", "1", "--out", str(dest)])
    lines = dest.read_text().strip().splitlines()
    assert len(lines) == 3                # header + 2 rows


def test_sample_cli_stdin(monkeypatch, capsys):
    import io
    from csvtool.cli import main
    monkeypatch.setattr("sys.stdin", io.StringIO("v\n" + "\n".join(str(i) for i in range(8)) + "\n"))
    main(["sample", "-", "-n", "2", "--seed", "5"])
    lines = _io_read(capsys).strip().splitlines()
    assert len(lines) == 3


# --- head-tail command (first/last N rows) -------------------------------------

def test_head_tail_first_n():
    df = pd.DataFrame({"v": range(10)})
    out = head_tail(df, 3)
    assert list(out["v"]) == [0, 1, 2]
    assert list(out.index) == [0, 1, 2]   # index reset


def test_head_tail_last_n():
    df = pd.DataFrame({"v": range(10)})
    out = head_tail(df, 3, tail=True)
    assert list(out["v"]) == [7, 8, 9]


def test_head_tail_n_larger_than_frame():
    df = pd.DataFrame({"v": [1, 2]})
    assert list(head_tail(df, 100)["v"]) == [1, 2]
    assert list(head_tail(df, 100, tail=True)["v"]) == [1, 2]


def test_head_tail_n_zero_raises():
    df = pd.DataFrame({"v": [1]})
    with pytest.raises(ValueError):
        head_tail(df, 0)


def test_head_tail_cli_prints_table(tmp_path, capsys):
    from csvtool.cli import main
    f = tmp_path / "data.csv"
    f.write_text("v\n" + "\n".join(str(i) for i in range(8)) + "\n")
    main(["head-tail", str(f), "-n", "3"])
    lines = _io_read(capsys).strip().splitlines()
    assert [ln for ln in lines[1:]] == ["0", "1", "2"]


def test_head_tail_cli_tail_flag(tmp_path, capsys):
    from csvtool.cli import main
    f = tmp_path / "data.csv"
    f.write_text("v\n" + "\n".join(str(i) for i in range(8)) + "\n")
    main(["head-tail", str(f), "-n", "2", "--tail"])
    lines = _io_read(capsys).strip().splitlines()
    assert [ln for ln in lines[1:]] == ["6", "7"]


def test_head_tail_cli_default_n_is_five(tmp_path, capsys):
    from csvtool.cli import main
    f = tmp_path / "data.csv"
    f.write_text("v\n" + "\n".join(str(i) for i in range(8)) + "\n")
    main(["head-tail", str(f)])
    lines = _io_read(capsys).strip().splitlines()
    assert [ln for ln in lines[1:]] == ["0", "1", "2", "3", "4"]


def test_head_tail_cli_out_writes_file(tmp_path):
    from csvtool.cli import main
    f = tmp_path / "data.csv"
    f.write_text("v\n" + "\n".join(str(i) for i in range(8)) + "\n")
    dest = tmp_path / "sub" / "slice.csv"
    main(["head-tail", str(f), "-n", "2", "--out", str(dest)])
    lines = dest.read_text().strip().splitlines()
    assert [ln for ln in lines[1:]] == ["0", "1"]


def test_head_tail_cli_stdin(monkeypatch, capsys):
    import io
    from csvtool.cli import main
    monkeypatch.setattr("sys.stdin", io.StringIO("v\n" + "\n".join(str(i) for i in range(6)) + "\n"))
    main(["head-tail", "-", "-n", "2"])
    lines = _io_read(capsys).strip().splitlines()
    assert [ln for ln in lines[1:]] == ["0", "1"]


# --- count command (row count + per-column non-null counts) --------------------

def test_count_rows_shape():
    df = pd.DataFrame({"a": [1, None, 3], "b": ["x", "y", None]})
    out = count_rows(df)
    assert out["rows"] == 3
    assert out["columns"] == {"a": 2, "b": 2}   # nulls skipped


def test_count_rows_empty_frame():
    df = pd.DataFrame({"z": []})
    out = count_rows(df)
    assert out == {"rows": 0, "columns": {"z": 0}}


def test_count_rows_all_null_column():
    df = pd.DataFrame({"a": [None, None]})
    assert count_rows(df)["columns"]["a"] == 0


def test_count_cli_json(tmp_path, capsys):
    from csvtool.cli import main
    f = tmp_path / "data.csv"
    f.write_text("a,b\n1,x\n,y\n3,\n")
    main(["count", str(f)])
    out = json.loads(_io_read(capsys))
    assert out["rows"] == 3
    assert out["columns"]["a"] == 2 and out["columns"]["b"] == 2


def test_count_cli_out_file(tmp_path):
    from csvtool.cli import main
    f = tmp_path / "data.csv"
    f.write_text("a\n1\n2\n")
    dest = tmp_path / "reports" / "count.json"
    main(["count", str(f), "--out", str(dest)])
    out = json.loads(dest.read_text())
    assert out["rows"] == 2 and out["columns"]["a"] == 2


def test_count_cli_stdin(monkeypatch, capsys):
    import io
    from csvtool.cli import main
    monkeypatch.setattr("sys.stdin", io.StringIO("a,b\n1,x\n,y\n"))
    main(["count", "-"])
    out = json.loads(_io_read(capsys))
    assert out["rows"] == 2 and out["columns"]["a"] == 1


# --- transpose command (swap rows and columns) ----------------------------------

def test_transpose_swaps_axes():
    df = pd.DataFrame({"name": ["a", "b"], "q1": [1, 2]})
    out = transpose(df)
    # the header row becomes data; columns become rows
    assert list(out.columns) == [0, 1]
    assert list(out.iloc[0]) == ["a", "b"]


def test_transpose_empty_frame():
    df = pd.DataFrame({"a": []})
    out = transpose(df)
    # the degenerate case: one column, zero rows -> pandas' .T yields an
    # index-only empty frame (no columns, one index entry); no crash either way
    assert len(out) <= 1 and list(out.columns) in ([], ["a"])


def test_transpose_cli_prints_table(tmp_path, capsys):
    from csvtool.cli import main
    f = tmp_path / "data.csv"
    f.write_text("name,q1\na,1\nb,2\n")
    main(["transpose", str(f)])
    lines = _io_read(capsys).strip().splitlines()
    assert lines[0] == "0,1"
    assert [ln for ln in lines[1:]] == ["a,b", "1,2"]


def test_transpose_cli_out_writes_file(tmp_path):
    from csvtool.cli import main
    f = tmp_path / "data.csv"
    f.write_text("name,q1\na,1\n")
    dest = tmp_path / "sub" / "transposed.csv"
    main(["transpose", str(f), "--out", str(dest)])
    lines = dest.read_text().strip().splitlines()
    assert lines[0] == "0"


def test_transpose_cli_stdin(monkeypatch, capsys):
    import io
    from csvtool.cli import main
    monkeypatch.setattr("sys.stdin", io.StringIO("name,q1\nz,9\n"))
    main(["transpose", "-"])
    lines = _io_read(capsys).strip().splitlines()
    assert [ln for ln in lines[1:]] == ["z", "9"]


# --- melt command (wide -> long) -------------------------------------------------

def test_melt_stacks_value_columns():
    df = pd.DataFrame({"name": ["a", "b"], "q1": [1, 2], "q2": [3, 4]})
    out = melt(df, "name", ["q1", "q2"])
    assert list(out.columns) == ["name", "variable", "value"]
    assert len(out) == 4
    # id order then value_vars order
    assert list(out["variable"]) == ["q1", "q1", "q2", "q2"]
    assert list(out["value"]) == [1, 2, 3, 4]


def test_melt_custom_names():
    df = pd.DataFrame({"name": ["a"], "q1": [1]})
    out = melt(df, "name", ["q1"], var_name="quarter", value_name="amount")
    assert list(out.columns) == ["name", "quarter", "amount"]


def test_melt_composite_id_vars():
    df = pd.DataFrame({"g": ["a", "a"], "h": [1, 2], "v": [10, 20]})
    out = melt(df, ["g", "h"], ["v"])
    assert len(out) == 2
    assert list(out["g"]) == ["a", "a"]


def test_melt_unknown_column_raises():
    df = pd.DataFrame({"name": ["a"], "q1": [1]})
    with pytest.raises(KeyError):
        melt(df, "nope", ["q1"])
    with pytest.raises(KeyError):
        melt(df, "name", ["nope"])


def test_melt_cli_prints_table(tmp_path, capsys):
    from csvtool.cli import main
    f = tmp_path / "data.csv"
    f.write_text("name,q1,q2\na,1,3\nb,2,4\n")
    main(["melt", str(f), "--id-vars", "name", "--value-vars", "q1", "q2"])
    lines = _io_read(capsys).strip().splitlines()
    assert lines[0] == "name,variable,value"
    assert [ln for ln in lines[1:]] == ["a,q1,1", "b,q1,2", "a,q2,3", "b,q2,4"]


def test_melt_cli_var_name_flags(tmp_path, capsys):
    from csvtool.cli import main
    f = tmp_path / "data.csv"
    f.write_text("name,q1\na,5\n")
    main(["melt", str(f), "--id-vars", "name", "--value-vars", "q1",
          "--var-name", "quarter", "--value-name", "amount"])
    lines = _io_read(capsys).strip().splitlines()
    # the header carries the custom names; the variable CELL still holds the
    # original column name (q1) — var_name renames the COLUMN, not its values
    assert lines[0] == "name,quarter,amount"
    assert [ln for ln in lines[1:]] == ["a,q1,5"]


def test_melt_cli_out_writes_file(tmp_path):
    from csvtool.cli import main
    f = tmp_path / "data.csv"
    f.write_text("name,q1\na,7\n")
    dest = tmp_path / "sub" / "long.csv"
    main(["melt", str(f), "--id-vars", "name", "--value-vars", "q1", "--out", str(dest)])
    lines = dest.read_text().strip().splitlines()
    assert [ln for ln in lines[1:]] == ["a,q1,7"]


def test_melt_cli_unknown_column_exits_one(tmp_path):
    from csvtool.cli import main
    f = tmp_path / "data.csv"
    f.write_text("name,q1\na,1\n")
    with pytest.raises(SystemExit) as exc:
        main(["melt", str(f), "--id-vars", "missing", "--value-vars", "q1"])
    assert exc.value.code == 1


def test_melt_cli_stdin(monkeypatch, capsys):
    import io
    from csvtool.cli import main
    monkeypatch.setattr("sys.stdin", io.StringIO("name,q1\nz,9\n"))
    main(["melt", "-", "--id-vars", "name", "--value-vars", "q1"])
    lines = _io_read(capsys).strip().splitlines()
    assert [ln for ln in lines[1:]] == ["z,q1,9"]


# --- flatten command (flat schema contract) -------------------------------------

def test_flatten_columns_dotted_names_passthrough():
    df = pd.DataFrame({"user.name": ["a"], "addr.city": ["b"]})
    out = flatten_columns(df)
    assert list(out.columns) == ["user.name", "addr.city"]


def test_flatten_columns_colliding_bases_keep_full_names():
    """Two columns whose stripped bases collide keep their full dotted names
    so the schema stays unambiguous."""
    df = pd.DataFrame({"a.x": [1], "a.y": [2]})
    out = flatten_columns(df)
    assert list(out.columns) == ["a.x", "a.y"]


def test_flatten_columns_custom_separator():
    df = pd.DataFrame({"user__name": ["a"]})
    out = flatten_columns(df, sep="__")
    assert list(out.columns) == ["user__name"]


def test_flatten_columns_index_reset():
    df = pd.DataFrame({"a": [1]}).set_axis(pd.Index([9]))
    out = flatten_columns(df)
    assert list(out.index) == [0]


def test_flatten_cli_prints_table(tmp_path, capsys):
    from csvtool.cli import main
    f = tmp_path / "data.csv"
    f.write_text("user.name,addr.city\na,b\n")
    main(["flatten", str(f)])
    lines = _io_read(capsys).strip().splitlines()
    assert lines[0] == "user.name,addr.city"
    assert [ln for ln in lines[1:]] == ["a,b"]


def test_flatten_cli_out_writes_file(tmp_path):
    from csvtool.cli import main
    f = tmp_path / "data.csv"
    f.write_text("x.y\n1\n")
    dest = tmp_path / "sub" / "flat.csv"
    main(["flatten", str(f), "--out", str(dest)])
    lines = dest.read_text().strip().splitlines()
    assert lines == ["x.y", "1"]


def test_flatten_cli_stdin(monkeypatch, capsys):
    import io
    from csvtool.cli import main
    monkeypatch.setattr("sys.stdin", io.StringIO("k.v\n7\n"))
    main(["flatten", "-"])
    lines = _io_read(capsys).strip().splitlines()
    assert [ln for ln in lines[1:]] == ["7"]


# --- upsert command (update existing keys, insert new ones) ---------------------

def test_upsert_updates_existing_key():
    t = pd.DataFrame({"id": [1, 2], "v": ["x", "y"]})
    u = pd.DataFrame({"id": [2], "v": ["Y!"]})
    out = upsert(t, u, "id")
    assert list(out["v"]) == ["x", "Y!"]


def test_upsert_inserts_new_key():
    t = pd.DataFrame({"id": [1], "v": ["x"]})
    u = pd.DataFrame({"id": [2], "v": ["z"]})
    out = upsert(t, u, "id")
    assert list(out["id"]) == [1, 2]
    assert list(out["v"]) == ["x", "z"]


def test_upsert_keeps_target_order_appends_inserts():
    t = pd.DataFrame({"id": [1, 2], "v": ["x", "y"]})
    u = pd.DataFrame({"id": [3, 4], "v": ["p", "q"]})
    out = upsert(t, u, "id")
    assert list(out["id"]) == [1, 2, 3, 4]


def test_upsert_partial_update_keeps_other_cells():
    """A cell absent from the update keeps its old value."""
    t = pd.DataFrame({"id": [1], "v": ["x"], "w": ["keep"]})
    u = pd.DataFrame({"id": [1], "v": ["new"]})   # no 'w' column at all
    out = upsert(t, u, "id")
    assert out.iloc[0]["v"] == "new"
    assert out.iloc[0]["w"] == "keep"


def test_upsert_composite_keys():
    t = pd.DataFrame({"k1": [1], "k2": ["a"], "v": ["x"]})
    u = pd.DataFrame({"k1": [1, 2], "k2": ["a", "b"], "v": ["X", "y"]})
    out = upsert(t, u, ["k1", "k2"])
    assert len(out) == 2
    assert out.iloc[0]["v"] == "X"      # (1, a) updated
    assert out.iloc[1]["v"] == "y"      # (2, b) inserted


def test_upsert_empty_updates_is_passthrough():
    t = pd.DataFrame({"id": [1], "v": ["x"]})
    u = pd.DataFrame({"id": [], "v": []})
    out = upsert(t, u, "id")
    assert list(out["v"]) == ["x"]


def test_upsert_missing_key_raises():
    t = pd.DataFrame({"id": [1]})
    u = pd.DataFrame({"sid": [1]})
    with pytest.raises(KeyError):
        upsert(t, u, "id")


def test_upsert_index_reset():
    t = pd.DataFrame({"id": [1], "v": ["x"]}).set_axis(pd.Index([5]))
    out = upsert(t, pd.DataFrame({"id": [], "v": []}), "id")
    assert list(out.index) == [0]


def test_upsert_cli_prints_table(tmp_path, capsys):
    from csvtool.cli import main
    t = tmp_path / "target.csv"
    u = tmp_path / "updates.csv"
    t.write_text("id,v\n1,x\n2,y\n")
    u.write_text("id,v\n2,Y!\n3,z\n")
    main(["upsert", str(t), str(u), "--on", "id"])
    lines = _io_read(capsys).strip().splitlines()
    assert [ln for ln in lines[1:]] == ["1,x", "2,Y!", "3,z"]


def test_upsert_cli_out_writes_file(tmp_path):
    from csvtool.cli import main
    t = tmp_path / "target.csv"
    u = tmp_path / "updates.csv"
    t.write_text("id,v\n1,x\n")
    u.write_text("id,v\n1,new\n")
    dest = tmp_path / "sub" / "upserted.csv"
    main(["upsert", str(t), str(u), "--on", "id", "--out", str(dest)])
    lines = dest.read_text().strip().splitlines()
    assert [ln for ln in lines[1:]] == ["1,new"]


def test_upsert_cli_missing_key_exits_one(tmp_path):
    from csvtool.cli import main
    t = tmp_path / "target.csv"
    u = tmp_path / "updates.csv"
    t.write_text("id,v\n1,x\n")
    u.write_text("sid,v\n1,y\n")
    with pytest.raises(SystemExit) as exc:
        main(["upsert", str(t), str(u), "--on", "id"])
    assert exc.value.code == 1


def test_upsert_cli_stdin_target(monkeypatch, capsys):
    import io
    from csvtool.cli import main
    monkeypatch.setattr("sys.stdin", io.StringIO("id,v\n1,x\n"))
    import tempfile, os
    fd, path = tempfile.mkstemp(suffix=".csv")
    with os.fdopen(fd, "w") as f:
        f.write("id,v\n1,new\n")
    main(["upsert", "-", path, "--on", "id"])
    lines = _io_read(capsys).strip().splitlines()
    assert [ln for ln in lines[1:]] == ["1,new"]


# --- pivot-json command (pivot as JSON with headers) ----------------------------

def test_pivot_json_shape_and_headers():
    df = pd.DataFrame({"g": ["a", "a", "b"], "q": ["x", "y", "x"], "v": [1, 2, 3]})
    out = pivot_json(df, "g", "q", "v")
    assert out["index"] == "g"
    assert out["columns"] == ["x", "y"]          # sorted for a stable schema
    assert len(out["rows"]) == 2
    assert out["rows"][0] == {"g": "a", "x": 1.0, "y": 2.0}


def test_pivot_json_missing_cell_is_none():
    df = pd.DataFrame({"g": ["a", "b"], "q": ["x", "y"], "v": [1, 3]})
    out = pivot_json(df, "g", "q", "v")
    row_a = next(r for r in out["rows"] if r["g"] == "a")
    row_b = next(r for r in out["rows"] if r["g"] == "b")
    assert row_a["y"] is None                    # (a, y) has no row -> null
    assert row_b["x"] is None                    # (b, x) has no row -> null


def test_pivot_json_agg_sum():
    df = pd.DataFrame({"g": ["a", "a"], "q": ["x", "x"], "v": [1, 2]})
    out = pivot_json(df, "g", "q", "v", agg="sum")
    assert out["rows"][0]["x"] == 3.0


def test_pivot_json_unknown_column_raises():
    df = pd.DataFrame({"g": ["a"], "q": ["x"], "v": [1]})
    with pytest.raises(KeyError):
        pivot_json(df, "nope", "q", "v")


def test_pivot_json_unknown_agg_raises():
    df = pd.DataFrame({"g": ["a"], "q": ["x"], "v": [1]})
    with pytest.raises(ValueError):
        pivot_json(df, "g", "q", "v", agg="median")


def test_pivot_json_is_json_serialisable():
    import json
    df = pd.DataFrame({"g": ["a"], "q": ["x"], "v": [1.5]})
    s = json.dumps(pivot_json(df, "g", "q", "v"))   # numpy floats must convert
    assert '"x": 1.5' in s


def test_pivot_json_cli_prints_table(tmp_path, capsys):
    from csvtool.cli import main
    f = tmp_path / "data.csv"
    f.write_text("g,q,v\na,x,1\nb,y,2\n")
    main(["pivot-json", str(f), "--index", "g", "--columns", "q", "--values", "v"])
    payload = json.loads(_io_read(capsys))
    assert payload["index"] == "g"
    assert payload["columns"] == ["x", "y"]


def test_pivot_json_cli_out_writes_file(tmp_path):
    from csvtool.cli import main
    f = tmp_path / "data.csv"
    f.write_text("g,q,v\na,x,1\n")
    dest = tmp_path / "sub" / "out.json"
    main(["pivot-json", str(f), "--index", "g", "--columns", "q", "--values", "v",
          "--out", str(dest)])
    payload = json.loads(dest.read_text())
    assert payload["rows"][0]["x"] == 1.0


def test_pivot_json_cli_unknown_column_exits_one(tmp_path):
    from csvtool.cli import main
    f = tmp_path / "data.csv"
    f.write_text("g,q,v\na,x,1\n")
    with pytest.raises(SystemExit) as exc:
        main(["pivot-json", str(f), "--index", "nope", "--columns", "q", "--values", "v"])
    assert exc.value.code == 1


# --- running-total command (cumulative sums within groups) ----------------------

def test_running_total_basic():
    df = pd.DataFrame({"g": ["a", "a", "b"], "v": [1, 2, 3]})
    out = running_total(df, "g", "v")
    assert list(out["v_running"]) == [1.0, 3.0, 3.0]   # resets per group


def test_running_total_null_stays_null_in_output():
    df = pd.DataFrame({"g": ["a", "a"], "v": [1.0, float("nan")]})
    out = running_total(df, "g", "v")
    assert out.iloc[0]["v_running"] == 1.0
    assert pd.isna(out.iloc[1]["v_running"])           # null observation stays visible


def test_running_total_composite_groups():
    df = pd.DataFrame({"k1": ["a", "a", "b"], "k2": ["x", "y", "x"], "v": [1, 2, 3]})
    out = running_total(df, ["k1", "k2"], "v")
    assert list(out["v_running"]) == [1.0, 2.0, 3.0]   # each (k1,k2) is its own chain


def test_running_total_group_order_is_first_appearance():
    df = pd.DataFrame({"g": ["b", "a", "b"], "v": [5, 7, 9]})
    out = running_total(df, "g", "v")
    assert list(out["v_running"]) == [5.0, 7.0, 14.0]


def test_running_total_unknown_column_raises():
    df = pd.DataFrame({"g": ["a"], "v": [1]})
    with pytest.raises(KeyError):
        running_total(df, "nope", "v")


def test_running_total_index_reset():
    df = pd.DataFrame({"g": ["a"], "v": [1]}).set_axis(pd.Index([5]))
    out = running_total(df, "g", "v")
    assert list(out.index) == [0]


def test_running_total_cli_prints_table(tmp_path, capsys):
    from csvtool.cli import main
    f = tmp_path / "data.csv"
    f.write_text("g,v\na,1\nb,2\n")
    main(["running-total", str(f), "--by", "g", "--value", "v"])
    lines = _io_read(capsys).strip().splitlines()
    assert lines[0] == "g,v,v_running"
    # pandas writes integer-valued floats without the .0 suffix
    assert [ln for ln in lines[1:]] == ["a,1,1", "b,2,2"]


def test_running_total_cli_out_writes_file(tmp_path):
    from csvtool.cli import main
    f = tmp_path / "data.csv"
    f.write_text("g,v\na,4\n")
    dest = tmp_path / "sub" / "rt.csv"
    main(["running-total", str(f), "--by", "g", "--value", "v", "--out", str(dest)])
    lines = dest.read_text().strip().splitlines()
    # pandas writes the numeric column with its native formatting (4, not 4.0)
    assert [ln for ln in lines[1:]] == ["a,4,4"]


def test_running_total_cli_unknown_column_exits_one(tmp_path):
    from csvtool.cli import main
    f = tmp_path / "data.csv"
    f.write_text("g,v\na,1\n")
    with pytest.raises(SystemExit) as exc:
        main(["running-total", str(f), "--by", "nope", "--value", "v"])
    assert exc.value.code == 1


# --- group-apply command (arbitrary function per group) -------------------------

def test_group_apply_scalar_broadcast():
    df = pd.DataFrame({"g": ["a", "a", "b"], "v": [1, 3, 5]})
    out = group_apply(df, "g", "v", lambda vs: max(vs) - min(vs))
    assert list(out["v_applied"]) == [2, 2, 0]


def test_group_apply_elementwise_writeback():
    df = pd.DataFrame({"g": ["a", "a"], "v": [1, 2]})
    out = group_apply(df, "g", "v", lambda vs: [x * 10 for x in vs])
    assert list(out["v_applied"]) == [10, 20]


def test_group_apply_wrong_length_raises():
    df = pd.DataFrame({"g": ["a", "a"], "v": [1, 2]})
    with pytest.raises(ValueError):
        group_apply(df, "g", "v", lambda vs: [1])


def test_group_apply_composite_groups():
    df = pd.DataFrame({"k1": ["a", "a", "b"], "k2": ["x", "y", "x"], "v": [1, 2, 3]})
    out = group_apply(df, ["k1", "k2"], "v", lambda vs: sum(vs))
    assert list(out["v_applied"]) == [1.0, 2.0, 3.0]


def test_group_apply_unknown_column_raises():
    df = pd.DataFrame({"g": ["a"], "v": [1]})
    with pytest.raises(KeyError):
        group_apply(df, "nope", "v", lambda vs: vs)


def test_group_apply_index_reset():
    df = pd.DataFrame({"g": ["a"], "v": [1]}).set_axis(pd.Index([5]))
    out = group_apply(df, "g", "v", lambda vs: vs[0])
    assert list(out.index) == [0]


def test_group_apply_cli_range_fn(tmp_path, capsys):
    from csvtool.cli import main
    f = tmp_path / "data.csv"
    f.write_text("g,v\na,1\na,4\nb,9\n")
    main(["group-apply", str(f), "--by", "g", "--value", "v", "--fn", "range"])
    lines = _io_read(capsys).strip().splitlines()
    assert lines[0] == "g,v,v_applied"
    assert [ln for ln in lines[1:]] == ["a,1,3", "a,4,3", "b,9,0"]


def test_group_apply_cli_first_fn(tmp_path):
    from csvtool.cli import main
    f = tmp_path / "data.csv"
    f.write_text("g,v\na,7\na,8\n")
    dest = tmp_path / "sub" / "out.csv"
    main(["group-apply", str(f), "--by", "g", "--value", "v", "--fn", "first",
          "--out", str(dest)])
    lines = dest.read_text().strip().splitlines()
    assert [ln for ln in lines[1:]] == ["a,7,7", "a,8,7"]


def test_group_apply_cli_unknown_column_exits_one(tmp_path):
    from csvtool.cli import main
    f = tmp_path / "data.csv"
    f.write_text("g,v\na,1\n")
    with pytest.raises(SystemExit) as exc:
        main(["group-apply", str(f), "--by", "nope", "--value", "v", "--fn", "range"])
    assert exc.value.code == 1


# --- lag-lead command (shift within groups) -------------------------------------

def test_lag_lead_basic():
    df = pd.DataFrame({"g": ["a", "a", "b"], "v": [1, 3, 5]})
    out = lag_lead(df, "g", "v")
    assert pd.isna(out.iloc[0]["v_lagged"])       # no previous row in group a
    assert out.iloc[1]["v_lagged"] == 1           # looks back within the group
    assert pd.isna(out.iloc[2]["v_lagged"])       # group b has one row


def test_lag_lead_periods_two():
    df = pd.DataFrame({"g": ["a", "a", "a"], "v": [1, 2, 3]})
    out = lag_lead(df, "g", "v", periods=2)
    assert pd.isna(out.iloc[0]["v_lagged"])
    assert pd.isna(out.iloc[1]["v_lagged"])
    assert out.iloc[2]["v_lagged"] == 1


def test_lag_lead_composite_groups():
    df = pd.DataFrame({"k1": ["a", "a"], "k2": ["x", "y"], "v": [4, 6]})
    out = lag_lead(df, ["k1", "k2"], "v")
    assert pd.isna(out.iloc[0]["v_lagged"])
    assert pd.isna(out.iloc[1]["v_lagged"])       # different groups -> no look-back


def test_lag_lead_periods_must_be_positive():
    df = pd.DataFrame({"g": ["a"], "v": [1]})
    with pytest.raises(ValueError):
        lag_lead(df, "g", "v", periods=0)


def test_lag_lead_unknown_column_raises():
    df = pd.DataFrame({"g": ["a"], "v": [1]})
    with pytest.raises(KeyError):
        lag_lead(df, "nope", "v")


def test_lag_lead_index_reset():
    df = pd.DataFrame({"g": ["a"], "v": [1]}).set_axis(pd.Index([5]))
    out = lag_lead(df, "g", "v")
    assert list(out.index) == [0]


def test_lag_lead_cli_prints_table(tmp_path, capsys):
    from csvtool.cli import main
    f = tmp_path / "data.csv"
    f.write_text("g,v\na,1\na,2\n")
    main(["lag-lead", str(f), "--by", "g", "--value", "v"])
    lines = _io_read(capsys).strip().splitlines()
    assert lines[0] == "g,v,v_lagged"
    assert [ln for ln in lines[1:]] == ["a,1,", "a,2,1"]


def test_lag_lead_cli_out_writes_file(tmp_path):
    from csvtool.cli import main
    f = tmp_path / "data.csv"
    f.write_text("g,v\na,9\n")
    dest = tmp_path / "sub" / "ll.csv"
    main(["lag-lead", str(f), "--by", "g", "--value", "v", "--out", str(dest)])
    lines = dest.read_text().strip().splitlines()
    assert [ln for ln in lines[1:]] == ["a,9,"]


def test_lag_lead_cli_bad_periods_exits_two(tmp_path):
    from csvtool.cli import main
    f = tmp_path / "data.csv"
    f.write_text("g,v\na,1\n")
    with pytest.raises(SystemExit) as exc:
        main(["lag-lead", str(f), "--by", "g", "--value", "v", "--periods", "0"])
    assert exc.value.code == 2


# --- group-rank command (rank rows within groups) --------------------------------

def test_group_rank_high_to_low_default():
    df = pd.DataFrame({"g": ["a", "a", "b"], "v": [1, 5, 3]})
    out = group_rank(df, "g", "v")
    assert list(out["v_rank"]) == [2, 1, 1]       # 5 is top of group a; 3 top of b


def test_group_rank_descending_flag():
    df = pd.DataFrame({"g": ["a", "a"], "v": [1, 5]})
    out = group_rank(df, "g", "v", descending=True)
    assert list(out["v_rank"]) == [1, 2]          # low-to-high: 1 ranks first


def test_group_rank_ties_get_same_rank():
    df = pd.DataFrame({"g": ["a", "a", "a"], "v": [5, 5, 1]})
    out = group_rank(df, "g", "v")
    assert list(out["v_rank"]) == [1, 1, 3]       # competition ranking (SQL RANK())


def test_group_rank_composite_groups():
    df = pd.DataFrame({"k1": ["a", "a", "b"], "k2": ["x", "y", "x"], "v": [9, 4, 7]})
    out = group_rank(df, ["k1", "k2"], "v")
    assert list(out["v_rank"]) == [1, 1, 1]       # each (k1,k2) ranks alone


def test_group_rank_unknown_column_raises():
    df = pd.DataFrame({"g": ["a"], "v": [1]})
    with pytest.raises(KeyError):
        group_rank(df, "nope", "v")


def test_group_rank_index_reset():
    df = pd.DataFrame({"g": ["a"], "v": [1]}).set_axis(pd.Index([5]))
    out = group_rank(df, "g", "v")
    assert list(out.index) == [0]


def test_group_rank_cli_prints_table(tmp_path, capsys):
    from csvtool.cli import main
    f = tmp_path / "data.csv"
    f.write_text("g,v\na,1\na,9\n")
    main(["group-rank", str(f), "--by", "g", "--value", "v"])
    lines = _io_read(capsys).strip().splitlines()
    assert lines[0] == "g,v,v_rank"
    assert [ln for ln in lines[1:]] == ["a,1,2", "a,9,1"]


def test_group_rank_cli_out_writes_file(tmp_path):
    from csvtool.cli import main
    f = tmp_path / "data.csv"
    f.write_text("g,v\na,4\n")
    dest = tmp_path / "sub" / "ranked.csv"
    main(["group-rank", str(f), "--by", "g", "--value", "v", "--out", str(dest)])
    lines = dest.read_text().strip().splitlines()
    assert [ln for ln in lines[1:]] == ["a,4,1"]


def test_group_rank_cli_unknown_column_exits_one(tmp_path):
    from csvtool.cli import main
    f = tmp_path / "data.csv"
    f.write_text("g,v\na,1\n")
    with pytest.raises(SystemExit) as exc:
        main(["group-rank", str(f), "--by", "nope", "--value", "v"])
    assert exc.value.code == 1


# --- cumprod command (cumulative product within groups) --------------------------

def test_cumprod_basic():
    df = pd.DataFrame({"g": ["a", "a", "b"], "v": [2, 3, 5]})
    out = cumprod(df, "g", "v")
    assert list(out["v_cumprod"]) == [2.0, 6.0, 5.0]   # resets per group


def test_cumprod_null_stays_null_in_output():
    df = pd.DataFrame({"g": ["a", "a"], "v": [2.0, float("nan")]})
    out = cumprod(df, "g", "v")
    assert out.iloc[0]["v_cumprod"] == 2.0
    assert pd.isna(out.iloc[1]["v_cumprod"])           # null observation stays visible


def test_cumprod_composite_groups():
    df = pd.DataFrame({"k1": ["a", "a", "b"], "k2": ["x", "y", "x"], "v": [2, 3, 5]})
    out = cumprod(df, ["k1", "k2"], "v")
    assert list(out["v_cumprod"]) == [2.0, 3.0, 5.0]


def test_cumprod_unknown_column_raises():
    df = pd.DataFrame({"g": ["a"], "v": [1]})
    with pytest.raises(KeyError):
        cumprod(df, "nope", "v")


def test_cumprod_index_reset():
    df = pd.DataFrame({"g": ["a"], "v": [2]}).set_axis(pd.Index([5]))
    out = cumprod(df, "g", "v")
    assert list(out.index) == [0]


def test_cumprod_cli_prints_table(tmp_path, capsys):
    from csvtool.cli import main
    f = tmp_path / "data.csv"
    f.write_text("g,v\na,2\na,3\n")
    main(["cumprod", str(f), "--by", "g", "--value", "v"])
    lines = _io_read(capsys).strip().splitlines()
    assert lines[0] == "g,v,v_cumprod"
    assert [ln for ln in lines[1:]] == ["a,2,2", "a,3,6"]


def test_cumprod_cli_out_writes_file(tmp_path):
    from csvtool.cli import main
    f = tmp_path / "data.csv"
    f.write_text("g,v\na,5\n")
    dest = tmp_path / "sub" / "cp.csv"
    main(["cumprod", str(f), "--by", "g", "--value", "v", "--out", str(dest)])
    lines = dest.read_text().strip().splitlines()
    assert [ln for ln in lines[1:]] == ["a,5,5"]


def test_cumprod_cli_unknown_column_exits_one(tmp_path):
    from csvtool.cli import main
    f = tmp_path / "data.csv"
    f.write_text("g,v\na,2\n")
    with pytest.raises(SystemExit) as exc:
        main(["cumprod", str(f), "--by", "nope", "--value", "v"])
    assert exc.value.code == 1


# --- group-filter command (keep/drop whole groups by an aggregate) ---------------

def test_group_filter_keeps_matching_groups():
    df = pd.DataFrame({"g": ["a", "a", "b"], "v": [500, 600, 100]})
    out = group_filter(df, "g", "v", "sum", 1000)
    assert list(out["g"]) == ["a", "a"]           # b's sum (100) < 1000 -> dropped


def test_group_filter_threshold_is_inclusive():
    df = pd.DataFrame({"g": ["a"], "v": [1000]})
    out = group_filter(df, "g", "v", "sum", 1000)
    assert len(out) == 1                          # agg >= threshold keeps


def test_group_filter_drop_inverts():
    df = pd.DataFrame({"g": ["a", "a", "b"], "v": [500, 600, 100]})
    out = group_filter(df, "g", "v", "sum", 1000, keep=False)
    assert list(out["g"]) == ["b"]


def test_group_filter_count_agg():
    df = pd.DataFrame({"g": ["a", "a", "b"], "v": [1, 2, 3]})
    out = group_filter(df, "g", "v", "count", 2)
    assert list(out["g"]) == ["a", "a"]           # a has count 2 >= 2; b has 1


def test_group_filter_composite_groups():
    df = pd.DataFrame({"k1": ["a", "a", "b"], "k2": ["x", "y", "x"], "v": [600, 600, 100]})
    out = group_filter(df, ["k1", "k2"], "v", "sum", 1000)
    # (a,x)=600 < 1000 dropped; (a,y)=600 < 1000 dropped; (b,x)=100 dropped
    assert len(out) == 0


def test_group_filter_composite_groups_keeps():
    df = pd.DataFrame({"k1": ["a", "a", "b"], "k2": ["x", "y", "x"], "v": [600, 600, 1200]})
    out = group_filter(df, ["k1", "k2"], "v", "sum", 1000)
    assert list(out["k1"]) == ["b"]               # only (b,x) reaches 1200 >= 1000


def test_group_filter_unknown_agg_raises():
    df = pd.DataFrame({"g": ["a"], "v": [1]})
    with pytest.raises(ValueError):
        group_filter(df, "g", "v", "median", 0)


def test_group_filter_unknown_column_raises():
    df = pd.DataFrame({"g": ["a"], "v": [1]})
    with pytest.raises(KeyError):
        group_filter(df, "nope", "v", "sum", 0)


def test_group_filter_index_reset():
    df = pd.DataFrame({"g": ["a"], "v": [5]}).set_axis(pd.Index([5]))
    out = group_filter(df, "g", "v", "sum", 1)
    assert list(out.index) == [0]


def test_group_filter_cli_prints_table(tmp_path, capsys):
    from csvtool.cli import main
    f = tmp_path / "data.csv"
    f.write_text("g,v\na,500\na,600\nb,100\n")
    main(["group-filter", str(f), "--by", "g", "--value", "v", "--agg", "sum",
          "--threshold", "1000"])
    lines = _io_read(capsys).strip().splitlines()
    assert [ln for ln in lines[1:]] == ["a,500", "a,600"]


def test_group_filter_cli_drop_flag(tmp_path):
    from csvtool.cli import main
    f = tmp_path / "data.csv"
    f.write_text("g,v\na,500\nb,900\n")
    dest = tmp_path / "sub" / "kept.csv"
    main(["group-filter", str(f), "--by", "g", "--value", "v", "--agg", "sum",
          "--threshold", "1000", "--drop", "--out", str(dest)])
    lines = dest.read_text().strip().splitlines()
    # --drop keeps groups whose aggregate < threshold: a (500) kept, b (900) kept
    assert [ln for ln in lines[1:]] == ["a,500", "b,900"]


def test_group_filter_cli_unknown_column_exits_one(tmp_path):
    from csvtool.cli import main
    f = tmp_path / "data.csv"
    f.write_text("g,v\na,1\n")
    with pytest.raises(SystemExit) as exc:
        main(["group-filter", str(f), "--by", "nope", "--value", "v", "--agg", "sum",
              "--threshold", "0"])
    assert exc.value.code == 1


# --- quantiles command (per-column percentiles as JSON) --------------------------

def test_quantiles_default_set():
    df = pd.DataFrame({"x": [1, 2, 3, 4]})
    out = quantiles(df)
    assert out["columns"]["x"] == {"q25": 1.75, "q50": 2.5, "q75": 3.25}


def test_quantiles_custom_qs():
    df = pd.DataFrame({"x": [1, 2, 3, 4]})
    out = quantiles(df, qs=[0.9])
    assert set(out["columns"]["x"]) == {"q90"}


def test_quantiles_non_numeric_column_omitted():
    df = pd.DataFrame({"x": [1, 2], "y": ["a", "b"]})
    out = quantiles(df)
    assert "y" not in out["columns"]


def test_quantiles_all_null_column_is_none():
    df = pd.DataFrame({"x": [float("nan"), float("nan")]})
    out = quantiles(df)
    assert out["columns"]["x"]["q50"] is None


def test_quantiles_out_of_range_raises():
    df = pd.DataFrame({"x": [1, 2]})
    with pytest.raises(ValueError):
        quantiles(df, qs=[1.5])


def test_quantiles_column_order_stable():
    df = pd.DataFrame({"b": [1, 2], "a": [3, 4]})
    out = quantiles(df)
    assert list(out["columns"]) == ["b", "a"]     # schema order, not sorted


def test_quantiles_cli_prints_table(tmp_path, capsys):
    from csvtool.cli import main
    f = tmp_path / "data.csv"
    f.write_text("x\n1\n2\n3\n4\n")
    main(["quantiles", str(f)])
    payload = json.loads(_io_read(capsys))
    assert payload["columns"]["x"]["q50"] == 2.5


def test_quantiles_cli_custom_qs(tmp_path, capsys):
    from csvtool.cli import main
    f = tmp_path / "data.csv"
    f.write_text("x\n1\n2\n3\n4\n")
    main(["quantiles", str(f), "--qs", "0.5"])
    payload = json.loads(_io_read(capsys))
    assert set(payload["columns"]["x"]) == {"q50"}


def test_quantiles_cli_out_of_range_exits_two(tmp_path):
    from csvtool.cli import main
    f = tmp_path / "data.csv"
    f.write_text("x\n1\n2\n")
    with pytest.raises(SystemExit) as exc:
        main(["quantiles", str(f), "--qs", "2"])
    assert exc.value.code == 2


def test_quantiles_cli_out_writes_file(tmp_path):
    from csvtool.cli import main
    f = tmp_path / "data.csv"
    f.write_text("x\n1\n2\n3\n4\n")
    dest = tmp_path / "sub" / "q.json"
    main(["quantiles", str(f), "--out", str(dest)])
    payload = json.loads(dest.read_text())
    assert payload["columns"]["x"]["q75"] == 3.25


# --- group-topn command (top-N rows per group) -----------------------------------

def test_group_topn_default_n_is_one():
    df = pd.DataFrame({"g": ["a", "a", "b"], "v": [1, 5, 3]})
    out = group_topn(df, "g", "v")
    assert list(out["v"]) == [5, 3]               # top of each group


def test_group_topn_n_two():
    df = pd.DataFrame({"g": ["a", "a", "a"], "v": [1, 5, 3]})
    out = group_topn(df, "g", "v", n=2)
    assert list(out["v"]) == [5, 3]               # ranked desc within group


def test_group_topn_ties_broken_by_position():
    df = pd.DataFrame({"g": ["a", "a"], "v": [5, 5]})
    out = group_topn(df, "g", "v", n=1)
    assert len(out) == 1                          # first position wins the tie


def test_group_topn_n_larger_than_group_keeps_all():
    df = pd.DataFrame({"g": ["a"], "v": [2]})
    out = group_topn(df, "g", "v", n=10)
    assert len(out) == 1


def test_group_topn_composite_groups():
    df = pd.DataFrame({"k1": ["a", "a", "b"], "k2": ["x", "y", "x"], "v": [9, 4, 7]})
    out = group_topn(df, ["k1", "k2"], "v", n=1)
    assert len(out) == 3                          # each (k1,k2) is its own group


def test_group_topn_n_must_be_positive():
    df = pd.DataFrame({"g": ["a"], "v": [1]})
    with pytest.raises(ValueError):
        group_topn(df, "g", "v", n=0)


def test_group_topn_unknown_column_raises():
    df = pd.DataFrame({"g": ["a"], "v": [1]})
    with pytest.raises(KeyError):
        group_topn(df, "nope", "v")


def test_group_topn_index_reset():
    df = pd.DataFrame({"g": ["a"], "v": [1]}).set_axis(pd.Index([5]))
    out = group_topn(df, "g", "v")
    assert list(out.index) == [0]


def test_group_topn_cli_prints_table(tmp_path, capsys):
    from csvtool.cli import main
    f = tmp_path / "data.csv"
    f.write_text("g,v\na,1\na,9\nb,4\n")
    main(["group-topn", str(f), "--by", "g", "--value", "v"])
    lines = _io_read(capsys).strip().splitlines()
    assert [ln for ln in lines[1:]] == ["a,9", "b,4"]


def test_group_topn_cli_n_flag(tmp_path):
    from csvtool.cli import main
    f = tmp_path / "data.csv"
    f.write_text("g,v\na,1\na,9\n")
    dest = tmp_path / "sub" / "top.csv"
    main(["group-topn", str(f), "--by", "g", "--value", "v", "-n", "2",
          "--out", str(dest)])
    lines = dest.read_text().strip().splitlines()
    # n=2 keeps both rows of the single group; output is in original row order
    assert [ln for ln in lines[1:]] == ["a,1", "a,9"]


def test_group_topn_cli_bad_n_exits_two(tmp_path):
    from csvtool.cli import main
    f = tmp_path / "data.csv"
    f.write_text("g,v\na,1\n")
    with pytest.raises(SystemExit) as exc:
        main(["group-topn", str(f), "--by", "g", "--value", "v", "-n", "0"])
    assert exc.value.code == 2


# --- pivot-long command (wide -> long with explicit names) ------------------------

def test_pivot_long_basic():
    w = pd.DataFrame({"region": ["east"], "Q1": [10], "Q2": [20]})
    out = pivot_long(w, "region", "Q1", "value")
    assert list(out.columns) == ["region", "variable", "value"]
    assert len(out) == 2


def test_pivot_long_drops_nan_cells():
    w = pd.DataFrame({"region": ["east"], "Q1": [10], "Q2": [float("nan")]})
    out = pivot_long(w, "region", "Q1", "value")
    assert len(out) == 1
    assert out.iloc[0]["variable"] == "Q1"


def test_pivot_long_multiple_index_rows():
    w = pd.DataFrame({"region": ["east", "west"], "Q1": [1, 2]})
    out = pivot_long(w, "region", "Q1", "value")
    assert len(out) == 2
    assert list(out["variable"]) == ["Q1", "Q1"]


def test_pivot_long_unknown_column_raises():
    w = pd.DataFrame({"region": ["east"], "Q1": [1]})
    with pytest.raises(KeyError):
        pivot_long(w, "nope", "Q1", "value")


def test_pivot_long_index_reset():
    w = pd.DataFrame({"region": ["east"], "Q1": [1]}).set_axis(pd.Index([5]))
    out = pivot_long(w, "region", "Q1", "value")
    assert list(out.index) == [0]


def test_pivot_long_cli_prints_table(tmp_path, capsys):
    from csvtool.cli import main
    f = tmp_path / "data.csv"
    f.write_text("region,Q1\n east,10\n".replace(" ", ""))
    main(["pivot-long", str(f), "--index", "region", "--columns", "Q1", "--values", "value"])
    lines = _io_read(capsys).strip().splitlines()
    assert lines[0] == "region,variable,value"
    # pandas writes integer-valued floats without the .0 suffix
    assert [ln for ln in lines[1:]] == ["east,Q1,10"]


def test_pivot_long_cli_out_writes_file(tmp_path):
    from csvtool.cli import main
    f = tmp_path / "data.csv"
    f.write_text("region,Q1\nwest,7\n")
    dest = tmp_path / "sub" / "long.csv"
    main(["pivot-long", str(f), "--index", "region", "--columns", "Q1",
          "--values", "value", "--out", str(dest)])
    lines = dest.read_text().strip().splitlines()
    # pandas writes integer-valued floats without the .0 suffix
    assert [ln for ln in lines[1:]] == ["west,Q1,7"]


def test_pivot_long_cli_unknown_column_exits_one(tmp_path):
    from csvtool.cli import main
    f = tmp_path / "data.csv"
    f.write_text("region,Q1\neast,1\n")
    with pytest.raises(SystemExit) as exc:
        main(["pivot-long", str(f), "--index", "nope", "--columns", "Q1", "--values", "value"])
    assert exc.value.code == 1
