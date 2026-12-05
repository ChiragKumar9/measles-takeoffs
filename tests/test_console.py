import polars as pl

from outbreak_size.console import report_table


def test_report_names_the_table_the_file_and_the_columns(capsys):
    table = pl.DataFrame(
        {"scenario": ["a", "b", "c"], "median": [1.0, 2.0, 3.0]}
    )
    report_table(
        table,
        "figures/x.csv",
        "Toy table",
        "One row per scenario.",
        {"median": "the median cases"},
        max_rows=2,
    )
    out = capsys.readouterr().out
    assert "TABLE: Toy table" in out
    assert "File: figures/x.csv  (3 rows x 2 columns)" in out
    assert "median: the median cases" in out
    assert "the first 2 of 3 rows" in out
