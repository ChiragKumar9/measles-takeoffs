"""
The console report of a table script: what the table is, the file it was written to and the table itself, so that
a reader of the log knows what every number is without opening the script.
"""

import textwrap

import polars as pl

LINE = "=" * 78


def report_table(table, path, title, what, columns=None, max_rows=60):
    """
    Print a titled report of `table` (a polars DataFrame that a script just wrote to `path`).

    title:    the name of the table.
    what:     one or two sentences on what each row and number is.
    columns:  {column name: what it is} for the columns that need a word of explanation (optional).
    max_rows: the rows printed (all of them are in the file).
    """
    print(f"\n{LINE}\nTABLE: {title}\n{LINE}")
    print(textwrap.fill(what, width=78))
    print(f"\nFile: {path}  ({table.height} rows x {table.width} columns)")
    if columns:
        print("Columns:")
        for name, meaning in columns.items():
            print(
                textwrap.fill(
                    f"{name}: {meaning}",
                    width=78,
                    initial_indent="  ",
                    subsequent_indent="      ",
                )
            )
    print()
    with pl.Config(
        tbl_rows=max_rows,
        tbl_cols=-1,
        tbl_width_chars=200,
        fmt_str_lengths=70,
        tbl_hide_dataframe_shape=True,
        tbl_hide_column_data_types=True,
    ):
        print(table)
    if table.height > max_rows:
        print(
            f"(the first {max_rows} of {table.height} rows; all rows are in the file)"
        )
    print(LINE)
